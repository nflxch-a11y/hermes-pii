"""Australian PII recognizers: phone, TFN, ABN, ACN, Medicare, BSB, bank account, driver
licence, street/postal addresses, and label-driven person names.

Presidio ships ``AuAbnRecognizer``, ``AuAcnRecognizer``, ``AuTfnRecognizer`` and
``AuMedicareRecognizer``. They were evaluated and replaced here because they
- accept only space separators (no hyphens) and no 8-digit TFNs or Medicare IRN suffixes;
- turn any checksum-valid 9/10/11-digit run into a 1.0-score hit with no negative context,
  so invoice, order and receipt numbers are redacted (1 in 11 random 9-digit numbers pass the
  TFN checksum);
- cannot tell a TFN from an ACN (same 3-3-3 layout) because context only boosts scores.

Here, every candidate is matched with explicit digit boundaries, validated by checksum where one
exists, and resolved against the closest preceding label ("TFN", "ABN", "Invoice", "Order", ...).
The closest label wins, so "Tax Invoice ABN 12 ..." is an ABN while "Invoice No 12..." is not.
All functions are pure and deterministic.
"""
import re

from presidio_analyzer import EntityRecognizer, RecognizerResult

from . import au_data

ENTITIES = (
    "AU_PHONE_NUMBER", "AU_TFN", "AU_ABN", "AU_ACN", "AU_MEDICARE", "AU_BSB", "AU_BANK_ACCOUNT",
    "AU_DRIVER_LICENCE", "AU_ADDRESS",
)
RECOGNIZER_NAME = "AuPiiRecognizer"

# --------------------------------------------------------------------------- checksums


def _digits(value):
    return [int(c) for c in value if c.isdigit()]


def abn_valid(value):
    d = _digits(value)
    if len(d) != 11 or d[0] == 0:
        return False
    d[0] -= 1
    weights = (10, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19)
    return sum(a * b for a, b in zip(d, weights)) % 89 == 0


def acn_valid(value):
    d = _digits(value)
    if len(d) != 9:
        return False
    total = sum(a * b for a, b in zip(d, (8, 7, 6, 5, 4, 3, 2, 1)))
    return (10 - total % 10) % 10 == d[8]


def tfn_valid(value):
    d = _digits(value)
    if len(d) == 9:
        weights = (1, 4, 3, 7, 5, 8, 6, 9, 10)
    elif len(d) == 8:
        weights = (10, 7, 8, 4, 6, 3, 5, 1)
    else:
        return False
    if not any(d):
        return False
    return sum(a * b for a, b in zip(d, weights)) % 11 == 0


def medicare_valid(value):
    d = _digits(value)
    if len(d) < 9 or d[0] not in (2, 3, 4, 5, 6):
        return False
    return sum(a * b for a, b in zip(d, (1, 3, 7, 9, 1, 3, 7, 9))) % 10 == d[8]


# --------------------------------------------------------------------------- labels

_POSITIVE = {
    "tfn": ("tfn", "t.f.n.", "tax file number", "tax file no", "tax file"),
    "abn": ("abn", "a.b.n.", "a.b.n", "australian business number"),
    "acn": ("acn", "a.c.n.", "a.c.n", "australian company number", "arbn"),
    "medicare": ("medicare", "medicare card", "medicare number", "medicare no", "irn"),
    "bsb": ("bsb", "b.s.b.", "bank state branch"),
    "account": ("account", "acc", "acct", "a/c", "account number", "account no", "acc no", "acct no",
                "bank account", "account #", "acc #", "acct #"),
    "licence": ("licence", "license", "driver licence", "driver license", "driver's licence",
                "driver's license", "driver’s licence", "driver’s license", "drivers licence",
                "drivers license", "dl", "lic", "lic no", "lic. no", "lic no.", "lic. no.", "lic#", "lic #",
                "licence no", "license no", "licence no.", "license no.", "licence number", "license number",
                "licence #", "license #", "licence#", "dl no", "dl no.", "dl#", "dl number",
                "driver's lic", "drivers lic", "driver lic", "driver’s lic", "licence card number",
                "driver licence card", "driving licence", "driving license"),
}
_LABEL_CATEGORY = {}
for _category, _words in _POSITIVE.items():
    for _word in _words:
        _LABEL_CATEGORY[_word] = _category
for _word in au_data.NEGATIVE_LABELS:
    _LABEL_CATEGORY.setdefault(_word, "negative")


def _keyword_regex(words):
    alternatives = []
    for word in sorted(set(words), key=lambda w: (-len(w), w)):
        alternatives.append(re.escape(word).replace(r"\ ", r"\s+"))
    return re.compile(r"(?<![A-Za-z])(?:" + "|".join(alternatives) + r")(?![A-Za-z])", re.IGNORECASE)


_LABEL_RE = _keyword_regex(_LABEL_CATEGORY)
_FILLER = r"(?:number|num|nbr|no|is|card|details|of|the|holder|for|code|id|nsw|vic|qld|wa|sa|tas|act|nt)"
_GAP_BEFORE = re.compile(r"^[\s:#.\-\u2013()\[\]/'’]*(?:" + _FILLER + r"\.?[\s:#.\-\u2013()\[\]/]*){0,3}$", re.IGNORECASE)
_GAP_AFTER = re.compile(r"^[\s:#.\-\u2013()\[\]/,]*$")


def _norm_label(value):
    return re.sub(r"\s+", " ", value.lower())


def label_before(text, start, window=48):
    """Category of the closest label that directly precedes ``start`` (or None)."""
    segment = text[max(0, start - window):start]
    last = None
    for last in _LABEL_RE.finditer(segment):
        pass
    if last is None or not _GAP_BEFORE.match(segment[last.end():]):
        return None
    return _LABEL_CATEGORY.get(_norm_label(last.group(0)))


def label_after(text, end, window=24):
    segment = text[end:end + window]
    match = _LABEL_RE.search(segment)
    if match is None or not _GAP_AFTER.match(segment[:match.start()]):
        return None
    return _LABEL_CATEGORY.get(_norm_label(match.group(0)))


# --------------------------------------------------------------------------- numeric patterns

# A numeric candidate must not continue a word, amount, date, code, or longer digit group.
_START = r"(?<![\w$@#+.,/\-])(?<!\d[ \-])"
_END = r"(?![\w@]|[.,/\-]?\d|[ \-]\d)"
_SEP = r"[ \-\u00a0]?"

_PHONE_RE = re.compile(
    _START + r"(?:"
    r"(?:(?:\+|00|0011[ ]?)[ ]?61|\(\+?61\)|\+\(61\))[ \-]?(?:\(0\)[ \-]?)?\(?[2-478]\)?(?:[ \-]?\d){8}"
    r"|(?:\(0[2-478]\)|0[2-478])(?:[ \-]?\d){8}"
    r")" + _END
)
_NINE_RE = re.compile(_START + r"\d{3}" + _SEP + r"\d{3}" + _SEP + r"\d{2,3}" + _END)
# Any whitespace/hyphen grouping of 11 digits.
_ABN_RE = re.compile(_START + r"[1-9](?:[ \u00a0\-]{0,2}\d){10}" + _END)
# Any grouping of 10 digits, optional IRN as "-1", "/1", or an 11th digit.
_MEDICARE_RE = re.compile(
    _START + r"[2-6]\d{3}(?:[ \-]?\d){6}(?:[ ]?[\-/][ ]?[1-9]|[ ]?\d)?" + _END)
_BSB_RE = re.compile(_START + r"\d{3}[ \-]?\d{3}" + _END)
_BSB_ACCOUNT_RE = re.compile(_START + r"(?P<bsb>\d{3}-\d{3})[ ,;/]{1,3}(?P<acc>\d(?:[ \-]?\d){5,9})" + _END)
_ACCOUNT_RE = re.compile(_START + r"\d(?:[ \-]?\d){5,9}" + _END)
_LICENCE_RE = re.compile(
    r"(?<![\w$@#+.,/\-])(?:[A-Z]{1,2}\d{4,9}|\d{4,9}[A-Z]{1,2}|\d{3}[ ]\d{3}[ ]\d{3}|\d{2,4}[ ]\d{3}[ ]\d{3}|\d{5,10})"
    r"(?![\w@]|[.,/\-]?\d)")

_AU_BUSINESS_RE = re.compile(r"^(?:61)?(?:13\d{4}|1[38]00\d{6})$")


def is_business_number(value):
    """13 xx xx, 1300 and 1800 numbers are business numbers (left unredacted, R5)."""
    return bool(_AU_BUSINESS_RE.match("".join(c for c in value if c.isdigit())))


def _phones(text):
    for match in _PHONE_RE.finditer(text):
        if label_before(text, match.start()) in ("negative", "account", "licence", "tfn", "abn", "acn",
                                                 "medicare", "bsb"):
            continue
        yield match.start(), match.end(), "AU_PHONE_NUMBER", 0.9


def _nine_digit_ids(text):
    """TFN (8/9 digits) and ACN (9 digits): both require a label because the layouts collide."""
    for match in _NINE_RE.finditer(text):
        value = match.group(0)
        label = label_before(text, match.start()) or label_after(text, match.end())
        if label == "tfn" and tfn_valid(value):
            yield match.start(), match.end(), "AU_TFN", 0.95
        elif label == "acn" and acn_valid(value):
            yield match.start(), match.end(), "AU_ACN", 0.95


def _abns(text):
    for match in _ABN_RE.finditer(text):
        label = label_before(text, match.start())
        if label == "abn" or (abn_valid(match.group(0)) and label not in (
                "negative", "account", "tfn", "acn", "medicare", "licence")):
            yield match.start(), match.end(), "AU_ABN", 0.95


def _medicare(text):
    for match in _MEDICARE_RE.finditer(text):
        value = match.group(0)
        if not medicare_valid(value):
            continue
        label = label_before(text, match.start()) or label_after(text, match.end())
        digits = sum(c.isdigit() for c in value)
        if digits == 11 and label != "medicare" and abn_valid(value):
            continue  # a checksum-valid ABN wins an unlabelled 11-digit collision
        grouped = not value.isdigit()
        if label == "medicare" or (label is None and (grouped or digits == 11)):
            yield match.start(), match.end(), "AU_MEDICARE", 0.95


def _bank(text):
    for match in _BSB_ACCOUNT_RE.finditer(text):
        if label_before(text, match.start()) in (None, "bsb", "account"):
            yield match.start("bsb"), match.end("bsb"), "AU_BSB", 0.9
            yield match.start("acc"), match.end("acc"), "AU_BANK_ACCOUNT", 0.9
    for match in _BSB_RE.finditer(text):
        if label_before(text, match.start()) == "bsb":
            yield match.start(), match.end(), "AU_BSB", 0.95
    for match in _ACCOUNT_RE.finditer(text):
        if label_before(text, match.start()) == "account":
            yield match.start(), match.end(), "AU_BANK_ACCOUNT", 0.95


def _licences(text):
    for match in _LICENCE_RE.finditer(text):
        if label_before(text, match.start(), window=64) == "licence":
            yield match.start(), match.end(), "AU_DRIVER_LICENCE", 0.9


# --------------------------------------------------------------------------- addresses


def _alt(words, upper=True):
    variants = set()
    for word in words:
        variants.add(word)
        if upper:
            variants.add(word.upper())
    return "(?:" + "|".join(re.escape(w) for w in sorted(variants, key=lambda w: (-len(w), w))) + ")"


_NAMEWORD = r"[A-Z][A-Za-z'’\-]*"
_STREET_TYPE = _alt(au_data.STREET_TYPES) + r"(?![A-Za-z0-9])"
_STATE = "(?:" + _alt(au_data.STATES_FULL) + "|" + _alt(au_data.STATES_ABBR, upper=False) + "|Vic|Qld|Tas)(?![A-Za-z])"
_UNIT = _alt(au_data.UNIT_PREFIXES) + r"\.?[ ]?\d{1,5}[A-Za-z]?"
_NUMBER = r"\d{1,5}(?:[ ]?[A-Za-z](?![A-Za-z]))?(?:[ ]?[\-\u2013][ ]?\d{1,5}[A-Za-z]?)?"
_STREET_START = (
    r"(?:(?:" + _UNIT + r"(?:[ \t]*,[ \t]*|[ \t]*/[ \t]*|\s+))+(?:(?:\d{1,5}[A-Za-z]?[ ]?/[ ]?)?" + _NUMBER + r"[ ]+)?"
    r"|(?:\d{1,5}[A-Za-z]?[ ]?/[ ]?)?" + _NUMBER + r"[ ]+)"
)
_STREET = _STREET_START + _NAMEWORD + r"(?:[ ]" + _NAMEWORD + r"){0,3}?[ ]" + _STREET_TYPE
# Street line with an unknown street type: only accepted when a full locality with postcode follows.
_STREET_LOOSE = _STREET_START + _NAMEWORD + r"(?:[ ]" + _NAMEWORD + r"){0,4}"
_SUBURB = r"[A-Z][A-Za-z'’\-]+(?:[ ][A-Z][A-Za-z'’\-]+){0,3}"
_LOCALITY_SEP = r"(?:[ \t]*,[ \t]*\n?[ \t]*|[ \t]*\n[ \t]*|[ \t]+)"
_POSTCODE = r"\d{4}(?!\d)"
_LOCALITY = (
    _SUBURB + r"(?:,[ \t]*|[ \t]+)" + _STATE + r"(?:,?[ \t]+" + _POSTCODE + r")?(?:,?[ \t]+Australia)?"
)
_LOCALITY_FULL = _SUBURB + r"(?:,[ \t]*|[ \t]+)" + _STATE + r",?[ \t]+" + _POSTCODE + r"(?:,?[ \t]+Australia)?"
_POBOX = r"(?i:p\.?[ ]?o\.?[ ]?box|post[ ]office[ ]box|gpo[ ]box|locked[ ]bag|private[ ]bag|[cr]mb)[ ]?\d{1,6}(?!\d)"

_ADDRESS_RE = re.compile(
    r"(?<![\w/])(?:" + _STREET + r"|" + _POBOX + r")(?:" + _LOCALITY_SEP + _LOCALITY + r")?"
)
_LOOSE_ADDRESS_RE = re.compile(
    r"(?<![\w/$.,])" + _STREET_LOOSE + r"[ \t]*(?:,[ \t]*\n?|\n)[ \t]*" + _LOCALITY_FULL
)
_LOCALITY_ONLY_RE = re.compile(
    r"(?<![\w])(?P<suburb>" + _SUBURB + r")(?:,[ \t]*|[ \t]+)" + _STATE + r",?[ \t]+" + _POSTCODE
)


def _trim_locality_start(text, start, end):
    """Do not let a standalone locality swallow brand or document words before the suburb."""
    words = list(re.finditer(r"\S+", text[start:end]))
    offset = 0
    for word in words[:-3]:  # always keep suburb + state + postcode
        if word.group(0).strip(",").lower() not in au_data.DENY_TOKENS:
            break
        offset = word.end()
    new_start = start + offset
    while new_start < end and text[new_start].isspace():
        new_start += 1
    return new_start


def _addresses(text):
    for match in _ADDRESS_RE.finditer(text):
        yield match.start(), match.end(), "AU_ADDRESS", 0.9
    for match in _LOOSE_ADDRESS_RE.finditer(text):
        yield match.start(), match.end(), "AU_ADDRESS", 0.88
    for match in _LOCALITY_ONLY_RE.finditer(text):
        start = _trim_locality_start(text, match.start(), match.end())
        if start < match.end() and not text[start].isdigit():
            yield start, match.end(), "AU_ADDRESS", 0.85


# --------------------------------------------------------------------------- label-driven names

_NAME_WORD = r"(?:Mc|Mac|O['’]|D['’])?[A-Z][A-Za-z'’\-]+"
_NAME = r"(?:[A-Z]\.?[ ]){0,2}" + _NAME_WORD + r"(?:[ ](?:[A-Z]\.?(?=[ ])[ ])?" + _NAME_WORD + r"){0,3}"
_NAME_RE = re.compile(_NAME)
_PERSON_LABELS = (
    "customer", "customer name", "name", "full name", "patient", "patient name", "attn", "attention",
    "bill to", "billed to", "ship to", "deliver to", "delivered to", "sold to", "account holder", "account name",
    "member", "member name", "policy holder", "policyholder", "insured", "dependant", "dependants",
    "dependent", "dependents", "dependant(s)", "employee", "employee name", "employees", "payee", "tenant",
    "tenants", "contact", "contact name", "contact person", "served by", "cashier", "operator", "technician",
    "prepared by", "issued to", "cardholder", "card holder", "recipient", "addressee", "client",
    "client name", "guest", "passenger", "applicant", "family members", "staff", "salesperson",
    "sales rep", "your server", "pharmacist", "doctor", "practitioner", "student",
)
_PERSON_LABEL_RE = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(re.escape(l).replace(r"\ ", r"[ \t]+") for l in sorted(_PERSON_LABELS, key=len, reverse=True))
    + r")(?![A-Za-z])", re.IGNORECASE)
_TITLE_RE = re.compile(r"(?<![A-Za-z])(?:Mr|Mrs|Ms|Miss|Mx|Dr|MR|MRS|MS|MISS|MX|DR)\.?[ ]+(?=[A-Z])")
_LABEL_GAP_RE = re.compile(r"[ \t]*[:\-\u2013]?[ \t]*")
_NAME_QUALIFIERS = frozenset((
    "company", "business", "store", "product", "trading", "file", "user", "host", "plan", "item", "brand",
    "merchant", "shop", "project", "variable", "display", "domain", "app", "package", "field", "column",
    "table", "model", "device", "network", "server", "bank", "street", "event", "course", "pet", "venue",
))
_NAME_STOPWORDS = frozenset((
    "number", "no", "id", "ref", "reference", "details", "detail", "service", "services", "copy", "type",
    "code", "care", "account", "name", "signature", "portal", "support", "address", "phone", "email",
    "date", "total", "balance", "summary", "information", "info", "statement", "us", "hours", "rate", "role",
    "position", "title", "department", "dept", "team", "start", "end", "pay", "salary", "gross", "net",
    "super", "accounts", "payable", "receivable", "manager", "office", "reception", "required", "sign",
    "here", "please", "none", "nil", "tba", "unknown", "card", "since", "status", "login", "level", "class",
    "the", "a", "an", "of", "and", "for", "to", "by", "on", "at", "in", "with", "from", "is", "my", "your",
    "our", "this", "that", "only", "receipt", "invoice", "order", "use", "notes", "note", "dob", "age",
    "gender", "relationship", "expiry", "valid", "plan", "cover", "benefits", "limit",
))
_LIST_SEP_RE = re.compile(r"[ \t]*(?:,|;|&|\band\b|/)[ \t]*")
_ROW_NAME_RE = re.compile(r"[ \t]*(?:[-•*][ \t]*|\d{1,2}[.)][ \t]*)?(" + _NAME + r")(?=[ \t]*$|[ \t]{2,}|\t|[ \t]*[,;|])")


def _valid_name(name):
    words = re.findall(r"[A-Za-z][A-Za-z'’\-]*", name)
    if not words:
        return False
    lowered = [w.lower().strip("'’") for w in words]
    if lowered[0] in _NAME_STOPWORDS or lowered[0] in au_data.DENY_TOKENS:
        return False
    if all(w in _NAME_STOPWORDS or w in au_data.DENY_TOKENS for w in lowered):
        return False
    if any(w in ("pty", "ltd", "limited", "inc", "llc", "group", "holdings", "corporation") for w in lowered):
        return False
    return True


def _names_after(text, pos, line_end):
    """Yield (start, end) for a list of names starting at ``pos`` on the current line."""
    while pos < line_end:
        match = _NAME_RE.match(text, pos, line_end)
        if not match:
            return
        end = match.end()
        if end < line_end and (text[end].isalnum() or text[end] in "@_/"):
            return
        if not _valid_name(match.group(0)):
            return
        yield match.start(), end
        sep = _LIST_SEP_RE.match(text, end, line_end)
        if not sep:
            return
        pos = sep.end()


def _following_rows(text, line_end):
    """Names listed one per line (or in the first column of a table) below a label line."""
    position = line_end + 1
    for _ in range(30):
        if position >= len(text):
            return
        next_end = text.find("\n", position)
        next_end = len(text) if next_end == -1 else next_end
        line = text[position:next_end]
        if not line.strip():
            return
        match = _ROW_NAME_RE.match(line)
        if not match or not _valid_name(match.group(1)):
            return
        yield position + match.start(1), position + match.end(1)
        position = next_end + 1


def _label_names(text):
    for label in _PERSON_LABEL_RE.finditer(text):
        word_before = re.search(r"([A-Za-z]+)[ \t]*$", text[max(0, label.start() - 20):label.start()])
        if word_before and word_before.group(1).lower() in _NAME_QUALIFIERS:
            continue
        line_end = text.find("\n", label.end())
        line_end = len(text) if line_end == -1 else line_end
        pos = _LABEL_GAP_RE.match(text, label.end(), line_end).end()
        found = list(_names_after(text, pos, line_end))
        for start, end in found:
            yield start, end, "PERSON", 0.86
        rest = text[pos:line_end].strip()
        header = bool(re.match(r"[ \t]{2,}|\t", text[label.end():line_end]))
        if not found and (not rest or header or rest.split()[0].lower().strip(":") in _NAME_STOPWORDS):
            for start, end in _following_rows(text, line_end):
                yield start, end, "PERSON", 0.86
    for title in _TITLE_RE.finditer(text):
        line_end = text.find("\n", title.end())
        line_end = len(text) if line_end == -1 else line_end
        for start, end in _names_after(text, title.end(), line_end):
            yield start, end, "PERSON", 0.86
            break


# --------------------------------------------------------------------------- recognizer

_FINDERS = (_phones, _nine_digit_ids, _abns, _medicare, _bank, _licences, _addresses)


def find_au_entities(text, include_person=False):
    """Return sorted, de-duplicated ``(start, end, entity_type, score)`` tuples."""
    found = set()
    for finder in _FINDERS:
        found.update(finder(text))
    if include_person:
        found.update(_label_names(text))
    return sorted(found)


class AuPiiRecognizer(EntityRecognizer):
    """Presidio adapter around :func:`find_au_entities`."""

    def __init__(self, supported_language="en", include_person=True):
        self.include_person = include_person
        entities = list(ENTITIES) + (["PERSON"] if include_person else [])
        super().__init__(
            supported_entities=entities, supported_language=supported_language,
            name=RECOGNIZER_NAME, context=[],
        )

    def load(self):
        """No model to load."""

    def analyze(self, text, entities, nlp_artifacts=None):
        wanted = set(entities) if entities else set(self.supported_entities)
        return [
            RecognizerResult(
                entity_type=entity, start=start, end=end, score=score,
                recognition_metadata={
                    RecognizerResult.RECOGNIZER_NAME_KEY: self.name,
                    RecognizerResult.RECOGNIZER_IDENTIFIER_KEY: self.id,
                },
            )
            for start, end, entity, score in find_au_entities(text, self.include_person)
            if entity in wanted
        ]
