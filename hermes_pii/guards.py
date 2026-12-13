"""Context guards shared by the first pass (filter_results) and the second pass (names_llm).

They protect what must stay readable: amounts, table columns, reference codes, business names
that look like person names (``X & Y Butchers``, ``Given's Kitchen``, ``Surname Family Bakery``,
``O'Surname Tyres``) and product varieties (``<Name> apples``, ``<Name> tea``). Pure functions.
"""
import re

from . import au_data

# Recognizers that match digit runs. None of them may cross an amount or a table-column gap.
NUMERIC_ENTITIES = frozenset((
    "PHONE_NUMBER", "CREDIT_CARD", "IBAN_CODE", "AU_PHONE_NUMBER", "AU_TFN", "AU_ABN", "AU_ACN",
    "AU_MEDICARE", "AU_BSB", "AU_BANK_ACCOUNT", "AU_DRIVER_LICENCE",
))

_DECIMAL_AMOUNT = re.compile(r"\d\.\d{2}(?!\d)")
_CURRENCY = re.compile(r"[$€£¥]|\b(?:AUD|NZD|USD|EUR|GBP)\b")
_COLUMN_GAP = re.compile(r"[ \u00a0]{2,}|\t")
_CODE_PREFIX = re.compile(r"[A-Za-z][A-Za-z0-9]*[-/#_]$")


def numeric_span_unsafe(text, start, end):
    """True when a numeric match crosses or touches an amount, a currency, a column gap, or
    continues an alphanumeric reference code (``RN-2026-...``, ``INV/...``)."""
    span = text[start:end]
    if _DECIMAL_AMOUNT.search(span) or _CURRENCY.search(span) or _COLUMN_GAP.search(span.strip()):
        return True
    before = text[max(0, start - 12):start]
    if before.endswith(("$", "$ ")) or re.search(r"\d\.$", before):
        return True  # inside or right after an amount
    if end < len(text) and text[end] == "." and re.match(r"\.\d{2}(?!\d)", text[end:end + 4]):
        return True  # the match is the integer part of an amount
    if _CODE_PREFIX.search(before):
        return True
    return False


# --------------------------------------------------------------------------- business / product context

def _words_regex(words):
    alts = sorted({re.escape(w).replace(r"\ ", r"[ ]+") for w in words}, key=len, reverse=True)
    return "(?:" + "|".join(alts) + ")"


_BUSINESS_WORD = _words_regex(au_data.BUSINESS_WORDS)
_PRODUCT_NOUN = _words_regex(au_data.PRODUCT_NOUNS)
_CAP = r"[A-Z][A-Za-z'’\-]*"
_BUSINESS_IN_SPAN = re.compile(r"(?<![A-Za-z])" + _BUSINESS_WORD + r"(?![A-Za-z])", re.IGNORECASE)
# What may follow a person-like token inside a business name on the same line (single spaces only,
# so a table-column gap ends the name): optional possessive, optional "& Other", up to two more
# capitalised words, then a business word.
_BUSINESS_AFTER = re.compile(
    r"(?:['’]s)?(?:[ ]?(?:&|and|\+)[ ]?" + _CAP + r")?(?:[ ]" + _CAP + r"){0,2}[ ]" + _BUSINESS_WORD + r"(?![A-Za-z])",
    re.IGNORECASE)
_AMP_BEFORE = re.compile(_CAP + r"[ ]?(?:&|\+)[ ]?$")
_PRODUCT_AFTER = re.compile(r"(?:[ ]" + _CAP + r"){0,1}[ ]" + _PRODUCT_NOUN + r"(?![A-Za-z])", re.IGNORECASE)
_PRODUCT_BEFORE = re.compile(r"(?<![A-Za-z])" + _PRODUCT_NOUN + r"[ ,:\-]+$", re.IGNORECASE)
_QTY_UNIT = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?[ ]?(?:kg|g|gm|mg|ml|mL|L|lt|ltr|pk|pack|ea|cm|mm|m)(?![A-Za-z])")


def _line_bounds(text, index):
    start = text.rfind("\n", 0, index) + 1
    end = text.find("\n", index)
    return start, (len(text) if end == -1 else end)


def business_context(text, start, end):
    """True when ``text[start:end]`` is (part of) a business name rather than a person."""
    if _BUSINESS_IN_SPAN.search(text[start:end]):
        return True
    _, line_end = _line_bounds(text, start)
    return bool(_BUSINESS_AFTER.match(text, end, line_end))


def product_context(text, start, end, has_cue=False):
    """True when the span names a product variety (``<Name> apples``) or sits on a quantity line."""
    line_start, line_end = _line_bounds(text, start)
    if _PRODUCT_AFTER.match(text, end, line_end):
        return True
    if _PRODUCT_BEFORE.search(text[line_start:start]):
        return True
    if not has_cue and _QTY_UNIT.search(text[line_start:line_end]):
        return True
    return False
