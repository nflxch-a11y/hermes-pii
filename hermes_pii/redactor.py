"""Local Presidio detection and replacement; no model downloads at runtime."""
import os
import re
from threading import RLock

import spacy
import tldextract
from presidio_analyzer import AnalyzerEngine, RecognizerRegistry, RecognizerResult
from presidio_analyzer.nlp_engine import NerModelConfiguration, SpacyNlpEngine
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    EmailRecognizer,
    IbanRecognizer,
    IpRecognizer,
    PhoneRecognizer,
    SpacyRecognizer,
)

from . import au_data, guards, names_llm
from .names_llm import LocalNameClient, NameSecondPass
from .au_recognizers import RECOGNIZER_NAME as AU_RECOGNIZER_NAME
from .au_recognizers import AuPiiRecognizer, is_business_number, label_before
from .masking import replace_detected_spans

NER_ENTITIES = ("PERSON", "LOCATION", "ORGANIZATION")
DEFAULT_NER_ENTITIES = ("PERSON",)
# spaCy needs roughly 1 GB of temporary memory per 100,000 characters for NER, so long tool
# outputs are analysed in line-aligned chunks of at most this size.
DEFAULT_MAX_CHUNK_CHARS = 100_000


class OfflineEmailRecognizer(EmailRecognizer):
    """Use the packaged suffix snapshot, not tldextract's remote refresh."""

    _extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

    def validate_result(self, pattern_text):
        return self._extract(pattern_text).fqdn != ""


def normalize_ner_entities(value):
    """Keep known NER entity names, in a stable order; invalid settings fall back to the default."""
    if value is None:
        return DEFAULT_NER_ENTITIES
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple, set, frozenset)):
        return DEFAULT_NER_ENTITIES
    wanted = {item.strip().upper() for item in value if isinstance(item, str)}
    return tuple(name for name in NER_ENTITIES if name in wanted)


# --------------------------------------------------------------------------- PERSON filters

_CODE_CHARS = re.compile(r"[_/\\<>{}()\[\]=@#:;0-9`|$%*+~^]")
_CAMEL = re.compile(r"[a-z][A-Z]")
_NAME_PREFIX = re.compile(r"^(?:Mc|Mac|De|Di|Da|Du|La|Le|Van|Von|Fitz|O')[A-Z]")
_WORD = re.compile(r"[A-Za-z][A-Za-z'’&\-]*")
_PRICE = re.compile(r"(?:\$\s?\d|\b\d+\.\d{2}\b)")
_CUE = re.compile(
    r"(?:^|[^A-Za-z])(?:" + "|".join(re.escape(c).replace(r"\ ", r"\s+") for c in sorted(au_data.PERSON_CUES, key=len, reverse=True))
    + r")\.?[\s:,\-]*$",
    re.IGNORECASE,
)
_DENY_PHRASE_RE = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in sorted(au_data.DENY_PHRASES, key=len, reverse=True))
    + r")(?![A-Za-z])",
    re.IGNORECASE,
)


def _line_bounds(text, index):
    start = text.rfind("\n", 0, index) + 1
    end = text.find("\n", index)
    return start, (len(text) if end == -1 else end)


def _keep_person(text, start, end, deny_phrase_spans, address_starts):
    span = text[start:end]
    if _CODE_CHARS.search(span):
        return False
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    if (before and before in "_/\\<`=@#.-") or (after and after in "_/\\(<`=@"):
        return False
    if after == "." and end + 1 < len(text) and (text[end + 1].isalnum() or text[end + 1] == "_"):
        return False  # dotted identifier such as Config.load
    words = _WORD.findall(span)
    if not words or all(word[0].islower() for word in words):
        return False
    if any(_CAMEL.search(word) and not _NAME_PREFIX.match(word) for word in words):
        return False
    if all(word.lower().strip("'’") in au_data.DENY_TOKENS for word in words):
        return False
    if any(p_start <= start and end <= p_end for p_start, p_end in deny_phrase_spans):
        return False
    line_start, line_end = _line_bounds(text, start)
    has_cue = bool(_CUE.search(text[line_start:start]))
    letters = [c for c in span if c.isalpha()]
    if len(letters) > 1 and all(c.isupper() for c in letters) and not has_cue:
        next_start = line_end + 1
        next_end = _line_bounds(text, next_start)[1] if next_start <= len(text) else next_start
        if not any(next_start <= a < next_end for a in address_starts):
            return False  # ALL-CAPS product/brand lines
    if _PRICE.search(text[line_start:line_end]) and not has_cue:
        return False  # receipt line items
    return True


def filter_results(text, results):
    """Drop detector results that the R5 guards identify as false positives."""
    deny_phrase_spans = [(m.start(), m.end()) for m in _DENY_PHRASE_RE.finditer(text)]
    address_starts = [r.start for r in results if r.entity_type == "AU_ADDRESS"]
    kept = []
    for result in results:
        entity = result.entity_type
        if entity in guards.NUMERIC_ENTITIES and guards.numeric_span_unsafe(text, result.start, result.end):
            continue  # N3: never across an amount, a currency, a column gap, or a reference code
        if entity == "PERSON":
            if guards.business_context(text, result.start, result.end):
                continue  # person-like business name ("X & Y Butchers", "Given's Kitchen")
            metadata = getattr(result, "recognition_metadata", None) or {}
            if metadata.get(RecognizerResult.RECOGNIZER_NAME_KEY) == AU_RECOGNIZER_NAME:
                kept.append(result)  # label-driven names carry their own guards
                continue
            if not _keep_person(text, result.start, result.end, deny_phrase_spans, address_starts):
                continue
            line_start = text.rfind("\n", 0, result.start) + 1
            if guards.product_context(text, result.start, result.end,
                                      has_cue=bool(_CUE.search(text[line_start:result.start]))):
                continue  # product variety ("<Name> apples") or quantity line
        elif entity == "PHONE_NUMBER":
            if is_business_number(text[result.start:result.end]) or label_before(text, result.start) == "negative":
                continue
        elif entity == "CREDIT_CARD":
            if label_before(text, result.start) == "negative":
                continue
        kept.append(result)
    return kept


class PresidioRedactor:
    """English text by default; model must already be installed locally.

    ``PresidioRedactor(language, model_name, score_threshold)`` and ``.redact(text) -> str`` are
    a stable contract used by external harnesses.
    """

    def __init__(self, language="en", model_name="en_core_web_sm", score_threshold=0.4,
                 ner_entities=DEFAULT_NER_ENTITIES, max_chunk_chars=None, *, patterns_only=False, nlp=None,
                 name_second_pass=None, name_llm_base_url=None, name_llm_model=None, name_llm_timeout_s=None,
                 name_llm_max_chars=None, local_hosts=(), name_client=None, name_selector=None):
        self.language = language
        self.score_threshold = score_threshold
        # Evaluation-only environment overrides (docs/design.md). The spaCy model override replaces the
        # positional name; the second-pass switch and LLM model apply only when not passed explicitly.
        model_name = os.environ.get("HERMES_PII_SPACY_MODEL", "").strip() or model_name
        if name_second_pass is None:
            env = os.environ.get("HERMES_PII_NAME_SECOND_PASS", "").strip().lower()
            name_second_pass = env not in ("0", "false", "no", "off")
        if name_llm_model is None:
            name_llm_model = os.environ.get("HERMES_PII_NAME_LLM_MODEL", "").strip() or None
        self.model_name = model_name
        # patterns_only: pattern recognizers only (e-mail, phones, cards, IBAN, IP, all AU_* types);
        # no spaCy NER entities and no label-driven PERSON. Used for memory text, where NER false
        # positives would damage tool and skill names.
        self.patterns_only = bool(patterns_only)
        self.ner_entities = () if self.patterns_only else normalize_ner_entities(ner_entities)
        self.max_chunk_chars = max_chunk_chars or DEFAULT_MAX_CHUNK_CHARS
        self._lock = RLock()
        # Do NOT call SpacyNlpEngine.load(): it downloads missing models.
        nlp = nlp if nlp is not None else spacy.load(model_name)
        self._nlp = nlp
        engine = SpacyNlpEngine(
            models=[{"lang_code": language, "model_name": model_name}],
            ner_model_configuration=NerModelConfiguration(
                model_to_presidio_entity_mapping={
                    "PER": "PERSON", "PERSON": "PERSON",
                    "LOC": "LOCATION", "GPE": "LOCATION", "LOCATION": "LOCATION",
                    "ORG": "ORGANIZATION", "ORGANIZATION": "ORGANIZATION",
                },
                low_score_entity_names=[],
                labels_to_ignore=["MISC"],
            ),
        )
        engine.nlp = {language: nlp}
        registry = RecognizerRegistry(supported_languages=[language])
        recognizers = [
            OfflineEmailRecognizer(supported_language=language),
            PhoneRecognizer(supported_language=language, supported_regions=("IT", "CH", "US", "GB", "DE", "FR")),
            IbanRecognizer(supported_language=language),
            CreditCardRecognizer(supported_language=language),
            IpRecognizer(supported_language=language),
            AuPiiRecognizer(supported_language=language, include_person="PERSON" in self.ner_entities),
        ]
        if self.ner_entities:
            recognizers.append(SpacyRecognizer(supported_language=language, supported_entities=list(self.ner_entities)))
        for recognizer in recognizers:
            registry.add_recognizer(recognizer)
        self._analyzer = AnalyzerEngine(
            registry=registry, nlp_engine=engine, supported_languages=[language]
        )
        # N1: local-model second pass for person names. Never in pattern-only mode.
        self.name_second_pass = bool(name_second_pass) and not self.patterns_only and "PERSON" in self.ner_entities
        self._second_pass = None
        if self.name_second_pass:
            client = name_client
            if client is None:
                client = LocalNameClient(
                    base_url=name_llm_base_url or names_llm.DEFAULT_BASE_URL,
                    model=name_llm_model or names_llm.DEFAULT_MODEL,  # empty: the currently loaded model
                    timeout_s=name_llm_timeout_s or names_llm.DEFAULT_TIMEOUT_S,
                    local_hosts=local_hosts,
                    selector=name_selector,
                )  # raises LocalNameModelUnavailable("not_local") for a non-local URL
            self._second_pass = NameSecondPass(client, max_chars=name_llm_max_chars or names_llm.DEFAULT_MAX_CHARS)

    @property
    def name_stats(self):
        return dict(self._second_pass.stats) if self._second_pass is not None else {}

    def _chunk_limit(self):
        model_limit = int(getattr(self._nlp, "max_length", 1_000_000)) - 1
        return max(1, min(self.max_chunk_chars, model_limit))

    def _chunks(self, text):
        """Split on line boundaries (then whitespace, then hard) into pieces within the limit."""
        limit = self._chunk_limit()
        position = 0
        while len(text) - position > limit:
            window_end = position + limit
            cut = text.rfind("\n", position, window_end)
            if cut < position:
                cut = max(text.rfind(" ", position, window_end), text.rfind("\t", position, window_end))
            if cut < position:
                cut = window_end - 1
            yield text[position:cut + 1]
            position = cut + 1
        if position < len(text):
            yield text[position:]

    def _caps_line_persons(self, text):
        """Run NER on a same-length title-cased copy of ALL-CAPS lines (the small model misses
        upper-case names). Offsets stay valid because only ASCII-safe lines are re-cased."""
        buffer, spans = [], []
        cursor = 0
        for match in re.finditer(r"[^\n]+", text):
            line = match.group(0)
            letters = [c for c in line if c.isalpha()]
            if len(letters) >= 4 and all(c.isupper() for c in letters):
                titled = line.title()
                if len(titled) == len(line):
                    buffer.extend((text[cursor:match.start()], titled))
                    cursor = match.end()
                    spans.append((match.start(), match.end()))
        if not spans:
            return []
        buffer.append(text[cursor:])
        doc = self._nlp("".join(buffer))
        return [
            RecognizerResult(entity_type="PERSON", start=ent.start_char, end=ent.end_char, score=0.85,
                             recognition_metadata={RecognizerResult.RECOGNIZER_NAME_KEY: "TitleCaseNer"})
            for ent in doc.ents
            if ent.label_ in ("PERSON", "PER") and any(s <= ent.start_char and ent.end_char <= e for s, e in spans)
        ]

    def _redact_chunk(self, text):
        results = list(self._analyzer.analyze(text=text, language=self.language, score_threshold=self.score_threshold))
        if "PERSON" in self.ner_entities:
            results.extend(self._caps_line_persons(text))
        return replace_detected_spans(text, filter_results(text, results))

    def redact(self, text):
        """Replace detections with type placeholders, without a recovery mapping."""
        if not text:
            return text
        with self._lock:
            first = "".join(self._redact_chunk(chunk) for chunk in self._chunks(text))
            if self._second_pass is None:
                return first
            return self._second_pass.apply(first)  # raises LocalNameModelUnavailable (fail-closed)
