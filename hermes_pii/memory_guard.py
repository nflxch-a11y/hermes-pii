"""S5: memory-write guard heuristics (one module).

Owner's rule: the user profile may hold general background (occupation, city of residence, family
status, interests) as well as preferences and habits; memory and the user profile never hold card
numbers, account numbers, identity-document numbers, passwords, or the contents of any of the
user's documents.

For a ``memory`` tool call, every operation except ``remove`` is checked (``add``, ``patch``, the
legacy ``replace``, and any unknown action that carries text); the checked text is ``content`` and
``new_text`` (``old_text`` is never written). A call is blocked when any entry:

1. matches a secret pattern (``secret_patterns.py``: password, PIN, API key or token, passport
   number, identity document number);
2. looks like pasted document content: more than ``MAX_ENTRY_LINES`` (3) lines, or more than
   ``MAX_ENTRY_CHARS`` (400) characters, or ``MIN_CURRENCY_AMOUNTS`` (3) or more currency amounts;
3. contains a structured identifier found by the pattern-only detector (no NER): credit card,
   IBAN, AU bank account, BSB, TFN, Medicare, driver licence, ABN, ACN. E-mail addresses, phone
   numbers, IP addresses and street addresses are not blocked by this rule.

Checks 1-2 are pure regular expressions and run first; check 3 needs the detector. If the
detector cannot run, the write is blocked (fail-closed) and the message names only the exception
class. Messages name the category only, never the matched text.
"""
import json
import re

from .secret_patterns import secret_category

MEMORY_TOOL_NAME = "memory"
MAX_ENTRY_LINES = 3
MAX_ENTRY_CHARS = 400
MIN_CURRENCY_AMOUNTS = 3

BLOCKED_ENTITY_CATEGORIES = {
    "CREDIT_CARD": "credit card number",
    "IBAN_CODE": "IBAN",
    "AU_BANK_ACCOUNT": "bank account number",
    "AU_BSB": "BSB",
    "AU_TFN": "tax file number (TFN)",
    "AU_MEDICARE": "Medicare number",
    "AU_DRIVER_LICENCE": "driver licence number",
    "AU_ABN": "ABN",
    "AU_ACN": "ACN",
}
_ENTITY_ORDER = tuple(BLOCKED_ENTITY_CATEGORIES)

_CURRENCY = re.compile(
    r"(?:(?:A|AU|US|NT|HK|NZ|S|C)?\$|€|£|¥|￥|\b(?:AUD|USD|NTD|TWD|RMB|CNY|EUR|GBP|JPY|HKD|NZD)\b)\s?\d[\d,]*(?:\.\d+)?"
    r"|\d[\d,]*(?:\.\d+)?\s?(?:元|圓|塊|(?:AUD|USD|NTD|TWD|RMB|CNY|EUR|GBP|JPY|HKD|NZD|dollars?)\b)",
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(r"<([A-Z][A-Z0-9_]*)>")

RULE_EN = ("Rule: the user profile may hold general background (occupation, city of residence, family "
           "status, interests) as well as preferences and habits; memory and the user profile must never "
           "contain card numbers, account numbers, identity-document numbers, passwords, or the contents "
           "of any of the user's documents.")
RULE_ZH = ("規則：個人檔案可以有一般背景（職業、居住城市、家庭狀況、興趣）以及偏好和習慣；"
           "記憶和個人檔案一律不准寫入卡號、帳號、證件號碼、密碼，也不准寫入使用者任何文件的內容。")
RETRY = ("Nothing was saved. Retry with a short entry that keeps only general background, a preference "
         "or a habit.")


class MemoryArgsError(ValueError):
    """The memory call's operations could not be interpreted."""


def memory_write_texts(args):
    """Texts a ``memory`` call would write. Raises ``MemoryArgsError`` on uninterpretable operations."""
    if not isinstance(args, dict):
        return []
    candidates = [args]
    operations = args.get("operations")
    if isinstance(operations, str) and operations.strip():
        try:
            operations = json.loads(operations)
        except ValueError:
            raise MemoryArgsError("operations is not JSON") from None
    if isinstance(operations, dict):
        operations = [operations]
    if isinstance(operations, list):
        candidates.extend(operations)
    elif operations not in (None, ""):
        raise MemoryArgsError("operations has an unexpected type")
    texts = []
    for op in candidates:
        if not isinstance(op, dict):
            continue
        action = str(op.get("action") or "").strip().lower()
        if action == "remove":
            continue
        for key in ("content", "new_text"):
            value = op.get(key)
            if isinstance(value, str) and value.strip():
                texts.append(value)
            elif value is not None and not isinstance(value, str):
                texts.append(json.dumps(value, ensure_ascii=False, default=str))
    return texts


def document_category(text):
    entry = text.strip()
    if len(entry.splitlines()) > MAX_ENTRY_LINES:
        return "document content (more than 3 lines)"
    if len(entry) > MAX_ENTRY_CHARS:
        return "document content (more than 400 characters)"
    if len(_CURRENCY.findall(entry)) >= MIN_CURRENCY_AMOUNTS:
        return "document content (3 or more currency amounts)"
    return None


def entity_category(original, redacted):
    found = set(_PLACEHOLDER.findall(redacted)) - set(_PLACEHOLDER.findall(original))
    for entity in _ENTITY_ORDER:
        if entity in found:
            return BLOCKED_ENTITY_CATEGORIES[entity]
    return None


def check_memory_texts(texts, redact):
    """First blocked category for ``texts`` or ``None``. ``redact`` errors propagate (caller fails closed)."""
    for text in texts:
        category = secret_category(text) or document_category(text)
        if category:
            return category
    for text in texts:
        redacted = redact(text)
        if not isinstance(redacted, str):
            raise TypeError("detector returned a non-string")
        category = entity_category(text, redacted)
        if category:
            return category
    return None


def block_message(category):
    return (f"hermes-pii blocked this memory write: an entry matched the category '{category}'. {RETRY}\n"
            f"{RULE_EN}\n{RULE_ZH}")


def failure_message(error):
    return (f"hermes-pii blocked this memory write: the local sensitive-data check could not run "
            f"({type(error).__name__}). {RETRY}\n{RULE_EN}\n{RULE_ZH}")
