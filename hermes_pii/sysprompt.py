"""S1/S3 helpers: locate the host's memory blocks inside system-prompt text, and map over every
system-prompt text field of a provider request.

Host format (tools/memory_tool_store.py ``_render_block``)::

    ══════════════════════════════════════════════   (46 x U+2550)
    USER PROFILE (who the user is) [12% — 165/1,375 chars]
    ══════════════════════════════════════════════
    entry one
    §
    entry two

System-prompt parts are joined with a blank line. The usage indicator carries the exact length of
the joined entries, which gives a precise block end. If that number does not fit (format change,
edited prompt), the block ends at the next separator line or the next blank line followed by a
known host part; failing that, at the end of the text. Over-removal is the safe direction.
"""
import re

USER_HEADER = "USER PROFILE (who the user is)"
MEMORY_HEADER = "MEMORY (your personal notes)"
PROFILE_REMOVED_LINE = "[hermes-pii: user profile withheld on cloud routes]"
SYSTEM_ROLES = frozenset({"system", "developer"})
_TEXT_PART_TYPES = frozenset({"text", "input_text"})

_SEP = r"[\u2550=\u2500\-]{3,}[ \t]*"
_USAGE = re.compile(r"\[\s*\d+\s*%\s*[\u2014\u2013\-]+\s*(?P<cur>[\d,]+)\s*/\s*[\d,]+\s*chars\s*\]")
_FOLLOWERS = ("Active Hermes profile", "Conversation started:", "## ", "# ", "<!--", "Timezone:",
              "Session ID:", MEMORY_HEADER, USER_HEADER)
_FALLBACK_END = re.compile(
    r"\n(?=" + _SEP + r"(?:\n|\Z))|\n\n(?=" + "|".join(re.escape(f) for f in _FOLLOWERS) + ")")
_HEADER_RES = {}


def _header_re(title):
    rx = _HEADER_RES.get(title)
    if rx is None:
        rx = re.compile(r"(?m)^(?:" + _SEP + r"\n)?" + re.escape(title) + r"(?P<usage>[^\n]*)(?:\n|\Z)(?:"
                        + _SEP + r"(?:\n|\Z))?")
        _HEADER_RES[title] = rx
    return rx


def _block_end(text, content_start, usage):
    match = _USAGE.search(usage or "")
    if match:
        try:
            count = int(match.group("cur").replace(",", ""))
        except ValueError:
            count = -1
        end = content_start + count
        if count >= 0 and (end == len(text) or text.startswith("\n\n", end)):
            return end
    fallback = _FALLBACK_END.search(text, content_start)
    return fallback.start() if fallback else len(text)


def find_blocks(text, title):
    """``[(block_start, content_start, end), ...]`` for every block with this header."""
    spans = []
    if not isinstance(text, str) or title not in text:
        return spans
    rx = _header_re(title)
    position = 0
    while position <= len(text):
        match = rx.search(text, position)
        if match is None:
            break
        end = max(_block_end(text, match.end(), match.group("usage")), match.end())
        spans.append((match.start(), match.end(), end))
        position = max(end, match.start() + 1)
    return spans


def strip_user_profile(text):
    """Replace every USER PROFILE block with ``PROFILE_REMOVED_LINE``. Returns ``(text, count)``."""
    spans = find_blocks(text, USER_HEADER)
    if not spans:
        return text, 0
    pieces, cursor = [], 0
    for start, _content_start, end in spans:
        pieces.extend((text[cursor:start], PROFILE_REMOVED_LINE))
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces), len(spans)


def map_memory_blocks(text, fn):
    """Apply ``fn(content) -> content`` to the entries of every MEMORY block (header kept)."""
    spans = find_blocks(text, MEMORY_HEADER)
    if not spans:
        return text
    pieces, cursor = [], 0
    for _start, content_start, end in spans:
        pieces.extend((text[cursor:content_start], fn(text[content_start:end])))
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


# --------------------------------------------------------------------------- request shapes
def _map_content(content, fn):
    if isinstance(content, str):
        return fn(content)
    if isinstance(content, list):
        updated = None
        for index, part in enumerate(content):
            new = part
            if isinstance(part, str):
                new = fn(part)
            elif (isinstance(part, dict) and isinstance(part.get("text"), str)
                  and part.get("type", "text") in _TEXT_PART_TYPES):
                text = fn(part["text"])
                if text != part["text"]:
                    new = {**part, "text": text}
            if new is not part and new != part:
                updated = updated if updated is not None else list(content)
                updated[index] = new
        return updated if updated is not None else content
    if isinstance(content, dict) and isinstance(content.get("parts"), list):  # Gemini systemInstruction
        parts = _map_content(content["parts"], fn)
        return content if parts is content["parts"] else {**content, "parts": parts}
    return content


def map_system_texts(request, fn):
    """Copy of ``request`` with ``fn(text) -> text`` applied to every system-prompt text field.

    Covers Anthropic/Bedrock ``system`` (string or list of text blocks; other keys such as
    ``cache_control`` are kept), Gemini ``systemInstruction``/``system_instruction``, Responses
    ``instructions``, and ``system``/``developer`` items in ``messages`` or ``input``.
    Unchanged branches are shared with the original.
    """
    updated = dict(request)
    for key in ("system", "systemInstruction", "system_instruction"):
        if key in updated:
            value = _map_content(updated[key], fn)
            if value is not updated[key]:
                updated[key] = value
    if isinstance(updated.get("instructions"), str):
        updated["instructions"] = fn(updated["instructions"])
    for key in ("messages", "input"):
        items = updated.get(key)
        if not isinstance(items, list):
            continue
        new_items = None
        for index, item in enumerate(items):
            if (isinstance(item, dict) and item.get("role") in SYSTEM_ROLES
                    and item.get("type") in (None, "message") and "content" in item):
                content = _map_content(item["content"], fn)
                if content is not item["content"] and content != item["content"]:
                    new_items = new_items if new_items is not None else list(items)
                    new_items[index] = {**item, "content": content}
        if new_items is not None:
            updated[key] = new_items
    return updated


def withhold_system(request, marker):
    """Replace every non-empty system-prompt text with ``marker``."""
    return map_system_texts(request, lambda text: marker if isinstance(text, str) and text else text)
