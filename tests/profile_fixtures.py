"""Invented profile/memory fixtures that mimic the host's MEMORY.md / USER.md rendering.

Every entry below is fictional. The rendering mirrors tools/memory_tool_store.py:
entries joined by "\\n§\\n", a 46-character "═" separator, a header line with a usage indicator
("[NN% — current/limit chars]", where current = len(joined content)), and parts of the system
prompt joined by a blank line.
"""
from pathlib import Path

SEP = "═" * 46
ENTRY_DELIMITER = "\n§\n"
USER_TITLE = "USER PROFILE (who the user is)"
MEMORY_TITLE = "MEMORY (your personal notes)"
REMOVED_LINE = "[hermes-pii: user profile withheld on cloud routes]"
PROFILE_MARKER = "[hermes-pii: profile text withheld]"

EN_PROFILE = [
    "Works as a pastry chef at a small bakery in Ballarat",
    "Has two daughters named Wren and Tilly",
    "Prefers short answers",
]
ZH_PROFILE = [
    "在新竹科學園區擔任晶片設計工程師",
    "住在高雄市鼓山區，養了一隻柴犬叫小麥",
    "喜歡喝無糖烏龍茶",
]
MEMORY_ENTRIES = [
    "Project Lantern uses the skill_view tool and the memory tool; Grace Hopper style notes",
    "Supplier contact for the demo: quill.test@example.org, mobile 0412 345 678",
]
HEAD = "You are Hermes Agent. Tools available: skill_view, memory, session_search, Grace_Hopper_helper."
TAIL = "Active Hermes profile: default.\n\nConversation started: Saturday, January 3, 2026"


def render_block(title, entries, limit=1375):
    content = ENTRY_DELIMITER.join(entries)
    pct = min(100, int(len(content) / limit * 100))
    return f"{SEP}\n{title} [{pct}% — {len(content):,}/{limit:,} chars]\n{SEP}\n{content}"


def system_prompt(user_entries, memory_entries=()):
    parts = [HEAD]
    if memory_entries:
        parts.append(render_block(MEMORY_TITLE, memory_entries, limit=2200))
    if user_entries:
        parts.append(render_block(USER_TITLE, user_entries))
    parts.append(TAIL)
    return "\n\n".join(parts)


def stripped_prompt(memory_block_text=None):
    parts = [HEAD]
    if memory_block_text is not None:
        parts.append(memory_block_text)
    parts.extend([REMOVED_LINE, TAIL])
    return "\n\n".join(parts)


def write_profile(directory, entries, *, name="USER.md"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(ENTRY_DELIMITER.join(entries), encoding="utf-8")
    return path


def all_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from all_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from all_strings(item)


def leaked_fragment(entries, request, window=12):
    """First entry fragment (whole short entry, or any `window`-char run) found in any string."""
    texts = list(all_strings(request))
    for entry in entries:
        pieces = [entry] if len(entry) < window else [entry[i:i + window] for i in range(len(entry) - window + 1)]
        for piece in pieces:
            if any(piece in text for text in texts):
                return piece
    return None
