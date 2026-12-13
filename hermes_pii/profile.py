"""S2: known-string backstop for the user profile file (``USER.md``).

The profile is read locally and split into entries exactly as the host does (``"\\n§\\n"``
delimiter, entries stripped, empty entries dropped). Outgoing text is then scanned for:

- long entries (>= ``MIN_FRAGMENT_CHARS`` = 12 code points): every run of 12 consecutive
  characters of the entry (a sliding window) that contains at least ``MIN_FRAGMENT_ALNUM`` = 4
  letters/digits/CJK characters. Overlapping or touching hits are merged and the merged span,
  trimmed of surrounding whitespace, is replaced with ``PROFILE_TEXT_MARKER``;
- short entries (< 12 code points): the whole entry. When the entry starts/ends with an ASCII
  letter or digit, the hit must not be glued to further ASCII letters/digits (so a short entry
  ``Ann`` does not mask ``Announcement``); CJK and other text have no boundary rule.

Matching is exact and case-sensitive on Python ``str`` code points (no Unicode normalisation).
The file is re-read when its path, mtime or size changes. A file that exists but cannot be read
(permissions, invalid UTF-8, a directory) raises ``ProfileUnreadable``; a missing file means
there is nothing to scrub.
"""
import json
import os
from pathlib import Path
import threading

PROFILE_TEXT_MARKER = "[hermes-pii: profile text withheld]"
PROFILE_FILENAME = "USER.md"
ENTRY_DELIMITER = "\n§\n"
MIN_FRAGMENT_CHARS = 12
MIN_FRAGMENT_ALNUM = 4

# String values under these keys are protocol data (ids, roles, names, binary payloads), not text.
_SKIP_KEYS = frozenset({
    "model", "role", "type", "id", "call_id", "tool_call_id", "tool_use_id", "toolUseId", "name",
    "media_type", "mime_type", "mimeType", "data", "url", "file_id", "signature", "encrypted_content",
    "status", "detail", "format", "cache_control", "stop", "service_tier", "reasoning_effort",
})
# Whole subtrees that never carry conversation text.
_SKIP_SUBTREES = frozenset({"tools", "tool_choice", "response_format", "cache_control", "image_url",
                            "source", "input_schema", "parameters"})
_TOOL_USE_TYPES = frozenset({"tool_use", "server_tool_use"})


class ProfileUnreadable(Exception):
    """The profile file exists but could not be read; the message is an exception class name."""


def default_memory_dir():
    """``<hermes home>/memories`` via the host helper when importable, else ``$HERMES_HOME``, else ``~/.hermes``."""
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home()) / "memories"
    except Exception:
        pass
    home = os.environ.get("HERMES_HOME", "").strip()
    base = Path(home).expanduser() if home else Path.home() / ".hermes"
    return base / "memories"


def parse_entries(raw):
    return [entry for entry in (piece.strip() for piece in raw.split(ENTRY_DELIMITER)) if entry]


def _is_ascii_alnum(char):
    return char.isascii() and char.isalnum()


class ProfileMatcher:
    """Finds profile entry text (whole short entries, 12-character fragments of long ones)."""

    def __init__(self, entries, signature=None):
        self.signature = signature
        short, windows = set(), set()
        for entry in entries:
            if not isinstance(entry, str) or not entry:
                continue
            if len(entry) < MIN_FRAGMENT_CHARS:
                short.add(entry)
                continue
            for index in range(len(entry) - MIN_FRAGMENT_CHARS + 1):
                window = entry[index:index + MIN_FRAGMENT_CHARS]
                if sum(1 for char in window if char.isalnum()) >= MIN_FRAGMENT_ALNUM:
                    windows.add(window)
        self.short = tuple(sorted(short, key=lambda e: (-len(e), e)))
        self.windows = frozenset(windows)

    def __bool__(self):
        return bool(self.short or self.windows)

    def spans(self, text):
        found = []
        size = MIN_FRAGMENT_CHARS
        windows = self.windows
        if windows and len(text) >= size:
            run_start = run_end = -1
            for index in range(len(text) - size + 1):
                if text[index:index + size] in windows:
                    if index <= run_end:
                        run_end = index + size
                    else:
                        if run_end >= 0:
                            found.append((run_start, run_end))
                        run_start, run_end = index, index + size
            if run_end >= 0:
                found.append((run_start, run_end))
        for entry in self.short:
            start = text.find(entry)
            while start != -1:
                end = start + len(entry)
                glued = ((_is_ascii_alnum(entry[0]) and start > 0 and _is_ascii_alnum(text[start - 1]))
                         or (_is_ascii_alnum(entry[-1]) and end < len(text) and _is_ascii_alnum(text[end])))
                if not glued:
                    found.append((start, end))
                start = text.find(entry, start + 1)
        if not found:
            return []
        found.sort()
        merged = [list(found[0])]
        for start, end in found[1:]:
            if start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        trimmed = []
        for start, end in merged:
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start < end:
                trimmed.append((start, end))
        return trimmed

    def scrub(self, text):
        """``text`` with every profile hit replaced by ``PROFILE_TEXT_MARKER``."""
        if not isinstance(text, str) or not text:
            return text
        spans = self.spans(text)
        if not spans:
            return text
        pieces, cursor = [], 0
        for start, end in spans:
            pieces.extend((text[cursor:start], PROFILE_TEXT_MARKER))
            cursor = end
        pieces.append(text[cursor:])
        return "".join(pieces)


class ProfileSource:
    """Cached profile matcher; re-reads ``USER.md`` when its path, mtime or size changes."""

    def __init__(self, memory_dir=None):
        self._memory_dir = memory_dir
        self._lock = threading.Lock()
        self._signature = None
        self._matcher = None

    def path(self):
        directory = self._memory_dir
        if callable(directory):
            directory = directory()
        if directory is None:
            directory = default_memory_dir()
        return Path(directory) / PROFILE_FILENAME

    def matcher(self):
        """The current ``ProfileMatcher`` or ``None`` (no file / no entries). Raises ``ProfileUnreadable``."""
        try:
            path = self.path()
            stat = os.stat(path)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except Exception as error:
            raise ProfileUnreadable(type(error).__name__) from None
        signature = (str(path), stat.st_mtime_ns, stat.st_size)
        with self._lock:
            if signature == self._signature:
                return self._matcher
        try:
            raw = path.read_bytes().decode("utf-8-sig")
        except FileNotFoundError:
            return None
        except Exception as error:
            raise ProfileUnreadable(type(error).__name__) from None
        built = ProfileMatcher(parse_entries(raw), signature=signature)
        built = built if built else None
        with self._lock:
            self._signature, self._matcher = signature, built
        return built


# --------------------------------------------------------------------------- request walking
def scrub_request(request, scrub_text):
    """Apply ``scrub_text(str) -> str`` to every free-text string in ``request`` (copy-on-write).

    Protocol keys (ids, roles, names, types, binary data) and tool schemas are skipped. JSON
    tool-call ``arguments`` strings are parsed and every string inside them is scrubbed; Anthropic
    ``tool_use.input`` objects are scrubbed in full. Returns ``(updated, changed_field_count)``.
    """
    changed = [0]

    def text(value):
        new = scrub_text(value)
        if new != value:
            changed[0] += 1
        return new

    def everything(value):
        if isinstance(value, str):
            return text(value)
        if isinstance(value, dict):
            out = None
            for key, item in value.items():
                new = everything(item)
                if new is not item:
                    out = out if out is not None else dict(value)
                    out[key] = new
            return out if out is not None else value
        if isinstance(value, list):
            out = None
            for index, item in enumerate(value):
                new = everything(item)
                if new is not item:
                    out = out if out is not None else list(value)
                    out[index] = new
            return out if out is not None else value
        return value

    def arguments(value):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return text(value)
        if isinstance(parsed, str):
            return text(value)
        new = everything(parsed)
        if new is parsed:
            return value
        return json.dumps(new, ensure_ascii=False)

    def walk(value, key=None):
        if isinstance(value, str):
            if key in _SKIP_KEYS:
                return value
            if key == "arguments":
                return arguments(value)
            new = text(value)
            return new
        if isinstance(value, dict):
            out = None
            tool_use = value.get("type") in _TOOL_USE_TYPES
            for item_key, item in value.items():
                if item_key in _SKIP_SUBTREES:
                    continue
                if (tool_use and item_key == "input") or item_key in ("toolUse", "args", "functionCall"):
                    new = everything(item)
                else:
                    new = walk(item, item_key)
                if new is not item:
                    out = out if out is not None else dict(value)
                    out[item_key] = new
            return out if out is not None else value
        if isinstance(value, list):
            out = None
            for index, item in enumerate(value):
                new = walk(item, key)
                if new is not item:
                    out = out if out is not None else list(value)
                    out[index] = new
            return out if out is not None else value
        return value

    updated = walk(request)
    return updated, changed[0]
