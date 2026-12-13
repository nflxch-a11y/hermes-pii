"""Bounded, in-memory cache of redaction results.

Conversation history is re-sent on every request, so unchanged text should not be analysed
again. Keys are SHA-256 digests of (settings, text); the plain text is never stored as a key.
Only successful redactions are cached.
"""
from collections import OrderedDict
import hashlib
from threading import Lock


def cache_key(settings, text):
    digest = hashlib.sha256()
    digest.update(repr(settings).encode("utf-8", "surrogatepass"))
    digest.update(b"\x00")
    digest.update(text.encode("utf-8", "surrogatepass"))
    return digest.hexdigest()


class RedactionCache:
    """LRU bounded by entry count and by total cached characters."""

    def __init__(self, max_entries=2048, max_chars=32_000_000):
        self.max_entries = max_entries
        self.max_chars = max_chars
        self._data = OrderedDict()
        self._chars = 0
        self._lock = Lock()

    def get(self, key):
        with self._lock:
            value = self._data.get(key)
            if value is not None:
                self._data.move_to_end(key)
            return value

    def put(self, key, value):
        size = len(value)
        if size > self.max_chars:
            return
        with self._lock:
            old = self._data.pop(key, None)
            if old is not None:
                self._chars -= len(old)
            self._data[key] = value
            self._chars += size
            while self._data and (len(self._data) > self.max_entries or self._chars > self.max_chars):
                _, evicted = self._data.popitem(last=False)
                self._chars -= len(evicted)

    def __len__(self):
        return len(self._data)
