"""N1/N2: second pass for person names with a LOCAL OpenAI-compatible model.

The first pass (Presidio + AU recognizers) runs first; its output, already partly masked, is sent
to a local model that lists the remaining name-like strings by kind (person / business / product /
place / other). Only ``person`` strings that survive the guards below are masked.

Model choice: unless a model id is pinned, every request uses the model currently LOADED on the local
LM Studio server, read from its native ``/api/v0/models`` endpoint (``select_loaded_model``; the list is
reused for at most ``MODEL_QUERY_TTL_S`` seconds). No model name is built in.

Fail-closed: any transport error, timeout, HTTP error, failed loaded-model query, no suitable loaded
model, or unparseable answer (after one bounded retry) raises :class:`LocalNameModelUnavailable`. The caller must then withhold the text.
The endpoint must be local (loopback or ``local_hosts``); this is checked at construction and
again before every request. Nothing here logs or stores input text.
"""
import concurrent.futures
import hashlib
import json
import logging
import re
import socket
import threading
import time
from collections import OrderedDict
import urllib.error
import urllib.request

from . import au_data, guards
from .routing import is_local_base_url

DEFAULT_BASE_URL = "http://localhost:1235/v1"
# Empty (or "auto"): no model is pinned; the model currently LOADED on the local server is selected
# for every request (see ``select_loaded_model``). A non-empty id pins that model.
DEFAULT_MODEL = ""
AUTO_MODEL_VALUES = frozenset(("", "auto"))
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MAX_CHARS = 4000
DEFAULT_SEED = 20261212
DEFAULT_MAX_TOKENS = 6000
# Least thinking the local server accepts for the name pass: reasoning models otherwise spend ~900-1400
# tokens (5-9 s) per call before answering. Bionic 1.2.6 answers "none" with HTTP 400 (it turns it into
# enable_thinking=false next to a default reasoning_effort=high and the chat template refuses that);
# "minimal" and "low" are accepted. "off" is always HTTP 400.
# A server/model that rejects the field (HTTP 400) gets ONE retry without it. The rejection is
# remembered per model for EFFORT_REJECT_TTL_S, then the field is tried again (a fixed server recovers).
REASONING_EFFORT = "minimal"
EFFORT_REJECT_TTL_S = 600.0
# Bionic cannot switch thinking off for the name model (measured Dec 2026: "none" -> HTTP 400,
# chat_template_kwargs.enable_thinking=false / thinking.type=disabled / reasoning.effort=none are accepted but the
# model still reasons, some of them longer than "minimal"). "minimal" (served as "low") is the shortest there is.
# Most answers need 100-700 tokens, but name-dense chunks (file lists, source code, contact tables) make the model
# draft the whole answer in its reasoning first and need 1,600-2,300; a cap of 1500 cut those off after ~9 s and
# the retry then cost another 9-17 s. The first attempt therefore gets a cap that covers them, with no
# retry needed; a cap still bounds a repetition runaway.
FIRST_ATTEMPT_MAX_TOKENS = 3000
# Retry after an unusable first answer (truncated, not JSON): LOW effort (never the server default "high"), a
# different seed (a deterministic repetition loop would otherwise repeat itself) and a bounded budget. One retry
# only; if it is unusable too the text is withheld (fail-closed).
RETRY_REASONING_EFFORT = "low"
RETRY_MAX_TOKENS = 3000
# Chunks of ONE text sent to the local server at the same time (Bionic serves them in parallel: 4 chunks 17 s ->
# 9 s). Any failing chunk still withholds the whole text.
NAME_PASS_PARALLEL = 3
# Bounded in-memory cache of model answers per chunk (key: SHA-256 of prompt + chunk; value: the parsed name
# lists). Never written to disk, never keyed by plain text, cleared when the loaded model changes.
ANSWER_CACHE_ENTRIES = 4096
DEFAULT_QUERY_TIMEOUT_S = 2.0
# Loaded-model list reuse window. Long enough that one request with many text fields (each field may
# make a second-pass call) does not query the server once per field; short enough that a model
# unloaded in LM Studio is noticed almost at once. Health checks (pre_llm_call) always query fresh,
# and any failed completion drops the cached list, so a stale entry never keeps a dead model in use.
MODEL_QUERY_TTL_S = 2.0
# LM Studio native REST endpoint that reports which models are LOADED. The OpenAI-compatible
# ``/v1/models`` lists every DOWNLOADED model, so it must not be used to decide what is loaded.
NATIVE_MODELS_PATH = "/api/v0/models"
CHAT_MODEL_TYPES = frozenset(("llm", "vlm"))
# Helper models shipped by LM Studio extension packs (tiny classifiers, not chat models).
EXCLUDED_PUBLISHERS = frozenset(("model-extension-pack",))
# The second pass needs prompt (~1.5k tokens) + chunk (~1.2k) + answer budget (6k): anything loaded
# with a smaller context cannot do the job and is never selected.
MIN_CONTEXT_TOKENS = 16384
PLACEHOLDER = "<PERSON>"
KINDS = ("person", "business", "product", "place", "other")
REASONS = frozenset(("not_local", "unreachable", "timeout", "http_error", "model_missing", "bad_output",
                     "no_model_loaded"))

logger = logging.getLogger(__name__)

_PLACEHOLDER_RE = re.compile(r"<[A-Z][A-Z_]*>")
_ALPHA_RE = re.compile(r"[^\W\d_]{2,}")


class LocalNameModelUnavailable(RuntimeError):
    """The local name model could not produce a usable answer. ``reason`` is a fixed code:
    not_local, unreachable, timeout, http_error, model_missing, bad_output, no_model_loaded."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


SCHEMA = {
    "type": "object",
    "properties": {kind: {"type": "array", "items": {"type": "string"}} for kind in KINDS},
    "required": list(KINDS),
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are a privacy filter. The text may be a receipt, bill, invoice, payslip, letter, e-mail, chat or log.
Some personal data was already replaced by placeholders such as <PERSON> or <AU_ADDRESS>; ignore placeholders.
List every remaining name-like string and put it in exactly one list:
- person: an individual human being, in any form: full name, given name only, surname only, "Surname, Given", initials with a surname ("J. Okoro", "M L Tran"), names from any culture or language, names in ALL CAPS, names in table rows without labels, names in greetings ("Hi Sam,") and in signatures.
- business: a business, shop, brand, trading or organisation name, including ones built from a person's name ("Smith & Lee Butchers", "Maria's Kitchen", "Doyle Family Bakery", "O'Neill Tyres").
- product: a product, plant/food variety, model or menu item ("Granny Smith apples", "Earl Grey tea", "Caesar salad").
- place: a suburb, town, street, building, region or country, even when it looks like a person's name.
- other: job titles, headings, software, anything else.
Copy every string exactly as it appears in the text (same spelling, capitalisation and punctuation). For a person, give each different way the same person is written (full name, "Surname, Given", initials, given name alone). Never include titles (Mr, Dr), labels, digits or placeholders.
Answer with JSON only: {"person": [...], "business": [...], "product": [...], "place": [...], "other": [...]}"""


# --------------------------------------------------------------------------- transport

def _http_json(url, body=None, timeout=DEFAULT_TIMEOUT_S):
    """GET (``body`` None) or POST JSON; raise ``LocalNameModelUnavailable`` with a reason code on failure.
    The caller checks that the URL is local first. Never uses a proxy."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="GET" if body is None else "POST",
                                     headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise LocalNameModelUnavailable("http_error") from error
    except (socket.timeout, TimeoutError) as error:
        raise LocalNameModelUnavailable("timeout") from error
    except urllib.error.URLError as error:
        if isinstance(getattr(error, "reason", None), (socket.timeout, TimeoutError)):
            raise LocalNameModelUnavailable("timeout") from error
        raise LocalNameModelUnavailable("unreachable") from error
    except (OSError, ConnectionError) as error:
        raise LocalNameModelUnavailable("unreachable") from error
    except ValueError as error:
        raise LocalNameModelUnavailable("bad_output") from error


def server_root(base_url):
    """``http://host:port`` part of a chat-completions base URL (a trailing ``/v1`` is dropped)."""
    value = str(base_url or "").strip().rstrip("/")
    for suffix in ("/v1", "/api/v0", "/api/v1"):
        if value.endswith(suffix):
            return value[: -len(suffix)]
    return value


# --------------------------------------------------------------------------- loaded-model selection

def _context_of(entry):
    value = entry.get("loaded_context_length")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def eligible_model(entry):
    """True for a LOADED chat model (type ``llm`` or ``vlm``) that is not an extension-pack helper and
    whose loaded context, when reported, is at least ``MIN_CONTEXT_TOKENS``."""
    if not isinstance(entry, dict):
        return False
    model_id = entry.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        return False
    if entry.get("state") != "loaded":
        return False
    if str(entry.get("type") or "").lower() not in CHAT_MODEL_TYPES:
        return False
    if str(entry.get("publisher") or "").lower() in EXCLUDED_PUBLISHERS:
        return False
    context = _context_of(entry)
    if context is not None and context < MIN_CONTEXT_TOKENS:
        return False
    return True


def select_loaded_model(entries, preferred=(), need_vision=False):
    """Pick one model id from an LM Studio ``/api/v0/models`` list; None when nothing is usable.

    Deterministic rule: keep only ``eligible_model`` entries, then order by
    1. type ``vlm`` first, only when the request carries images;
    2. the earliest id in ``preferred`` that is loaded (callers pass the request's own model, then the
       Hermes main model);
    3. largest ``loaded_context_length`` (unknown counts as 0);
    4. id, ascending.
    """
    candidates = [entry for entry in entries or () if eligible_model(entry)]
    if not candidates:
        return None
    ranks = {}
    for model_id in preferred or ():
        if isinstance(model_id, str) and model_id.strip():
            ranks.setdefault(model_id.strip(), len(ranks))

    def key(entry):
        vision = 0 if (not need_vision or str(entry.get("type")).lower() == "vlm") else 1
        return (vision, ranks.get(entry["id"], len(ranks)), -(_context_of(entry) or 0), entry["id"])

    return min(candidates, key=key)["id"]


class LoadedModelSelector:
    """Asks the local LM Studio server which models are LOADED (``GET /api/v0/models``) and picks one.

    The list is reused for at most ``ttl_s`` seconds; ``fresh=True`` always queries. Raises
    ``LocalNameModelUnavailable``: a transport code when the query fails, ``bad_output`` for an
    unexpected answer, ``no_model_loaded`` when no loaded model is suitable.
    """

    def __init__(self, base_url=DEFAULT_BASE_URL, local_hosts=(), timeout_s=DEFAULT_QUERY_TIMEOUT_S,
                 ttl_s=MODEL_QUERY_TTL_S, preferred=None, clock=time.monotonic):
        self.base_url = str(base_url or "").rstrip("/")
        self.local_hosts = local_hosts
        self.timeout_s = float(timeout_s)
        self.ttl_s = max(0.0, float(ttl_s))
        self._preferred = preferred  # callable -> extra preferred ids (e.g. the Hermes main model)
        self._clock = clock
        self._lock = threading.Lock()
        self._cached = None  # (timestamp, entries, preferred ids read at the same moment)
        self.queries = 0
        self.last_model = None

    def _check_local(self):
        if not is_local_base_url(self.base_url, self.local_hosts):
            raise LocalNameModelUnavailable("not_local")

    def query(self, timeout_s=None):
        """The raw entries from the native endpoint (never cached)."""
        self._check_local()
        self.queries += 1
        out = _http_json(server_root(self.base_url) + NATIVE_MODELS_PATH, timeout=timeout_s or self.timeout_s)
        data = out.get("data") if isinstance(out, dict) else None
        if not isinstance(data, list):
            raise LocalNameModelUnavailable("bad_output")
        return [entry for entry in data if isinstance(entry, dict)]

    def _snapshot(self, fresh=False, timeout_s=None):
        with self._lock:
            cached = self._cached
        if not fresh and cached is not None and 0 <= self._clock() - cached[0] < self.ttl_s:
            return cached
        try:
            entries = self.query(timeout_s)
        except BaseException:
            self.invalidate()
            raise
        snapshot = (self._clock(), entries, self.preferred_ids())
        with self._lock:
            self._cached = snapshot
        return snapshot

    def entries(self, fresh=False, timeout_s=None):
        return self._snapshot(fresh, timeout_s)[1]

    def invalidate(self):
        with self._lock:
            self._cached = None

    def preferred_ids(self):
        if self._preferred is None:
            return ()
        try:
            value = self._preferred()
        except Exception:
            return ()
        if isinstance(value, str):
            return (value,)
        return tuple(v for v in value or () if isinstance(v, str))

    def select(self, fresh=False, preferred=(), need_vision=False, timeout_s=None):
        _, entries, hinted = self._snapshot(fresh=fresh, timeout_s=timeout_s)
        model = select_loaded_model(entries, tuple(preferred or ()) + tuple(hinted), need_vision)
        if model is None:
            raise LocalNameModelUnavailable("no_model_loaded")
        self.last_model = model
        return model


# --------------------------------------------------------------------------- client

class LocalNameClient:
    """Minimal OpenAI-compatible client that refuses non-local endpoints.

    ``model`` empty or ``"auto"`` (the default): every request uses the model currently LOADED on the
    server, chosen by ``LoadedModelSelector``. Any other value pins that model id.
    """

    def __init__(self, base_url=DEFAULT_BASE_URL, model=DEFAULT_MODEL, timeout_s=DEFAULT_TIMEOUT_S,
                 local_hosts=(), seed=DEFAULT_SEED, max_tokens=DEFAULT_MAX_TOKENS, selector=None,
                 preferred_models=None, clock=time.monotonic):
        self._clock = clock
        self.base_url = str(base_url or "").rstrip("/")
        pinned = str(model or "").strip()
        self.auto = pinned.lower() in AUTO_MODEL_VALUES
        self.model = "" if self.auto else pinned
        self.timeout_s = float(timeout_s)
        self.local_hosts = local_hosts
        self.seed = seed
        self.max_tokens = int(max_tokens)
        self._check_local()
        self.selector = selector if selector is not None else LoadedModelSelector(
            self.base_url, local_hosts, preferred=preferred_models)
        self.last_model = None
        self._effort_rejected = {}  # model id -> clock() deadline; the server answered HTTP 400 to reasoning_effort
        self.last_effort = None  # effort the last completion was sent with (None = field omitted)

    def _check_local(self):
        if not is_local_base_url(self.base_url, self.local_hosts):
            raise LocalNameModelUnavailable("not_local")

    def _reject_key(self, model, effort):
        return model if effort == REASONING_EFFORT else (model, effort)

    def _post_completion(self, model, body, effort, full_max_tokens=None):
        """Low-thinking POST (``reasoning_effort=effort``); on HTTP 400 retry ONCE without it (warning logged,
        model remembered for EFFORT_REJECT_TTL_S so later calls skip the field, then it is tried again).
        The no-effort retry runs with thinking at the model default, so it gets the full token budget.
        Any other failure, or a second failure, raises. Never loops. Returns ``(response, effort_sent)``
        (``effort_sent`` None = field omitted)."""
        full = int(full_max_tokens or body["max_tokens"])
        key = self._reject_key(model, effort)
        deadline = self._effort_rejected.get(key)
        if deadline is not None:
            if self._clock() < deadline:
                self.last_effort = None
                return self._request("/chat/completions", dict(body, max_tokens=full)), None
            self._effort_rejected.pop(key, None)  # remembered rejection expired: try the field again
        try:
            self.last_effort = effort
            return self._request("/chat/completions", dict(body, reasoning_effort=effort)), effort
        except LocalNameModelUnavailable as error:
            if error.reason != "http_error" or getattr(error.__cause__, "code", None) != 400:
                raise
        logger.warning("hermes-pii: local name model rejected reasoning_effort=%r (HTTP 400); "
                       "retrying once without it", effort)
        self.last_effort = None
        out = self._request("/chat/completions", dict(body, max_tokens=full))
        self._effort_rejected[key] = self._clock() + EFFORT_REJECT_TTL_S
        return out, None

    def _request(self, path, body=None, timeout=None):
        self._check_local()  # before every call
        return _http_json(self.base_url + path, body, timeout or self.timeout_s)

    def current_model(self, fresh=False, timeout_s=None):
        """The model id for the next request. Auto mode raises ``LocalNameModelUnavailable`` when the
        server cannot be asked or no suitable model is loaded."""
        if not self.auto:
            return self.model
        self._check_local()
        self.selector.local_hosts = self.local_hosts
        return self.selector.select(fresh=fresh, timeout_s=timeout_s)

    def complete(self, messages, max_tokens=None, thinking=False):
        """Return ``(content, usage, finish_reason)``.

        ``thinking=False`` (first attempt): ``reasoning_effort=REASONING_EFFORT`` and at most
        ``FIRST_ATTEMPT_MAX_TOKENS`` output tokens. ``thinking=True`` (the single retry after an unusable
        answer; the name is kept for older callers): ``reasoning_effort=RETRY_REASONING_EFFORT``, seed + 1 and
        at most ``RETRY_MAX_TOKENS``. Neither attempt ever uses the server's default (high) effort unless the
        server rejected the field (HTTP 400), in which case the budget is the full ``max_tokens``."""
        self._check_local()
        model = self.current_model()
        self.last_model = model
        full = int(max_tokens or self.max_tokens)
        retry = bool(thinking)
        effort = RETRY_REASONING_EFFORT if retry else REASONING_EFFORT
        cap = RETRY_MAX_TOKENS if retry else FIRST_ATTEMPT_MAX_TOKENS
        body = {
            "model": model, "messages": messages, "temperature": 0, "top_p": 1,
            "seed": self.seed + 1 if retry else self.seed,
            "max_tokens": min(cap, full), "stream": False,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "names", "strict": True, "schema": SCHEMA}},
        }
        started = time.perf_counter()
        sent = effort
        try:
            out, sent = self._post_completion(model, body, effort, full_max_tokens=full)
            choice = out["choices"][0]
            self._log_call(model, started, retry, "ok", choice.get("finish_reason"), out.get("usage"), sent)
            return choice["message"].get("content") or "", out.get("usage") or {}, choice.get("finish_reason")
        except LocalNameModelUnavailable as error:
            self._log_call(model, started, retry, error.reason, effort=sent)
            if self.auto:
                self.selector.invalidate()  # the next request asks the server again
            raise
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            if self.auto:
                self.selector.invalidate()
            raise LocalNameModelUnavailable("bad_output") from error

    def _log_call(self, model, started, retry, outcome, finish=None, usage=None, effort=None):
        """One INFO line per name-model call: timing and thinking settings only, never any text."""
        details = (usage or {}).get("completion_tokens_details") if isinstance(usage, dict) else None
        reasoning_tokens = (details or {}).get("reasoning_tokens") if isinstance(details, dict) else None
        logger.info("hermes-pii: name model call model=%s outcome=%s seconds=%.2f effort=%s attempt=%s "
                    "finish=%s reasoning_tokens=%s", model, outcome, time.perf_counter() - started,
                    effort or "default", "retry" if retry else "first", finish, reasoning_tokens)

    def health(self, timeout_s=2.0):
        """None when a suitable model is loaded (auto) or the pinned model is available; else a reason
        code. Always asks the server (no cache)."""
        try:
            if self.auto:
                self.current_model(fresh=True, timeout_s=timeout_s)
                return None
            return self._pinned_health(timeout_s)
        except LocalNameModelUnavailable as error:
            return error.reason

    def _pinned_health(self, timeout_s):
        # LM Studio: the native list says whether the pinned model is LOADED. Servers without the
        # native endpoint (or whose entries carry no ``state``) fall back to the /v1/models listing.
        self._check_local()
        try:
            entries = self.selector.query(timeout_s)
        except LocalNameModelUnavailable as error:
            if error.reason not in ("http_error", "bad_output"):
                raise
            entries = None
        if entries is not None and any("state" in entry for entry in entries):
            loaded = any(entry.get("id") == self.model and entry.get("state") == "loaded" for entry in entries)
            return None if loaded else "model_missing"
        out = self._request("/models", timeout=timeout_s)
        try:
            ids = {str(item.get("id")) for item in out.get("data", []) if isinstance(item, dict)}
        except AttributeError:
            return "bad_output"
        return None if self.model in ids else "model_missing"


# --------------------------------------------------------------------------- parsing and guards

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")
_ALLOWED_NAME_RE = re.compile(r"^[^\W\d_][\w'’.\-, ]*$")
_PARTICLES = frozenset(("van", "von", "der", "den", "de", "da", "di", "del", "della", "la", "le", "du", "bin",
                        "binti", "bint", "al", "el", "st", "ter", "ten", "mac", "y"))
_GREETING_WORDS = frozenset(("hi", "hello", "hey", "dear", "thanks", "thank", "cheers", "regards", "from", "to",
                             "attn", "cc", "by", "for", "with", "love", "ta", "morning", "afternoon", "evening",
                             "sincerely", "best", "warm", "kind", "mr", "mrs", "ms", "miss", "mx", "dr", "prof"))
_STOP = au_data.DENY_TOKENS | frozenset(w.lower() for w in au_data.BUSINESS_WORDS)


def parse_answer(content):
    """Return ``{kind: [str, ...]}``; raise ValueError when the answer is not the expected JSON."""
    data = json.loads(_FENCE_RE.sub("", content or ""))
    if not isinstance(data, dict):
        raise ValueError("not an object")
    result = {}
    for kind in KINDS:
        values = data.get(kind, [])
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ValueError("not a list of strings")
        result[kind] = values
    return result


def _clean(candidate):
    return candidate.strip().strip(",;:").strip()


def acceptable_person(candidate, text):
    """Guards for a ``person`` string: literal substring, no digits/placeholders, name-shaped,
    not made only of document vocabulary, not containing a business word."""
    if not candidate or len(candidate) < 2 or len(candidate) > 60 or candidate not in text:
        return False
    if any(c.isdigit() for c in candidate) or _PLACEHOLDER_RE.search(candidate) or "<" in candidate or ">" in candidate:
        return False
    if not _ALLOWED_NAME_RE.match(candidate):
        return False
    words = [w for w in re.split(r"[\s,]+", candidate) if w]
    if len(words) > 5 or not any(w[0].isupper() for w in words):
        return False
    lowered = [w.lower().strip(".'’") for w in words]
    if all(w in _STOP or w in _PARTICLES or w in _GREETING_WORDS or len(w) <= 1 for w in lowered):
        return False
    if guards.business_context(candidate, 0, len(candidate)):
        return False
    return True


def _name_regex(name):
    words = [re.escape(w) for w in re.split(r"\s+", name.strip()) if w]
    return re.compile(r"(?<![\w'’])" + r"[ \t]+".join(words) + r"(?![\w’]|'\w)", re.IGNORECASE)


def _parts(name):
    parts = []
    for word in re.split(r"[\s,]+", name):
        word = word.strip(".")
        if len(word) < 2 or not word[0].isupper() or word.lower() in _PARTICLES:
            continue
        if word.lower().strip("'’") in _STOP or word.lower() in _GREETING_WORDS:
            continue
        parts.append(word)
    return parts


def _overlaps(start, end, spans):
    return any(s < end and start < e for s, e in spans)


def _standalone(text, start, end):
    """A name part is masked alone only when it is not glued (single space) to another capitalised
    word, except greeting/cue words: ``Hi Bao,`` yes; ``Bao Street`` or ``Granny Bao`` no."""
    line_start = text.rfind("\n", 0, start) + 1
    before = re.search(r"([^\W\d_][\w'’\-]*)[ ]$", text[line_start:start])
    if before and before.group(1)[0].isupper() and before.group(1).lower().strip(".") not in _GREETING_WORDS:
        return False
    if re.search(r"(?:&|\+)[ ]?$", text[line_start:start]):
        return False
    if re.match(r"[ ](?:&|\+|[A-Z])", text[end:end + 2]) and not re.match(r"[ ]<[A-Z_]+>", text[end:end + 12]):
        return False
    return True


# --------------------------------------------------------------------------- second pass

class NameSecondPass:
    """Chunk, ask the local model, validate, and mask person names."""

    def __init__(self, client, max_chars=DEFAULT_MAX_CHARS, retries=1, parallel=NAME_PASS_PARALLEL,
                 cache_entries=ANSWER_CACHE_ENTRIES):
        self.client = client
        self.max_chars = max(500, int(max_chars or DEFAULT_MAX_CHARS))
        self.retries = max(0, int(retries))
        self.parallel = max(1, int(parallel or 1))
        self.cache_entries = max(0, int(cache_entries))
        self.stats = {"calls": 0, "chunks_skipped": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "reasoning_tokens": 0, "seconds": 0.0, "retries": 0,
                      "thinking_fallbacks": 0, "thinking_fallbacks_ok": 0, "cache_hits": 0, "cache_misses": 0}
        self._lock = threading.Lock()
        self._answers = OrderedDict()   # SHA-256(prompt + chunk) -> parsed answer; memory only
        self._answers_model = None

    def chunks(self, text):
        """Line-aligned chunks of at most ``max_chars`` (a longer single line is split hard)."""
        current, size = [], 0
        for line in text.splitlines(keepends=True):
            while len(line) > self.max_chars:
                if current:
                    yield "".join(current)
                    current, size = [], 0
                yield line[:self.max_chars]
                line = line[self.max_chars:]
            if size + len(line) > self.max_chars and current:
                yield "".join(current)
                current, size = [], 0
            current.append(line)
            size += len(line)
        if current:
            yield "".join(current)

    @staticmethod
    def may_contain_name(chunk):
        return bool(_ALPHA_RE.search(_PLACEHOLDER_RE.sub(" ", chunk)))

    # ---- per-chunk answer cache (memory only, hashed keys, successful answers only)
    @staticmethod
    def _answer_key(chunk):
        digest = hashlib.sha256()
        digest.update(SYSTEM_PROMPT.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(chunk.encode("utf-8", "surrogatepass"))
        return digest.hexdigest()

    def _model_changed(self):
        """Drop every cached answer when the model that produced them is no longer the one in use."""
        model = getattr(self.client, "last_model", None)
        with self._lock:
            if model and self._answers_model and model != self._answers_model:
                self._answers.clear()
            if model:
                self._answers_model = model

    def _cache_get(self, key):
        with self._lock:
            value = self._answers.get(key)
            if value is not None:
                self._answers.move_to_end(key)
                self.stats["cache_hits"] += 1
            return value

    def _cache_put(self, key, answer):
        if self.cache_entries <= 0:
            return
        with self._lock:
            self._answers[key] = {kind: list(values) for kind, values in answer.items()}
            self._answers.move_to_end(key)
            while len(self._answers) > self.cache_entries:
                self._answers.popitem(last=False)

    def _ask(self, chunk):
        """At most ``1 + retries`` (default 2) attempts: the first with ``minimal`` effort and the first-attempt
        budget, every retry with ``low`` effort, another seed and the retry budget. A retry that still does not
        parse raises ``bad_output`` (fail-closed). The 400 fallback inside ``complete`` adds at most one HTTP
        call to an attempt, so the default worst case is 4 model calls per chunk (2 in practice: a server that
        rejects the effort field is remembered)."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "TEXT:\n<<<\n" + chunk + "\n>>>"}]
        max_tokens = getattr(self.client, "max_tokens", DEFAULT_MAX_TOKENS)
        for attempt in range(self.retries + 1):
            started = time.perf_counter()
            if attempt == 0:
                content, usage, finish = self.client.complete(messages, max_tokens=max_tokens)
            else:
                content, usage, finish = self.client.complete(messages, max_tokens=max_tokens, thinking=True)
            elapsed = time.perf_counter() - started
            with self._lock:
                self.stats["calls"] += 1
                self.stats["seconds"] += elapsed
                if isinstance(usage, dict):
                    self.stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                    self.stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    details = usage.get("completion_tokens_details") or {}
                    self.stats["reasoning_tokens"] += int(details.get("reasoning_tokens") or 0)
            try:
                result = parse_answer(content)
            except (ValueError, TypeError):
                if attempt < self.retries:
                    with self._lock:
                        self.stats["retries"] += 1
                        self.stats["thinking_fallbacks"] += 1
                    logger.warning("hermes-pii: name pass answer unusable (finish=%s); retrying once with "
                                   "low effort", finish)
                    continue
                if attempt > 0:
                    logger.warning("hermes-pii: name pass retry also unusable (finish=%s); failing closed", finish)
                raise LocalNameModelUnavailable("bad_output") from None
            if attempt > 0:
                with self._lock:
                    self.stats["thinking_fallbacks_ok"] += 1
                logger.info("hermes-pii: name pass retry succeeded")
            return result
        raise LocalNameModelUnavailable("bad_output")

    def _answer(self, chunk, abort=None):
        """The model's answer for one chunk: from the cache, else asked (and cached when usable)."""
        key = self._answer_key(chunk)
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        if abort is not None and abort.is_set():
            raise LocalNameModelUnavailable("bad_output")  # another chunk already failed: the text is withheld
        with self._lock:
            self.stats["cache_misses"] += 1
        answer = self._ask(chunk)
        self._model_changed()
        self._cache_put(key, answer)
        return answer

    def _answers_for(self, chunks):
        """Answers for distinct chunks, in order. Up to ``parallel`` uncached chunks are asked at once; the first
        failure (in chunk order) is raised and nothing further is started."""
        self._model_changed()
        if len(chunks) <= 1 or self.parallel <= 1:
            return [self._answer(chunk) for chunk in chunks]
        abort = threading.Event()

        def work(chunk):
            try:
                return self._answer(chunk, abort)
            except BaseException:
                abort.set()
                raise

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(self.parallel, len(chunks))) as pool:
            futures = [pool.submit(work, chunk) for chunk in chunks]
            results, error = [], None
            for future in futures:
                try:
                    results.append(future.result())
                except BaseException as exc:  # keep the first failure in chunk order
                    if error is None:
                        error = exc
            if error is not None:
                raise error
            return results

    def find(self, text):
        """Return ``(persons, protected_strings)`` for the whole text."""
        persons, protected = [], []
        todo = []
        for chunk in self.chunks(text):
            if not self.may_contain_name(chunk):
                self.stats["chunks_skipped"] += 1
                continue
            todo.append(chunk)
        distinct = list(dict.fromkeys(todo))  # the same chunk twice in one text is asked once
        answers = dict(zip(distinct, self._answers_for(distinct)))
        for chunk in todo:
            answer = answers[chunk]
            for kind in KINDS:
                for raw in answer[kind]:
                    value = _clean(raw)
                    if kind == "person":
                        if acceptable_person(value, chunk) and value not in persons:
                            persons.append(value)
                    elif value and value in chunk and len(value) <= 120:
                        protected.append(value)
        return persons, protected

    def apply(self, text):
        if not text or not self.may_contain_name(text):
            return text
        persons, protected = self.find(text)
        if not persons:
            return text
        return mask_names(text, persons, protected)


def mask_names(text, persons, protected=()):
    """Mask accepted person names (every case-insensitive, token-bounded occurrence that starts
    with a capital) and, where safe, standalone given-name/surname parts."""
    protected_spans = []
    person_set = {p.lower() for p in persons}
    for value in protected:
        if value.lower() in person_set:
            continue  # same string reported as a person and something else: the person list wins only outside protected spans
        for match in re.finditer(r"(?<![\w])" + re.escape(value) + r"(?![\w])", text):
            protected_spans.append((match.start(), match.end()))

    spans = []

    def consider(start, end, standalone_only):
        if not text[start].isupper() or _overlaps(start, end, spans) or _overlaps(start, end, protected_spans):
            return
        if guards.business_context(text, start, end) or guards.product_context(text, start, end, has_cue=True):
            return
        if standalone_only and not _standalone(text, start, end):
            return
        spans.append((start, end))

    for name in sorted(persons, key=len, reverse=True):
        for match in _name_regex(name).finditer(text):
            consider(match.start(), match.end(), standalone_only=len(name.split()) == 1)
    for name in persons:
        if len(re.split(r"[\s,]+", name.strip())) < 2:
            continue
        for part in _parts(name):
            for match in _name_regex(part).finditer(text):
                consider(match.start(), match.end(), standalone_only=True)
    if not spans:
        return text
    out, cursor = [], 0
    for start, end in sorted(spans):
        out.append(text[cursor:start])
        out.append(PLACEHOLDER)
        cursor = end
    out.append(text[cursor:])
    return "".join(out)
