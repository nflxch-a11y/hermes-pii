"""Guard for Hermes AUXILIARY LLM calls (titles, compression, approval, vision, MCP, ...).

Auxiliary calls never pass through plugin middleware or hooks, so this module wraps the host's
per-attempt wire seams in ``agent.auxiliary_client`` (see docs/aux_guard.md):

- ``_relay_sync_completion(client, kwargs, *, provider, api_mode, create)``
- ``_relay_async_completion(client, kwargs, *, provider, api_mode, create)``
- ``_relay_sync_stream(client, kwargs, *, provider, api_mode)``

Every physical provider attempt (first try, same-provider retry, credential ladder rung, provider
fallback, stream recovery) calls one of them with the concrete ``client`` it is about to send on,
and the host resolves them by module-global (or ``aux.<name>``) lookup at call time, so replacing the
module attributes also covers callers that imported ``call_llm`` by name.

Per attempt: a LOCAL destination (loopback or ``local_hosts``) gets its content unchanged; for the
name-model server only the ``model`` field may be pointed at the currently loaded model (``aux_auto_model``).
Anything else (cloud, unknown, unparseable) gets images withheld, the plugin's profile/memory
protection, and ALL text fields of ALL roles redacted with the plugin's own redactor; on any failure
the text is withheld, and if even withholding fails ``AuxGuardError`` is raised so nothing is sent.
Logs carry exception class names and counts only.
"""
import asyncio
import contextvars
import functools
import importlib
import inspect
import logging
import re
import threading
import types

from .names_llm import LocalNameModelUnavailable
from .profile import scrub_request
from .routing import is_local_base_url, same_endpoint

logger = logging.getLogger(__name__)

HOST_MODULE = "agent.auxiliary_client"
STREAM_RECOVERY_MODULE = "agent.auxiliary_stream_recovery"
SYNC_SEAM, ASYNC_SEAM, STREAM_SEAM = "_relay_sync_completion", "_relay_async_completion", "_relay_sync_stream"
SEAMS = (SYNC_SEAM, ASYNC_SEAM, STREAM_SEAM)
# agent.auxiliary_stream_recovery._open(aux, client, kwargs, req, task): for task "moa_aggregator" with a
# CodexAuxiliaryClient it calls client.chat.completions.create directly, skipping STREAM_SEAM.
RECOVERY_SEAM = "_open"
RECOVERY_ENTRY = "open_stream_with_pool_recovery"
# Public entry points that must reach each seam through module-global lookup.
CALLSITES = (("call_llm", SYNC_SEAM), ("async_call_llm", ASYNC_SEAM))
IMAGE_WITHHELD_TEXT = "[hermes-pii: image withheld — vision is local-only]"
SELF_CHECK_BASE_URL = "http://127.0.0.1:9/hermes-pii-aux-self-check/v1"
STATUS_INSTALLED = "installed"
STATUS_DISABLED = "disabled"
STATUS_NOT_INSTALLED = "not-installed"

_TEXT_KEYS = ("messages", "input", "system", "instructions", "prompt", "contents")
_TEXT_TYPES = frozenset({"text", "input_text", "output_text"})
_MEDIA_TYPES = frozenset({"image_url", "input_image", "image", "image_file", "file", "input_file", "input_audio",
                          "audio", "document", "video", "video_url"})
_MEDIA_KEYS = ("image_url", "image", "inline_data", "inlineData", "file_data", "fileData", "input_audio")
_DATA_URL = re.compile(r"data:(?:image|audio|video|application)/[\w.+-]+;base64,[A-Za-z0-9+/=\s]+")
_MARK = "__hermes_pii_aux_guard__"
_ORIGINAL = "__hermes_pii_original__"


class AuxGuardError(RuntimeError):
    """The guard could not make an auxiliary request safe; the call fails instead of sending."""


class HostMismatch(Exception):
    """The host's auxiliary internals do not look as expected; ``code`` is a short reason code."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


class _Active:
    """Process-wide install state (the host module is process-global)."""

    def __init__(self):
        self.lock = threading.RLock()
        self.guard = None
        self.module = None
        self.originals = {}
        self.recovery = None
        self.recovery_originals = {}


_ACTIVE = _Active()
# (client, request) already protected by the _open wrapper in this context: the stream seam it calls
# next for the same client and request object must not redact the redacted text a second time.
_PREGUARDED = contextvars.ContextVar("hermes_pii_aux_preguarded", default=None)


# ---------------------------------------------------------------------------------------------- helpers
def _base_url_of(client):
    for obj in (client, getattr(client, "_real_client", None), getattr(client, "_client", None)):
        if obj is None:
            continue
        for attr in ("base_url", "_base_url"):
            try:
                value = getattr(obj, attr, None)
            except Exception:
                value = None
            if value:
                return str(value)
    return None


def _media_part(part):
    part_type = part.get("type")
    if part_type in _TEXT_TYPES:
        return False
    if part_type in _MEDIA_TYPES:
        return True
    return any(key in part for key in _MEDIA_KEYS) or (
        isinstance(part.get("source"), dict) and part_type not in _TEXT_TYPES)


def withhold_media(request):
    """Replace every image/audio/file part (and inline base64 data URLs) under the text keys.

    Returns ``(updated, count)``; copy-on-write. Raises on malformed structures (caller fails closed).
    """
    count = [0]

    def walk(value):
        if isinstance(value, str):
            if "base64," in value and _DATA_URL.search(value):
                count[0] += 1
                return _DATA_URL.sub(IMAGE_WITHHELD_TEXT, value)
            return value
        if isinstance(value, list):
            out = None
            for index, item in enumerate(value):
                if isinstance(item, dict) and _media_part(item):
                    count[0] += 1
                    kind = "input_text" if str(item.get("type") or "").startswith("input_") else "text"
                    new = {"type": kind, "text": IMAGE_WITHHELD_TEXT}
                else:
                    new = walk(item)
                if new is not item:
                    out = out if out is not None else list(value)
                    out[index] = new
            return out if out is not None else value
        if isinstance(value, dict):
            out = None
            for key, item in value.items():
                if key in _MEDIA_KEYS and not isinstance(item, str):
                    new = IMAGE_WITHHELD_TEXT
                    count[0] += 1
                else:
                    new = walk(item)
                if new is not item:
                    out = out if out is not None else dict(value)
                    out[key] = new
            return out if out is not None else value
        return value

    updated = dict(request)
    for key in _TEXT_KEYS:
        if key in updated:
            updated[key] = walk(updated[key])
    return updated, count[0]


# ---------------------------------------------------------------------------------------------- the guard
class AuxGuard:
    """Per-attempt decision: local passthrough, or cloud protection through the plugin's functions."""

    def __init__(self, plugin):
        self._plugin = plugin
        self._lock = threading.Lock()
        self.seen = 0
        self.protected = 0

    def is_local(self, client):
        try:
            return is_local_base_url(_base_url_of(client), getattr(self._plugin, "_local_hosts", ()))
        except Exception:
            return False

    def guard(self, client, request):
        """Request to send for ``client``. Raises ``AuxGuardError`` instead of returning unsafe content."""
        with self._lock:
            self.seen += 1
        if self.is_local(client):
            return self._local_request(client, request)
        if not isinstance(request, dict):
            logger.warning("hermes-pii aux guard: unrecognised request (%s); auxiliary call refused",
                           type(request).__name__)
            raise AuxGuardError("unrecognised auxiliary request")
        try:
            updated = self._protect(request)
            with self._lock:
                self.protected += 1
            return updated
        except Exception as error:
            logger.warning("hermes-pii aux guard: redaction failed (%s); auxiliary text withheld",
                           type(error).__name__)
        try:
            withheld, _ = withhold_media(self._plugin._deep_withhold(request))
            return withheld
        except Exception as error:
            logger.warning("hermes-pii aux guard: withholding failed (%s); auxiliary call refused",
                           type(error).__name__)
            raise AuxGuardError(type(error).__name__) from None

    def _local_request(self, client, request):
        """Local destination: content unchanged; only the ``model`` field may be pointed at the model
        currently loaded on the name-model server (``aux_auto_model``). Never raises."""
        rewrite = getattr(self._plugin, "_aux_local_model", None)
        if rewrite is None:
            return request
        try:
            return rewrite(_base_url_of(client), request)
        except Exception as error:
            logger.debug("hermes-pii aux model: selection skipped (%s)", type(error).__name__)
            return request

    def _protect(self, request):
        from .plugin import _CallState  # deferred: plugin.py imports this module

        plugin = self._plugin
        prepared, media = withhold_media(request)
        prepared, notes, scrub_failed = plugin._protect_request(prepared)
        if scrub_failed:
            withheld, _ = withhold_media(plugin._deep_withhold(prepared))
            logger.info("hermes-pii aux guard: cloud auxiliary request withheld (profile check failed)")
            return withheld
        plugin._local.state = _CallState()
        try:
            texts = {key: prepared[key] for key in _TEXT_KEYS if key in prepared}
            redacted, changed = scrub_request(texts, plugin._redact_text)
        finally:
            plugin._local.state = None
        updated = dict(prepared)
        updated.update(redacted)
        logger.debug("hermes-pii aux guard: cloud auxiliary request protected (%d field(s) changed, "
                     "%d media part(s) withheld, %d note(s))", changed, media, len(notes))
        return updated


# ---------------------------------------------------------------------------------------------- wrapping
def _original_of(fn):
    seen = 0
    while getattr(fn, _MARK, False) and seen < 16:
        fn = getattr(fn, _ORIGINAL)
        seen += 1
    return fn


def _guard_arguments(args, kwargs):
    guard = _ACTIVE.guard
    if guard is None:  # explicitly uninstalled while a stale wrapper is still referenced
        return args, kwargs
    pre = _PREGUARDED.get()
    if pre is not None and len(args) >= 2 and args[0] is pre[0] and args[1] is pre[1]:
        return args, kwargs  # protected by the stream-recovery wrapper for this very client and request
    if len(args) >= 2:
        args = (args[0], guard.guard(args[0], args[1])) + tuple(args[2:])
    elif len(args) == 1 and "kwargs" in kwargs:
        kwargs = {**kwargs, "kwargs": guard.guard(args[0], kwargs["kwargs"])}
    elif "client" in kwargs and "kwargs" in kwargs:
        kwargs = {**kwargs, "kwargs": guard.guard(kwargs["client"], kwargs["kwargs"])}
    else:
        raise AuxGuardError("auxiliary request not found in seam arguments")
    return args, kwargs


def _make_wrapper(name, original):
    if inspect.iscoroutinefunction(original):
        @functools.wraps(original)
        async def guarded(*args, **kwargs):
            # The detector is CPU-bound; keep it off the event loop.
            args, kwargs = await asyncio.to_thread(_guard_arguments, args, kwargs)
            return await original(*args, **kwargs)
    else:
        @functools.wraps(original)
        def guarded(*args, **kwargs):
            args, kwargs = _guard_arguments(args, kwargs)
            return original(*args, **kwargs)
    setattr(guarded, _MARK, True)
    setattr(guarded, _ORIGINAL, original)
    return guarded


def _make_open_wrapper(original):
    """Wrap ``auxiliary_stream_recovery._open``: guard (client, kwargs) before any of its branches."""
    @functools.wraps(original)
    def guarded(aux, client, kwargs, *args, **extra):
        guard = _ACTIVE.guard
        if guard is None:
            return original(aux, client, kwargs, *args, **extra)
        safe = guard.guard(client, kwargs)
        token = _PREGUARDED.set((client, safe))
        try:
            return original(aux, client, safe, *args, **extra)
        finally:
            _PREGUARDED.reset(token)
    setattr(guarded, _MARK, True)
    setattr(guarded, _ORIGINAL, original)
    return guarded


def _default_loader():
    return importlib.import_module(HOST_MODULE)


def _load_recovery(module, recovery_loader=None):
    """The stream-recovery module to guard, or None (fake hosts in tests; module absent in the host)."""
    if recovery_loader is not None:
        return recovery_loader()
    if getattr(module, "__name__", None) != HOST_MODULE:
        return None
    try:
        return importlib.import_module(STREAM_RECOVERY_MODULE)
    except ImportError:
        return None


def _reachable_names(fn, module, depth=4):
    """Global names referenced by ``fn`` and, transitively, by same-module functions it calls."""
    names, queue, visited = set(), [(inspect.unwrap(fn), 0)], set()
    while queue:
        func, level = queue.pop()
        code = getattr(func, "__code__", None)
        if code is None or id(code) in visited:
            continue
        visited.add(id(code))
        codes = [code]
        while codes:
            current = codes.pop()
            names.update(current.co_names)
            codes.extend(const for const in current.co_consts if isinstance(const, types.CodeType))
        if level < depth:
            for name in list(names):
                target = module.__dict__.get(name)
                if isinstance(target, types.FunctionType) and target.__module__ == module.__name__:
                    queue.append((_original_of(target), level + 1))  # see through our own wrappers
    return names


def check_host(module, recovery=None):
    """Raise ``HostMismatch`` unless the seams exist with the expected shape and are reached."""
    for name in SEAMS:
        current = getattr(module, name, None)
        if not callable(current):
            raise HostMismatch(f"missing:{name}")
        original = _original_of(current)
        try:
            params = inspect.signature(original).parameters
        except (TypeError, ValueError):
            raise HostMismatch(f"signature:{name}") from None
        names = list(params)
        if names[:2] != ["client", "kwargs"] or "provider" not in params or "api_mode" not in params:
            raise HostMismatch(f"signature:{name}")
        if (name == ASYNC_SEAM) != inspect.iscoroutinefunction(original):
            raise HostMismatch(f"signature:{name}")
    for entry, seam in CALLSITES:
        fn = getattr(module, entry, None)
        if not callable(fn):
            raise HostMismatch(f"missing:{entry}")
        if seam not in _reachable_names(fn, module):
            raise HostMismatch(f"callsite:{entry}")
    if recovery is not None:
        entry = getattr(recovery, RECOVERY_ENTRY, None)
        if not callable(entry):
            raise HostMismatch(f"missing:{RECOVERY_ENTRY}")
        reached = _reachable_names(entry, recovery)
        if STREAM_SEAM not in reached:
            raise HostMismatch("callsite:stream_recovery")
        current = getattr(recovery, RECOVERY_SEAM, None)
        if not callable(current):
            raise HostMismatch(f"missing:{RECOVERY_SEAM}")
        try:
            params = list(inspect.signature(_original_of(current)).parameters)
        except (TypeError, ValueError):
            raise HostMismatch(f"signature:{RECOVERY_SEAM}") from None
        if params[:3] != ["aux", "client", "kwargs"] or inspect.iscoroutinefunction(_original_of(current)):
            raise HostMismatch(f"signature:{RECOVERY_SEAM}")
        if RECOVERY_SEAM not in reached:
            raise HostMismatch(f"callsite:{RECOVERY_ENTRY}")


class _SelfCheckCompletions:
    def __init__(self, owner):
        self._owner = owner

    def create(self, **kwargs):
        self._owner.received.append(kwargs)
        return self._owner.sentinel


class _SelfCheckClient:
    """Loopback stand-in; nothing is ever sent (the seams call back into it or into ``create``)."""

    def __init__(self):
        self.base_url = SELF_CHECK_BASE_URL
        self.api_key = "hermes-pii-self-check"
        self.received = []
        self.sentinel = object()
        self.chat = types.SimpleNamespace(completions=_SelfCheckCompletions(self))


def _self_check(module, guard, recovery=None):
    """Route one synthetic loopback request through each guarded seam; no network."""
    request = {"model": "hermes-pii-self-check", "max_tokens": 1,
               "messages": [{"role": "user", "content": "hermes-pii aux guard self-check"}]}

    def expect(seam, run):
        client = _SelfCheckClient()
        before = guard.seen
        try:
            result = run(client)
        except Exception as error:
            raise HostMismatch(f"selfcheck:{seam}:{type(error).__name__}") from None
        if guard.seen != before + 1 or result is not client.sentinel or len(client.received) != 1:
            raise HostMismatch(f"selfcheck:{seam}")

    def sync_run(client):
        def create(req):
            client.received.append(req)
            return client.sentinel
        return getattr(module, SYNC_SEAM)(client, dict(request), create=create)

    def async_run(client):
        async def create(req):
            client.received.append(req)
            return client.sentinel
        box = {}

        def runner():
            try:
                box["result"] = asyncio.run(getattr(module, ASYNC_SEAM)(client, dict(request), create=create))
            except BaseException as error:  # reported by class name
                box["error"] = error
        thread = threading.Thread(target=runner, name="hermes-pii-aux-self-check", daemon=True)
        thread.start()
        thread.join(10)
        if "error" in box:
            raise box["error"]
        if "result" not in box:
            raise TimeoutError()
        return box["result"]

    def stream_run(client):
        return getattr(module, STREAM_SEAM)(client, dict(request))

    def recovery_run(client):
        # Drive the host's real _open down its direct-create branch (task moa_aggregator, client is a
        # "CodexAuxiliaryClient"); the guarded stream seam is offered too in case the host routes there.
        fake_aux = types.SimpleNamespace(CodexAuxiliaryClient=_SelfCheckClient,
                                         _relay_sync_stream=getattr(module, STREAM_SEAM))
        req = types.SimpleNamespace(request_provider="hermes-pii-self-check", resolved_api_mode="chat_completions")
        return getattr(recovery, RECOVERY_SEAM)(fake_aux, client, dict(request), req, "moa_aggregator")

    expect(SYNC_SEAM, sync_run)
    expect(ASYNC_SEAM, async_run)
    expect(STREAM_SEAM, stream_run)
    if recovery is not None:
        expect(RECOVERY_SEAM, recovery_run)


def install(plugin, loader=None, recovery_loader=None):
    """Install (or re-point) the guard; never double-wraps. Returns the status string."""
    try:
        module = (loader or _default_loader)()
        recovery = _load_recovery(module, recovery_loader)
        check_host(module, recovery)
        with _ACTIVE.lock:
            if _ACTIVE.module is not None and _ACTIVE.module is not module:
                _restore(_ACTIVE.module, _ACTIVE.originals)
            if _ACTIVE.recovery is not None and _ACTIVE.recovery is not recovery:
                _restore(_ACTIVE.recovery, _ACTIVE.recovery_originals)
            originals = {name: _original_of(getattr(module, name)) for name in SEAMS}
            recovery_originals = ({RECOVERY_SEAM: _original_of(getattr(recovery, RECOVERY_SEAM))}
                                  if recovery is not None else {})
            guard = AuxGuard(plugin)
            _ACTIVE.guard, _ACTIVE.module, _ACTIVE.originals = guard, module, originals
            _ACTIVE.recovery, _ACTIVE.recovery_originals = recovery, recovery_originals
            for name, original in recovery_originals.items():
                current = getattr(recovery, name)
                if getattr(current, _MARK, False) and getattr(current, _ORIGINAL, None) is original \
                        and current.__code__ is _make_open_wrapper(original).__code__:
                    continue
                setattr(recovery, name, _make_open_wrapper(original))
            for name in SEAMS:
                current = getattr(module, name)
                if getattr(current, _MARK, False) and getattr(current, _ORIGINAL, None) is originals[name] \
                        and current.__code__ is _make_wrapper(name, originals[name]).__code__:
                    continue  # already ours (same plugin code): re-pointing the guard is enough
                setattr(module, name, _make_wrapper(name, originals[name]))
        _self_check(module, guard, recovery)
        return STATUS_INSTALLED
    except HostMismatch as mismatch:
        status = f"failed:{mismatch.code}"
    except Exception as error:
        status = f"failed:{type(error).__name__}"
    logger.warning("hermes-pii aux guard not installed (%s); cloud turns will be blocked", status)
    return status


def _restore(module, originals):
    for name, original in originals.items():
        current = getattr(module, name, None)
        if getattr(current, _MARK, False):
            setattr(module, name, original)


def uninstall(plugin=None):
    """Restore the host's original seams. With ``plugin``, only if that plugin's guard is active."""
    with _ACTIVE.lock:
        if plugin is not None and (_ACTIVE.guard is None or _ACTIVE.guard._plugin is not plugin):
            return False
        if _ACTIVE.module is not None:
            _restore(_ACTIVE.module, _ACTIVE.originals)
        if _ACTIVE.recovery is not None:
            _restore(_ACTIVE.recovery, _ACTIVE.recovery_originals)
        _ACTIVE.guard, _ACTIVE.module, _ACTIVE.originals = None, None, {}
        _ACTIVE.recovery, _ACTIVE.recovery_originals = None, {}
        return True


def is_active(plugin=None):
    """The guard is wrapped around every seam (optionally: and belongs to ``plugin``)."""
    with _ACTIVE.lock:
        if _ACTIVE.guard is None or _ACTIVE.module is None:
            return False
        if plugin is not None and _ACTIVE.guard._plugin is not plugin:
            return False
        if _ACTIVE.recovery is not None and not all(
                getattr(getattr(_ACTIVE.recovery, name, None), _MARK, False) for name in _ACTIVE.recovery_originals):
            return False
        return all(getattr(getattr(_ACTIVE.module, name, None), _MARK, False) for name in SEAMS)


def active_guard():
    return _ACTIVE.guard


def block_message(status):
    return (
        "hermes-pii 已擋下這則訊息，沒有送出任何內容。背景／輔助呼叫（標題產生、上下文壓縮、核准評估、"
        f"圖片辨識等）的個資保護無法安裝（{status}），很可能是 Hermes 更新後內部結構改變了。"
        "解決方法：切換到本機模型，或執行 `hermes plugins disable hermes-pii` 停用外掛後重新啟動 Hermes。\n"
        "hermes-pii blocked this message (nothing was sent): protection for background/auxiliary calls "
        "could not be installed, likely after a Hermes update; switch to the local model or run "
        "`hermes plugins disable hermes-pii`."
    )


def _as_bool(value, default=True):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("false", "0", "no", "off"):
        return False
    if isinstance(value, str) and value.strip().lower() in ("true", "1", "yes", "on"):
        return True
    return default


class AuxGuardMixin:
    """``PiiPlugin`` methods for the auxiliary-call guard (kept here to keep plugin.py's diff small)."""

    def _init_aux_guard(self, enabled=True, host_loader=None, recovery_loader=None):
        self._aux_enabled = _as_bool(enabled)
        self._aux_host_loader = host_loader
        self._aux_recovery_loader = recovery_loader
        self._aux_status = STATUS_NOT_INSTALLED if self._aux_enabled else STATUS_DISABLED

    def install_aux_guard(self):
        if not self._aux_enabled:
            self._aux_status = STATUS_DISABLED
            return self._aux_status
        self._aux_status = install(self, self._aux_host_loader, getattr(self, "_aux_recovery_loader", None))
        if self._aux_status == STATUS_INSTALLED:
            logger.info("hermes-pii aux guard installed")
        return self._aux_status

    def uninstall_aux_guard(self):
        uninstall(self)
        if self._aux_enabled:
            self._aux_status = STATUS_NOT_INSTALLED

    def aux_guard_status(self):
        if self._aux_status == STATUS_INSTALLED and not is_active(self):
            return "failed:replaced"
        return self._aux_status

    def _aux_guard_ready(self):
        """False only when an install was attempted and the guard is not in place (retries once)."""
        status = self.aux_guard_status()
        if status in (STATUS_INSTALLED, STATUS_DISABLED, STATUS_NOT_INSTALLED):
            return True
        return self.install_aux_guard() == STATUS_INSTALLED

    def _aux_block_message(self):
        return block_message(self.aux_guard_status())

    def _aux_local_model(self, base_url, request):
        """For an auxiliary request to the name-model server (same scheme/host/port as
        ``name_llm_base_url``): keep the request's model when it is loaded and suitable, else use the
        model selected from the loaded ones (``names_llm.select_loaded_model``; a ``vlm`` when the
        request carries images). If the server cannot be asked or nothing suitable is loaded, the request
        is returned unchanged: it stays on the local server either way. Only ``model`` ever changes."""
        if not getattr(self, "_aux_auto_model", False) or not isinstance(request, dict):
            return request
        current = request.get("model")
        selector = getattr(self, "_model_selector", None)
        if not isinstance(current, str) or selector is None:
            return request
        if not same_endpoint(base_url, getattr(self, "_name_base_url", None)):
            return request
        try:
            _, media = withhold_media(request)
            chosen = selector.select(preferred=(current,), need_vision=media > 0)
        except LocalNameModelUnavailable as error:
            logger.warning("hermes-pii aux model: no loaded local model selected (%s); auxiliary request "
                           "left unchanged", error.reason)
            return request
        if chosen == current:
            return request
        logger.info("hermes-pii aux model: %r is not a suitable loaded model; using loaded model %r",
                    current, chosen)
        updated = dict(request)
        updated["model"] = chosen
        return updated
