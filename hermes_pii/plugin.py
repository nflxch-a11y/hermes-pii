"""Fail-closed, cloud-only PII redaction of provider requests.

Policy summary (see docs/design.md):
- Local routes (loopback ``base_url`` or a host in ``local_hosts``) pass through unchanged and never
  load the detector.
- Cloud routes (anything else, including a missing or unparseable ``base_url``) get user text and
  tool outputs redacted. Any error replaces the affected text with ``WITHHELD_MARKER``; an error
  outside per-field handling withholds every redactable field. ``llm_request`` never raises.
- ``pre_llm_call`` blocks the turn when the route is known to be cloud and the detector cannot be
  initialised or fails its self-test.
- Logs carry exception class names only, never input text, exception messages, or tracebacks.
"""
from collections import OrderedDict
import importlib
import importlib.util
import logging
import os
import sys
import threading

from .cache import RedactionCache, cache_key
from .profile import ProfileSource, scrub_request
from .sysprompt import map_memory_blocks, map_system_texts, strip_user_profile, withhold_system
from .toolmap import MEMORY_RESULT_MARKERS, replace_memory_results
from .memory_guard import (MEMORY_TOOL_NAME, block_message as memory_block_message, check_memory_texts,
                           failure_message as memory_failure_message, memory_write_texts)
from .routing import is_local_base_url, parse_local_hosts
from . import names_llm
from .names_llm import LocalNameModelUnavailable
from .aux_guard import AuxGuardMixin

logger = logging.getLogger(__name__)

SOURCE = "hermes-pii"
WITHHELD_MARKER = "[hermes-pii: content withheld — PII detection failed]"
RULES_VERSION = "0.6.0.dev1"
SELF_TEST_TEXT = "Contact jane.citizen@example.com or 0412 345 678."
SELF_TEST_SECRETS = ("jane.citizen@example.com", "0412 345 678")
TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})
DEFAULT_NER_ENTITIES = ("PERSON",)
_NER_NAMES = ("PERSON", "LOCATION", "ORGANIZATION")
_MAX_ROUTES = 512
# Top-level packages the detector imports lazily (hermes_pii/redactor.py); the spaCy model package is
# added from the model_name setting when it is an importable name.
DETECTOR_PACKAGES = ("spacy", "presidio_analyzer", "tldextract")


def _name_unavailable_reason(error):
    """The reason code when ``error`` (or an exception it was raised from) is ``LocalNameModelUnavailable``."""
    seen = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, LocalNameModelUnavailable):
            reason = getattr(error, "reason", None)
            return reason if reason in names_llm.REASONS else "unreachable"
        error = error.__cause__ or error.__context__
    return None


def _norm_path(entry):
    try:
        return os.path.normcase(os.path.realpath(entry))
    except (OSError, ValueError):
        return entry


def detector_import_roots(names):
    """The ``sys.path`` entries that make ``names`` importable now, found with ``find_spec``.

    ``importlib.util.find_spec`` on a top-level name locates the package without executing it, so
    no NLP library is imported here. Names that are not importable are skipped.
    """
    present = {_norm_path(entry): entry for entry in sys.path if isinstance(entry, str) and entry}
    roots = []
    for name in names:
        if not isinstance(name, str) or not name.isidentifier():
            continue
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError, AttributeError):
            continue
        if spec is None:
            continue
        locations = list(spec.submodule_search_locations or ()) or ([spec.origin] if spec.origin else [])
        for location in locations:
            if not isinstance(location, str) or not os.path.isabs(location):
                continue
            parent = _norm_path(os.path.dirname(location))
            entry = present.get(parent)
            if entry is not None and entry not in roots:
                roots.append(entry)
    return tuple(roots)


def restore_import_roots(roots):
    """Put back any of ``roots`` that is no longer on ``sys.path``; returns how many were restored.

    They go in front of the first ``site-packages`` entry (else at the end), so the project root
    the host keeps first stays first. Only directories that still exist are restored.
    """
    present = {_norm_path(entry) for entry in sys.path if isinstance(entry, str) and entry}
    missing = [root for root in roots if _norm_path(root) not in present and os.path.isdir(root)]
    if not missing:
        return 0
    index = next((i for i, entry in enumerate(sys.path) if isinstance(entry, str)
                  and os.path.basename(os.path.normpath(entry)) in ("site-packages", "dist-packages")),
                 len(sys.path))
    sys.path[index:index] = missing
    importlib.invalidate_caches()
    return len(missing)

# Providers that are always remote when no base_url is configured for them.
KNOWN_CLOUD_PROVIDERS = frozenset({
    "openrouter", "nous", "nous-api", "anthropic", "openai", "openai-codex", "gemini", "zai",
    "kimi-coding", "minimax", "minimax-cn", "huggingface", "nvidia", "xiaomi", "arcee", "ollama-cloud",
    "deepinfra", "kilocode", "ai-gateway", "azure-foundry", "bedrock", "vertex", "xai", "qwen", "copilot",
})


class SelfTestFailed(RuntimeError):
    """The detector loaded but did not redact a known synthetic sample."""


def _normalize_ner_entities(value):
    if value is None:
        return DEFAULT_NER_ENTITIES
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple, set, frozenset)):
        return DEFAULT_NER_ENTITIES
    wanted = {item.strip().upper() for item in value if isinstance(item, str)}
    return tuple(name for name in _NER_NAMES if name in wanted)


def _as_bool(value, default=True):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("false", "0", "no", "off"):
            return False
        if lowered in ("true", "1", "yes", "on"):
            return True
    return default


def _as_float(value, default):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def _same_model(a, b):
    a, b = str(a).strip().lower(), str(b).strip().lower()
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def _default_config_loader():
    try:
        from hermes_cli.config import load_config_readonly as load
    except Exception:
        try:
            from hermes_cli.config import load_config as load
        except Exception:
            return None
    return load()


class _CallState:
    __slots__ = ("init_error", "logged")

    def __init__(self):
        self.init_error = None
        self.logged = set()


class PiiPlugin(AuxGuardMixin):
    """One cached detector, a bounded result cache, and per-session route memory."""

    def __init__(self, language="en", model_name="en_core_web_sm", score_threshold=0.4, *,
                 ner_entities=DEFAULT_NER_ENTITIES, local_hosts=(), redact_tool_outputs=True,
                 redactor_factory=None, config_loader=None, cache=None, strip_user_profile=True,
                 memory_dir=None, guard_memory_writes=True, name_second_pass=True,
                 name_llm_base_url=names_llm.DEFAULT_BASE_URL, name_llm_model=names_llm.DEFAULT_MODEL,
                 name_llm_timeout_s=names_llm.DEFAULT_TIMEOUT_S, name_llm_max_chars=names_llm.DEFAULT_MAX_CHARS,
                 name_client=None, name_health_timeout_s=2.0, guard_auxiliary_calls=True, aux_host_loader=None,
                 aux_recovery_loader=None, aux_auto_model=True, model_selector=None):
        self._settings = (language, model_name, score_threshold)
        self._model_name = model_name
        self._ner_entities = _normalize_ner_entities(ner_entities)
        self._local_hosts = parse_local_hosts(local_hosts)
        self._name_second_pass = _as_bool(name_second_pass) and "PERSON" in self._ner_entities
        self._name_base_url = str(name_llm_base_url or names_llm.DEFAULT_BASE_URL)
        # Empty or "auto" (default): the currently loaded model; the env var is an explicit pin.
        pinned = str(name_llm_model or "").strip() or os.environ.get("HERMES_PII_NAME_LLM_MODEL", "").strip()
        self._name_model = "" if pinned.lower() in names_llm.AUTO_MODEL_VALUES else pinned
        self._name_timeout_s = _as_float(name_llm_timeout_s, names_llm.DEFAULT_TIMEOUT_S)
        self._name_max_chars = int(_as_float(name_llm_max_chars, names_llm.DEFAULT_MAX_CHARS))
        self._name_client = name_client
        self._name_health_timeout_s = _as_float(name_health_timeout_s, 2.0)
        self._aux_auto_model = _as_bool(aux_auto_model)
        self._redact_tool_outputs = _as_bool(redact_tool_outputs)
        self._factory = redactor_factory
        self._config_loader = config_loader or _default_config_loader
        # One loaded-model selector for the name second pass, its health check and aux-call model choice.
        self._model_selector = model_selector if model_selector is not None else names_llm.LoadedModelSelector(
            self._name_base_url, self._local_hosts, timeout_s=self._name_health_timeout_s,
            preferred=self._main_model_hint)
        self._cache = cache if cache is not None else RedactionCache()
        self._cache_settings = (language, model_name, score_threshold, self._ner_entities, RULES_VERSION,
                                ("names", self._name_second_pass, self._name_model, self._name_base_url,
                                 self._name_max_chars))
        self._redactor = None
        self._self_tested = False
        self._lock = threading.Lock()
        self._routes_lock = threading.Lock()
        self._session_routes = OrderedDict()
        self._model_routes = OrderedDict()
        self._local = threading.local()
        self._strip_user_profile = _as_bool(strip_user_profile)
        self._profile = ProfileSource(memory_dir)
        self._profile_cache = RedactionCache(max_entries=4096, max_chars=16_000_000)
        self._pattern_redactor = None
        self._guard_memory_writes = _as_bool(guard_memory_writes)
        self._pattern_lock = threading.Lock()
        self._init_aux_guard(guard_auxiliary_calls, aux_host_loader, aux_recovery_loader)
        self._import_roots = ()

    # ------------------------------------------------------------------ detector import path
    def remember_detector_import_path(self):
        """At register(): note the sys.path entries that make the detector importable (no import)."""
        names = DETECTOR_PACKAGES + ((self._model_name,) if isinstance(self._model_name, str) else ())
        try:
            self._import_roots = detector_import_roots(names)
        except Exception as error:
            logger.debug("Detector import path not recorded (%s)", type(error).__name__)
            self._import_roots = ()
        return self._import_roots

    def _restore_detector_import_path(self):
        """Before the lazy detector import: restore remembered entries the host removed since. Never raises."""
        try:
            restored = restore_import_roots(self._import_roots)
        except Exception as error:
            logger.debug("Detector import path not restored (%s)", type(error).__name__)
            return 0
        if restored:
            logger.warning("hermes-pii: restored %d detector import path entr%s removed from sys.path after "
                           "registration", restored, "y" if restored == 1 else "ies")
        return restored

    # ------------------------------------------------------------------ logging
    def _warn(self, error, what="PII redaction failed"):
        state = getattr(self._local, "state", None)
        name = type(error).__name__
        if state is not None:
            if name in state.logged:
                return
            state.logged.add(name)
        logger.warning("%s (%s); affected text is withheld from cloud providers. Future calls retry.", what, name)

    # ------------------------------------------------------------------ detector
    def _main_model_hint(self):
        """The Hermes main model id from the configuration (a tie-break preference only); () if unknown."""
        try:
            config = self._config_loader()
        except Exception:
            return ()
        model_cfg = config.get("model") if isinstance(config, dict) else None
        if isinstance(model_cfg, dict):
            model_cfg = model_cfg.get("default") or model_cfg.get("model")
        return (model_cfg.strip(),) if isinstance(model_cfg, str) and model_cfg.strip() else ()

    def _name_kwargs(self):
        return {"name_second_pass": self._name_second_pass, "name_llm_base_url": self._name_base_url,
                "name_llm_model": self._name_model, "name_llm_timeout_s": self._name_timeout_s,
                "name_llm_max_chars": self._name_max_chars, "local_hosts": self._local_hosts,
                "name_client": self._name_client, "name_selector": self._model_selector}

    def _build_redactor(self):
        self._restore_detector_import_path()
        if self._factory is not None:
            return self._factory(*self._settings, ner_entities=self._ner_entities, **self._name_kwargs())
        from .redactor import PresidioRedactor
        return PresidioRedactor(*self._settings, ner_entities=self._ner_entities, **self._name_kwargs())

    # ------------------------------------------------------------------ local name model (N2)
    def _name_health(self):
        """None when the local name model is usable, else a fixed reason code. Never raises."""
        try:
            client = self._name_client
            if client is None:
                client = names_llm.LocalNameClient(self._name_base_url, self._name_model, self._name_timeout_s,
                                                   local_hosts=self._local_hosts, selector=self._model_selector)
            reason = client.health(self._name_health_timeout_s)
            return reason if reason in names_llm.REASONS or reason is None else "unreachable"
        except LocalNameModelUnavailable as error:
            return error.reason
        except Exception:
            return "unreachable"

    def _name_block_message(self, reason):
        url, model = self._name_base_url, self._name_model
        # Auto mode (no pinned model): name no model; ask for any chat model to be loaded.
        zh_model = f"模型 {model}" if model else "目前載入的模型"
        en_model = f"the model {model}" if model else "the currently loaded model"
        zh = {
            "not_local": f"設定的名稱模型網址 {url} 不是本機位址，外掛拒絕連線",
            "unreachable": f"無法連線到本機模型服務 {url}",
            "timeout": f"本機模型服務 {url} 回應逾時",
            "http_error": f"本機模型服務 {url} 回傳錯誤",
            "model_missing": f"本機模型服務 {url} 上沒有可用的{zh_model}",
            "bad_output": f"本機模型服務 {url} 上的{zh_model}的回應無法解析",
            "no_model_loaded": f"本機模型服務 {url} 目前沒有載入可用的語言模型",
        }.get(reason, f"無法使用本機模型服務 {url}")
        en = {
            "not_local": f"the configured name-model URL {url} is not local, so it is refused",
            "unreachable": f"the local model server is not reachable at {url}",
            "timeout": f"the local model server at {url} timed out",
            "http_error": f"the local model server at {url} returned an HTTP error",
            "model_missing": f"{en_model} is not available on the local model server at {url}",
            "bad_output": f"{en_model} at {url} returned output that could not be parsed",
            "no_model_loaded": f"no usable chat model is loaded on the local model server at {url}",
        }.get(reason, f"the local model server at {url} cannot be used")
        code = reason if reason in names_llm.REASONS else "unknown"
        if model:
            zh_fix, en_fix = f"載入模型 {model}", f"load {model}"
        else:
            zh_fix = "載入一個語言模型（外掛會自動使用目前載入的模型）"
            en_fix = "load a chat model (the plugin uses whichever model is loaded)"
        return (
            f"hermes-pii 已封鎖這則訊息，沒有任何內容被送出。原因（{code}）：{zh}。"
            f"請啟動本機模型服務並{zh_fix}；或改用本機模型；"
            f"或執行 `hermes plugins disable hermes-pii` 停用此外掛。\n"
            f"hermes-pii blocked this message; nothing was sent. Reason ({code}): {en}. Start the local model "
            f"service and {en_fix}, or switch to the local model, or run `hermes plugins disable hermes-pii`."
        )

    def _get_redactor(self):
        with self._lock:
            if self._redactor is None:
                self._redactor = self._build_redactor()
                self._self_tested = False
            return self._redactor

    def _get_ready_redactor(self):
        redactor = self._get_redactor()
        with self._lock:
            if not self._self_tested:
                output = redactor.redact(SELF_TEST_TEXT)
                if not isinstance(output, str) or any(secret in output for secret in SELF_TEST_SECRETS):
                    raise SelfTestFailed()
                self._self_tested = True
        return redactor

    def _redact_text(self, text):
        """Redacted text, or WITHHELD_MARKER on any failure. Never raises."""
        if not isinstance(text, str) or not text or text == WITHHELD_MARKER:
            return text
        try:
            key = cache_key(self._cache_settings, text)
            cached = self._cache.get(key)
        except Exception as error:
            self._warn(error)
            return WITHHELD_MARKER
        if cached is not None:
            return cached
        state = getattr(self._local, "state", None)
        if state is not None and state.init_error is not None:
            return WITHHELD_MARKER
        try:
            redactor = self._get_ready_redactor()
        except Exception as error:
            if state is not None:
                state.init_error = error
            self._warn(error, "PII detector unavailable")
            return WITHHELD_MARKER
        try:
            result = redactor.redact(text)
            if not isinstance(result, str):
                raise TypeError("detector returned a non-string")
        except Exception as error:
            self._warn(error)
            return WITHHELD_MARKER
        try:
            self._cache.put(key, result)
        except Exception as error:
            self._warn(error, "PII cache update failed")
        return result

    # ------------------------------------------------------------------ routing
    def _is_local(self, context):
        try:
            return is_local_base_url(context.get("base_url"), self._local_hosts)
        except Exception:
            return False

    def _remember_route(self, context, local):
        session_id, model = context.get("session_id"), context.get("model")
        with self._routes_lock:
            if isinstance(session_id, str) and session_id:
                self._session_routes[session_id] = (model, local)
                self._session_routes.move_to_end(session_id)
                while len(self._session_routes) > _MAX_ROUTES:
                    self._session_routes.popitem(last=False)
            if isinstance(model, str) and model:
                self._model_routes[model] = local
                self._model_routes.move_to_end(model)
                while len(self._model_routes) > _MAX_ROUTES:
                    self._model_routes.popitem(last=False)

    def _route_from_config(self, model):
        try:
            config = self._config_loader()
        except Exception as error:
            logger.debug("Route lookup from configuration failed (%s)", type(error).__name__)
            return None
        if not isinstance(config, dict):
            return None
        model_cfg = config.get("model")
        if isinstance(model_cfg, str):
            cfg_model, provider, base_url = model_cfg, "", ""
        elif isinstance(model_cfg, dict):
            cfg_model = model_cfg.get("default") or model_cfg.get("model") or ""
            provider = model_cfg.get("provider") or ""
            base_url = model_cfg.get("base_url") or ""
        else:
            return None
        if not isinstance(cfg_model, str) or not isinstance(provider, str) or not isinstance(base_url, str):
            return None
        if model and cfg_model and not _same_model(model, cfg_model):
            return None
        if base_url.strip():
            return is_local_base_url(base_url, self._local_hosts)
        if provider:
            provider_url = self._provider_base_url(config, provider)
            if provider_url:
                return is_local_base_url(provider_url, self._local_hosts)
            if provider.strip().lower() in KNOWN_CLOUD_PROVIDERS:
                return False
        return None

    @staticmethod
    def _provider_base_url(config, provider):
        providers = config.get("providers")
        if isinstance(providers, dict) and isinstance(providers.get(provider), dict):
            for key in ("base_url", "api", "url"):
                value = providers[provider].get(key)
                if isinstance(value, str) and value.strip():
                    return value
        custom = config.get("custom_providers")
        if isinstance(custom, list):
            for entry in custom:
                if isinstance(entry, dict) and entry.get("name") == provider:
                    value = entry.get("base_url")
                    if isinstance(value, str) and value.strip():
                        return value
        return None

    def _route_for_turn(self, session_id, model):
        """True = local, False = cloud, None = unknown."""
        with self._routes_lock:
            entry = self._session_routes.get(session_id) if isinstance(session_id, str) and session_id else None
            if entry is not None and (not model or not entry[0] or _same_model(entry[0], model)):
                return entry[1]
            if isinstance(model, str) and model in self._model_routes:
                return self._model_routes[model]
        return self._route_from_config(model)

    # ------------------------------------------------------------------ request walking
    def _walk_tool_content(self, content, fn):
        if isinstance(content, str):
            return fn(content, "tool")
        if isinstance(content, list):
            updated = list(content)
            for index, part in enumerate(content):
                if isinstance(part, str):
                    updated[index] = fn(part, "tool")
                elif (isinstance(part, dict) and (part.get("type") in TEXT_PART_TYPES or "type" not in part)
                      and isinstance(part.get("text"), str)):
                    updated[index] = {**part, "text": fn(part["text"], "tool")}
            return updated
        return content

    def _walk_user_content(self, content, fn):
        if isinstance(content, str):
            return fn(content, "user")
        if isinstance(content, list):
            updated = list(content)
            for index, part in enumerate(content):
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")
                if part_type in TEXT_PART_TYPES and isinstance(part.get("text"), str):
                    updated[index] = {**part, "text": fn(part["text"], "user")}
                elif part_type == "tool_result" and "content" in part:  # Anthropic Messages
                    updated[index] = {**part, "content": self._walk_tool_content(part["content"], fn)}
                elif part_type is None and isinstance(part.get("text"), str):  # Bedrock Converse
                    updated[index] = {**part, "text": fn(part["text"], "user")}
                elif part_type is None and isinstance(part.get("toolResult"), dict) and "content" in part["toolResult"]:
                    result = part["toolResult"]
                    updated[index] = {**part, "toolResult": {**result, "content": self._walk_tool_content(result["content"], fn)}}
            return updated
        return content

    def _walk_item(self, item, fn):
        item_type = item.get("type")
        if item_type is not None and item_type != "message":
            # Responses API: function_call_output, custom_tool_call_output, ...
            if isinstance(item_type, str) and item_type.endswith("_call_output") and "output" in item:
                return {**item, "output": self._walk_tool_content(item["output"], fn)}
            return item
        role = item.get("role")
        if "content" not in item:
            return item
        if role == "user":
            return {**item, "content": self._walk_user_content(item["content"], fn)}
        if role in ("tool", "function"):
            return {**item, "content": self._walk_tool_content(item["content"], fn)}
        return item

    def _walk(self, request, fn):
        """Copy only rewritten branches; everything else is shared with ``request``."""
        updated = dict(request)
        if isinstance(updated.get("input"), str):
            updated["input"] = fn(updated["input"], "user")
        for key in ("messages", "input"):
            items = updated.get(key)
            if isinstance(items, list):
                updated[key] = [self._walk_item(item, fn) if isinstance(item, dict) else item for item in items]
        return updated

    def _rewrite_request(self, request):
        stats = {"fields": 0, "withheld": 0}

        def apply(text, kind):
            if kind == "tool" and not self._redact_tool_outputs:
                return text
            if text in MEMORY_RESULT_MARKERS:
                return text
            stats["fields"] += 1
            result = self._redact_text(text)
            if result == WITHHELD_MARKER and text != WITHHELD_MARKER:
                stats["withheld"] += 1
            return result

        return self._walk(request, apply), stats

    def _withhold_all(self, request):
        def apply(text, kind):
            if kind == "tool" and not self._redact_tool_outputs:
                return text
            return WITHHELD_MARKER if isinstance(text, str) and text else text

        return self._walk(request, apply)

    @staticmethod
    def _last_resort(request):
        try:
            updated = {k: v for k, v in request.items() if k not in ("messages", "input")}
            if "messages" in request:
                updated["messages"] = [{"role": "user", "content": WITHHELD_MARKER}]
            if "input" in request:
                if isinstance(request.get("input"), str):
                    updated["input"] = WITHHELD_MARKER
                else:
                    updated["input"] = [{"role": "user", "content": [{"type": "input_text", "text": WITHHELD_MARKER}]}]
            return updated
        except Exception:
            return {"messages": [{"role": "user", "content": WITHHELD_MARKER}]}

    # ------------------------------------------------------------------ system prompt and profile (S1, S2)
    def _scrub_profile_text(self, matcher, text):
        if not isinstance(text, str) or not text:
            return text
        key = cache_key(("profile", matcher.signature, RULES_VERSION), text)
        cached = self._profile_cache.get(key)
        if cached is not None:
            return cached
        result = matcher.scrub(text)
        if not isinstance(result, str):
            raise TypeError("profile scrub returned a non-string")
        self._profile_cache.put(key, result)
        return result

    def _system_text(self, text, stats):
        """S1 for one system-prompt text field."""
        if not isinstance(text, str) or not text:
            return text
        if self._strip_user_profile:
            text, removed = strip_user_profile(text)
            stats["profile_blocks"] += removed
        return map_memory_blocks(text, lambda content: self._redact_memory_block(content, stats))

    # ------------------------------------------------------------------ pattern-only detector (S3, S5)
    def _build_pattern_redactor(self):
        self._restore_detector_import_path()
        if self._factory is not None:
            return self._factory(*self._settings, ner_entities=(), patterns_only=True)
        from .redactor import PresidioRedactor
        shared_nlp = getattr(self._redactor, "_nlp", None)
        return PresidioRedactor(*self._settings, ner_entities=(), patterns_only=True, nlp=shared_nlp)

    def _get_ready_pattern_redactor(self):
        with self._pattern_lock:
            if self._pattern_redactor is None:
                redactor = self._build_pattern_redactor()
                output = redactor.redact(SELF_TEST_TEXT)
                if not isinstance(output, str) or any(secret in output for secret in SELF_TEST_SECRETS):
                    raise SelfTestFailed()
                self._pattern_redactor = redactor
            return self._pattern_redactor

    def _redact_patterns(self, text):
        """Pattern-only redaction; raises on failure (callers decide how to fail closed)."""
        key = cache_key(self._cache_settings + ("patterns-only",), text)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        result = self._get_ready_pattern_redactor().redact(text)
        if not isinstance(result, str):
            raise TypeError("detector returned a non-string")
        self._cache.put(key, result)
        return result

    def _redact_memory_block(self, content, stats):
        if not isinstance(content, str) or not content.strip():
            return content
        try:
            result = self._redact_patterns(content)
        except Exception as error:
            self._warn(error, "MEMORY block redaction failed")
            stats["memory_withheld"] += 1
            return WITHHELD_MARKER
        stats["memory_blocks"] += 1
        return result

    def _hard_fallback(self, request):
        updated = self._last_resort(request)
        for key in ("system", "instructions", "systemInstruction", "system_instruction"):
            if key in updated:
                updated[key] = WITHHELD_MARKER
        return updated

    def _withhold_system_safely(self, request):
        try:
            return withhold_system(request, WITHHELD_MARKER)
        except Exception as error:
            self._warn(error, "System prompt withholding failed")
            return self._hard_fallback(request)

    def _deep_withhold(self, request):
        """Every free-text string (system prompt included) becomes WITHHELD_MARKER."""
        try:
            updated, _ = scrub_request(request, lambda text: WITHHELD_MARKER if text else text)
            return withhold_system(updated, WITHHELD_MARKER)
        except Exception as error:
            self._warn(error, "PII withholding failed")
            return self._hard_fallback(request)

    def _protect_request(self, request):
        """S1 and the S2 backstop before field redaction. Returns ``(request, notes, scrub_failed)``."""
        notes = []
        system_failed = None
        scrub_failed = False
        stats = {"profile_blocks": 0, "memory_blocks": 0, "memory_withheld": 0}
        matcher = None
        try:
            request, replaced = replace_memory_results(request)
            if replaced:
                notes.append(f"{replaced} memory tool result(s) withheld")
        except Exception as error:
            self._warn(error, "Memory tool result mapping failed")
        if self._strip_user_profile:
            try:
                matcher = self._profile.matcher()
            except Exception as error:
                self._warn(error, "User profile file unreadable")
                system_failed = type(error).__name__
        if system_failed is None:
            try:
                request = map_system_texts(request, lambda text: self._system_text(text, stats))
            except Exception as error:
                self._warn(error, "System prompt rewrite failed")
                system_failed = type(error).__name__
        if stats["profile_blocks"]:
            notes.append(f"user profile block removed ({stats['profile_blocks']})")
        if stats["memory_blocks"]:
            notes.append(f"memory block pattern-redacted ({stats['memory_blocks']})")
        if stats["memory_withheld"]:
            notes.append(f"memory block withheld ({stats['memory_withheld']}; detector failed)")
        if matcher is not None and system_failed is None:
            try:
                request, hits = scrub_request(request, lambda text: self._scrub_profile_text(matcher, text))
                if hits:
                    notes.append(f"profile text withheld in {hits} field(s)")
            except Exception as error:
                self._warn(error, "Profile text scrub failed")
                system_failed = type(error).__name__
                scrub_failed = True
        if system_failed is not None:
            request = self._withhold_system_safely(request)
            notes.append(f"system prompt withheld (profile check failed: {system_failed})")
        return request, notes, scrub_failed

    def _process_cloud(self, request):
        """Profile protection, then field redaction. Never raises; never returns original text."""
        self._local.state = _CallState()
        try:
            try:
                prepared, notes, scrub_failed = self._protect_request(request)
            except Exception as error:
                self._warn(error, "Profile protection failed")
                prepared, notes, scrub_failed = request, ["profile protection failed"], True
            if scrub_failed:
                updated = self._deep_withhold(prepared)
                return {"request": updated, "source": SOURCE,
                        "reason": "hermes-pii: withheld all text (" + "; ".join(notes) + ")"}
        finally:
            self._local.state = None
        result = self._process_cloud_base(prepared)
        if notes:
            result["reason"] = f"{result['reason']}; " + "; ".join(notes)
        return result

    def _process_cloud_base(self, request):
        """Field redaction of user text and tool outputs. Never raises; never returns original redactable text."""
        self._local.state = _CallState()
        try:
            try:
                updated, stats = self._rewrite_request(request)
                if stats["withheld"]:
                    reason = (f"hermes-pii: withheld {stats['withheld']} of {stats['fields']} text field(s) "
                              "(PII detection failed); others redacted")
                else:
                    reason = f"hermes-pii: redacted (cloud route; {stats['fields']} text field(s) checked)"
            except Exception as error:
                self._warn(error, "PII request rewrite failed")
                try:
                    updated = self._withhold_all(request)
                except Exception as second:
                    self._warn(second, "PII withholding failed")
                    updated = self._last_resort(request)
                reason = "hermes-pii: withheld all redactable text (PII redaction failed)"
            return {"request": updated, "source": SOURCE, "reason": reason}
        finally:
            self._local.state = None

    # ------------------------------------------------------------------ host callbacks
    def pre_llm_call(self, user_message="", session_id="", model="", **kwargs):
        """Prepare the detector; block a known-cloud turn when it is unusable. Never analyzes user text."""
        try:
            route = self._route_for_turn(session_id, model)
            if route is True:
                return None
            if route is False and not self._aux_guard_ready():
                return {"action": "block", "message": self._aux_block_message()}
            try:
                self._get_ready_redactor()
            except Exception as error:
                # The self-test runs end to end (first pass + name second pass). A local name model that
                # cannot be used is reported with the dedicated message, not as a detector problem.
                reason = _name_unavailable_reason(error)
                if reason is not None:
                    logger.warning("hermes-pii: local name model unavailable (%s)", reason)
                    if route is False:
                        return {"action": "block", "message": self._name_block_message(reason)}
                    return None
                self._warn(error, "PII detector unavailable")
                if route is False:
                    return {"action": "block", "message": self._block_message(error)}
            if self._name_second_pass:
                reason = self._name_health()
                if reason is not None:
                    logger.warning("hermes-pii: local name model unavailable (%s)", reason)
                    if route is False:
                        return {"action": "block", "message": self._name_block_message(reason)}
            return None
        except Exception as error:
            self._warn(error, "PII preparation failed")
            return None

    def pre_tool_call(self, tool_name="", args=None, **kwargs):
        """S5 memory-write guard (all routes). Blocks sensitive or document-like memory entries.

        Returns ``None`` (allow) or ``{"action": "block", "message": ...}``. Never raises; for the
        ``memory`` tool any internal failure blocks the write.
        """
        try:
            if tool_name != MEMORY_TOOL_NAME or not self._guard_memory_writes:
                return None
        except Exception:
            return None
        try:
            texts = memory_write_texts(args)
            if not texts:
                return None
            category = check_memory_texts(texts, self._redact_patterns)
        except Exception as error:
            self._warn(error, "Memory-write check failed; memory write blocked")
            try:
                return {"action": "block", "message": memory_failure_message(error)}
            except Exception:
                return {"action": "block", "message": "hermes-pii blocked this memory write: the check failed."}
        if category is None:
            return None
        logger.info("hermes-pii blocked a memory write (category: %s)", category)
        return {"action": "block", "message": memory_block_message(category)}

    def _block_message(self, error):
        return (
            f"hermes-pii blocked this message: the current model is a cloud provider, but local PII "
            f"detection is not working ({type(error).__name__}). Nothing was sent. To fix it: install the "
            f"spaCy model '{self._model_name}' into the Hermes Python environment (see the hermes-pii "
            f"README), or switch to a local model, or disable the plugin with "
            f"`hermes plugins disable hermes-pii` and restart Hermes."
        )

    def llm_request(self, request, **context):
        """Rewrite the provider-bound copy. Never raises."""
        if not isinstance(request, dict):
            return None
        local = self._is_local(context)
        try:
            self._remember_route(context, local)
        except Exception:
            pass
        if local:
            return {"request": request, "source": SOURCE,
                    "reason": "hermes-pii: passthrough-local (local endpoint; request unchanged)"}
        return self._process_cloud(request)

    def llm_execution(self, request, next_call, middleware_trace=None, **context):
        """Backstop: if the llm_request pass did not run for this plugin, redact here before sending."""
        payload = None
        try:
            if (isinstance(request, dict) and isinstance(middleware_trace, list)
                    and not any(isinstance(entry, dict) and entry.get("source") == SOURCE for entry in middleware_trace)
                    and not self._is_local(context)):
                payload = self._process_cloud(request)["request"]
        except Exception as error:
            self._warn(error, "PII execution backstop failed")
            payload = self._last_resort(request) if isinstance(request, dict) else None
        if payload is None:
            return next_call()
        return next_call(payload)


def register(ctx):
    """Register callbacks without importing NLP libraries or loading a model."""
    if hasattr(ctx, "get_config"):
        get_setting = ctx.get_config
    else:
        from hermes_cli.config import load_config
        settings = (load_config() or {}).get("plugins", {}).get("entries", {}).get("hermes-pii", {}).get("settings", {})
        get_setting = settings.get
    plugin = PiiPlugin(
        language=get_setting("language", "en"),
        model_name=get_setting("model_name", "en_core_web_sm"),
        score_threshold=get_setting("score_threshold", 0.4),
        ner_entities=get_setting("ner_entities", list(DEFAULT_NER_ENTITIES)),
        local_hosts=get_setting("local_hosts", []),
        redact_tool_outputs=get_setting("redact_tool_outputs", True),
        strip_user_profile=get_setting("strip_user_profile", True),
        guard_memory_writes=get_setting("guard_memory_writes", True),
        name_second_pass=get_setting("name_second_pass", True),
        name_llm_base_url=get_setting("name_llm_base_url", names_llm.DEFAULT_BASE_URL),
        name_llm_model=get_setting("name_llm_model", names_llm.DEFAULT_MODEL),
        name_llm_timeout_s=get_setting("name_llm_timeout_s", names_llm.DEFAULT_TIMEOUT_S),
        name_llm_max_chars=get_setting("name_llm_max_chars", names_llm.DEFAULT_MAX_CHARS),
        guard_auxiliary_calls=get_setting("guard_auxiliary_calls", True),
        aux_auto_model=get_setting("aux_auto_model", True),
    )
    # Remember where the detector's packages are importable from now (find_spec only, no import): a
    # later sys.path rewrite by the host is undone just before the lazy detector import.
    plugin.remember_detector_import_path()
    ctx.register_hook("pre_llm_call", plugin.pre_llm_call)
    ctx.register_hook("pre_tool_call", plugin.pre_tool_call)
    ctx.register_middleware("llm_request", plugin.llm_request)
    ctx.register_middleware("llm_execution", plugin.llm_execution)
    # Auxiliary calls bypass the callbacks above: guard them now, before any auxiliary call can run.
    plugin.install_aux_guard()
    if callable(getattr(ctx, "on_unload", None)):
        ctx.on_unload(plugin.uninstall_aux_guard)
    return None
