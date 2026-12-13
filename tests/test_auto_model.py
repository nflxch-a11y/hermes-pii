"""Auto-selection of the LOADED local model (LM Studio ``/api/v0/models``) for the name second pass and
for auxiliary calls. No test contacts the real model server: selection is tested on literal lists, the
HTTP path against a stub server on an ephemeral loopback port or a closed port. Model ids are invented.
"""
import json
import logging
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from hermes_pii import names_llm
from hermes_pii.aux_guard import AuxGuard
from hermes_pii.names_llm import (LoadedModelSelector, LocalNameClient, LocalNameModelUnavailable,
                                  eligible_model, select_loaded_model, server_root)
from hermes_pii.plugin import WITHHELD_MARKER, PiiPlugin
from hermes_pii.routing import same_endpoint
from tests.helpers import CLOUD, LOCAL, FakeRedactor

ROOT = Path(__file__).resolve().parents[1]
CJK = re.compile(r"[\u4e00-\u9fff]")

# Shapes copied from a real LM Studio answer; ids invented.
BIG_VLM = {"id": "org-a/big-vision-35b", "type": "vlm", "publisher": "org-a", "state": "loaded",
           "loaded_context_length": 262144, "arch": "moe"}
TINY_PACK = {"id": "helper-40m", "type": "llm", "publisher": "model-extension-pack", "state": "loaded",
             "loaded_context_length": 2048}
EMBED = {"id": "org-e/embed-small", "type": "embeddings", "publisher": "org-e", "state": "loaded",
         "loaded_context_length": 8192}
DOWNLOADED = {"id": "org-b/downloaded-only-70b", "type": "llm", "publisher": "org-b", "state": "not-loaded",
              "max_context_length": 131072}
MID_LLM = {"id": "org-c/text-14b", "type": "llm", "publisher": "org-c", "state": "loaded",
           "loaded_context_length": 32768}
REAL_SHAPE = [DOWNLOADED, TINY_PACK, BIG_VLM, EMBED]


# --------------------------------------------------------------------------- selection rule

def test_real_shape_picks_the_big_model_never_the_extension_pack_one():
    assert select_loaded_model(REAL_SHAPE) == BIG_VLM["id"]
    assert not eligible_model(TINY_PACK) and not eligible_model(EMBED) and not eligible_model(DOWNLOADED)


@pytest.mark.parametrize("entries", [[], [TINY_PACK], [EMBED], [DOWNLOADED], [TINY_PACK, EMBED, DOWNLOADED],
                                     [dict(MID_LLM, loaded_context_length=4096)], [{"id": "", "state": "loaded",
                                                                                     "type": "llm"}],
                                     ["not a dict", None]])
def test_nothing_suitable_loaded_selects_nothing(entries):
    assert select_loaded_model(entries) is None


def test_small_context_from_any_publisher_is_excluded():
    small = dict(MID_LLM, publisher="org-x", loaded_context_length=names_llm.MIN_CONTEXT_TOKENS - 1)
    assert select_loaded_model([small]) is None
    assert select_loaded_model([dict(small, loaded_context_length=names_llm.MIN_CONTEXT_TOKENS)]) == small["id"]


def test_tie_break_preferred_then_context_then_id():
    other = dict(MID_LLM, id="org-d/text-14b-b")
    entries = [MID_LLM, BIG_VLM, other]
    assert select_loaded_model(entries) == BIG_VLM["id"]  # largest context
    assert select_loaded_model(entries, preferred=("org-z/absent", MID_LLM["id"])) == MID_LLM["id"]
    assert select_loaded_model(entries, preferred=(other["id"], MID_LLM["id"])) == other["id"]
    assert select_loaded_model([other, MID_LLM]) == MID_LLM["id"]  # same context: id ascending
    assert select_loaded_model([other, MID_LLM]) == select_loaded_model([MID_LLM, other])  # order-independent


def test_unknown_context_is_eligible_but_ranked_last():
    unknown = {"id": "org-u/no-context", "type": "llm", "state": "loaded"}
    assert select_loaded_model([unknown]) == unknown["id"]
    assert select_loaded_model([unknown, MID_LLM]) == MID_LLM["id"]


def test_vision_requests_prefer_a_vlm_even_over_the_preferred_text_model():
    entries = [MID_LLM, BIG_VLM]
    assert select_loaded_model(entries, preferred=(MID_LLM["id"],)) == MID_LLM["id"]
    assert select_loaded_model(entries, preferred=(MID_LLM["id"],), need_vision=True) == BIG_VLM["id"]
    assert select_loaded_model([MID_LLM], need_vision=True) == MID_LLM["id"]  # no vlm: best text model


def test_server_root_and_same_endpoint():
    assert server_root("http://localhost:1235/v1") == "http://localhost:1235"
    assert server_root("http://localhost:1235/v1/") == "http://localhost:1235"
    assert same_endpoint("http://localhost:1235/v1", "http://127.0.0.1:1235")
    assert same_endpoint("http://[::1]:1235/v1", "http://localhost:1235/api")
    assert not same_endpoint("http://localhost:1235/v1", "http://localhost:1234/v1")
    assert not same_endpoint("http://localhost:1235/v1", "https://localhost:1235/v1")
    assert not same_endpoint("http://localhost:1235/v1", "http://gpu-box.lan:1235/v1")
    assert not same_endpoint(None, "http://localhost:1235/v1") and not same_endpoint("", "")


def test_no_model_name_is_built_in():
    assert names_llm.DEFAULT_MODEL == ""
    for path in list((ROOT / "hermes_pii").glob("*.py")) + [ROOT / "plugin.yaml"]:
        text = path.read_text(encoding="utf-8").lower()
        assert not re.search(r"qwen\d|phonon|a3b|-reasoning", text), path.name  # no model id; "qwen" provider is fine
    assert re.search(r'name_llm_model:\n    type: str\n    default: ""\n', (ROOT / "plugin.yaml").read_text())


# --------------------------------------------------------------------------- selector cache (no network)

class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _counting_selector(monkeypatch, answers, **kwargs):
    clock = _Clock()
    selector = LoadedModelSelector("http://localhost:1235/v1", clock=clock, **kwargs)
    calls = []

    def query(self, timeout_s=None):
        calls.append(timeout_s)
        answer = answers[min(len(calls), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(LoadedModelSelector, "query", query)
    return selector, clock, calls


def test_cache_is_short_and_fresh_always_queries(monkeypatch):
    selector, clock, calls = _counting_selector(monkeypatch, [[BIG_VLM], [MID_LLM]])
    assert selector.select() == BIG_VLM["id"] and len(calls) == 1
    clock.now += names_llm.MODEL_QUERY_TTL_S / 2
    assert selector.select() == BIG_VLM["id"] and len(calls) == 1  # reused within the window
    clock.now += names_llm.MODEL_QUERY_TTL_S
    assert selector.select() == MID_LLM["id"] and len(calls) == 2  # window over: asked again
    assert selector.select(fresh=True) == MID_LLM["id"] and len(calls) == 3
    assert names_llm.MODEL_QUERY_TTL_S <= 5


def test_failed_query_is_never_cached(monkeypatch):
    selector, clock, calls = _counting_selector(
        monkeypatch, [[BIG_VLM], LocalNameModelUnavailable("unreachable"), [BIG_VLM]])
    selector.select()
    with pytest.raises(LocalNameModelUnavailable) as info:
        selector.select(fresh=True)
    assert info.value.reason == "unreachable"
    assert selector.select() == BIG_VLM["id"] and len(calls) == 3  # the failure dropped the old list


def test_preferred_hint_is_the_hermes_main_model(monkeypatch):
    config = {"model": {"default": MID_LLM["id"], "provider": "bionic"}}
    plugin = PiiPlugin(redactor_factory=FakeRedactor, config_loader=lambda: config, guard_auxiliary_calls=False)
    monkeypatch.setattr(LoadedModelSelector, "query", lambda self, timeout_s=None: [BIG_VLM, MID_LLM, TINY_PACK])
    assert plugin._model_selector.select(fresh=True) == MID_LLM["id"]
    config["model"]["default"] = "org-z/main-model-not-loaded"
    assert plugin._model_selector.select(fresh=True) == BIG_VLM["id"]


def test_env_var_pins_the_name_model(monkeypatch):
    monkeypatch.setenv("HERMES_PII_NAME_LLM_MODEL", "org-p/pinned")
    assert PiiPlugin(redactor_factory=FakeRedactor, guard_auxiliary_calls=False)._name_model == "org-p/pinned"
    assert PiiPlugin(redactor_factory=FakeRedactor, guard_auxiliary_calls=False,
                     name_llm_model="org-q/explicit")._name_model == "org-q/explicit"
    monkeypatch.delenv("HERMES_PII_NAME_LLM_MODEL")
    for value in ("", "auto", "AUTO", None):
        assert PiiPlugin(redactor_factory=FakeRedactor, guard_auxiliary_calls=False,
                         name_llm_model=value)._name_model == ""


# --------------------------------------------------------------------------- real HTTP path (stub server)

class _LmStudio(BaseHTTPRequestHandler):
    native = {"data": REAL_SHAPE}  # GET /api/v0/models answer (dict) or an int HTTP status
    openai = {"data": [{"id": e["id"]} for e in REAL_SHAPE]}  # GET /v1/models: every DOWNLOADED model
    chat_status = 200
    posts = []
    gets = []

    def log_message(self, *args):
        pass

    def _send(self, code, payload):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        _LmStudio.gets.append(self.path)
        if self.path == "/api/v0/models":
            native = _LmStudio.native
            return self._send(native, {"error": "x"}) if isinstance(native, int) else self._send(200, native)
        if self.path == "/v1/models":
            return self._send(200, _LmStudio.openai)
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        _LmStudio.posts.append(json.loads(self.rfile.read(length)))
        if _LmStudio.chat_status != 200:
            return self._send(_LmStudio.chat_status, {"error": "model unloaded"})
        content = json.dumps({kind: [] for kind in names_llm.KINDS})
        self._send(200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {}})


@pytest.fixture
def lmstudio(real_name_client):
    server = HTTPServer(("127.0.0.1", 0), _LmStudio)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _LmStudio.native, _LmStudio.chat_status = {"data": REAL_SHAPE}, 200
    _LmStudio.posts, _LmStudio.gets = [], []
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


def _closed_url():
    port = socket.socket()
    port.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{port.getsockname()[1]}/v1"
    port.close()
    return url


def test_real_query_uses_native_endpoint_and_skips_downloaded_and_pack_models(lmstudio):
    client = LocalNameClient(lmstudio, timeout_s=5)
    assert client.auto and client.health() is None
    client.complete([{"role": "user", "content": "x"}])
    assert _LmStudio.posts[-1]["model"] == BIG_VLM["id"]
    assert "/api/v0/models" in _LmStudio.gets and "/v1/models" not in _LmStudio.gets


@pytest.mark.parametrize("native,reason", [
    ({"data": [TINY_PACK]}, "no_model_loaded"),
    ({"data": [DOWNLOADED, EMBED]}, "no_model_loaded"),
    ({"data": []}, "no_model_loaded"),
    (500, "http_error"),
    (404, "http_error"),
    ({"models": []}, "bad_output"),
])
def test_unusable_server_states_fail_closed(lmstudio, native, reason):
    _LmStudio.native = native
    client = LocalNameClient(lmstudio, timeout_s=5)
    assert client.health() == reason
    with pytest.raises(LocalNameModelUnavailable) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert info.value.reason == reason
    assert _LmStudio.posts == []  # nothing was sent for completion


def test_closed_port_fails_closed(real_name_client):
    client = LocalNameClient(_closed_url(), timeout_s=2)
    assert client.health(0.5) == "unreachable"
    with pytest.raises(LocalNameModelUnavailable) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert info.value.reason == "unreachable"


def test_chosen_model_error_fails_closed_and_forces_a_new_query(lmstudio):
    client = LocalNameClient(lmstudio, timeout_s=5)
    client.complete([{"role": "user", "content": "x"}])
    queries = client.selector.queries
    _LmStudio.chat_status = 400
    with pytest.raises(LocalNameModelUnavailable) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert info.value.reason == "http_error"
    _LmStudio.chat_status = 200
    _LmStudio.native = {"data": [MID_LLM]}  # the user loaded another model meanwhile
    client.complete([{"role": "user", "content": "x"}])
    assert client.selector.queries == queries + 1 and _LmStudio.posts[-1]["model"] == MID_LLM["id"]


def test_pinned_model_must_be_loaded_on_lm_studio(lmstudio):
    assert LocalNameClient(lmstudio, BIG_VLM["id"]).health() is None
    # Listed by /v1/models (downloaded) but not loaded: unusable.
    assert LocalNameClient(lmstudio, DOWNLOADED["id"]).health() == "model_missing"
    _LmStudio.native = 404  # not LM Studio: the OpenAI listing decides
    assert LocalNameClient(lmstudio, DOWNLOADED["id"]).health() is None
    assert LocalNameClient(lmstudio, "org-z/absent").health() == "model_missing"


def _cloud_turn(plugin):
    plugin.llm_request({"messages": []}, **CLOUD)
    return plugin.pre_llm_call(user_message="x", session_id=CLOUD["session_id"], model=CLOUD["model"])


@pytest.mark.parametrize("native", [{"data": [TINY_PACK]}, {"data": []}])
def test_plugin_blocks_cloud_turn_and_withholds_when_no_model_loaded(lmstudio, native, monkeypatch, caplog):
    monkeypatch.delenv("HERMES_PII_NAME_SECOND_PASS", raising=False)
    _LmStudio.native = native
    plugin = PiiPlugin(name_llm_base_url=lmstudio, name_health_timeout_s=2, name_llm_timeout_s=5,
                       config_loader=lambda: None, guard_auxiliary_calls=False)
    result = _cloud_turn(plugin)
    assert result["action"] == "block"
    zh_line, en_line = result["message"].split("\n")
    assert CJK.search(zh_line) and not CJK.search(en_line)
    assert "原因（no_model_loaded）" in zh_line and "沒有載入可用的語言模型" in zh_line and "載入一個語言模型" in zh_line
    assert "Reason (no_model_loaded)" in en_line and "no usable chat model is loaded" in en_line
    assert lmstudio in zh_line and lmstudio in en_line
    assert TINY_PACK["id"] not in result["message"]
    secret = "Hi Wilhelmina Quartermaine-Oduya, call 0412 555 207"
    out = plugin.llm_request({"messages": [{"role": "user", "content": secret}]}, **CLOUD)
    assert out["request"]["messages"][0]["content"] == WITHHELD_MARKER
    assert _LmStudio.posts == [] and "Quartermaine" not in caplog.text
    # Local routes are never blocked.
    plugin.llm_request({"messages": []}, **LOCAL)
    assert plugin.pre_llm_call(user_message="x", session_id=LOCAL["session_id"], model=LOCAL["model"]) is None


def test_plugin_uses_the_loaded_model_for_the_second_pass(lmstudio, monkeypatch):
    monkeypatch.delenv("HERMES_PII_NAME_SECOND_PASS", raising=False)
    plugin = PiiPlugin(name_llm_base_url=lmstudio, name_health_timeout_s=2, name_llm_timeout_s=5,
                       config_loader=lambda: None, guard_auxiliary_calls=False)
    assert _cloud_turn(plugin) is None
    plugin.llm_request({"messages": [{"role": "user", "content": "Parcel for Ottoline at the depot."}]}, **CLOUD)
    assert _LmStudio.posts and {post["model"] for post in _LmStudio.posts} == {BIG_VLM["id"]}


def test_plugin_closed_port_blocks(real_name_client, monkeypatch):
    monkeypatch.delenv("HERMES_PII_NAME_SECOND_PASS", raising=False)
    plugin = PiiPlugin(name_llm_base_url=_closed_url(), name_health_timeout_s=1, name_llm_timeout_s=2,
                       config_loader=lambda: None, guard_auxiliary_calls=False)
    result = _cloud_turn(plugin)
    assert result["action"] == "block" and "原因（unreachable）" in result["message"]


# --------------------------------------------------------------------------- auxiliary calls

class _Client:
    def __init__(self, base_url):
        self.base_url = base_url


def _aux_plugin(monkeypatch, entries, base_url="http://localhost:1235/v1", **kwargs):
    if isinstance(entries, Exception):
        def query(self, timeout_s=None):
            raise entries
    else:
        def query(self, timeout_s=None):
            return [dict(entry) for entry in entries]
    monkeypatch.setattr(LoadedModelSelector, "query", query)
    plugin = PiiPlugin(redactor_factory=FakeRedactor, config_loader=lambda: None, guard_auxiliary_calls=False,
                       name_llm_base_url=base_url, **kwargs)
    return plugin, AuxGuard(plugin)


def _aux_request(model, image=False):
    content = [{"type": "text", "text": "Summarise for Ottoline"}]
    if image:
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}})
    return {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0.3}


@pytest.mark.parametrize("url", ["http://127.0.0.1:1235/v1", "http://localhost:1235/v1", "http://[::1]:1235/v1"])
def test_aux_request_to_lm_studio_uses_the_loaded_model(monkeypatch, url):
    _, guard = _aux_plugin(monkeypatch, REAL_SHAPE)
    request = _aux_request("org-old/configured-but-unloaded")
    out = guard.guard(_Client(url), request)
    assert out["model"] == BIG_VLM["id"]
    assert {k: v for k, v in out.items() if k != "model"} == {k: v for k, v in request.items() if k != "model"}
    assert out["messages"] is request["messages"]  # content untouched (local destination)
    assert request["model"] == "org-old/configured-but-unloaded"  # caller's object not mutated


def test_aux_request_keeps_its_model_when_it_is_loaded(monkeypatch):
    _, guard = _aux_plugin(monkeypatch, [BIG_VLM, MID_LLM])
    request = _aux_request(MID_LLM["id"])
    assert guard.guard(_Client("http://localhost:1235/v1"), request) is request
    vision = _aux_request(MID_LLM["id"], image=True)
    assert guard.guard(_Client("http://localhost:1235/v1"), vision)["model"] == BIG_VLM["id"]


@pytest.mark.parametrize("entries", [[TINY_PACK], [], LocalNameModelUnavailable("unreachable")])
def test_aux_request_left_unchanged_when_nothing_usable(monkeypatch, entries, caplog):
    _, guard = _aux_plugin(monkeypatch, entries)
    request = _aux_request("org-old/configured")
    with caplog.at_level(logging.WARNING):
        assert guard.guard(_Client("http://localhost:1235/v1"), request) is request
    assert "Ottoline" not in caplog.text


def test_aux_other_local_endpoints_and_disabled_setting_untouched(monkeypatch):
    calls = []
    _, guard = _aux_plugin(monkeypatch, REAL_SHAPE)
    monkeypatch.setattr(LoadedModelSelector, "query", lambda self, timeout_s=None: calls.append(1) or REAL_SHAPE)
    request = _aux_request("org-old/configured")
    assert guard.guard(_Client("http://127.0.0.1:11434/v1"), request) is request  # another local server
    _, disabled = _aux_plugin(monkeypatch, REAL_SHAPE, aux_auto_model=False)
    assert disabled.guard(_Client("http://localhost:1235/v1"), request) is request
    assert calls == []


def test_aux_cloud_requests_are_still_redacted_and_model_untouched(monkeypatch):
    _, guard = _aux_plugin(monkeypatch, REAL_SHAPE)
    request = {"model": "cloud-model", "messages": [{"role": "user", "content": "mail a@b.example"}]}
    out = guard.guard(_Client("https://api.example.com/v1"), request)
    assert out["model"] == "cloud-model" and "a@b.example" not in json.dumps(out)


def test_aux_real_http_selection(lmstudio, monkeypatch):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, config_loader=lambda: None, guard_auxiliary_calls=False,
                       name_llm_base_url=lmstudio)
    out = AuxGuard(plugin).guard(_Client(lmstudio), _aux_request("org-old/configured"))
    assert out["model"] == BIG_VLM["id"] and "/api/v0/models" in _LmStudio.gets
