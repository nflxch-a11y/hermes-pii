"""Auxiliary-call guard (A1/A2). No network: a fake host module built from source, fake clients.

Every name, address and number below is invented.
"""
import asyncio
import json
import logging
import sys
import types

import pytest

from hermes_pii import aux_guard
from hermes_pii.aux_guard import IMAGE_WITHHELD_TEXT, AuxGuardError
from hermes_pii.plugin import WITHHELD_MARKER, PiiPlugin, register

from helpers import BrokenRedactor, FakeRedactor

EMAIL = "mira.okafor@example.test"
MOBILE = "0491 570 156"
PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
CLOUD_URL = "https://api.example-cloud.test/v1"
LOCAL_URL = "http://127.0.0.1:11434/v1"

# A miniature of agent/auxiliary_client.py: public entry points reach the seams by global lookup.
FAKE_HOST_SRC = '''
SENT = []

def _relay_sync_completion(client, kwargs, *, provider=None, api_mode=None, create=None):
    send = create or (lambda request: client.chat.completions.create(**request))
    return send(kwargs)

async def _relay_async_completion(client, kwargs, *, provider=None, api_mode=None, create=None):
    if create is not None:
        return await create(kwargs)
    return client.chat.completions.create(**kwargs)

def _relay_sync_stream(client, kwargs, *, provider=None, api_mode=None):
    return client.chat.completions.create(**kwargs)

def _attempt(client, kwargs):
    return _relay_sync_completion(client, kwargs, provider="p")

def call_llm(task=None, *, clients=(), messages=None, stream=False):
    last = None
    for client in clients:  # provider fallback chain: one physical attempt per client
        try:
            if stream:
                return _relay_sync_stream(client, {"model": "m", "messages": messages, "stream": True})
            return _attempt(client, {"model": "m", "messages": messages})
        except ConnectionError as exc:
            last = exc
    raise last

async def async_call_llm(task=None, *, clients=(), messages=None):
    return await _relay_async_completion(clients[0], {"model": "m", "messages": messages})
'''


def make_host(name="fake_aux_host", src=FAKE_HOST_SRC):
    module = types.ModuleType(name)
    exec(compile(src, name, "exec"), module.__dict__)
    sys.modules[name] = module
    return module


class Completions:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kwargs):
        if self.owner.fail:
            raise ConnectionError("down")
        self.owner.sent.append(kwargs)
        return {"ok": True}


class Client:
    def __init__(self, base_url, fail=False):
        self.base_url = base_url
        self.fail = fail
        self.sent = []
        self.chat = types.SimpleNamespace(completions=Completions(self))


def messages():
    return [
        {"role": "system", "content": f"Summarise. Notes: the user is reachable at {EMAIL}."},
        {"role": "user", "content": [
            {"type": "text", "text": f"Call me on {MOBILE}"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG_B64}},
        ]},
        {"role": "assistant", "content": f"Noted {EMAIL}",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "lookup", "arguments": json.dumps({"email": EMAIL})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": f"found {MOBILE}"},
    ]


@pytest.fixture
def host():
    module = make_host()
    yield module
    aux_guard.uninstall()


def plugin_for(module, factory=FakeRedactor, **kwargs):
    return PiiPlugin(redactor_factory=factory, aux_host_loader=lambda: module, **kwargs)


def installed(module, factory=FakeRedactor, **kwargs):
    plugin = plugin_for(module, factory, **kwargs)
    assert plugin.install_aux_guard() == "installed", plugin.aux_guard_status()
    return plugin


def assert_clean(payload):
    blob = json.dumps(payload, ensure_ascii=False)
    assert EMAIL not in blob and MOBILE not in blob and PNG_B64 not in blob


# --------------------------------------------------------------------------- A1
def test_local_passthrough_is_identity(host):
    installed(host)
    local = Client(LOCAL_URL)
    msgs = messages()
    request = {"model": "m", "messages": msgs}
    seen = []
    host._relay_sync_completion(local, request, create=lambda r: seen.append(r) or {"ok": True})
    assert seen[0] is request and seen[0]["messages"] is msgs


def test_local_hosts_setting_counts_as_local(host):
    installed(host, local_hosts=["192.168.50.10"])
    lan = Client("http://192.168.50.10:8080/v1")
    host.call_llm(clients=[lan], messages=messages())
    assert PNG_B64 in json.dumps(lan.sent)


def test_cloud_sync_all_roles_redacted_and_image_withheld(host):
    installed(host)
    cloud = Client(CLOUD_URL)
    msgs = messages()
    host.call_llm(clients=[cloud], messages=msgs)
    sent = cloud.sent[0]
    assert_clean(sent)
    assert sent["messages"][0]["content"].endswith("reachable at <EMAIL_ADDRESS>")  # system role redacted too
    assert sent["messages"][1]["content"][1] == {"type": "text", "text": IMAGE_WITHHELD_TEXT}
    assert json.loads(sent["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {"email": "<EMAIL_ADDRESS>"}
    assert sent["messages"][3]["content"] == "found <AU_PHONE_NUMBER>"
    assert msgs == messages()  # caller's objects untouched


def test_cloud_async_redacted(host):
    installed(host)
    cloud = Client(CLOUD_URL)
    asyncio.run(host.async_call_llm(clients=[cloud], messages=messages()))
    assert len(cloud.sent) == 1
    assert_clean(cloud.sent[0])


def test_cloud_async_create_callback_redacted(host):
    installed(host)
    seen = []

    async def create(request):
        seen.append(request)
        return {"ok": True}
    asyncio.run(host._relay_async_completion(Client(CLOUD_URL), {"messages": messages()}, create=create))
    assert_clean(seen[0])


def test_cloud_stream_redacted(host):
    installed(host)
    cloud = Client(CLOUD_URL)
    host.call_llm(clients=[cloud], messages=messages(), stream=True)
    assert cloud.sent[0]["stream"] is True
    assert_clean(cloud.sent[0])


def test_by_name_importer_is_covered(host):
    installed(host)
    importer = types.ModuleType("fake_title_generator")
    exec("from fake_aux_host import call_llm\n"
         "def generate_title(text, clients):\n"
         "    return call_llm('title_generation', clients=clients, messages=[{'role': 'user', 'content': text}])\n",
         importer.__dict__)
    cloud = Client(CLOUD_URL)
    importer.generate_title(f"Invoice for {EMAIL}", [cloud])
    assert_clean(cloud.sent[0])


def test_fallback_local_to_cloud_decided_per_attempt(host):
    installed(host)
    local, cloud = Client(LOCAL_URL, fail=True), Client(CLOUD_URL)
    seen = []
    original_create = local.chat.completions.create

    def record(**kwargs):
        seen.append(kwargs)
        return original_create(**kwargs)
    local.chat.completions.create = record
    host.call_llm(clients=[local, cloud], messages=messages())
    assert EMAIL in json.dumps(seen[0])  # the local attempt got the original
    assert_clean(cloud.sent[0])  # the cloud fallback got the protected copy


def test_unknown_destination_is_cloud(host):
    installed(host)
    nowhere = Client(None)
    host.call_llm(clients=[nowhere], messages=messages())
    assert_clean(nowhere.sent[0])


def test_redactor_error_withholds_text(host):
    installed(host, factory=BrokenRedactor)
    cloud = Client(CLOUD_URL)
    host.call_llm(clients=[cloud], messages=messages())
    sent = cloud.sent[0]
    assert_clean(sent)
    assert sent["messages"][0]["content"] == WITHHELD_MARKER
    assert sent["messages"][3]["content"] == WITHHELD_MARKER


def test_profile_block_removed_and_memory_block_pattern_redacted(host, tmp_path):
    (tmp_path / "USER.md").write_text("Lives at 12 Wattle Grove, Ashfield NSW 2131", encoding="utf-8")
    installed(host, memory_dir=tmp_path)
    cloud = Client(CLOUD_URL)
    system = ("You are a helper.\n══════════════\nUSER PROFILE (who the user is)\n══════════════\n"
              "Lives at 12 Wattle Grove, Ashfield NSW 2131\n\nConversation started: today")
    host.call_llm(clients=[cloud], messages=[{"role": "system", "content": system},
                                             {"role": "user", "content": "Lives at 12 Wattle Grove, Ashfield NSW 2131"}])
    assert "Wattle Grove" not in json.dumps(cloud.sent[0])


def test_guard_error_when_withholding_impossible(host, monkeypatch):
    plugin = installed(host)

    def boom(*args, **kwargs):
        raise RuntimeError("boom " + EMAIL)
    monkeypatch.setattr(plugin, "_protect_request", boom)
    monkeypatch.setattr(plugin, "_deep_withhold", boom)
    cloud = Client(CLOUD_URL)
    with pytest.raises(AuxGuardError):
        host.call_llm(clients=[cloud], messages=messages())
    assert cloud.sent == []


def test_guard_error_on_unrecognised_request(host):
    installed(host)
    with pytest.raises(AuxGuardError):
        host._relay_sync_stream(Client(CLOUD_URL), "not a dict")


def test_no_request_text_in_logs(host, caplog):
    installed(host, factory=BrokenRedactor)
    caplog.set_level(logging.DEBUG)
    host.call_llm(clients=[Client(CLOUD_URL)], messages=messages())
    assert caplog.records  # something was logged ...
    assert EMAIL not in caplog.text and MOBILE not in caplog.text  # ... but no request text
    assert "synthetic failure" not in caplog.text and "Traceback" not in caplog.text


# --------------------------------------------------------------------------- A2
def test_install_is_idempotent_and_never_double_wraps(host):
    originals = {name: getattr(host, name) for name in aux_guard.SEAMS}
    plugin = installed(host)
    first = {name: getattr(host, name) for name in aux_guard.SEAMS}
    assert plugin.install_aux_guard() == "installed"
    second = installed(host)  # a plugin reload registers a new instance
    for name in aux_guard.SEAMS:
        current = getattr(host, name)
        assert current is first[name]
        assert getattr(current, "__hermes_pii_original__") is originals[name]
    guard = aux_guard.active_guard()
    assert guard._plugin is second
    before = guard.seen
    host.call_llm(clients=[Client(CLOUD_URL)], messages=messages())
    assert guard.seen == before + 1


def test_uninstall_restores_originals(host):
    originals = {name: getattr(host, name) for name in aux_guard.SEAMS}
    plugin = installed(host)
    plugin.uninstall_aux_guard()
    for name in aux_guard.SEAMS:
        assert getattr(host, name) is originals[name]
    cloud = Client(CLOUD_URL)
    host.call_llm(clients=[cloud], messages=messages())
    assert EMAIL in json.dumps(cloud.sent[0])  # really unguarded again
    assert plugin.aux_guard_status() == "not-installed"


def test_register_installs_and_hooks_unload(host, monkeypatch):
    monkeypatch.setattr(aux_guard, "_default_loader", lambda: host)
    original = host._relay_sync_completion

    class Ctx:
        def __init__(self):
            self.hooks, self.unload = {}, []

        def register_hook(self, name, fn):
            self.hooks[name] = fn

        def register_middleware(self, name, fn):
            pass

        def on_unload(self, fn):
            self.unload.append(fn)

        def get_config(self, key, default=None):
            return default

    ctx = Ctx()
    register(ctx)
    plugin = ctx.hooks["pre_llm_call"].__self__
    assert plugin.aux_guard_status() == "installed"
    assert host._relay_sync_completion is not original
    ctx.unload[0]()
    assert host._relay_sync_completion is original


CLOUD_CONFIG = {"model": {"default": "cloud-model", "provider": "anthropic"}}
LOCAL_CONFIG = {"model": {"default": "local-model", "base_url": LOCAL_URL}}


def failing_loader():
    raise ImportError("agent.auxiliary_client moved")


def test_install_failure_blocks_cloud_turn_only(caplog):
    caplog.set_level(logging.DEBUG)
    cloud_plugin = PiiPlugin(redactor_factory=FakeRedactor, aux_host_loader=failing_loader,
                             config_loader=lambda: CLOUD_CONFIG)
    assert cloud_plugin.install_aux_guard() == "failed:ImportError"
    assert cloud_plugin.aux_guard_status() == "failed:ImportError"
    result = cloud_plugin.pre_llm_call(user_message=f"hi {EMAIL}", session_id="s1", model="cloud-model")
    assert result["action"] == "block"
    message = result["message"]
    assert "沒有送出任何內容" in message and "本機模型" in message
    assert "hermes plugins disable hermes-pii" in message and "nothing was sent" in message
    assert "moved" not in message and "moved" not in caplog.text
    local_plugin = PiiPlugin(redactor_factory=FakeRedactor, aux_host_loader=failing_loader,
                             config_loader=lambda: LOCAL_CONFIG)
    local_plugin.install_aux_guard()
    assert local_plugin.pre_llm_call(user_message="hi", session_id="s2", model="local-model") is None


@pytest.mark.parametrize("src_edit,code", [
    (("def _relay_sync_stream(client, kwargs,", "def _relay_sync_stream_v2(client, kwargs,"),
     "failed:missing:_relay_sync_stream"),
    (("def _relay_sync_completion(client, kwargs,", "def _relay_sync_completion(request, client,"),
     "failed:signature:_relay_sync_completion"),
    (("return _relay_sync_completion(client, kwargs, provider=\"p\")", "return client.chat.completions.create(**kwargs)"),
     "failed:callsite:call_llm"),
])
def test_host_mismatch_status_and_block(src_edit, code):
    module = make_host("fake_aux_changed", FAKE_HOST_SRC.replace(*src_edit))
    plugin = PiiPlugin(redactor_factory=FakeRedactor, aux_host_loader=lambda: module,
                       config_loader=lambda: CLOUD_CONFIG)
    assert plugin.install_aux_guard() == code
    assert plugin.pre_llm_call(session_id="s", model="cloud-model")["action"] == "block"
    aux_guard.uninstall()


def test_installed_guard_does_not_block_cloud(host):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, aux_host_loader=lambda: host,
                       config_loader=lambda: CLOUD_CONFIG)
    assert plugin.install_aux_guard() == "installed"
    assert plugin.pre_llm_call(session_id="s", model="cloud-model") is None


def test_guard_replaced_later_is_detected_and_reinstalled(host):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, aux_host_loader=lambda: host,
                       config_loader=lambda: CLOUD_CONFIG)
    plugin.install_aux_guard()
    host._relay_sync_completion = aux_guard._original_of(host._relay_sync_completion)  # e.g. module reload
    assert plugin.aux_guard_status() == "failed:replaced"
    assert plugin.pre_llm_call(session_id="s", model="cloud-model") is None  # retried and reinstalled
    assert plugin.aux_guard_status() == "installed"


def test_setting_off_disables_guard_and_never_blocks():
    plugin = PiiPlugin(redactor_factory=FakeRedactor, aux_host_loader=failing_loader,
                       config_loader=lambda: CLOUD_CONFIG, guard_auxiliary_calls=False)
    assert plugin.install_aux_guard() == "disabled"
    assert plugin.pre_llm_call(session_id="s", model="cloud-model") is None


def test_self_check_sees_synthetic_request(host):
    installed(host)
    assert aux_guard.active_guard().seen == 3  # one synthetic loopback request per seam
