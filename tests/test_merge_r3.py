"""Merged build (names + aux guard): the guard uses the full pipeline including the local-model name
second pass, the stream-recovery ``_open`` shortcut is guarded, ``guard_auxiliary_calls`` is wired, and
the detector import path survives a host ``sys.path`` rewrite. All data here is invented."""
import json
import os
import subprocess
import sys
import textwrap
import types

import pytest

from hermes_pii import aux_guard
from hermes_pii import plugin as plugin_module
from hermes_pii.names_llm import LocalNameModelUnavailable
from hermes_pii.plugin import WITHHELD_MARKER, PiiPlugin, register

from helpers import FakeRedactor
from test_aux_guard import Client, make_host
from test_names_second_pass import FakeNameClient, answer

CLOUD_URL = "https://api.example-cloud.test/v1"
LOCAL_URL = "http://127.0.0.1:11434/v1"
INVENTED_EMAIL = "quinn.harlow@example.test"
INVENTED_MOBILE = "0412 555 019"
INVENTED_NAME = "Tamsin Okonedo-Vale"
PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A miniature of agent/auxiliary_stream_recovery.py (_open with the MoA/Codex direct-create branch).
FAKE_RECOVERY_SRC = '''
def _open(aux, client, kwargs, req, task):
    if task == "moa_aggregator" and isinstance(client, aux.CodexAuxiliaryClient):
        return client.chat.completions.create(**kwargs)
    return aux._relay_sync_stream(client, kwargs, provider=req.request_provider, api_mode=req.resolved_api_mode)

def open_stream_with_pool_recovery(req, retry_kwargs, *, task):
    import fake_aux_host_r3 as aux
    return _open(aux, req.client, req.kwargs, req, task)
'''


class CodexClient(Client):
    pass


@pytest.fixture
def host():
    module = make_host("fake_aux_host_r3")
    module.CodexAuxiliaryClient = CodexClient
    yield module
    aux_guard.uninstall()


@pytest.fixture
def recovery():
    return make_host("fake_aux_recovery_r3", FAKE_RECOVERY_SRC)


class RecordingRedactor(FakeRedactor):
    instances = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        RecordingRedactor.instances.append(self)


def _req(client, text):
    return types.SimpleNamespace(client=client, request_provider="p", resolved_api_mode="chat_completions",
                                 kwargs={"model": "m", "stream": True,
                                         "messages": [{"role": "user", "content": text}]})


# ------------------------------------------------------------------ Stage 2.1: full pipeline in the guard
def test_aux_guard_runs_local_name_second_pass(host):
    names = FakeNameClient(answer(person=[INVENTED_NAME]))
    plugin = PiiPlugin(name_client=names, aux_host_loader=lambda: host)
    assert plugin.install_aux_guard() == "installed"
    cloud = Client(CLOUD_URL)
    text = f"thanks again to {INVENTED_NAME} for checking the meter readings"
    host.call_llm(clients=[cloud], messages=[{"role": "system", "content": text}, {"role": "user", "content": text}])
    blob = json.dumps(cloud.sent, ensure_ascii=False)
    assert names.prompts, "the guard must run the local-model second pass"
    assert "Okonedo" not in blob and "Tamsin" not in blob
    assert "meter readings" in blob


def test_aux_guard_withholds_when_local_name_model_unavailable(host):
    names = FakeNameClient(error=LocalNameModelUnavailable("unreachable"))
    plugin = PiiPlugin(name_client=names, aux_host_loader=lambda: host)
    assert plugin.install_aux_guard() == "installed"
    cloud = Client(CLOUD_URL)
    text = f"Note from {INVENTED_NAME}: please call back about the invoice"
    host.call_llm(clients=[cloud], messages=[{"role": "user", "content": text}])
    sent = cloud.sent[0]["messages"][0]["content"]
    assert sent == WITHHELD_MARKER
    assert names.prompts  # it was asked, and failed closed


def test_name_client_does_not_use_guarded_seams():
    # The second-pass client talks urllib directly; it never imports the host's auxiliary client.
    source = open(os.path.join(PLUGIN_ROOT, "hermes_pii", "names_llm.py"), encoding="utf-8").read()
    assert "auxiliary_client" not in source and "openai" not in source.lower().replace("openai-compatible", "")
    assert "urllib.request" in source


# ------------------------------------------------------------------ Stage 2.4: stream-recovery _open
def test_recovery_open_moa_codex_shortcut_is_guarded(host, recovery):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, aux_host_loader=lambda: host,
                       aux_recovery_loader=lambda: recovery)
    assert plugin.install_aux_guard() == "installed", plugin.aux_guard_status()
    codex = CodexClient(CLOUD_URL)
    recovery.open_stream_with_pool_recovery(_req(codex, f"mail {INVENTED_EMAIL} or {INVENTED_MOBILE}"), {},
                                            task="moa_aggregator")
    blob = json.dumps(codex.sent)
    assert codex.sent and INVENTED_EMAIL not in blob and INVENTED_MOBILE not in blob


def test_recovery_open_normal_path_redacts_once(host, recovery):
    RecordingRedactor.instances.clear()
    plugin = PiiPlugin(redactor_factory=RecordingRedactor, aux_host_loader=lambda: host,
                       aux_recovery_loader=lambda: recovery)
    assert plugin.install_aux_guard() == "installed", plugin.aux_guard_status()
    cloud = Client(CLOUD_URL)
    recovery.open_stream_with_pool_recovery(_req(cloud, f"mail {INVENTED_EMAIL}"), {}, task="compression")
    assert cloud.sent and INVENTED_EMAIL not in json.dumps(cloud.sent)
    calls = [text for redactor in RecordingRedactor.instances for text in redactor.calls]
    assert not any("<EMAIL_ADDRESS>" in text for text in calls), "already-redacted text must not be redacted again"


def test_recovery_open_local_is_identity(host, recovery):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, aux_host_loader=lambda: host,
                       aux_recovery_loader=lambda: recovery)
    assert plugin.install_aux_guard() == "installed"
    local = CodexClient(LOCAL_URL)
    req = _req(local, f"mail {INVENTED_EMAIL}")
    recovery.open_stream_with_pool_recovery(req, {}, task="moa_aggregator")
    assert local.sent[0]["messages"] == req.kwargs["messages"]


def test_recovery_open_missing_fails_closed(host):
    broken = make_host("fake_aux_recovery_r3_broken", FAKE_RECOVERY_SRC.replace("def _open(", "def _opened(")
                       .replace("return _open(", "return _opened("))
    plugin = PiiPlugin(redactor_factory=FakeRedactor, aux_host_loader=lambda: host,
                       aux_recovery_loader=lambda: broken,
                       config_loader=lambda: {"model": {"default": "cloud-model", "provider": "anthropic"}})
    assert plugin.install_aux_guard() == "failed:missing:_open"
    verdict = plugin.pre_llm_call(user_message="hi", session_id="s", model="cloud-model")
    assert verdict and verdict["action"] == "block"


def test_uninstall_restores_recovery_open(host, recovery):
    original = recovery._open
    plugin = PiiPlugin(redactor_factory=FakeRedactor, aux_host_loader=lambda: host,
                       aux_recovery_loader=lambda: recovery)
    assert plugin.install_aux_guard() == "installed"
    assert recovery._open is not original
    assert plugin.install_aux_guard() == "installed"  # idempotent: never wraps a wrapper
    assert getattr(recovery._open, "__hermes_pii_original__") is original
    plugin.uninstall_aux_guard()
    assert recovery._open is original


def test_replacing_recovery_open_reports_failed_replaced(host, recovery):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, aux_host_loader=lambda: host,
                       aux_recovery_loader=lambda: recovery)
    assert plugin.install_aux_guard() == "installed"
    recovery._open = getattr(recovery._open, "__hermes_pii_original__")
    assert plugin.aux_guard_status() == "failed:replaced"


# ------------------------------------------------------------------ Stage 2.2: setting wired
class Ctx:
    def __init__(self, settings):
        self.settings, self.hooks, self.middleware, self.unload = settings, {}, {}, []

    def get_config(self, key, default=None):
        return self.settings.get(key, default)

    def register_hook(self, name, fn):
        self.hooks[name] = fn

    def register_middleware(self, name, fn):
        self.middleware[name] = fn

    def on_unload(self, fn):
        self.unload.append(fn)


def test_guard_auxiliary_calls_setting_disables_guard(host, monkeypatch):
    monkeypatch.setattr(aux_guard, "_default_loader", lambda: host)
    original = host._relay_sync_completion
    ctx = Ctx({"guard_auxiliary_calls": False})
    register(ctx)
    plugin = ctx.hooks["pre_llm_call"].__self__
    assert plugin.aux_guard_status() == "disabled"
    assert host._relay_sync_completion is original


def test_guard_auxiliary_calls_in_manifest_schema():
    text = open(os.path.join(PLUGIN_ROOT, "plugin.yaml"), encoding="utf-8").read()
    block = text.split("guard_auxiliary_calls:", 1)[1].split("\n  ", 3)
    assert "type: bool" in block[1] and "default: true" in block[2]


# ------------------------------------------------------------------ Stage 2.3: detector import path
def test_detector_path_restored_before_lazy_import(tmp_path, monkeypatch):
    package = tmp_path / "hpii_invented_detector_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("VALUE = 7\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    roots = plugin_module.detector_import_roots(["hpii_invented_detector_pkg"])
    assert roots == (str(tmp_path),)
    assert "hpii_invented_detector_pkg" not in sys.modules  # find_spec does not import

    seen = {}

    def factory(*args, **kwargs):
        seen["on_path"] = str(tmp_path) in sys.path
        import importlib
        seen["value"] = importlib.import_module("hpii_invented_detector_pkg").VALUE
        return FakeRedactor()

    plugin = PiiPlugin(redactor_factory=factory, guard_auxiliary_calls=False)
    plugin._import_roots = roots
    sys.path.remove(str(tmp_path))  # the host rewrites sys.path after registration
    sys.modules.pop("hpii_invented_detector_pkg", None)
    plugin._get_ready_redactor()
    assert seen == {"on_path": True, "value": 7}
    sys.modules.pop("hpii_invented_detector_pkg", None)


def test_restore_is_noop_when_entries_present(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    before = list(sys.path)
    assert plugin_module.restore_import_roots((str(tmp_path),)) == 0
    assert sys.path == before


def test_register_records_detector_roots_without_importing(tmp_path):
    script = tmp_path / "register_check.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {PLUGIN_ROOT!r})
        from hermes_pii.plugin import register

        class Ctx:
            def get_config(self, key, default=None):
                return False if key == "guard_auxiliary_calls" else default
            def register_hook(self, name, fn):
                self.plugin = fn.__self__
            def register_middleware(self, name, fn):
                pass

        ctx = Ctx()
        register(ctx)
        heavy = [name for name in ("spacy", "presidio_analyzer", "tldextract", "en_core_web_sm") if name in sys.modules]
        print("roots", len(ctx.plugin._import_roots), "heavy", heavy)
    """))
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120, env=env,
                          cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().startswith("roots ") and "heavy []" in done.stdout
    assert int(done.stdout.split()[1]) >= 1
