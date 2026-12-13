"""Block message when the local name model cannot be used (fix 1). All data is invented; no test contacts
the local model server: fake clients raise reason codes, and the one real-client test uses a closed
loopback port."""
import re

import pytest

from hermes_pii.names_llm import DEFAULT_MODEL, LocalNameModelUnavailable
from hermes_pii.plugin import PiiPlugin, WITHHELD_MARKER

from helpers import CLOUD, LOCAL, FakeRedactor
from test_names_second_pass import FakeNameClient

USER_TEXT = "Hi, this is Wilhelmina Strachan-Ode, my mobile is 0412 555 207"
CLOSED_URL = "http://127.0.0.1:9/v1"
CJK = re.compile(r"[\u4e00-\u9fff]")

REASON_TEXT = {
    "unreachable": ("無法連線到本機模型服務", "not reachable at"),
    "timeout": ("回應逾時", "timed out"),
    "http_error": ("回傳錯誤", "HTTP error"),
    "model_missing": ("上沒有可用的", "is not available on the local model server"),
    "bad_output": ("回應無法解析", "could not be parsed"),
    "not_local": ("不是本機位址", "is not local"),
    "no_model_loaded": ("沒有載入可用的語言模型", "no usable chat model is loaded"),
}


def _raising_factory(reason):
    class SecondPassDown(FakeRedactor):
        def redact(self, text):
            raise LocalNameModelUnavailable(reason)
    return SecondPassDown


def _cloud_turn(plugin):
    plugin.llm_request({"messages": []}, **CLOUD)  # learn the cloud route
    return plugin.pre_llm_call(user_message=USER_TEXT, session_id=CLOUD["session_id"], model=CLOUD["model"])


def _assert_dedicated(message, reason, url, model=DEFAULT_MODEL):
    zh_line, en_line = message.split("\n")
    assert CJK.search(zh_line) and not CJK.search(en_line)
    assert "沒有任何內容被送出" in zh_line and "nothing was sent" in en_line
    assert REASON_TEXT[reason][0] in zh_line and REASON_TEXT[reason][1] in en_line
    assert f"原因（{reason}）" in zh_line and f"Reason ({reason})" in en_line
    assert url in zh_line and url in en_line
    if model:
        assert f"載入模型 {model}" in zh_line and f"load {model}" in en_line
    else:  # auto mode: no model is named; any chat model may be loaded
        assert "載入一個語言模型" in zh_line and "load a chat model" in en_line
    assert "改用本機模型" in zh_line and "switch to the local model" in en_line
    assert zh_line.count("hermes plugins disable hermes-pii") == 1 and "hermes plugins disable hermes-pii" in en_line
    assert "spaCy" not in message and "en_core_web_sm" not in message
    assert "Wilhelmina" not in message and "Strachan" not in message and "555 207" not in message


@pytest.mark.parametrize("reason", sorted(REASON_TEXT))
def test_self_test_failure_uses_dedicated_message(reason, caplog):
    plugin = PiiPlugin(redactor_factory=_raising_factory(reason), name_client=FakeNameClient(),
                       config_loader=lambda: None, guard_auxiliary_calls=False)
    result = _cloud_turn(plugin)
    assert result["action"] == "block"
    _assert_dedicated(result["message"], reason, "http://localhost:1235/v1")
    assert "Wilhelmina" not in caplog.text


@pytest.mark.parametrize("reason", sorted(set(REASON_TEXT) - {"not_local"}))
def test_health_check_failure_uses_dedicated_message(reason):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, name_client=FakeNameClient(health_reason=reason),
                       config_loader=lambda: None, guard_auxiliary_calls=False)
    _assert_dedicated(_cloud_turn(plugin)["message"], reason, "http://localhost:1235/v1")


def test_wrapped_name_model_error_still_dedicated():
    class Wrapping(FakeRedactor):
        def redact(self, text):
            try:
                raise LocalNameModelUnavailable("timeout")
            except LocalNameModelUnavailable as error:
                raise RuntimeError("wrapped") from error

    plugin = PiiPlugin(redactor_factory=Wrapping, name_client=FakeNameClient(), config_loader=lambda: None,
                       guard_auxiliary_calls=False)
    _assert_dedicated(_cloud_turn(plugin)["message"], "timeout", "http://localhost:1235/v1")


def test_missing_language_model_package_keeps_generic_message():
    def factory(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'en_core_web_sm'")

    plugin = PiiPlugin(redactor_factory=factory, name_client=FakeNameClient(), config_loader=lambda: None,
                       guard_auxiliary_calls=False)
    message = _cloud_turn(plugin)["message"]
    assert "install the spaCy model 'en_core_web_sm'" in message and "ModuleNotFoundError" in message
    assert "local model server" not in message and "Wilhelmina" not in message


def test_local_route_not_blocked_when_name_model_down():
    plugin = PiiPlugin(redactor_factory=_raising_factory("unreachable"),
                       name_client=FakeNameClient(health_reason="unreachable"),
                       config_loader=lambda: None, guard_auxiliary_calls=False)
    plugin.llm_request({"messages": []}, **LOCAL)
    assert plugin.pre_llm_call(user_message=USER_TEXT, session_id=LOCAL["session_id"], model=LOCAL["model"]) is None


def test_real_client_closed_port_end_to_end(real_name_client, monkeypatch, caplog):
    # The autouse fixture stubs LocalNameClient.health/complete as a healthy server that finds no names;
    # real_name_client puts the real methods back so the HTTP path to the closed port really runs.
    monkeypatch.delenv("HERMES_PII_NAME_SECOND_PASS", raising=False)
    plugin = PiiPlugin(name_llm_base_url=CLOSED_URL, name_health_timeout_s=1.0, name_llm_timeout_s=2,
                       config_loader=lambda: None, guard_auxiliary_calls=False)
    result = _cloud_turn(plugin)
    assert result["action"] == "block"
    _assert_dedicated(result["message"], "unreachable", CLOSED_URL)
    assert "Wilhelmina" not in caplog.text
    # The cloud request path is unchanged: the text is withheld, never sent.
    out = plugin.llm_request({"messages": [{"role": "user", "content": USER_TEXT}]}, **CLOUD)
    assert out["request"]["messages"][0]["content"] == WITHHELD_MARKER
    # Local route: not blocked, request unchanged.
    plugin.llm_request({"messages": []}, **LOCAL)
    assert plugin.pre_llm_call(user_message=USER_TEXT, session_id=LOCAL["session_id"], model=LOCAL["model"]) is None
    print("\nDEDICATED MESSAGE (unreachable):\n" + result["message"])
