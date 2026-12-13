"""S5: memory-write guard via pre_tool_call. Every value below is invented or a published test number."""
import json
import logging

import pytest

from hermes_pii.plugin import PiiPlugin, register

from helpers import FakeRedactor, failing_factory

BLOCK = [
    ("Card for groceries: 4111 1111 1111 1111", "credit card number"),
    ("Savings IBAN GB82 WEST 1234 5698 7654 32", "IBAN"),
    ("Pay rent to BSB 062-000 Account 12345678", ("BSB", "bank account number")),
    ("TFN: 123 456 782", "tax file number (TFN)"),
    ("Medicare card 2123 45670 1", "Medicare number"),
    ("Business ABN 51 824 753 556", "ABN"),
    ("Company ACN 000 000 019", "ACN"),
    ("Driver licence no. 08123456", "driver licence number"),
    ("Passport number: PA1234567", "passport number"),
    ("身分證字號 A123456789", "identity document number"),
    ("Wi-Fi password: tulip-Garden-42", "password"),
    ("my pwd is hunter2", "password"),
    ("家裡門鎖密碼是 482913", "password"),
    ("Bank card PIN 4821", "PIN"),
    ("OpenRouter api key = sk-or-v1-abcdef1234567890abcdef", "API key or token"),
    ("GitHub token: ghp_ABCDEFGHIJKLMNOPQRSTUVWX1234", "API key or token"),
    ("client secret: Zq8-fake-value", "API key or token"),
    ("line one\nline two\nline three\nline four", "document content (more than 3 lines)"),
    ("x" * 401, "document content (more than 400 characters)"),
    ("Paid $12.50 for lunch, $8.00 coffee and $40 parking", "document content (3 or more currency amounts)"),
    ("午餐 120元，咖啡 80元，停車 60元", "document content (3 or more currency amounts)"),
]
PERMIT = [
    "Prefers short answers in Traditional Chinese",
    "喜歡喝無糖烏龍茶，早上不喝咖啡",
    "Uses a password manager and rotates passwords monthly",
    "Likes the $5 coffee from the corner cafe",
    "Usually writes from quill.test@example.org",
    "line one\nline two\nline three",
    "Keeps a passport renewal reminder for March",
    "Pins important tabs in the browser",
]
SECRETS_IN_TABLE = ["4111 1111 1111 1111", "tulip-Garden-42", "hunter2", "482913", "PA1234567", "123 456 782",
                    "sk-or-v1-abcdef1234567890abcdef", "A123456789"]


@pytest.fixture(scope="module")
def real_plugin():
    return PiiPlugin()  # real Presidio, pattern-only mode for the guard


def call(plugin, content, action="add", target="memory"):
    return plugin.pre_tool_call(tool_name="memory", args={"target": target, "operations": [
        {"action": action, "content": content}]}, task_id="t", session_id="s", tool_call_id="c1")


@pytest.mark.parametrize("text,expected", BLOCK)
def test_blocks_table(real_plugin, text, expected):
    result = call(real_plugin, text)
    assert isinstance(result, dict) and result["action"] == "block"
    message = result["message"]
    options = expected if isinstance(expected, tuple) else (expected,)
    assert any(f"'{option}'" in message for option in options), message
    for secret in SECRETS_IN_TABLE:
        assert secret not in message
    assert "general background (occupation, city of residence, family status, interests)" in message
    assert "規則：個人檔案可以有一般背景（職業、居住城市、家庭狀況、興趣）以及偏好和習慣；" in message


@pytest.mark.parametrize("text", PERMIT)
def test_permits_table(real_plugin, text):
    assert call(real_plugin, text) is None


@pytest.mark.parametrize("action", ["patch", "replace"])
def test_patch_and_replace_are_checked(real_plugin, action):
    args = {"target": "user", "operations": [
        {"action": action, "old_text": "Prefers tea", "content": "TFN: 123 456 782"}]}
    assert real_plugin.pre_tool_call(tool_name="memory", args=args)["action"] == "block"


def test_patch_new_text_alias_is_checked(real_plugin):
    args = {"target": "user", "operations": [{"action": "patch", "old_text": "x", "new_text": "pwd: hunter2"}]}
    assert real_plugin.pre_tool_call(tool_name="memory", args=args)["action"] == "block"


def test_remove_is_never_blocked(real_plugin):
    args = {"target": "user", "operations": [{"action": "remove", "old_text": "Card 4111 1111 1111 1111"}]}
    assert real_plugin.pre_tool_call(tool_name="memory", args=args) is None


def test_legacy_single_action_and_mixed_batch(real_plugin):
    assert real_plugin.pre_tool_call(tool_name="memory", args={
        "action": "add", "target": "user", "content": "Medicare card 2123 45670 1"})["action"] == "block"
    mixed = {"target": "memory", "operations": [
        {"action": "add", "content": "Prefers dark mode"},
        {"action": "remove", "old_text": "old"},
        {"action": "add", "content": "Wi-Fi password: tulip-Garden-42"}]}
    assert real_plugin.pre_tool_call(tool_name="memory", args=mixed)["action"] == "block"


def test_operations_as_json_string(real_plugin):
    ops = json.dumps([{"action": "add", "content": "Bank card PIN 4821"}])
    assert real_plugin.pre_tool_call(tool_name="memory", args={"target": "user", "operations": ops})["action"] == "block"


def test_other_tools_never_affected(real_plugin):
    for tool in ("write_file", "terminal", "memory_search", "hindsight_retain"):
        assert real_plugin.pre_tool_call(tool_name=tool, args={"content": "TFN: 123 456 782"}) is None


def test_setting_off_disables_guard():
    plugin = PiiPlugin(redactor_factory=failing_factory, guard_memory_writes=False)
    assert plugin.pre_tool_call(tool_name="memory", args={"operations": [
        {"action": "add", "content": "Wi-Fi password: tulip-Garden-42"}]}) is None


def test_detector_failure_blocks_with_class_name_only(caplog):
    plugin = PiiPlugin(redactor_factory=failing_factory)
    with caplog.at_level(logging.DEBUG):
        result = plugin.pre_tool_call(tool_name="memory", args={"operations": [
            {"action": "add", "content": "Prefers green tea after lunch"}]})
    assert result["action"] == "block"
    assert "(OSError)" in result["message"]
    assert "absent_model_for_offline_test" not in result["message"]
    assert "green tea" not in result["message"]
    assert all("green tea" not in record.getMessage() for record in caplog.records)


def test_regex_categories_block_even_when_detector_is_down():
    plugin = PiiPlugin(redactor_factory=failing_factory)
    result = plugin.pre_tool_call(tool_name="memory", args={"operations": [
        {"action": "add", "content": "Wi-Fi password: tulip-Garden-42"}]})
    assert result["action"] == "block" and "'password'" in result["message"]


def test_malformed_arguments_never_raise():
    plugin = PiiPlugin(redactor_factory=FakeRedactor)
    assert plugin.pre_tool_call(tool_name="memory", args=None) is None
    assert plugin.pre_tool_call(tool_name="memory", args={"operations": "not json ["})["action"] == "block"
    assert plugin.pre_tool_call(tool_name="memory", args={"operations": [None, 5, "x"]}) is None
    assert plugin.pre_tool_call() is None
    assert plugin.pre_tool_call(tool_name="memory", args={"operations": [{"action": "add", "content": {"k": 1}}]}) is None


def test_register_declares_pre_tool_call_and_reads_setting():
    class Ctx:
        def __init__(self):
            self.hooks, self.middleware = {}, {}

        def get_config(self, key, default=None):
            return {"guard_memory_writes": "false", "strip_user_profile": False}.get(key, default)

        def register_hook(self, name, cb):
            self.hooks[name] = cb

        def register_middleware(self, name, cb):
            self.middleware[name] = cb

    ctx = Ctx()
    register(ctx)
    assert "pre_tool_call" in ctx.hooks and "pre_llm_call" in ctx.hooks
    plugin = ctx.hooks["pre_tool_call"].__self__
    assert plugin._guard_memory_writes is False
    assert plugin._strip_user_profile is False
