"""A3: refined memory rule. General background is allowed; blocked categories are unchanged.

Every value below is invented or a published test number.
"""
import pytest

from hermes_pii import memory_guard
from hermes_pii.plugin import PiiPlugin

RULE_ZH_EXACT = ("規則：個人檔案可以有一般背景（職業、居住城市、家庭狀況、興趣）以及偏好和習慣；"
                 "記憶和個人檔案一律不准寫入卡號、帳號、證件號碼、密碼，也不准寫入使用者任何文件的內容。")

BACKGROUND_ALLOWED = [
    "Works as a primary school teacher",
    "Lives in Brisbane",
    "Married with two young children",
    "Interested in birdwatching and sourdough baking",
    "User is a civil engineer living in Hobart; enjoys trail running",
    "職業是護理師",
    "住在台中",
    "已婚，有一個女兒",
    "興趣是登山和拍照",
    "在墨爾本當軟體工程師，喜歡下圍棋",
]

STILL_BLOCKED = [
    ("Card for groceries: 4111 1111 1111 1111", "credit card number"),
    ("TFN: 123 456 782", "tax file number (TFN)"),
    ("Passport number: PA1234567", "passport number"),
    ("身分證字號 A123456789", "identity document number"),
    ("Wi-Fi password: tulip-Garden-42", "password"),
    ("line one\nline two\nline three\nline four", "document content (more than 3 lines)"),
    ("午餐 120元，咖啡 80元，停車 60元", "document content (3 or more currency amounts)"),
]


@pytest.fixture(scope="module")
def real_plugin():
    return PiiPlugin()


def call(plugin, content):
    return plugin.pre_tool_call(tool_name="memory", args={"target": "user", "operations": [
        {"action": "add", "content": content}]}, task_id="t", session_id="s", tool_call_id="c1")


def test_rule_text_exact():
    assert memory_guard.RULE_ZH == RULE_ZH_EXACT
    en = memory_guard.RULE_EN
    for phrase in ("general background", "occupation", "city of residence", "family status", "interests",
                   "preferences and habits", "card numbers", "account numbers", "identity-document numbers",
                   "passwords", "contents of any of the user's documents"):
        assert phrase in en
    assert en.count(".") == 1 and en.endswith(".")  # one sentence


@pytest.mark.parametrize("text", BACKGROUND_ALLOWED)
def test_general_background_allowed(real_plugin, text):
    assert call(real_plugin, text) is None


@pytest.mark.parametrize("text,category", STILL_BLOCKED)
def test_blocked_categories_unchanged(real_plugin, text, category):
    result = call(real_plugin, text)
    assert isinstance(result, dict) and result["action"] == "block"
    assert f"'{category}'" in result["message"]
    assert RULE_ZH_EXACT in result["message"]
    assert memory_guard.RULE_EN in result["message"]
