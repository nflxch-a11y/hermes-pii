"""S1 (USER PROFILE block removal) and S2 (known-string backstop). Invented data only."""
import json
import logging
import os

import pytest

from hermes_pii.plugin import WITHHELD_MARKER, PiiPlugin

from helpers import CLOUD, LOCAL, FakeRedactor
from profile_fixtures import (
    EN_PROFILE, PROFILE_MARKER, REMOVED_LINE, ZH_PROFILE, leaked_fragment, stripped_prompt, system_prompt,
    write_profile,
)


def make(memory_dir, **kwargs):
    return PiiPlugin(redactor_factory=FakeRedactor, memory_dir=memory_dir, **kwargs)


@pytest.fixture
def empty_dir(tmp_path):
    path = tmp_path / "memories_empty"
    path.mkdir()
    return path


# --------------------------------------------------------------------------- S1 request shapes
def test_anthropic_system_string_block_removed(empty_dir):
    plugin = make(empty_dir)
    request = {"system": system_prompt(EN_PROFILE), "messages": [{"role": "user", "content": "hi"}]}
    sent = plugin.llm_request(request=request, **CLOUD)["request"]
    assert sent["system"] == stripped_prompt()
    assert leaked_fragment(EN_PROFILE, sent) is None


def test_anthropic_system_blocks_keep_cache_control(empty_dir):
    plugin = make(empty_dir)
    first = {"type": "text", "text": "Stable identity.", "cache_control": {"type": "ephemeral"}}
    second = {"type": "text", "text": system_prompt(ZH_PROFILE), "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    request = {"system": [first, second], "messages": [{"role": "user", "content": "hi"}]}
    sent = plugin.llm_request(request=request, **CLOUD)["request"]
    assert sent["system"][0] == first
    assert sent["system"][1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert sent["system"][1]["text"] == stripped_prompt()
    assert request["system"][1]["text"] == system_prompt(ZH_PROFILE)  # original history untouched


@pytest.mark.parametrize("role", ["system", "developer"])
def test_chat_system_and_developer_string_and_parts(empty_dir, role):
    plugin = make(empty_dir)
    request = {"messages": [
        {"role": role, "content": system_prompt(EN_PROFILE)},
        {"role": role, "content": [{"type": "text", "text": system_prompt(ZH_PROFILE)}]},
        {"role": "user", "content": "hello"},
    ]}
    sent = plugin.llm_request(request=request, **CLOUD)["request"]
    assert sent["messages"][0]["content"] == stripped_prompt()
    assert sent["messages"][1]["content"][0] == {"type": "text", "text": stripped_prompt()}
    assert leaked_fragment(EN_PROFILE + ZH_PROFILE, sent) is None


def test_responses_instructions_and_input_items(empty_dir):
    plugin = make(empty_dir)
    request = {
        "instructions": system_prompt(EN_PROFILE),
        "input": [
            {"role": "system", "content": system_prompt(ZH_PROFILE)},
            {"type": "message", "role": "developer",
             "content": [{"type": "input_text", "text": system_prompt(EN_PROFILE)}]},
            {"role": "user", "content": [{"type": "input_text", "text": "hello"}]},
        ],
    }
    sent = plugin.llm_request(request=request, **CLOUD)["request"]
    assert sent["instructions"] == stripped_prompt()
    assert sent["input"][0]["content"] == stripped_prompt()
    assert sent["input"][1]["content"][0]["text"] == stripped_prompt()
    assert sent["input"][1]["type"] == "message"


def test_output_is_deterministic_and_reason_mentions_profile(empty_dir):
    plugin = make(empty_dir)
    request = {"system": system_prompt(EN_PROFILE), "messages": [{"role": "user", "content": "hi"}]}
    first = plugin.llm_request(request=request, **CLOUD)
    second = make(empty_dir).llm_request(request=request, **CLOUD)
    assert first["request"]["system"] == second["request"]["system"]
    assert "profile" in first["reason"]


def test_memory_block_and_rest_untouched_by_s1(empty_dir):
    plugin = make(empty_dir)
    prompt = system_prompt(EN_PROFILE, memory_entries=["Uses tabs not spaces"])
    sent = plugin.llm_request(request={"system": prompt, "messages": []}, **CLOUD)["request"]
    assert "MEMORY (your personal notes)" in sent["system"]
    assert "Uses tabs not spaces" in sent["system"]
    assert sent["system"].endswith(REMOVED_LINE + "\n\nActive Hermes profile: default.\n\nConversation started: Saturday, January 3, 2026")


def test_usage_count_mismatch_and_missing_separators_still_removed(empty_dir):
    plugin = make(empty_dir)
    # Content longer than the usage count says, and no separator lines: the fallback boundary applies.
    broken = (system_prompt(EN_PROFILE)
              .replace("Prefers short answers", "Prefers short answers\n§\nSells lemon tarts at the Sunday market")
              .replace("═" * 46 + "\n", ""))
    sent = plugin.llm_request(request={"system": broken, "messages": []}, **CLOUD)["request"]
    assert REMOVED_LINE in sent["system"]
    assert "lemon tarts" not in sent["system"]
    assert leaked_fragment(EN_PROFILE, sent) is None
    assert sent["system"].endswith("Conversation started: Saturday, January 3, 2026")


def test_setting_off_keeps_system_prompt(empty_dir):
    plugin = make(empty_dir, strip_user_profile=False)
    request = {"system": system_prompt(EN_PROFILE), "messages": []}
    sent = plugin.llm_request(request=request, **CLOUD)["request"]
    assert sent["system"] == request["system"]


def test_local_route_byte_for_byte(tmp_path):
    write_profile(tmp_path / "m", EN_PROFILE)
    plugin = make(tmp_path / "m")
    request = {"messages": [{"role": "system", "content": system_prompt(EN_PROFILE)},
                            {"role": "user", "content": EN_PROFILE[0]}]}
    snapshot = json.dumps(request, ensure_ascii=False)
    result = plugin.llm_request(request=request, **LOCAL)
    assert result["request"] is request
    assert json.dumps(result["request"], ensure_ascii=False) == snapshot


# --------------------------------------------------------------------------- S2 backstop
def test_chinese_profile_fragments_in_user_and_tool_text(tmp_path):
    memdir = tmp_path / "m"
    write_profile(memdir, ZH_PROFILE)
    plugin = make(memdir)
    request = {"messages": [
        {"role": "system", "content": system_prompt(ZH_PROFILE)},
        {"role": "user", "content": "你記得嗎？我在新竹科學園區擔任晶片設計工程師喔"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "notes.txt"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "筆記：喜歡喝無糖烏龍茶，每天兩杯"},
    ]}
    sent = plugin.llm_request(request=request, **CLOUD)["request"]
    assert sent["messages"][1]["content"] == "你記得嗎？我" + PROFILE_MARKER + "喔"
    assert sent["messages"][3]["content"] == "筆記：" + PROFILE_MARKER + "，每天兩杯"
    assert leaked_fragment(ZH_PROFILE, sent) is None


def test_english_profile_format_change_without_header(tmp_path):
    memdir = tmp_path / "m"
    write_profile(memdir, EN_PROFILE)
    plugin = make(memdir)
    # Simulated host format change: entries injected without any recognisable block header.
    prompt = "You are Hermes.\n\nAbout the user:\n- " + "\n- ".join(EN_PROFILE) + "\n\nBe helpful."
    request = {"system": [{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}],
               "messages": [{"role": "user", "content": "Say hi to Wren and Tilly from me"}]}
    sent = plugin.llm_request(request=request, **CLOUD)
    assert leaked_fragment(EN_PROFILE, sent["request"]) is None
    assert sent["request"]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert sent["request"]["system"][0]["text"].startswith("You are Hermes.")
    assert sent["request"]["messages"][0]["content"] == "Say hi to " + PROFILE_MARKER + " from me"
    assert "profile text withheld" in sent["reason"]


def test_matching_is_case_sensitive(tmp_path):
    memdir = tmp_path / "m"
    write_profile(memdir, EN_PROFILE)
    plugin = make(memdir)
    text = "WORKS AS A PASTRY CHEF AT A SMALL BAKERY"
    sent = plugin.llm_request(request={"messages": [{"role": "user", "content": text}]}, **CLOUD)["request"]
    assert sent["messages"][0]["content"] == text


def test_tool_call_arguments_are_scrubbed_and_stay_valid_json(tmp_path):
    memdir = tmp_path / "m"
    write_profile(memdir, EN_PROFILE)
    plugin = make(memdir)
    args = json.dumps({"target": "user", "operations": [{"action": "add", "content": EN_PROFILE[1]}]})
    request = {"input": [
        {"type": "function_call", "call_id": "k1", "name": "memory", "arguments": args},
        {"role": "user", "content": [{"type": "input_text", "text": "ok"}]},
    ]}
    sent = plugin.llm_request(request=request, **CLOUD)["request"]
    parsed = json.loads(sent["input"][0]["arguments"])
    assert parsed["operations"][0]["content"] == PROFILE_MARKER
    assert sent["input"][0]["name"] == "memory" and sent["input"][0]["call_id"] == "k1"


def test_profile_reread_when_file_changes(tmp_path):
    memdir = tmp_path / "m"
    path = write_profile(memdir, EN_PROFILE[:1])
    plugin = make(memdir)
    request = {"messages": [{"role": "user", "content": "Has two daughters named Wren and Tilly"}]}
    assert plugin.llm_request(request=request, **CLOUD)["request"]["messages"][0]["content"] == request["messages"][0]["content"]
    write_profile(memdir, EN_PROFILE)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    assert plugin.llm_request(request=request, **CLOUD)["request"]["messages"][0]["content"] == PROFILE_MARKER


def test_missing_profile_file_means_nothing_to_scrub(tmp_path):
    plugin = make(tmp_path / "does_not_exist")
    request = {"system": "Plain prompt.", "messages": [{"role": "user", "content": "Works as a pastry chef"}]}
    sent = plugin.llm_request(request=request, **CLOUD)["request"]
    assert sent["system"] == "Plain prompt."
    assert sent["messages"][0]["content"] == "Works as a pastry chef"


@pytest.mark.parametrize("breakage", ["bad_utf8", "directory"])
def test_unreadable_profile_withholds_system_prompt(tmp_path, caplog, breakage):
    memdir = tmp_path / "m"
    memdir.mkdir()
    if breakage == "bad_utf8":
        (memdir / "USER.md").write_bytes("住在高雄市".encode("utf-8") + b"\xff\xfe\xfa")
    else:
        (memdir / "USER.md").mkdir()
    plugin = make(memdir)
    request = {"system": system_prompt(ZH_PROFILE), "instructions": "Be brief.",
               "messages": [{"role": "system", "content": "Developer notes"}, {"role": "user", "content": "hi"}]}
    with caplog.at_level(logging.DEBUG):
        result = plugin.llm_request(request=request, **CLOUD)
    sent = result["request"]
    assert sent["system"] == WITHHELD_MARKER
    assert sent["instructions"] == WITHHELD_MARKER
    assert sent["messages"][0]["content"] == WITHHELD_MARKER
    assert sent["messages"][1]["content"] == "hi"
    assert "system prompt withheld" in result["reason"]
    assert leaked_fragment(ZH_PROFILE, [r.getMessage() for r in caplog.records]) is None


def test_scrub_exception_withholds_system_and_text(tmp_path, caplog, monkeypatch):
    memdir = tmp_path / "m"
    write_profile(memdir, EN_PROFILE)
    from hermes_pii import profile

    def boom(self, text):
        raise RuntimeError("scrub failed on " + text)

    monkeypatch.setattr(profile.ProfileMatcher, "scrub", boom)
    plugin = make(memdir)
    request = {"system": system_prompt(EN_PROFILE),
               "messages": [{"role": "user", "content": EN_PROFILE[0]}]}
    with caplog.at_level(logging.DEBUG):
        result = plugin.llm_request(request=request, **CLOUD)
    sent = result["request"]
    assert sent["system"] == WITHHELD_MARKER
    assert sent["messages"][0]["content"] == WITHHELD_MARKER
    assert "withheld" in result["reason"]
    assert leaked_fragment(EN_PROFILE, sent) is None
    assert leaked_fragment(EN_PROFILE, [r.getMessage() for r in caplog.records]) is None


def test_execution_backstop_also_scrubs(tmp_path):
    memdir = tmp_path / "m"
    write_profile(memdir, ZH_PROFILE)
    plugin = make(memdir)
    request = {"system": system_prompt(ZH_PROFILE), "messages": [{"role": "user", "content": "喜歡喝無糖烏龍茶嗎"}]}
    seen = []
    plugin.llm_execution(request, lambda payload=None: seen.append(payload), middleware_trace=[], **CLOUD)
    assert seen and seen[0] is not None
    assert seen[0]["system"] == stripped_prompt()
    assert seen[0]["messages"][0]["content"] == PROFILE_MARKER + "嗎"


def test_callbacks_never_raise_on_garbage(tmp_path):
    memdir = tmp_path / "m"
    write_profile(memdir, EN_PROFILE)
    plugin = make(memdir)
    for request in ({"system": 5}, {"system": [None, 3, {"text": None}]}, {"messages": [{"role": "system"}]},
                    {"instructions": ["x"], "input": [None, {"role": "developer", "content": 7}]}):
        result = plugin.llm_request(request=request, **CLOUD)
        assert isinstance(result, dict) and "request" in result
