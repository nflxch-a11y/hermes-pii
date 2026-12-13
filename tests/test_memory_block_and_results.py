"""S3 (MEMORY block, pattern-only redaction) and S4 (memory tool results). Invented data only."""
import json
import socket
from unittest.mock import patch

import pytest

from hermes_pii.plugin import WITHHELD_MARKER, PiiPlugin

from helpers import CLOUD, LOCAL, BrokenRedactor, FakeRedactor
from profile_fixtures import (
    EN_PROFILE, MEMORY_ENTRIES, MEMORY_TITLE, PROFILE_MARKER, ZH_PROFILE, leaked_fragment, render_block,
    system_prompt, write_profile,
)

MEMORY_OK = "[hermes-pii: memory tool result withheld on cloud routes — the write status is: ok]"
MEMORY_ERROR = "[hermes-pii: memory tool result withheld on cloud routes — the write status is: error]"
MEMORY_UNKNOWN = "[hermes-pii: memory tool result withheld on cloud routes — the write status is: unknown]"
FAKE_EMAIL = "quill.test@example.org"
FAKE_MOBILE = "0412 345 678"


class RecordingFactory:
    """Builds FakeRedactor (or another class) and records the keyword arguments of each build."""

    def __init__(self, normal=FakeRedactor, patterns=FakeRedactor):
        self.builds = []
        self.normal, self.patterns = normal, patterns

    def __call__(self, *args, **kwargs):
        cls = self.patterns if kwargs.get("patterns_only") else self.normal
        instance = cls(*args, **kwargs)
        self.builds.append((kwargs, instance))
        return instance

    def instances(self, patterns_only):
        return [inst for kwargs, inst in self.builds if bool(kwargs.get("patterns_only")) == patterns_only]


@pytest.fixture
def memdir(tmp_path):
    path = tmp_path / "memories"
    path.mkdir()
    return path


# --------------------------------------------------------------------------- S3
def test_presidio_patterns_only_mode_keeps_names_and_masks_contacts():
    from hermes_pii.redactor import PresidioRedactor
    text = "\n§\n".join(MEMORY_ENTRIES) + "\nCustomer Grace Hopper prefers the skill_view tool."
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")):
        redactor = PresidioRedactor("en", "en_core_web_sm", 0.4, patterns_only=True)
        result = redactor.redact(text)
    assert FAKE_EMAIL not in result and FAKE_MOBILE not in result
    assert "<EMAIL_ADDRESS>" in result
    assert "Grace Hopper" in result
    assert "skill_view" in result and "memory tool" in result
    assert "<PERSON>" not in result


def test_presidio_default_constructor_unchanged():
    from hermes_pii.redactor import PresidioRedactor
    redactor = PresidioRedactor("en", "en_core_web_sm", 0.4)
    assert redactor.patterns_only is False
    assert redactor.ner_entities == ("PERSON",)


def test_memory_block_redacted_with_pattern_mode_rest_untouched(memdir):
    factory = RecordingFactory()
    plugin = PiiPlugin(redactor_factory=factory, memory_dir=memdir)
    prompt = "Owner contact for escalation: desk@example.com\n\n" + system_prompt([], memory_entries=MEMORY_ENTRIES)
    result = plugin.llm_request(request={"system": prompt, "messages": [{"role": "user", "content": "hi"}]}, **CLOUD)
    sent = result["request"]["system"]
    assert "desk@example.com" in sent                      # outside the MEMORY block: untouched
    assert FAKE_EMAIL not in sent and FAKE_MOBILE not in sent
    assert "Supplier contact for the demo: <EMAIL_ADDRESS>, mobile <AU_PHONE_NUMBER>" in sent
    assert render_block(MEMORY_TITLE, MEMORY_ENTRIES, limit=2200).split("\n")[1] in sent  # header + usage kept
    assert "skill_view" in sent and "Grace_Hopper_helper" in sent
    pattern = factory.instances(patterns_only=True)
    assert pattern and any(FAKE_EMAIL in call for call in pattern[0].calls)
    assert factory.builds[[k.get("patterns_only") for k, _ in factory.builds].index(True)][0]["ner_entities"] == ()
    assert "memory block" in result["reason"]


def test_memory_block_withheld_when_pattern_detector_fails(memdir):
    factory = RecordingFactory(patterns=BrokenRedactor)
    plugin = PiiPlugin(redactor_factory=factory, memory_dir=memdir)
    prompt = system_prompt([], memory_entries=MEMORY_ENTRIES)
    result = plugin.llm_request(request={"system": prompt, "messages": []}, **CLOUD)
    sent = result["request"]["system"]
    assert FAKE_EMAIL not in sent
    assert sent.endswith("\n" + WITHHELD_MARKER + "\n\nActive Hermes profile: default.\n\nConversation started: Saturday, January 3, 2026")
    assert sent.startswith("You are Hermes Agent.")
    assert "withheld" in result["reason"]


def test_memory_block_local_route_unchanged(memdir):
    plugin = PiiPlugin(redactor_factory=RecordingFactory(), memory_dir=memdir)
    request = {"system": system_prompt(EN_PROFILE, memory_entries=MEMORY_ENTRIES), "messages": []}
    assert plugin.llm_request(request=request, **LOCAL)["request"] is request


# --------------------------------------------------------------------------- S4
def _chat(memory_result, other_result):
    return {"messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "remember my tea"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_mem", "type": "function",
             "function": {"name": "memory", "arguments": json.dumps({"target": "user", "operations": [
                 {"action": "add", "content": "Likes oolong"}]})}},
            {"id": "call_web", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_mem", "content": memory_result},
        {"role": "tool", "tool_call_id": "call_web", "content": other_result},
    ]}


def test_chat_memory_result_withheld_status_ok(memdir):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, memory_dir=memdir)
    mem = json.dumps({"success": True, "patched_entries": {"1": "Lives near Lake Wendouree"}})
    result = plugin.llm_request(request=_chat(mem, f"Result: {FAKE_EMAIL}"), **CLOUD)
    sent = result["request"]["messages"]
    assert sent[3]["content"] == MEMORY_OK
    assert sent[3]["tool_call_id"] == "call_mem"
    assert sent[4]["content"] == "Result: <EMAIL_ADDRESS>"
    assert sent[2]["tool_calls"][0]["function"]["name"] == "memory"
    assert "memory tool result" in result["reason"]


def test_chat_memory_result_list_content_status_error(memdir):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, memory_dir=memdir)
    mem = [{"type": "text", "text": json.dumps({"success": False, "error": "over budget",
                                                  "current_entries": ["Lives near Lake Wendouree"]})}]
    sent = plugin.llm_request(request=_chat(mem, "ok"), **CLOUD)["request"]["messages"]
    assert sent[3]["content"] == MEMORY_ERROR


def test_anthropic_memory_tool_result(memdir):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, memory_dir=memdir)
    request = {"system": "sys", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "save it"}]},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_mem", "name": "memory", "input": {"target": "memory", "operations": []}},
            {"type": "tool_use", "id": "toolu_other", "name": "read_file", "input": {"path": "a.txt"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_mem", "cache_control": {"type": "ephemeral"},
             "content": [{"type": "text", "text": json.dumps({"success": False})}]},
            {"type": "tool_result", "tool_use_id": "toolu_other", "content": f"mail {FAKE_EMAIL}"}]},
    ]}
    sent = plugin.llm_request(request=request, **CLOUD)["request"]["messages"][2]["content"]
    assert sent[0]["content"] == MEMORY_ERROR
    assert sent[0]["cache_control"] == {"type": "ephemeral"} and sent[0]["tool_use_id"] == "toolu_mem"
    assert sent[1]["content"] == "mail <EMAIL_ADDRESS>"


def test_responses_memory_function_call_output_unknown_status(memdir):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, memory_dir=memdir)
    request = {"instructions": "sys", "input": [
        {"type": "function_call", "call_id": "fc_mem", "name": "memory", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "fc_mem", "output": "Saved: Lives near Lake Wendouree"},
        {"type": "function_call", "call_id": "fc_x", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "fc_x", "output": f"see {FAKE_EMAIL}"},
    ]}
    sent = plugin.llm_request(request=request, **CLOUD)["request"]["input"]
    assert sent[1] == {"type": "function_call_output", "call_id": "fc_mem", "output": MEMORY_UNKNOWN}
    assert sent[3]["output"] == "see <EMAIL_ADDRESS>"


def test_unresolvable_mapping_is_ordinary_tool_output_and_backstop_applies(memdir):
    write_profile(memdir, ZH_PROFILE)
    plugin = PiiPlugin(redactor_factory=FakeRedactor, memory_dir=memdir)
    orphan = json.dumps({"success": True, "patched_entries": {"1": ZH_PROFILE[1]}}, ensure_ascii=False)
    request = {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "unknown_call", "content": orphan + f" {FAKE_EMAIL}"},
    ]}
    sent = plugin.llm_request(request=request, **CLOUD)["request"]
    content = sent["messages"][1]["content"]
    assert content.startswith('{"success": true')
    assert PROFILE_MARKER in content and "<EMAIL_ADDRESS>" in content
    assert leaked_fragment(ZH_PROFILE, sent) is None


def test_memory_results_untouched_on_local_route(memdir):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, memory_dir=memdir)
    request = _chat(json.dumps({"success": True}), "x")
    assert plugin.llm_request(request=request, **LOCAL)["request"] is request
