"""R1-R3: fail-closed rewriting, cloud-only scope, tool outputs, cache. Synthetic data only."""
from copy import deepcopy
import logging
import socket
import unittest
from unittest.mock import patch

from hermes_pii.plugin import WITHHELD_MARKER, PiiPlugin

from helpers import (
    CLOUD, LOCAL, BrokenRedactor, FakeRedactor, IdentityRedactor, failing_factory, forbidden_factory,
)

USER_TEXT = "Please email jane.citizen@example.com about it."
TOOL_TEXT = "Found contact: sam.sample@example.org in the CRM export."
SECRET_VALUES = ("jane.citizen@example.com", "sam.sample@example.org")


def make(factory=FakeRedactor, **kwargs):
    instances = []

    def build(*args, **kw):
        instance = factory(*args, **kw)
        instances.append(instance)
        return instance

    # First pass only unless a test opts in: the name second pass needs a local model server.
    kwargs.setdefault("name_second_pass", False)
    plugin = PiiPlugin(redactor_factory=build, **kwargs)
    return plugin, instances


def chat_request():
    return {
        "model": "x", "stream": True,
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "messages": [
            {"role": "system", "content": "System prompt mentions admin@example.com."},
            {"role": "user", "content": USER_TEXT},
            {"role": "assistant", "content": "Calling tool for x@example.com", "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "lookup", "arguments": '{"q": "jane.citizen@example.com"}'}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": TOOL_TEXT},
            {"role": "tool", "tool_call_id": "call_2", "content": [
                {"type": "text", "text": TOOL_TEXT},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ]},
        ],
    }


def anthropic_request():
    return {
        "model": "claude-test", "max_tokens": 100,
        "system": [{"type": "text", "text": "System for admin@example.com"}],
        "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": USER_TEXT, "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Looking up x@example.com"},
                {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "jane.citizen@example.com"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": TOOL_TEXT},
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": [
                    {"type": "text", "text": TOOL_TEXT},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                ]},
                {"type": "text", "text": USER_TEXT},
            ]},
        ],
    }


def responses_request():
    return {
        "model": "gpt-test", "instructions": "Instructions mention admin@example.com.",
        "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": USER_TEXT}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok x@example.com"}]},
            {"type": "function_call", "call_id": "call_a", "name": "lookup", "arguments": '{"q":"jane.citizen@example.com"}'},
            {"type": "function_call_output", "call_id": "call_a", "output": TOOL_TEXT},
            {"type": "function_call_output", "call_id": "call_b", "output": [
                {"type": "input_text", "text": TOOL_TEXT},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            ]},
            {"type": "custom_tool_call_output", "call_id": "call_c", "output": TOOL_TEXT},
        ],
    }


def bedrock_request():
    return {
        "modelId": "anthropic.claude-test", "__bedrock_converse__": True,
        "system": [{"text": "System for admin@example.com"}],
        "messages": [
            {"role": "user", "content": [{"text": USER_TEXT}]},
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "lookup",
                                                           "input": {"q": "jane.citizen@example.com"}}}]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": TOOL_TEXT}]}}]},
        ],
    }


class LocalPassthroughTests(unittest.TestCase):
    def test_local_request_is_returned_unchanged_without_loading_detector(self):
        plugin, _ = make(forbidden_factory)
        for build in (chat_request, anthropic_request, responses_request, bedrock_request):
            with self.subTest(shape=build.__name__):
                request = build()
                original = deepcopy(request)
                result = plugin.llm_request(request=request, **LOCAL)
                self.assertIs(result["request"], request)
                self.assertEqual(result["request"], original)
                self.assertIn("passthrough-local", result["reason"])

    def test_local_is_never_blocked_or_withheld_even_when_detector_is_broken(self):
        plugin, _ = make(failing_factory)
        request = chat_request()
        self.assertEqual(plugin.llm_request(request=request, **LOCAL)["request"], chat_request())
        self.assertIsNone(plugin.pre_llm_call(user_message=USER_TEXT, session_id=LOCAL["session_id"],
                                              model=LOCAL["model"]))

    def test_configured_local_hosts_pass_through(self):
        plugin, _ = make(forbidden_factory, local_hosts=["inference.lan", "10.0.0.0/8"])
        for url in ("http://inference.lan:8080/v1", "http://10.9.8.7:1234/v1"):
            with self.subTest(url=url):
                request = chat_request()
                result = plugin.llm_request(request=request, **{**LOCAL, "base_url": url})
                self.assertEqual(result["request"], chat_request())

    def test_missing_or_garbage_base_url_is_treated_as_cloud(self):
        plugin, _ = make()
        for url in (None, "", "::::"):
            with self.subTest(url=url):
                result = plugin.llm_request(request=chat_request(), **{**LOCAL, "base_url": url})
                self.assertNotIn("jane.citizen@example.com", result["request"]["messages"][1]["content"])
        result = plugin.llm_request(request=chat_request())  # no context at all
        self.assertNotIn("jane.citizen@example.com", result["request"]["messages"][1]["content"])


class CloudRedactionTests(unittest.TestCase):
    def assert_clean_user_and_tool_text(self, sent):
        text = repr(sent)
        self.assertNotIn(USER_TEXT, text)
        self.assertNotIn(TOOL_TEXT, text)
        self.assertNotIn("sam.sample@example.org", text)

    def test_chat_completions_user_and_tool_messages(self):
        plugin, _ = make()
        request = chat_request()
        sent = plugin.llm_request(request=request, **CLOUD)["request"]
        self.assert_clean_user_and_tool_text(sent)
        self.assertEqual(sent["messages"][1]["content"], "Please email <EMAIL_ADDRESS> about it.")
        self.assertEqual(sent["messages"][3]["content"], "Found contact: <EMAIL_ADDRESS> in the CRM export.")
        self.assertEqual(sent["messages"][4]["content"][0]["text"], "Found contact: <EMAIL_ADDRESS> in the CRM export.")
        # preserved: system, assistant, tool calls, non-text parts, schemas, ids
        self.assertEqual(sent["messages"][0], request["messages"][0])
        self.assertEqual(sent["messages"][2], request["messages"][2])
        self.assertIs(sent["messages"][4]["content"][1], request["messages"][4]["content"][1])
        self.assertEqual(sent["messages"][3]["tool_call_id"], "call_1")
        self.assertEqual(sent["tools"], request["tools"])
        self.assertEqual(request, chat_request(), "input request must not be mutated")
        self.assertIn("redacted", plugin.llm_request(request=chat_request(), **CLOUD)["reason"])

    def test_anthropic_messages_tool_result_blocks(self):
        plugin, _ = make()
        request = anthropic_request()
        sent = plugin.llm_request(request=request, **CLOUD)["request"]
        self.assert_clean_user_and_tool_text(sent)
        blocks = sent["messages"][2]["content"]
        self.assertEqual(blocks[0]["content"], "Found contact: <EMAIL_ADDRESS> in the CRM export.")
        self.assertEqual(blocks[0]["tool_use_id"], "toolu_1")
        self.assertEqual(blocks[1]["content"][0]["text"], "Found contact: <EMAIL_ADDRESS> in the CRM export.")
        self.assertEqual(blocks[1]["content"][1], request["messages"][2]["content"][1]["content"][1])
        self.assertEqual(blocks[2]["text"], "Please email <EMAIL_ADDRESS> about it.")
        self.assertEqual(sent["messages"][0]["content"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(sent["system"], request["system"])
        self.assertEqual(sent["messages"][1], request["messages"][1])
        self.assertEqual(sent["tools"], request["tools"])

    def test_responses_function_call_outputs(self):
        plugin, _ = make()
        request = responses_request()
        sent = plugin.llm_request(request=request, **{**CLOUD, "api_mode": "codex_responses"})["request"]
        self.assert_clean_user_and_tool_text(sent)
        items = sent["input"]
        self.assertEqual(items[0]["content"][0]["text"], "Please email <EMAIL_ADDRESS> about it.")
        self.assertEqual(items[1], request["input"][1])
        self.assertEqual(items[2], request["input"][2])
        self.assertEqual(items[3], {"type": "function_call_output", "call_id": "call_a",
                                    "output": "Found contact: <EMAIL_ADDRESS> in the CRM export."})
        self.assertEqual(items[4]["output"][0]["text"], "Found contact: <EMAIL_ADDRESS> in the CRM export.")
        self.assertEqual(items[4]["output"][1], request["input"][4]["output"][1])
        self.assertEqual(items[5]["output"], "Found contact: <EMAIL_ADDRESS> in the CRM export.")
        self.assertEqual(sent["instructions"], request["instructions"])
        self.assertEqual(sent["tools"], request["tools"])

    def test_responses_string_input(self):
        plugin, _ = make()
        sent = plugin.llm_request(request={"input": USER_TEXT, "instructions": "x@example.com"}, **CLOUD)["request"]
        self.assertEqual(sent["input"], "Please email <EMAIL_ADDRESS> about it.")
        self.assertEqual(sent["instructions"], "x@example.com")

    def test_bedrock_converse_text_and_tool_results(self):
        plugin, _ = make()
        request = bedrock_request()
        sent = plugin.llm_request(request=request, **{**CLOUD, "api_mode": "bedrock_converse", "base_url": ""})["request"]
        self.assert_clean_user_and_tool_text(sent)
        self.assertEqual(sent["messages"][0]["content"][0]["text"], "Please email <EMAIL_ADDRESS> about it.")
        self.assertEqual(sent["messages"][2]["content"][0]["toolResult"]["content"][0]["text"],
                         "Found contact: <EMAIL_ADDRESS> in the CRM export.")
        self.assertEqual(sent["messages"][1], request["messages"][1])
        self.assertEqual(sent["system"], request["system"])

    def test_tool_output_redaction_can_be_disabled(self):
        plugin, _ = make(redact_tool_outputs=False)
        sent = plugin.llm_request(request=chat_request(), **CLOUD)["request"]
        self.assertEqual(sent["messages"][1]["content"], "Please email <EMAIL_ADDRESS> about it.")
        self.assertEqual(sent["messages"][3]["content"], TOOL_TEXT)


class FailClosedTests(unittest.TestCase):
    def assert_withheld(self, sent, request_builder=chat_request):
        text = repr(sent)
        for value in SECRET_VALUES:
            if value == "jane.citizen@example.com":
                # Only assistant tool-call arguments may still mention it (preserved by design).
                text = text.replace('{"q": "jane.citizen@example.com"}', "")
                text = text.replace("'q': 'jane.citizen@example.com'", "")
                text = text.replace('{"q":"jane.citizen@example.com"}', "")
            self.assertNotIn(value, text)
        self.assertIn(WITHHELD_MARKER, text)

    def test_missing_model_withholds_text_and_never_raises(self):
        plugin = PiiPlugin(model_name="absent_model_for_offline_test", name_second_pass=False)
        with patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")):
            with self.assertLogs("hermes_pii", level="WARNING") as logs:
                result = plugin.llm_request(request=chat_request(), **CLOUD)
        sent = result["request"]
        self.assert_withheld(sent)
        self.assertEqual(sent["messages"][1]["content"], WITHHELD_MARKER)
        self.assertEqual(sent["messages"][3]["content"], WITHHELD_MARKER)
        self.assertEqual(sent["messages"][4]["content"][0]["text"], WITHHELD_MARKER)
        self.assertEqual(sent["messages"][0], chat_request()["messages"][0])
        self.assertIn("withheld", result["reason"])
        for record in logs.records:
            self.assertIsNone(record.exc_info)
            self.assertNotIn("absent_model_for_offline_test", record.getMessage())
            self.assertNotIn("example", record.getMessage())

    def test_analyzer_exception_withholds_each_shape(self):
        for build, mode in ((chat_request, "chat_completions"), (anthropic_request, "anthropic_messages"),
                            (responses_request, "codex_responses"), (bedrock_request, "bedrock_converse")):
            with self.subTest(shape=build.__name__):
                plugin, _ = make(BrokenRedactor)
                with self.assertLogs("hermes_pii", level="WARNING") as logs:
                    result = plugin.llm_request(request=build(), **{**CLOUD, "api_mode": mode})
                self.assert_withheld(result["request"])
                self.assertNotIn("synthetic failure", repr(logs.output))
                self.assertNotIn("example", repr(logs.output))

    def test_self_test_failure_withholds(self):
        plugin, _ = make(IdentityRedactor)
        with self.assertLogs("hermes_pii", level="WARNING"):
            result = plugin.llm_request(request=chat_request(), **CLOUD)
        self.assert_withheld(result["request"])

    def test_exception_outside_per_field_handling_withholds_everything(self):
        for build in (chat_request, anthropic_request, responses_request, bedrock_request):
            with self.subTest(shape=build.__name__):
                plugin, _ = make()
                with patch.object(plugin, "_rewrite_request", side_effect=RuntimeError("boom")):
                    with self.assertLogs("hermes_pii", level="WARNING") as logs:
                        result = plugin.llm_request(request=build(), **CLOUD)
                self.assert_withheld(result["request"])
                self.assertIn("withheld", result["reason"])
                self.assertNotIn("boom", repr(logs.output))
                request = build()
                if "system" in request:
                    self.assertEqual(result["request"]["system"], request["system"])

    def test_last_resort_when_withholding_itself_fails(self):
        plugin, _ = make()
        with patch.object(plugin, "_rewrite_request", side_effect=RuntimeError("boom")):
            with patch.object(plugin, "_withhold_all", side_effect=RuntimeError("boom2")):
                with self.assertLogs("hermes_pii", level="WARNING"):
                    result = plugin.llm_request(request=chat_request(), **CLOUD)
        self.assertNotIn("jane.citizen@example.com", repr(result["request"]))
        self.assertNotIn("sam.sample@example.org", repr(result["request"]))
        self.assertIn(WITHHELD_MARKER, repr(result["request"]))
        with patch.object(plugin, "_rewrite_request", side_effect=RuntimeError("boom")):
            with patch.object(plugin, "_withhold_all", side_effect=RuntimeError("boom2")):
                with self.assertLogs("hermes_pii", level="WARNING"):
                    result = plugin.llm_request(request={"input": USER_TEXT}, **CLOUD)
        self.assertEqual(result["request"]["input"], WITHHELD_MARKER)

    def test_llm_request_never_raises_on_odd_shapes(self):
        plugin, _ = make(BrokenRedactor)
        odd = [
            {}, {"messages": "a string"}, {"messages": [None, 3, "x", {"role": "user"}]},
            {"messages": [{"role": "user", "content": 5}, {"role": "user", "content": [None, {"type": "text"}]}]},
            {"messages": [{"role": "tool", "content": None}], "input": 7},
            {"input": [{"type": "function_call_output"}, {"type": "function_call_output", "output": {"a": 1}}]},
            {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": [3, None]}]}]},
            {"messages": [{"role": "user", "content": [{"toolResult": "x"}, {"toolResult": {"content": "y"}}]}]},
        ]
        for request in odd:
            with self.subTest(request=request):
                with self.assertNoLogs("hermes_pii", level="ERROR"):
                    result = plugin.llm_request(request=deepcopy(request), **CLOUD)
                self.assertIsInstance(result["request"], dict)
        self.assertIsNone(plugin.llm_request(request="not a dict", **CLOUD))


class PreLlmCallTests(unittest.TestCase):
    def test_blocks_on_cloud_route_learned_from_previous_request(self):
        plugin, _ = make(failing_factory)
        with self.assertLogs("hermes_pii", level="WARNING"):
            plugin.llm_request(request=chat_request(), **CLOUD)
            verdict = plugin.pre_llm_call(user_message=USER_TEXT, session_id=CLOUD["session_id"], model=CLOUD["model"])
        self.assertEqual(verdict["action"], "block")
        message = verdict["message"]
        self.assertIn("OSError", message)
        self.assertIn("hermes plugins disable hermes-pii", message)
        self.assertIn("local model", message)
        self.assertNotIn("jane.citizen", message)
        self.assertNotIn("E050", message)

    def test_blocks_on_self_test_failure(self):
        plugin, _ = make(IdentityRedactor)
        plugin.llm_request(request={"messages": []}, **CLOUD)
        with self.assertLogs("hermes_pii", level="WARNING"):
            verdict = plugin.pre_llm_call(user_message="hi", session_id=CLOUD["session_id"], model=CLOUD["model"])
        self.assertEqual(verdict["action"], "block")
        self.assertIn("SelfTestFailed", verdict["message"])

    def test_cloud_route_from_configuration(self):
        config = {"model": {"default": "claude-test", "provider": "anthropic"}}
        plugin, _ = make(failing_factory, config_loader=lambda: config)
        with self.assertLogs("hermes_pii", level="WARNING"):
            verdict = plugin.pre_llm_call(user_message="hi", session_id="new", model="claude-test")
        self.assertEqual(verdict["action"], "block")

    def test_local_route_from_configuration_is_not_blocked(self):
        config = {"model": {"default": "local-test", "provider": "bionic", "base_url": "http://localhost:1235/v1"}}
        plugin, _ = make(forbidden_factory, config_loader=lambda: config)
        self.assertIsNone(plugin.pre_llm_call(user_message="hi", session_id="new", model="local-test"))

    def test_local_route_learned_from_previous_request_is_not_blocked(self):
        plugin, _ = make(forbidden_factory)
        plugin.llm_request(request=chat_request(), **LOCAL)
        self.assertIsNone(plugin.pre_llm_call(user_message="hi", session_id=LOCAL["session_id"], model=LOCAL["model"]))

    def test_model_switch_invalidates_learned_route(self):
        plugin, _ = make(failing_factory, config_loader=lambda: {})
        plugin.llm_request(request=chat_request(), **LOCAL)
        with self.assertLogs("hermes_pii", level="WARNING"):
            # Unknown route for a different model: documented choice is not to block.
            self.assertIsNone(plugin.pre_llm_call(user_message="hi", session_id=LOCAL["session_id"], model="other"))

    def test_unknown_route_with_broken_detector_does_not_block(self):
        plugin, _ = make(failing_factory, config_loader=lambda: None)
        with self.assertLogs("hermes_pii", level="WARNING"):
            self.assertIsNone(plugin.pre_llm_call(user_message="hi", session_id="unknown", model="m"))

    def test_config_loader_errors_mean_unknown_route(self):
        def broken():
            raise ValueError("no config")
        plugin, _ = make(FakeRedactor, config_loader=broken)
        self.assertIsNone(plugin.pre_llm_call(user_message="hi", session_id="x", model="m"))

    def test_healthy_detector_on_cloud_route_is_not_blocked(self):
        plugin, instances = make()
        plugin.llm_request(request={"messages": []}, **CLOUD)
        self.assertIsNone(plugin.pre_llm_call(user_message=USER_TEXT, session_id=CLOUD["session_id"], model=CLOUD["model"]))
        self.assertNotIn(USER_TEXT, instances[0].calls, "pre_llm_call must not analyze user text")


class ExecutionBackstopTests(unittest.TestCase):
    def run_execution(self, plugin, request, trace, **context):
        captured = []

        def next_call(payload=None):
            captured.append(payload)
            return "response"

        result = plugin.llm_execution(request=request, next_call=next_call, middleware_trace=trace, **context)
        self.assertEqual(result, "response")
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_redacts_when_request_pass_did_not_run(self):
        plugin, _ = make()
        payload = self.run_execution(plugin, chat_request(), [], **CLOUD)
        self.assertEqual(payload["messages"][1]["content"], "Please email <EMAIL_ADDRESS> about it.")

    def test_does_not_reprocess_after_request_pass(self):
        plugin, instances = make()
        update = plugin.llm_request(request=chat_request(), **CLOUD)
        calls = len(instances[0].calls)
        trace = [{"source": update["source"], "reason": update["reason"]}]
        self.assertIsNone(self.run_execution(plugin, update["request"], trace, **CLOUD))
        self.assertEqual(len(instances[0].calls), calls)

    def test_local_and_unknown_trace_are_left_alone(self):
        plugin, _ = make(forbidden_factory)
        self.assertIsNone(self.run_execution(plugin, chat_request(), [], **LOCAL))
        self.assertIsNone(self.run_execution(plugin, chat_request(), None, **LOCAL))

    def test_withholds_when_detector_broken_and_never_raises_before_next_call(self):
        plugin, _ = make(failing_factory)
        with self.assertLogs("hermes_pii", level="WARNING"):
            payload = self.run_execution(plugin, chat_request(), [], **CLOUD)
        self.assertEqual(payload["messages"][1]["content"], WITHHELD_MARKER)
        with patch.object(plugin, "_rewrite_request", side_effect=RuntimeError("boom")):
            with patch.object(plugin, "_withhold_all", side_effect=RuntimeError("boom")):
                with self.assertLogs("hermes_pii", level="WARNING"):
                    payload = self.run_execution(plugin, chat_request(), [], **CLOUD)
        self.assertNotIn("jane.citizen@example.com", repr(payload["messages"]))

    def test_downstream_errors_propagate(self):
        plugin, _ = make()

        def next_call(payload=None):
            raise ConnectionError("provider down")

        with self.assertRaises(ConnectionError):
            plugin.llm_execution(request=chat_request(), next_call=next_call, middleware_trace=[], **CLOUD)


class CacheTests(unittest.TestCase):
    def test_unchanged_history_is_not_reanalysed_and_output_is_stable(self):
        plugin, instances = make()
        first = plugin.llm_request(request=chat_request(), **CLOUD)["request"]
        calls_after_first = len(instances[0].calls)
        second = plugin.llm_request(request=chat_request(), **CLOUD)["request"]
        self.assertEqual(first, second)
        self.assertEqual(len(instances[0].calls), calls_after_first)

    def test_failures_are_not_cached(self):
        state = {"fail": True}

        class Flaky(FakeRedactor):
            def redact(self, text):
                if state["fail"] and text == USER_TEXT:
                    raise RuntimeError("transient")
                return super().redact(text)

        plugin, _ = make(Flaky)
        with self.assertLogs("hermes_pii", level="WARNING"):
            first = plugin.llm_request(request=chat_request(), **CLOUD)["request"]
        self.assertEqual(first["messages"][1]["content"], WITHHELD_MARKER)
        state["fail"] = False
        second = plugin.llm_request(request=chat_request(), **CLOUD)["request"]
        self.assertEqual(second["messages"][1]["content"], "Please email <EMAIL_ADDRESS> about it.")

    def test_cache_key_depends_on_settings_and_text(self):
        from hermes_pii.cache import RedactionCache, cache_key
        self.assertEqual(cache_key(("en", "m", 0.4), "abc"), cache_key(("en", "m", 0.4), "abc"))
        self.assertNotEqual(cache_key(("en", "m", 0.4), "abc"), cache_key(("en", "m", 0.5), "abc"))
        self.assertNotEqual(cache_key(("en", "m", 0.4), "abc"), cache_key(("en", "m", 0.4), "abd"))
        self.assertNotIn("abc", cache_key(("en", "m", 0.4), "abc"))
        cache = RedactionCache(max_entries=2, max_chars=100)
        cache.put("a", "1"), cache.put("b", "2"), cache.put("c", "3")
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("c"), "3")
        cache.put("big", "x" * 101)
        self.assertIsNone(cache.get("big"))
        cache.put("d", "y" * 60), cache.put("e", "z" * 60)
        self.assertIsNone(cache.get("d"))
        self.assertEqual(cache.get("e"), "z" * 60)


class LoggingTests(unittest.TestCase):
    def test_no_input_text_or_exception_message_in_any_log_record(self):
        records = []

        class Collect(logging.Handler):
            def emit(self, record):
                records.append(record)

        handler = Collect(level=logging.DEBUG)
        logger = logging.getLogger("hermes_pii")
        old_level = logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            for factory in (failing_factory, BrokenRedactor, IdentityRedactor, FakeRedactor):
                plugin, _ = make(factory)
                plugin.llm_request(request=chat_request(), **CLOUD)
                plugin.pre_llm_call(user_message=USER_TEXT, session_id=CLOUD["session_id"], model=CLOUD["model"])
                plugin.llm_execution(request=chat_request(), next_call=lambda p=None: None, middleware_trace=[], **CLOUD)
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)
        self.assertTrue(records)
        for record in records:
            rendered = record.getMessage()
            self.assertIsNone(record.exc_info)
            for forbidden in ("example.com", "example.org", "synthetic failure", "E050", "absent_model"):
                self.assertNotIn(forbidden, rendered)


if __name__ == "__main__":
    unittest.main()
