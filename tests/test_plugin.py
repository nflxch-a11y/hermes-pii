"""Synthetic provider boundary: real Presidio, no remote LLM calls."""
from copy import deepcopy
import unittest

from hermes_pii import register


class PluginContext:
    def __init__(self):
        self.hooks = {}
        self.middleware = {}

    def get_config(self, key, default=None):
        # First pass only: the name second pass needs a local model server (not available in CI).
        return False if key == "name_second_pass" else default

    def register_hook(self, name, callback):
        self.hooks[name] = callback

    def register_middleware(self, name, callback):
        self.middleware[name] = callback


class PluginTests(unittest.TestCase):
    def test_user_pii_is_not_logged_at_debug_level(self):
        from unittest.mock import patch
        from hermes_pii.plugin import PiiPlugin

        plugin = PiiPlugin(name_second_pass=False)
        text = "Contact private@example.com"
        request = {"messages": [{"role": "user", "content": text}]}
        with self.assertNoLogs("hermes_pii.plugin", level="DEBUG"):
            with patch.object(plugin, "_redact_text", return_value="<EMAIL_ADDRESS>"):
                result = plugin.llm_request(request)["request"]
        self.assertEqual(result["messages"][0]["content"], "<EMAIL_ADDRESS>")

    def test_selective_copy_preserves_nested_input_and_skips_opaque_fields(self):
        from unittest.mock import patch
        from hermes_pii.plugin import PiiPlugin

        class Opaque:
            def __deepcopy__(self, memo):
                raise AssertionError("Unfiltered fields must not be copied")

        asset = {"type": "image_url", "image_url": {"url": "opaque"}}
        text = {"type": "text", "text": "private@example.com"}
        function = {"name": "send", "arguments": '{"email":"private@example.com"}'}
        message = {"role": "user", "content": [text, asset], "tool_calls": [{"id": "1", "function": function}]}
        metadata = Opaque()
        request = {"messages": [message], "metadata": metadata}
        plugin = PiiPlugin(name_second_pass=False)
        with patch.object(plugin, "_redact_text", side_effect=lambda value: value.replace("private@example.com", "<EMAIL_ADDRESS>")):
            result = plugin.llm_request(request)["request"]
        self.assertEqual(text["text"], "private@example.com")
        self.assertEqual(function["arguments"], '{"email":"private@example.com"}')
        self.assertIs(result["metadata"], metadata)
        self.assertIs(result["messages"][0]["content"][1], asset)
        self.assertEqual(result["messages"][0]["content"][0]["text"], "<EMAIL_ADDRESS>")
        self.assertEqual(result["messages"][0]["tool_calls"][0]["function"]["arguments"], function["arguments"])

    def test_hook_and_middleware_remove_pii_from_chat_provider_request(self):
        ctx = PluginContext()
        register(ctx)
        self.assertIn("pre_llm_call", ctx.hooks)
        self.assertIn("llm_request", ctx.middleware)
        text = "Mi chiamo Mario Rossi, email mario.rossi@example.com."
        request = {"model": "local-test", "stream": True, "messages": [
            {"role": "system", "content": "Rispondi in italiano."},
            {"role": "user", "content": text},
        ]}
        original = deepcopy(request)
        # Returning redacted text here would APPEND it, leaving the raw prompt.
        self.assertIsNone(ctx.hooks["pre_llm_call"](user_message=text, session_id="synthetic", future_field=True))
        self.assertIn("llm_execution", ctx.middleware)
        # Changed: an explicit cloud base_url is passed because local routes now pass through (R2).
        update = ctx.middleware["llm_request"](request=request, session_id="synthetic",
                                               base_url="https://api.example-cloud.test/v1")
        sent = []
        def local_provider(**kwargs):
            sent.append(kwargs)
            return {"content": "Risposta di test"}
        result = local_provider(**update["request"])
        self.assertEqual(result["content"], "Risposta di test")
        self.assertNotIn("Mario Rossi", repr(sent))
        self.assertNotIn("mario.rossi@example.com", repr(sent))
        self.assertIn("<EMAIL_ADDRESS>", repr(sent))
        self.assertEqual(request, original)
        self.assertEqual(sent[0]["model"], "local-test")
        self.assertTrue(sent[0]["stream"])


    def test_responses_api_text_is_redacted(self):
        ctx = PluginContext()
        register(ctx)
        request = {
            "model": "local-test",
            "instructions": "Invia una copia a private@example.com.",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Email user@example.com"}]},
                {"type": "function_call_output", "call_id": "call_private@example.com", "output": "Contatto user@example.com"},
            ],
        }
        sent = ctx.middleware["llm_request"](request=request)["request"]
        self.assertEqual(sent["instructions"], request["instructions"])
        self.assertNotIn("user@example.com", sent["input"][0]["content"][0]["text"])
        # Changed: tool outputs are now redacted on cloud routes (R3); call ids stay untouched.
        self.assertNotIn("user@example.com", sent["input"][1]["output"])
        self.assertEqual(sent["input"][1]["call_id"], "call_private@example.com")


    def test_only_user_prompts_are_analyzed(self):
        from unittest.mock import patch
        from hermes_pii.plugin import PiiPlugin
        plugin = PiiPlugin(name_second_pass=False)
        text = "Contact private@example.com"
        # Changed: role "tool" and function_call_output are now analyzed too (R3), so they moved
        # from the excluded list to the analyzed list.
        excluded = [
            {"role": role, "content": text}
            for role in ("system", "developer", "assistant")
        ] + [
            {"content": text},
            {"type": "function_call", "arguments": text},
        ]
        analyzed = [{"role": "tool", "content": text}, {"type": "function_call_output", "output": text}]
        for field in ("messages", "input"):
            with self.subTest(field=field):
                user = {"role": "user", "content": text}
                request = {field: excluded + analyzed + [user], "instructions": text}
                with patch.object(plugin, "_redact_text", return_value="<EMAIL_ADDRESS>") as redact:
                    result = plugin.llm_request(request)["request"]
                self.assertEqual(redact.call_count, 3)
                self.assertEqual(result[field][:len(excluded)], excluded)
                self.assertEqual(result[field][-3]["content"], "<EMAIL_ADDRESS>")
                self.assertEqual(result[field][-2]["output"], "<EMAIL_ADDRESS>")
                self.assertEqual(result[field][-1]["content"], "<EMAIL_ADDRESS>")
                self.assertEqual(result["instructions"], text)
                self.assertEqual(user["content"], text)
        with patch.object(plugin, "_redact_text", return_value="<EMAIL_ADDRESS>") as redact:
            result = plugin.llm_request({"input": text, "instructions": text})["request"]
        redact.assert_called_once_with(text)
        self.assertEqual(result["input"], "<EMAIL_ADDRESS>")
        self.assertEqual(result["instructions"], text)


    def test_missing_model_withholds_text_and_retries_without_logging_pii(self):
        # Changed: the old test asserted fail-open (original text sent); R1 requires fail-closed.
        import socket
        from unittest.mock import patch
        from hermes_pii.plugin import WITHHELD_MARKER, PiiPlugin
        text = "Contact test@example.com."
        request = {"messages": [{"role": "user", "content": text}]}
        plugin = PiiPlugin(model_name="absent_model_for_offline_test", name_second_pass=False)
        with patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")):
            with self.assertLogs("hermes_pii.plugin", level="WARNING") as logs:
                for _ in range(2):
                    sent = plugin.llm_request(request=request)
                    self.assertEqual(sent["request"]["messages"][0]["content"], WITHHELD_MARKER)
                    self.assertEqual(sent["source"], "hermes-pii")
                    self.assertIn("withheld", sent["reason"])
        self.assertEqual(len(logs.output), 2)
        for record in logs.records:
            self.assertIsNone(record.exc_info)
            self.assertIn("OSError", record.getMessage())
            self.assertNotIn(text, record.getMessage())
            self.assertNotIn("absent_model_for_offline_test", record.getMessage())
        self.assertEqual(request["messages"][0]["content"], text)

    def test_missing_model_does_not_make_preparation_raise(self):
        from hermes_pii.plugin import PiiPlugin
        # Unknown route (no configuration available): preparation warns but does not block.
        plugin = PiiPlugin(model_name="absent_model_for_offline_test", config_loader=lambda: None,
                           name_second_pass=False)
        with self.assertLogs("hermes_pii.plugin", level="WARNING") as logs:
            self.assertIsNone(plugin.pre_llm_call(user_message="A harmless test prompt."))
        self.assertEqual(len(logs.output), 1)
        self.assertNotIn("A harmless test prompt", logs.output[0])


if __name__ == "__main__":
    unittest.main()
