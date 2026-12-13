"""R6: manifest, version and settings stay consistent."""
from pathlib import Path
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _yaml_top_keys(text):
    return {line.split(":")[0] for line in text.splitlines() if line and not line.startswith((" ", "-", "#"))}


class MetadataTests(unittest.TestCase):
    def test_versions_match(self):
        import hermes_pii
        manifest = (ROOT / "plugin.yaml").read_text()
        from hermes_pii.plugin import RULES_VERSION
        self.assertIn("version: 0.6.0.dev1", manifest)
        self.assertEqual(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"], "0.6.0.dev1")
        self.assertEqual(hermes_pii.__version__, "0.6.0.dev1")
        self.assertEqual(RULES_VERSION, "0.6.0.dev1")

    def test_manifest_declares_settings_and_callbacks(self):
        manifest = (ROOT / "plugin.yaml").read_text()
        self.assertLessEqual({"name", "version", "description", "provides_hooks", "provides_middleware",
                              "config_schema"}, _yaml_top_keys(manifest))
        for key in ("ner_entities:", "local_hosts:", "redact_tool_outputs:", "- llm_execution", "- llm_request",
                    "- pre_llm_call", "- pre_tool_call", "strip_user_profile:", "guard_memory_writes:"):
            self.assertIn(key, manifest)
        self.assertNotIn("fail-open", manifest.lower())
        self.assertNotIn("returns original text", manifest.lower())

    def test_register_reads_new_settings(self):
        from hermes_pii.plugin import register

        class Ctx:
            def __init__(self):
                self.hooks, self.middleware = {}, {}

            def get_config(self, key, default=None):
                return {"local_hosts": ["box.lan"], "redact_tool_outputs": False, "ner_entities": ["PERSON", "LOCATION"]}.get(key, default)

            def register_hook(self, name, cb):
                self.hooks[name] = cb

            def register_middleware(self, name, cb):
                self.middleware[name] = cb

        ctx = Ctx()
        register(ctx)
        plugin = ctx.middleware["llm_request"].__self__
        self.assertEqual(plugin._ner_entities, ("PERSON", "LOCATION"))
        self.assertFalse(plugin._redact_tool_outputs)
        request = {"messages": [{"role": "user", "content": "x@example.com"}]}
        self.assertIs(ctx.middleware["llm_request"](request=request, base_url="http://box.lan:1/v1")["request"], request)


if __name__ == "__main__":
    unittest.main()
