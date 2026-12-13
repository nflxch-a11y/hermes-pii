"""Smoke test of hermes-pii 0.3.0.dev1 under the Hermes runtime interpreter. Invented data only.

Uses a temporary HERMES_HOME with a fake USER.md; never reads the real Hermes home.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tmp = Path(tempfile.mkdtemp(prefix="pii_smoke_"))
os.environ["HERMES_HOME"] = str(tmp)
memories = tmp / "memories"
memories.mkdir()
SEP = "═" * 46
USER_ENTRIES = ["在新竹科學園區擔任晶片設計工程師", "Has two daughters named Wren and Tilly", "喜歡喝無糖烏龍茶"]
MEM_ENTRIES = ["Project Lantern uses the skill_view tool", "Supplier: quill.test@example.org, 0412 345 678"]
(memories / "USER.md").write_text("\n§\n".join(USER_ENTRIES), encoding="utf-8")


def block(title, entries, limit):
    content = "\n§\n".join(entries)
    return f"{SEP}\n{title} [{int(len(content) / limit * 100)}% — {len(content):,}/{limit:,} chars]\n{SEP}\n{content}"


system = "\n\n".join(["You are Hermes Agent.", block("MEMORY (your personal notes)", MEM_ENTRIES, 2200),
                      block("USER PROFILE (who the user is)", USER_ENTRIES, 1375),
                      "Active Hermes profile: default.", "Conversation started: Saturday"])

import hermes_pii
from hermes_pii import plugin as plugin_mod
from hermes_pii.profile import default_memory_dir

print("python", sys.version.split()[0], "| hermes_pii", hermes_pii.__version__, "| rules", plugin_mod.RULES_VERSION)
try:
    import hermes_constants  # noqa: F401
    host_helper = True
except Exception:
    host_helper = False
print("host get_hermes_home importable:", host_helper, "| default memory dir is temp:",
      str(default_memory_dir()).startswith(str(tmp)))


class Ctx:
    def __init__(self):
        self.hooks, self.middleware = {}, {}

    def get_config(self, key, default=None):
        return default

    def register_hook(self, name, cb):
        self.hooks[name] = cb

    def register_middleware(self, name, cb):
        self.middleware[name] = cb


ctx = Ctx()
hermes_pii.register(ctx)
print("hooks:", sorted(ctx.hooks), "| middleware:", sorted(ctx.middleware))

cloud = {"provider": "anthropic", "base_url": "https://api.anthropic.com", "model": "claude-test", "session_id": "smoke"}
request = {"system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}], "messages": [
    {"role": "user", "content": [{"type": "text", "text": "Say hi to Wren and Tilly; email me at desk.smoke@example.com"}]},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "tu1", "name": "memory",
                                         "input": {"target": "user", "operations": [{"action": "add", "content": "Likes rain"}]}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1",
                                    "content": json.dumps({"success": True, "patched_entries": {"1": USER_ENTRIES[0]}}, ensure_ascii=False)}]},
]}
result = ctx.middleware["llm_request"](request=request, **cloud)
sent = result["request"]
print("reason:", result["reason"])
print("system text sent:\n" + sent["system"][0]["text"])
print("cache_control kept:", sent["system"][0].get("cache_control"))
print("user text sent:", sent["messages"][0]["content"][0]["text"])
print("memory tool result sent:", sent["messages"][2]["content"][0]["content"])
blob = json.dumps(sent, ensure_ascii=False)
leaks = [e for e in USER_ENTRIES if any(e[i:i + 12] in blob for i in range(max(1, len(e) - 11)))]
print("profile entries leaked:", leaks)

local = {"provider": "bionic", "base_url": "http://localhost:1235/v1", "model": "local", "session_id": "smoke-local"}
print("local route returns same object:", ctx.middleware["llm_request"](request=request, **local)["request"] is request)

guard = ctx.hooks["pre_tool_call"]
for content in ("Prefers short answers in Traditional Chinese", "TFN: 123 456 782", "Wi-Fi password: tulip-Garden-42",
                "Paid $12.50 lunch, $8.00 coffee, $40 parking"):
    verdict = guard(tool_name="memory", args={"target": "user", "operations": [{"action": "add", "content": content}]},
                    task_id="t", session_id="smoke", tool_call_id="c")
    print("guard", repr(content[:28]), "->", "allow" if verdict is None else verdict["message"].splitlines()[0])
print("guard remove ->", guard(tool_name="memory", args={"operations": [{"action": "remove", "old_text": "TFN: 123 456 782"}]}))
print("guard other tool ->", guard(tool_name="write_file", args={"content": "TFN: 123 456 782"}))
