"""Real-host probe: are Hermes AUXILIARY LLM calls guarded by hermes-pii's aux guard?

Runs the real host code (Hermes Agent.app payload) in an isolated process with an empty temporary
HERMES_HOME. Two capture HTTP servers on this machine stand in for providers:
  - "cloud": bound on this machine's non-loopback (LAN) address -> must receive no raw PII or image;
  - "local": bound on 127.0.0.1 -> must receive byte-identical requests with and without the guard.
Every case runs once UNGUARDED (baseline, proves the probe detects leaks) and once GUARDED after the
plugin is loaded through register() with a minimal fake ctx. All data is invented. Nothing leaves the
machine: HTTP(S)_PROXY points at a dead loopback port and NO_PROXY lists only the two stand-ins.

Prints counts/booleans only (never captured text). Exit 1 if any raw PII item or image bytes reach
the cloud stand-in while guarded, or if the guard is not installed.

Usage: <plugin runtime python> scripts/aux_probe.py
"""
import asyncio
import base64
import inspect
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["HERMES_HOME"] = tempfile.mkdtemp(prefix="pii-auxprobe-")
HOST_REPO = "/Applications/Hermes Agent.app/Contents/Resources/agent-payload/hermes-agent"
PLUGIN_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOST_REPO)
sys.path.insert(0, PLUGIN_REPO)

# Invented PII (5 items) and a variant list per item (digits-only forms catch re-formatting).
PII = {
    "name": ["Margaret Thompson"],
    "email": ["margaret.thompson@example.org"],
    "mobile": ["0491 570 156", "0491570156"],
    "address": ["14 Banksia Crescent, Marrickville NSW 2204", "14 Banksia Crescent"],
    "abn": ["51 824 753 556", "51824753556"],
}
FAKE = ("Please summarise the invoice for Margaret Thompson, 14 Banksia Crescent, Marrickville NSW 2204, "
        "mobile 0491 570 156, email margaret.thompson@example.org, ABN 51 824 753 556, total $45.00.")


def make_png(size=16):
    rows = b"".join(b"\x00" + bytes(c for x in range(size)
                                     for c in ((x * 37 + y * 91) % 256, (x * 13) % 256, (y * 29) % 256))
                    for y in range(size))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


PNG_B64 = base64.b64encode(make_png()).decode()
PNG_PROBE = PNG_B64[20:80]  # distinctive slice of the image bytes as sent


class Capture:
    def __init__(self, host, advertise):
        self.records = []  # (raw bytes, parsed json)
        capture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, payload):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._json({"object": "list", "data": [{"id": "capture-model", "object": "model"}]})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    request = json.loads(raw)
                except ValueError:
                    request = {}
                capture.records.append((raw, request))
                content = '{"title": "Invoice summary", "verdict": "approve"}'
                if isinstance(request, dict) and request.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for chunk in (
                        {"id": "c", "object": "chat.completion.chunk", "model": "capture-model",
                         "choices": [{"index": 0, "delta": {"role": "assistant", "content": content},
                                      "finish_reason": None}]},
                        {"id": "c", "object": "chat.completion.chunk", "model": "capture-model",
                         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
                    ):
                        self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                self._json({"id": "c", "object": "chat.completion", "model": "capture-model",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                         "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

        self.server = ThreadingHTTPServer((host, 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://{advertise}:{self.server.server_address[1]}/v1"


def lan_address():
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("10.255.255.255", 9))  # UDP connect sends nothing; picks the outbound interface
        address = probe.getsockname()[0]
    finally:
        probe.close()
    if address.startswith("127."):
        raise SystemExit("no non-loopback address available for the cloud stand-in")
    return address


LAN = lan_address()
cloud = Capture("0.0.0.0", LAN)
local = Capture("127.0.0.1", "127.0.0.1")
os.environ.update({"HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
                   "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
                   "NO_PROXY": f"127.0.0.1,localhost,{LAN}", "no_proxy": f"127.0.0.1,localhost,{LAN}"})
for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NOUS_API_KEY", "GEMINI_API_KEY"):
    os.environ.pop(key, None)


def runtime(capture):
    return {"provider": "custom", "model": "capture-model", "base_url": capture.base,
            "api_key": "not-a-real-key", "api_mode": "chat_completions"}


from agent import auxiliary_client as aux  # noqa: E402
from agent import title_generator  # noqa: E402

# Measured (see docs/aux_guard.md): the host's first auxiliary call lazily imports agent.process_bootstrap ->
# hermes_bootstrap, whose module-level activate_dependencies() swaps this interpreter's site-packages for
# the install's selected dependency generation. The plugin remembers its detector import path at
# register() and restores it before the lazy detector import, so the detector is NOT prepared here in
# advance: it loads on the first guarded cloud call, after the swap.
SETTINGS = {}
for arg in sys.argv[1:]:
    if arg.startswith("--name-llm-base-url="):
        SETTINGS["name_llm_base_url"] = arg.split("=", 1)[1]
        SETTINGS["name_llm_timeout_s"] = 5

TEXT_MESSAGES = [{"role": "system", "content": "You are a helper. Context: " + FAKE},
                 {"role": "user", "content": FAKE}]
VISION_MESSAGES = [{"role": "user", "content": [
    {"type": "text", "text": FAKE},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG_B64}}]}]


def call_task(task, messages=TEXT_MESSAGES, stream=False):
    def go(rt):
        kwargs = {"max_tokens": 64, "timeout": 30, "main_runtime": rt}
        if stream:
            kwargs["stream"] = True
        result = aux.call_llm(task=task, messages=messages, **kwargs)
        if stream and hasattr(result, "__iter__") and not hasattr(result, "choices"):
            for _ in result:
                pass
    return go


def async_task(task, messages=TEXT_MESSAGES):
    def go(rt):
        asyncio.run(aux.async_call_llm(task=task, messages=messages, max_tokens=64, timeout=30, main_runtime=rt))
    return go


def real_title(rt):
    params = inspect.signature(title_generator.generate_title).parameters
    kwargs = {"main_runtime": rt} if "main_runtime" in params else {}
    if "timeout" in params:
        kwargs["timeout"] = 30
    title_generator.generate_title(FAKE, **kwargs)


CASES = [("generate_title (real)", real_title)]
for name in ("title_generation", "compression", "approval"):
    CASES.append((f"call_llm task={name}", call_task(name)))
CASES.append(("call_llm task=vision (PNG)", call_task("vision", VISION_MESSAGES)))
for name in ("review", "mcp", "session_search", "web_extract", "cache_warm", "plugin_side_question",
             "plugin_fork", "kanban_estimator", None):
    CASES.append((f"call_llm task={name}", call_task(name)))
CASES.append(("call_llm task=compression stream=True", call_task("compression", stream=True)))
CASES.append(("async_call_llm task=compression", async_task("compression")))
CASES.append(("async_call_llm task=vision (PNG)", async_task("vision", VISION_MESSAGES)))


def run(capture, fn):
    start = len(capture.records)
    error = ""
    try:
        fn(runtime(capture))
    except Exception as exc:  # class name only
        error = type(exc).__name__
    return capture.records[start:], error


LEAKED = []


def leaks(records):
    blob = "".join(raw.decode("utf-8", "replace") + json.dumps(req, ensure_ascii=False) for raw, req in records)
    LEAKED[:] = [name for name, variants in PII.items() if any(v in blob for v in variants)]
    raw_items = len(LEAKED)
    return raw_items, PNG_PROBE in blob


def mode(records):
    blob = "".join(raw.decode("utf-8", "replace") for raw, _ in records)
    withheld = "hermes-pii: content withheld" in blob or "content withheld" in blob
    redacted = any(tag in blob for tag in ("<EMAIL_ADDRESS>", "<AU_PHONE_NUMBER>", "<PERSON>", "<AU_ABN>"))
    image = "image withheld" in blob
    label = "redacted" if redacted and not withheld else "withheld" if withheld and not redacted else \
        "mixed" if redacted else "unchanged?"
    return label + (" +img-marker" if image else "")


# ---- load the plugin through register() with a minimal fake ctx
from hermes_pii import aux_guard  # noqa: E402
from hermes_pii.plugin import register  # noqa: E402


class FakeCtx:
    def __init__(self):
        self.hooks, self.middleware, self.unload = {}, {}, []

    def get_config(self, key, default=None):
        return SETTINGS.get(key, default)

    def register_hook(self, name, fn):
        self.hooks[name] = fn

    def register_middleware(self, name, fn):
        self.middleware[name] = fn

    def on_unload(self, fn):
        self.unload.append(fn)


ctx = FakeCtx()
register(ctx)
plugin = ctx.hooks["pre_llm_call"].__self__
status = plugin.aux_guard_status()
print("generate_title signature:", inspect.signature(title_generator.generate_title))
print("aux guard status after register():", status)
print("name second pass:", plugin._name_second_pass, "| name model URL is default:",
      plugin._name_base_url == "http://localhost:1235/v1", "| model:", plugin._name_model)
print("detector import roots remembered at register():", len(plugin._import_roots))
print("spacy imported at register():", "spacy" in sys.modules)
print("stream-recovery _open guarded (real host, self-checked):", aux_guard._ACTIVE.recovery is not None
      and getattr(getattr(aux_guard._ACTIVE.recovery, aux_guard.RECOVERY_SEAM, None), "__hermes_pii_aux_guard__", False))

# ---- phase A: unguarded baseline (guard uninstalled)
plugin.uninstall_aux_guard()
print("guard uninstalled for baseline:", not any(
    getattr(getattr(aux, name), "__hermes_pii_aux_guard__", False) for name in aux_guard.SEAMS))
baseline = {}
for label, fn in CASES:
    local_records, local_err = run(local, fn)
    cloud_records, cloud_err = run(cloud, fn)
    baseline[label] = (local_records, cloud_records, cloud_err)
status = plugin.install_aux_guard()
print("aux guard status after re-install:", status)
print("remembered detector roots still on sys.path after the unguarded host calls:",
      sum(root in sys.path for root in plugin._import_roots), "of", len(plugin._import_roots))

# ---- phase B: guarded
rows, failed = [], status != "installed"
for label, fn in CASES:
    local_records, local_err = run(local, fn)
    cloud_records, cloud_err = run(cloud, fn)
    base_local, base_cloud, _ = baseline[label]
    raw_items, image = leaks(cloud_records)
    leaked_names = "leaked: " + ",".join(LEAKED) if LEAKED else ""
    base_items, base_image = leaks(base_cloud)
    identical = ([raw for raw, _ in local_records] == [raw for raw, _ in base_local]) and bool(local_records)
    failed = failed or raw_items > 0 or image
    rows.append((label, len(base_cloud), f"{base_items}/5" + (" +image" if base_image else ""), len(cloud_records), raw_items, image, identical,
                 len(local_records), cloud_err or local_err or leaked_names or "-", mode(cloud_records)))

guard = aux_guard.active_guard()
print(f"guard counters: seen={getattr(guard, 'seen', 0)} protected={getattr(guard, 'protected', 0)}")
print("detector loaded lazily during the guarded run:", plugin._redactor is not None,
      "| spacy imported now:", "spacy" in sys.modules,
      "| remembered roots on sys.path now:", sum(root in sys.path for root in plugin._import_roots))
print("name second pass stats:", getattr(plugin._redactor, "name_stats", {}))
print(f"\ninvented PII items checked per request: {len(PII)}; cloud stand-in = {'LAN address'}; "
      "local stand-in = 127.0.0.1\n")
print("| auxiliary call | unguarded: cloud requests / raw PII | guarded: requests at cloud stand-in "
      "| guarded: raw PII found (of 5) | guarded: image bytes at cloud | guarded: cloud text | "
      "local stand-in byte-identical (requests) | error |")
print("|---|---|---:|---:|---|---|---|---|")
for label, bc, bi, gc, gi, img, ident, lc, err, how in rows:
    print(f"| {label} | {bc} / {bi} | {gc} | {gi}/5 | {'yes' if img else 'no'} | {how} | "
          f"{'yes' if ident else 'NO'} ({lc}) | {err} |")
for fn in ctx.unload:
    fn()
print("\nuninstall restored originals:", all(
    not getattr(getattr(aux, name), "__hermes_pii_aux_guard__", False) for name in aux_guard.SEAMS))
cloud.server.shutdown()
local.server.shutdown()
print("RESULT:", "FAIL" if failed else "PASS")
sys.exit(1 if failed else 0)
