"""Needs the real local model server (LM Studio / Bionic on :1235) and the spaCy model; uses invented data only.
Per-turn benchmark of hermes-pii on invented data. Usage: python -I bench_turns.py <plugin_root> <label> [scenarios]
Prints counts / seconds / booleans only (never the text). Everything (names, phones) is invented."""
import json, os, random, sys, time, tempfile, collections, socket, statistics as st
sys.dont_write_bytecode = True
ROOT = os.path.abspath(sys.argv[1]); LABEL = sys.argv[2]
WANT = sys.argv[3].split(",") if len(sys.argv) > 3 else ["short", "history", "long", "failclosed"]
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests", "data"))
from hermes_pii import names_llm as N
from hermes_pii import plugin as P

NAMES = ["Priya Ramanathan", "Marcus O'Sullivan", "Delia Whitcombe", "Tomasz Wrobel", "Aroha Tipene", "Linh Nguyen-Hart",
         "Declan Fairweather", "Sunita Kapoor", "Jorge Almeida", "Freya Lindqvist", "Callum Redfern", "Mei-Ling Tan"]
PHONES = ["0412 345 678", "0498 765 432", "(02) 9555 0143", "0423 111 909", "(03) 9012 4477", "0455 220 118"]
SPACY = os.environ.get("HERMES_PII_BENCH_SPACY", os.path.expanduser("~/.hermes/models/en_core_web_sm/en_core_web_sm-3.8.0"))
CLOUD = {"provider": "anthropic", "base_url": "https://api.anthropic.com", "api_mode": "chat_completions",
         "model": "claude-test", "session_id": "bench-session"}

# ---- spy on every POST to the local model
CALLS = []
_orig_http = N._http_json
MODE = {"fault": None}
def spy(url, body=None, timeout=None):
    if body is None or "chat/completions" not in url:
        return _orig_http(url, body, timeout)
    f = MODE["fault"]
    if f == "timeout":
        raise N.LocalNameModelUnavailable("timeout")
    if f == "garbage":
        return {"choices": [{"message": {"content": "not json {{"}, "finish_reason": "stop"}], "usage": {}}
    t = time.perf_counter()
    out = _orig_http(url, body, timeout)
    ch = out["choices"][0]
    u = out.get("usage") or {}
    CALLS.append({"effort": body.get("reasoning_effort", "default"), "max_tokens": body["max_tokens"], "s": time.perf_counter() - t,
                  "finish": ch.get("finish_reason"), "prompt": u.get("prompt_tokens"), "comp": u.get("completion_tokens")})
    return out
N._http_json = spy

def build_plugin():
    tmp = tempfile.mkdtemp(prefix="bench_mem_")
    return P.PiiPlugin(model_name=SPACY, ner_entities=["PERSON"], strip_user_profile=False, memory_dir=tmp,
                       guard_memory_writes=False, guard_auxiliary_calls=False, config_loader=lambda: {})

def log_block(rng, people, n_lines):
    out = []
    for i in range(n_lines):
        k = rng.random()
        if k < 0.12:
            out.append(f"2031-03-07 19:{i % 60:02d}:{rng.randint(0, 59):02d} INFO ticket #{4000 + i} reassigned to {rng.choice(people)} (queue=billing)")
        elif k < 0.2:
            out.append(f"2031-03-07 19:{i % 60:02d}:{rng.randint(0, 59):02d} INFO callback requested: ring {rng.choice(people)} on {rng.choice(PHONES)}")
        elif k < 0.6:
            out.append(f"2031-03-07 19:{i % 60:02d}:{rng.randint(0, 59):02d} WARNING gateway.run: HERMES_HOME not set; using default for session_key")
        else:
            out.append(f"2031-03-07 19:{i % 60:02d}:{rng.randint(0, 59):02d} INFO tools.registry: check_fn _browser_cdp_check returned False")
    return "\n".join(out)

def chat_block(rng, people, n_lines):
    out = []
    for i in range(n_lines):
        p, q = rng.choice(people), rng.choice(people)
        out.append(rng.choice([
            f"{p}: can you ask {q} to ring me back on {rng.choice(PHONES)}? Order #{3000 + i} is late.",
            f"{q}: Hi {p}, I will check the stock list for the Granny Smith apples and email the supplier.",
            f"{p}: Thanks {q}. The Harbourview Plumbing invoice is attached, total $ {100 + i * 13}.50.",
        ]))
    return "\n".join(out)

def flatten(request):
    parts = []
    for m in request["messages"]:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts.extend(x.get("text", "") for x in c if isinstance(x, dict))
    return "\n".join(parts)

def leaks(request, used_names, used_phones):
    text = flatten(request)
    full = sum(n in text for n in used_names)
    parts = sum(any(w in text for w in n.replace("'", " ").replace("-", " ").split() if len(w) > 3) for n in used_names)
    ph = sum(p in text for p in used_phones)
    return {"full_name_leaks": full, "any_name_part_leaks": parts, "phone_leaks": ph}

def run_turn(plugin, label, messages, names, phones):
    CALLS.clear()
    req = {"model": "claude-test", "messages": [dict(m) for m in messages]}
    t = time.perf_counter()
    res = plugin.llm_request(req, **CLOUD)
    wall = time.perf_counter() - t
    out = res["request"]
    withheld = flatten(out).count(P.WITHHELD_MARKER)
    lk = leaks(out, names, phones)
    secs = [c["s"] for c in CALLS]
    print(f"[{LABEL}] {label:34s} local_calls={len(CALLS):2d} retries(thinking-on/default)={sum(c['effort']=='default' for c in CALLS):2d} "
          f"truncated={sum(c['finish']=='length' for c in CALLS)} max_tok={sorted({c['max_tokens'] for c in CALLS})} "
          f"call_s_sum={sum(secs):5.1f} call_s_max={max(secs) if secs else 0:5.1f} wall={wall:5.1f}s withheld={withheld} {lk}", flush=True)
    return CALLS.copy()

plugin = build_plugin()
t = time.perf_counter(); plugin._get_ready_redactor()
print(f"[{LABEL}] warm-up (spaCy load + self-test): {time.perf_counter()-t:.1f}s, local_calls={len(CALLS)}", flush=True)
CALLS.clear()
SYS = {"role": "system", "content": "You are a helpful assistant."}

if "short" in WANT:
    rng = random.Random(11)
    people = NAMES[:4]; ph = PHONES[:3]
    msgs = [SYS,
            {"role": "user", "content": f"Hi, please call {people[0]} on {ph[0]} about the delivery and cc {people[1]}. Her mobile is {ph[1]}."},
            {"role": "assistant", "content": "Sure."},
            {"role": "tool", "tool_call_id": "t1", "content": log_block(rng, people, 12)},
            {"role": "user", "content": "Thanks. Also email Tomasz Wrobel and ring (03) 9012 4477."}]
    names = [n for n in NAMES if n in flatten({"messages": msgs})]
    phs = [p for p in PHONES if p in flatten({"messages": msgs})]
    run_turn(plugin, "short turn 1 (4 fields)", msgs, names, phs)
    run_turn(plugin, "short turn 1 again (identical)", msgs, names, phs)

if "history" in WANT:
    rng = random.Random(21)
    people = NAMES[:8]
    base = [SYS, {"role": "user", "content": f"Please review the support queue. Contact {people[0]} on {PHONES[0]}."}]
    turns = []
    msgs = list(base)
    for step in range(1, 7):  # six tool steps in one agent turn, history re-sent every step
        msgs = msgs + [{"role": "assistant", "content": f"step {step}"},
                       {"role": "tool", "tool_call_id": f"t{step}", "content": log_block(rng, people, 14 + step * 4)}]
        names = [n for n in NAMES if n in flatten({"messages": msgs})]
        phs = [p for p in PHONES if p in flatten({"messages": msgs})]
        run_turn(plugin, f"agent step {step} (+1 new tool result)", msgs, names, phs)

if "long" in WANT:
    rng = random.Random(31)
    people = NAMES[:10]
    # ~3,000 tokens of chat (~12k chars) as ONE user paste, then the same inside the history of a later step
    big = chat_block(rng, people, 120)
    big = big[:12000]
    names = [n for n in NAMES if n in big]; phs = [p for p in PHONES if p in big]
    msgs = [SYS, {"role": "user", "content": "Summarise this chat:\n" + big}]
    c = run_turn(plugin, f"long paste ({len(big)} chars) first time", msgs, names, phs)
    msgs2 = msgs + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "And who spoke most?"}]
    run_turn(plugin, "long paste, next turn (history reused)", msgs2, names, phs)
    # the paste changes slightly (a dynamic line is prefixed/appended each call) -> field-level cache misses
    msgs3 = [SYS, {"role": "user", "content": "Summarise this chat:\n" + big + "\n[note: time 10:31:07]"}]
    run_turn(plugin, "long paste + 1 changed tail line", msgs3, names, phs)
    msgs4 = [SYS, {"role": "user", "content": "[note: time 10:31:42]\nSummarise this chat:\n" + big}]
    run_turn(plugin, "long paste + changed FIRST line", msgs4, names, phs)
    # same amount of text spread over many tool results (3 x 4k)
    parts = [chat_block(random.Random(40 + i), people, 40)[:4000] for i in range(3)]
    msgs5 = [SYS, {"role": "user", "content": "go"}] + [{"role": "tool", "tool_call_id": f"x{i}", "content": p} for i, p in enumerate(parts)]
    nm = [n for n in NAMES if n in flatten({"messages": msgs5})]; pp = [p for p in PHONES if p in flatten({"messages": msgs5})]
    run_turn(plugin, "3 tool results x ~4k chars", msgs5, nm, pp)

if "failclosed" in WANT:
    people = NAMES[:3]
    for fault in ("timeout", "garbage"):
        MODE["fault"] = fault
        plugin2 = build_plugin()
        plugin2._self_tested = True  # skip self-test; the fault is exercised on the request itself
        plugin2._redactor = plugin._redactor
        text = f"Please ring {people[0]} on {PHONES[0]} and tell {people[1]}. Unique-{fault}-{time.time()}"
        msgs = [SYS, {"role": "user", "content": text}]
        req = {"model": "claude-test", "messages": msgs}
        CALLS.clear()
        t = time.perf_counter(); res = plugin2.llm_request(req, **CLOUD); wall = time.perf_counter() - t
        out = flatten(res["request"])
        ok = (P.WITHHELD_MARKER in out) and not any(n in out for n in people) and PHONES[0] not in out and "Please ring" not in out
        print(f"[{LABEL}] fail-closed fault={fault:8s} wall={wall:5.1f}s blocked_and_nothing_original_sent={ok} reason={res.get('reason','')[:70]!r}", flush=True)
        MODE["fault"] = None
