"""Probe Bionic /v1/chat/completions: which request fields really switch thinking off. Fake data only."""
import json, os, sys, time, urllib.request, urllib.error
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hermes_pii import names_llm as N

TEXT = """Hi Priya Ramanathan,
Thanks for your call yesterday. Please phone Marcus O'Sullivan on <PHONE_NUMBER> or email Delia Whitcombe.
Invoice for Harbourview Plumbing, 14 Jarrah Lane. Signed, Tomasz Wrobel"""
MODEL = "local/qwen4-35b-a3b-reasoning"
BASE = "http://localhost:1235/v1/chat/completions"

def body(extra, max_tokens=1500):
    b = {"model": MODEL, "temperature": 0, "top_p": 1, "seed": 1, "stream": False, "max_tokens": max_tokens,
         "messages": [{"role": "system", "content": N.SYSTEM_PROMPT},
                      {"role": "user", "content": "TEXT:\n<<<\n" + TEXT + "\n>>>"}],
         "response_format": {"type": "json_schema", "json_schema": {"name": "names", "strict": True, "schema": N.SCHEMA}}}
    b.update(extra)
    return b

VARIANTS = {
    "effort=minimal (current)": {"reasoning_effort": "minimal"},
    "effort=low": {"reasoning_effort": "low"},
    "effort=none": {"reasoning_effort": "none"},
    "ctk enable_thinking=false": {"chat_template_kwargs": {"enable_thinking": False}},
    "ctk false + effort=minimal": {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "minimal"},
    "ctk false + effort=low": {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"},
    "thinking:{type:disabled}": {"thinking": {"type": "disabled"}},
    "enable_thinking=false (top)": {"enable_thinking": False},
    "reasoning:{effort:none}": {"reasoning": {"effort": "none"}},
    "no field (default)": {},
}
for name, extra in VARIANTS.items():
    for rep in range(2):
        t = time.perf_counter()
        try:
            req = urllib.request.Request(BASE, json.dumps(body(extra)).encode(), {"Content-Type": "application/json"})
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=120) as r:
                out = json.loads(r.read())
            ch = out["choices"][0]
            u = out.get("usage", {})
            det = (u.get("completion_tokens_details") or {})
            try:
                parsed = N.parse_answer(ch["message"].get("content") or "")
                persons = len(parsed["person"])
            except Exception:
                persons = "bad_json"
            has_rc = bool(ch["message"].get("reasoning_content") or ch["message"].get("reasoning"))
            print(f"{name:32s} rep{rep} {time.perf_counter()-t:5.1f}s finish={ch.get('finish_reason')} comp={u.get('completion_tokens')} "
                  f"reasoning={det.get('reasoning_tokens')} has_reasoning_text={has_rc} persons={persons}")
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:160].replace("\n", " ")
            print(f"{name:32s} rep{rep} HTTP {e.code} {msg}")
            break
        except Exception as e:
            print(f"{name:32s} rep{rep} ERR {type(e).__name__}")
            break
