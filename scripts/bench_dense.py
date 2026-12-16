"""Name-dense invented chunks (file lists, code, contacts, Chinese docs, catalogue) through NameSecondPass against the REAL
local server. Prints POST counts, seconds, retries, truncations per chunk set; text is never printed.
Usage: python -I bench_dense.py <plugin_root> <label>"""
import json, os, random, sys, time
sys.dont_write_bytecode = True
ROOT = os.path.abspath(sys.argv[1]); LABEL = sys.argv[2]
sys.path.insert(0, ROOT)
from hermes_pii import names_llm as N

G = ["Priya", "Marcus", "Delia", "Tomasz", "Aroha", "Linh", "Declan", "Sunita", "Jorge", "Freya", "Callum", "Mei", "Oskar", "Noor", "Ines", "Bram", "Kofi", "Yuki", "Rhea", "Hugo"]
S = ["Ramanathan", "O'Sullivan", "Whitcombe", "Wrobel", "Tipene", "Nguyen", "Fairweather", "Kapoor", "Almeida", "Lindqvist", "Redfern", "Tan", "Berg", "Hassan", "Rossi", "Visser", "Mensah", "Sato", "Iyer", "Dubois"]
SHOPS = ["Harbourview Plumbing", "Smith & Lee Butchers", "Maria's Kitchen", "Doyle Family Bakery", "O'Neill Tyres", "Jarrah Lane Pharmacy"]
rng = random.Random(5)
def contacts(n): return "\n".join(f"{G[rng.randrange(20)]} {S[rng.randrange(20)]}\t04{rng.randint(10,99)} {rng.randint(100,999)} {rng.randint(100,999)}\t{rng.choice(SHOPS)}" for _ in range(n))
def code(n):
    return "\n".join(rng.choice([f"def handle_{S[rng.randrange(20)].lower()}_{i}(session_key, tool_defs):", f"    return LoadedModelSelector(base_url, ttl_s={i})",
                                 f"    logger.info('check_fn %s returned False', '{G[rng.randrange(20)].lower()}_check')", f"# TODO({G[rng.randrange(20)]}): retry when MODEL_QUERY_TTL_S expires"]) for i in range(n))
def filelist(n):
    return "\n".join(f"-rw-r--r--  1 demo  staff  {rng.randint(100,99999):>7} Dec {rng.randint(1,15):2d} 10:{rng.randint(10,59)} {rng.choice(['報告','發票','Invoice','Statement','Notes','Resume'])}_{G[rng.randrange(20)]}_{S[rng.randrange(20)]}_{i}.{rng.choice(['pdf','docx','xlsx','png'])}" for i in range(n))
def zhdoc(n):
    t = ["第{i}章 檔案整理流程：先盤點、再分類、最後把候選檔案搬到待刪資料夾。", "負責人：{g} {s}，聯絡電話 04{a} {b} {c}。", "附件清單：報告_{i}.pdf、發票_{i}.xlsx、會議紀錄_{i}.docx。"]
    return "\n".join(rng.choice(t).format(i=i, g=G[rng.randrange(20)], s=S[rng.randrange(20)], a=rng.randint(10,99), b=rng.randint(100,999), c=rng.randint(100,999)) for i in range(n))

KINDS = {"file_list": filelist, "code": code, "contacts": contacts, "zh_doc": zhdoc}
sets = [(k, fn(n)[:4000]) for k, fn in KINDS.items() for n in (40, 60, 80)]       # 12 single-chunk samples
big = [("12k_file_list(3 chunks)", filelist(240)[:12000]), ("12k_code(3 chunks)", code(300)[:12000])]

POSTS = []
orig = N._http_json
def spy(url, body=None, timeout=None):
    if body is None or "chat/completions" not in url:
        return orig(url, body, timeout)
    t = time.perf_counter(); out = orig(url, body, timeout); ch = out["choices"][0]
    POSTS.append({"effort": body.get("reasoning_effort", "default"), "cap": body["max_tokens"], "s": time.perf_counter() - t,
                  "finish": ch["finish_reason"], "comp": (out.get("usage") or {}).get("completion_tokens")})
    return out
N._http_json = spy

tot_posts = tot_s = trunc = high = 0
for name, text in sets + big:
    POSTS.clear()
    sp = N.NameSecondPass(N.LocalNameClient(), max_chars=4000)
    t = time.perf_counter()
    try:
        sp.apply(text); res = "ok"
    except N.LocalNameModelUnavailable as e:
        res = "BLOCKED:" + e.reason
    wall = time.perf_counter() - t
    tot_posts += len(POSTS); tot_s += wall; trunc += sum(p["finish"] == "length" for p in POSTS); high += sum(p["effort"] == "default" for p in POSTS)
    print(f"[{LABEL}] {name:24s} posts={len(POSTS)} retries={sp.stats['thinking_fallbacks']} truncated={sum(p['finish']=='length' for p in POSTS)} "
          f"caps={sorted({p['cap'] for p in POSTS})} efforts={sorted({p['effort'] for p in POSTS})} wall={wall:5.1f}s slowest_post={max(p['s'] for p in POSTS):5.1f}s {res}", flush=True)
print(f"[{LABEL}] TOTAL posts={tot_posts} wall={tot_s:.1f}s truncated={trunc} default(high)-effort posts={high}")
