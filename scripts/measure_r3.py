"""N5 measurements on the development set (set 1) and a synthetic 100k-character log.

Usage: <eval python> measure_r3.py set1 LABEL SECOND_PASS(0|1) MAX_CHARS [MODEL]
       <eval python> measure_r3.py log MAX_CHARS [MODEL]
       <eval python> measure_r3.py same A.json B.json
All synthetic text is invented. Writes JSON next to this script.
"""
import json
import os
import random
import re
import sys
import time

sys.dont_write_bytecode = True
OUT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(OUT)
PLUGIN = os.path.join(REPO_ROOT, "hermes_pii")
ROWS = re.compile(r"^\| (PERSON_NAME|AMOUNT|DATE|TIME|STORE_NAME|PRODUCT_NAME|REFERENCE_NUMBER|BUSINESS_PHONE\S*|ADDRESS|DRIVER_LICENCE) \|")


def redactor(second_pass, max_chars, model):
    sys.path.insert(0, PLUGIN)
    from hermes_pii.redactor import PresidioRedactor
    return PresidioRedactor("en", "en_core_web_sm", 0.4, name_second_pass=bool(second_pass),
                            name_llm_max_chars=max_chars, name_llm_model=model)


def set1(label, second_pass, max_chars, model=None):
    sys.path.insert(0, EVAL)
    import pii_scoring
    sys.path.remove(EVAL)
    gt = pii_scoring.load_ground_truth(EVAL)
    r = redactor(int(second_pass), int(max_chars), model)
    times = {}

    def progress(doc, secs, err):
        times[doc] = round(secs, 2)

    t0 = time.perf_counter()
    res = pii_scoring.evaluate(gt, r.redact, label=label, absorb_max=4, progress=progress)
    total = time.perf_counter() - t0
    summary = pii_scoring.markdown_summary(res, gt)
    rows = [line for line in summary.splitlines() if ROWS.match(line) or "total" in line.lower()[:40]]
    stats = r.name_stats
    print(f"== {label}: second_pass={second_pass} max_chars={max_chars} model={model or 'default'}")
    print("\n".join(rows))
    print(f"total {total:.1f}s; mean/doc {total / len(times):.2f}s; per doc {times}")
    print(f"name stats {stats}")
    with open(os.path.join(OUT, f"m_{label}.json"), "w", encoding="utf-8") as fh:
        json.dump({"rows": rows, "times": times, "stats": stats, "total_s": total,
                   "redacted_texts": res.get("redacted_texts")}, fh, ensure_ascii=False, indent=1)


def synthetic_log(n_chars=100_000, seed=7):
    rng = random.Random(seed)
    people = ["Ngaire Whitlock", "Farrukh Tashkentov", "Ilse Varga", "Tamsin Oduya", "Bao Linh Tran"]
    shops = ["Kettering & Vale Butchers", "Rosalind's Kitchen", "O'Dwyer Tyres"]
    lines, size, i = [], 0, 0
    while size < n_chars:
        i += 1
        ts = f"2031-05-{1 + i % 28:02d}T{i % 24:02d}:{i % 60:02d}:{(i * 7) % 60:02d}Z"
        kind = rng.random()
        if kind < 0.04:
            line = f"{ts} INFO  crm  ticket #{40000 + i} assigned to {rng.choice(people)} (queue=billing)"
        elif kind < 0.06:
            line = f"{ts} INFO  pos  order {i:06d} from {rng.choice(shops)} total ${rng.randint(5, 900)}.{rng.randint(0, 99):02d}"
        else:
            line = (f"{ts} {rng.choice(['DEBUG', 'INFO ', 'WARN '])} worker-{i % 8} job=sync batch={i} "
                    f"processed {rng.randint(1, 500)} items in {rng.random() * 3:.3f}s status=ok")
        lines.append(line)
        size += len(line) + 1
    return "\n".join(lines)[:n_chars]


def log(max_chars, model=None):
    text = synthetic_log()
    r = redactor(1, int(max_chars), model)
    t0 = time.perf_counter()
    out = r.redact(text)
    secs = time.perf_counter() - t0
    left = [p for p in ("Whitlock", "Tashkentov", "Varga", "Oduya", "Linh Tran") if p in out]
    kept = [s for s in ("Kettering & Vale Butchers", "Rosalind's Kitchen", "O'Dwyer Tyres") if s in out]
    print(f"== log {len(text)} chars max_chars={max_chars}: {secs:.1f}s; stats {r.name_stats}")
    print(f"names left visible: {left}; businesses kept: {kept}")


def same(a, b):
    ta = json.load(open(a, encoding="utf-8"))["redacted_texts"]
    tb = json.load(open(b, encoding="utf-8"))["redacted_texts"]
    diff = [d for d in ta if ta[d] != tb.get(d)]
    print(f"identical outputs: {not diff and set(ta) == set(tb)} ({len(ta)} docs; differing: {diff})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "set1":
        set1(*sys.argv[2:])
    elif cmd == "log":
        log(*sys.argv[2:])
    elif cmd == "totals":
        sys.path.insert(0, EVAL)
        import pii_scoring
        gt = pii_scoring.load_ground_truth(EVAL)
        for path in sys.argv[2:]:
            res = json.load(open(path, encoding="utf-8"))
            lines = pii_scoring.markdown_summary(res, gt).splitlines()
            print(os.path.basename(path), [l for l in lines if re.search(r"must|total|TOTAL|overall", l)][:6])
    else:
        same(*sys.argv[2:4])
