"""Masking output of NameSecondPass on invented dense texts: prints per-text placeholder count and a hash (no text).
Usage: python -I mask_compare.py <plugin_root>"""
import hashlib, os, sys
sys.dont_write_bytecode = True
ROOT = os.path.abspath(sys.argv[1]); sys.path.insert(0, ROOT)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_dense.py")).read()
head = src.split("POSTS = []")[0].replace("ROOT = os.path.abspath(sys.argv[1]); LABEL = sys.argv[2]", "LABEL = 'x'")
exec(head)
for name, text in sets + big:
    out = N.NameSecondPass(N.LocalNameClient(), max_chars=4000).apply(text)
    print(name, out.count("<PERSON>"), hashlib.sha256(out.encode()).hexdigest()[:12], flush=True)
