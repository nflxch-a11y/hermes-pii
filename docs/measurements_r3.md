# Round 3 measurements (development set = set 1, 14 invented documents)

Interpreter: the Hermes eval venv (spaCy + Presidio). Harness: `hermes-pii-eval/run_eval.py`
(`PresidioRedactor("en", "en_core_web_sm", 0.4)`, second pass ON by default). Script for the extra
numbers: `scripts/measure_r3.py`. Local server `http://localhost:1235/v1`.

## Per-category results

| category | v0.3.0.dev1 (5f1b787) | r3, second pass OFF | r3, second pass ON (default) |
|---|---:|---:|---:|
| PERSON_NAME (redact) | 28/48 | 28/48 | **48/48** |
| must-redact total | 226/250 | 226/250 | **246/250** |
| AMOUNT (keep) | 163/165 | 165/165 | 165/165 |
| STORE_NAME (keep) | 18/20 | 20/20 | 20/20 |
| PRODUCT_NAME (keep) | 68/68 | 68/68 | 68/68 |
| DATE (keep) | 54/54 | 54/54 | 54/54 |
| TIME (keep) | 13/13 | 13/13 | 13/13 |
| REFERENCE_NUMBER (keep) | 18/19 | 19/19 | 19/19 |
| BUSINESS_PHONE (keep) | 8/8 | 8/8 | 8/8 |
| over-redactions (touching must-keep) | 15 (4) | 5 (0) | 5 (0) |

Remaining must-redact misses with the second pass ON: DRIVER_LICENCE 2 missed, ADDRESS 2 partial
(unchanged from v0.3.0.dev1; not in scope of this round).

## Model comparison (second pass ON, `name_llm_max_chars` 4000)

| model | PERSON_NAME | must-keep damaged | wall time, 14 docs | completion / reasoning tokens |
|---|---:|---:|---:|---:|
| local/qwen4-35b-a3b-reasoning (default) | 48/48 | 0 | 69.6 s (mean 4.97 s/doc) | 12,327 / 11,267 |
| qwen/qwen3.5-9b | 43/48 | 0 | 104.2 s (first doc 41.5 s incl. on-demand load) | 2,550 / 488 |

35b: 14 model calls, 11,904 prompt tokens, 0 retries. Request settings: `temperature` 0, `top_p` 1,
fixed `seed`, `response_format` json_schema (strict), `max_tokens` 6000 (the reasoning model spends
roughly 800 reasoning tokens per document before answering; 400 was too few).

## Chunk size

| setting | set 1 PERSON_NAME | set 1 calls | 100,000-char synthetic log |
|---|---:|---:|---:|
| max_chars 1500 | 48/48 | 17 | not run |
| max_chars 4000 (default) | 48/48 | 14 | 88.0 s, 26 calls, 63,271 prompt + 9,586 completion tokens; all 5 invented names masked, 3 person-like businesses kept |
| max_chars 8000 | not run | not run | 60.7 s, 13 calls, 58,214 prompt + 4,796 completion tokens; same output checks |

Default 4000: same recall as 1500 with fewer calls; 8000 is faster on the log but was not measured on
dense name lists, where long answers are the risk.

## Determinism

Two full harness runs of the final configuration (`results/r3_dev.json`, `results/r3_dev_run2.json`)
and a third run through `scripts/measure_r3.py` produced byte-identical redacted text for all 14 documents.
