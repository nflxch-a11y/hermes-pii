# Name second pass: speed (Dec 2026)

Measured on Bionic 1.2.6 with `local/qwen4-35b-a3b-reasoning`, invented data only.

## Thinking cannot be switched off on this model
`scripts/probe_thinking_switches.py` sends the same request with every switch we know of:

| field | result |
|---|---|
| `reasoning_effort: "none"` | HTTP 400 (Bionic maps it to `enable_thinking=false`, which conflicts with its default effort `high`) |
| `chat_template_kwargs.enable_thinking=false` | accepted, model still reasons, and more than with `minimal` |
| `thinking: {type: disabled}`, top-level `enable_thinking`, `reasoning: {effort: none}` | accepted, no effect |
| `minimal` / `low` | shortest reasoning available (the server serves `minimal` as `low`) |

## What made calls slow
Most chunks need 100-700 output tokens. Name-dense chunks (file listings, source code, contact tables) make the model
draft the whole answer in its reasoning first and need 1,600-2,300 tokens. The old first attempt was cut at 1500
(~9 s wasted) and then retried with the server default effort (`high`, cap 6000: another 9-17 s).

## Current behaviour (`names_llm.py`)
- First attempt: `reasoning_effort=minimal`, `max_tokens=3000` (`FIRST_ATTEMPT_MAX_TOKENS`).
- One retry on an unusable answer (truncated / not JSON): `reasoning_effort=low`, seed + 1, `max_tokens=3000`
  (`RETRY_MAX_TOKENS`). Never the server default effort, except after an HTTP 400 on the field (then the no-field
  POST gets the full budget, as before).
- Still unusable, timeout, HTTP error, bad JSON: `LocalNameModelUnavailable` -> the text is withheld (fail-closed).
- Per-chunk answer cache (`ANSWER_CACHE_ENTRIES` = 4096): key SHA-256(system prompt + chunk), value the parsed name
  lists; memory only, successful answers only, cleared when the loaded model changes. A text that changed only in
  its tail re-asks only the changed chunks; chunks of a text that failed elsewhere are kept for the next try.
  Name guards and masking still run on every use, so output is identical to an uncached run.
- Identical chunks inside one text are asked once. Up to `NAME_PASS_PARALLEL` (3) uncached chunks of one text are
  asked at the same time; the first failure (in chunk order) withholds the whole text and no new chunk is started.
- Log line per call: `attempt=first|retry`, `effort=...`, seconds, finish reason.

## Scripts (need the real server; invented data)
- `bench_turns.py <plugin_root> <label>`: per-turn local call counts, seconds, retries, name/phone leak counts,
  fail-closed on timeout and bad JSON.
- `bench_dense.py <plugin_root> <label>`: name-dense chunk sets; POSTs, retries, truncations per set.
- `mask_compare.py <plugin_root>`: placeholder count + hash of the masked output per dense text (compare two roots).
- `probe_thinking_switches.py`: the thinking-switch table above.
