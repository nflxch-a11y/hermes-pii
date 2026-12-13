# Design

## Responsibilities

- Users provision the default English spaCy model in the Hermes environment.
- Registration only installs callbacks; it does not import spaCy or load models.
- `routing.py` classifies the provider `base_url` as local or cloud.
- `pre_llm_call` prepares and self-tests the detector, without analyzing or appending user text,
  and blocks the turn when the route is known to be cloud and the detector is unusable.
- `llm_request` rewrites a provider-bound copy using an explicit field whitelist (user text and
  tool outputs) on cloud routes only.
- `llm_execution` is a backstop: if the request trace shows the `llm_request` pass did not run for
  this plugin (host-side middleware failure), it redacts the request before calling the provider.
- `PresidioRedactor` owns offline detection, chunking, false-positive filters and serialized inference.
- `au_recognizers.py` / `au_data.py` hold the Australian recognizers and word lists.
- `cache.py` holds a bounded LRU of redaction results keyed by SHA-256 of (settings, text).
- `masking.py` replaces full overlapping-span unions with entity-type placeholders.
- `sysprompt.py` finds the host's MEMORY / USER PROFILE blocks and maps system-prompt fields (S1, S3).
- `profile.py` reads `USER.md` and withholds known profile text anywhere in a request (S2).
- `toolmap.py` maps tool results to tool names and withholds `memory` tool results (S4).
- `memory_guard.py` (+ `secret_patterns.py`) is the memory-write guard behind `pre_tool_call` (S5).

## Routing (R2)

Local = the `base_url` host is `localhost`, any `127.0.0.0/8` address, `::1`, or a host/IP/CIDR in
`local_hosts`. Everything else is cloud, including a missing, empty, or unparseable `base_url`.
Local requests are returned as the same object (byte-for-byte unchanged); the detector is not loaded.

`pre_llm_call` does not receive `base_url`, so the route for a turn is resolved in this order:
1. the route last seen by `llm_request` for the same session (if the model has not changed);
2. the route last seen for the same model name in any session;
3. the configured `model` section (`base_url`, a named provider's `base_url`, or a known cloud
   provider name), only when the configured model matches the turn's model.

If none applies, the route is **unknown**: the hook does not block (blocking could stop a local
user whose detector is broken). The `llm_request` withhold layer is the authoritative guarantee.

## Failure policy (R1, fail-closed)

- Any error while redacting one text field replaces that field with
  `[hermes-pii: content withheld — PII detection failed]`.
- An error outside per-field handling withholds every redactable field (user text, and tool outputs
  when `redact_tool_outputs` is on). If even that fails, `messages`/`input` are replaced by one
  user message containing only the marker. `llm_request` never raises: a raise would make the host
  send the request unmodified.
- After loading, the detector must redact a synthetic sample (e-mail + AU mobile); otherwise it is
  treated as failed (`SelfTestFailed`).
- Within one request, a failed initialisation is not retried per field; the next request retries.
- Middleware `reason` says `passthrough-local`, `redacted`, or `withheld N of M`.
- Warnings contain only the exception class, never input, exception messages, or tracebacks.
- Failed redactions are never cached.

## Determinism and performance (R3)

History is re-sent on every request. Each text field is looked up in a bounded in-memory LRU
(2048 entries / 32M characters) keyed by SHA-256 of (language, model, threshold, NER entities,
rules version, text). Detection is deterministic and overlap resolution ranks by
(structured type, score, type name), so placeholders are stable and provider prompt caching works.
Texts longer than 100,000 characters (or the model's `max_length`) are split on line boundaries,
then whitespace, then hard boundaries, analysed per chunk, and concatenated.

## Australian recognizers and false-positive guards (R4, R5)

Presidio's `AuAbn/AuAcn/AuTfn/AuMedicare` recognizers were evaluated and replaced: they accept only
space separators, no 8-digit TFNs or Medicare IRN suffixes, cannot separate TFN from ACN, and turn
any checksum-valid digit run into a 1.0-score hit with no negative context. The replacements use
explicit digit boundaries, checksums, and the closest preceding label. Choices:

- ABN: always redacted when the checksum validates (spaced 2-3-3-3 or 11 plain digits), unless the
  closest label is an invoice/order/reference-type label.
- TFN and ACN (same 3-3-3 layout): require a `TFN`/`ACN` label and the checksum.
- Medicare: spaced 4-5-1 with checksum needs no label; unspaced needs a `Medicare` label.
- BSB needs a `BSB` label, or a `xxx-xxx` directly followed by an account number.
- Bank account (6-10 digits) needs an account label (`Account`, `Acc No`, `A/C`, ...).
- Driver licence needs a licence label (`licence`, `license`, `DL`, `Lic No`, ...).
- 13 xx xx, 1300 and 1800 numbers are business numbers and are left unredacted.
- spaCy `ORGANIZATION`/`LOCATION` are off by default (`ner_entities: [PERSON]`); addresses come from
  the address recognizer. PERSON spans are dropped for code identifiers, paths, brand/document
  words (one list in `au_data.py`), ALL-CAPS product lines, and lines with prices unless a person
  cue (Mr, Name:, Served by, ...) precedes the span.
- Invoice, receipt, order and customer reference numbers are not redacted.
- PERSON also comes from a rule-based recognizer: names after labels (`Customer:`, `Patient:`,
  `Bill to:`, `Served by:`, `Cashier`, ... with or without a colon, column layouts, lists and rows
  under a label) and after titles (Mr, Mrs, Ms, Miss, Mx, Dr). spaCy is also run on a same-length
  title-cased copy of ALL-CAPS lines; those names are kept only after a person cue or directly
  above an address. Brand, document and stop words never start a label-driven name.
- Medicare accepts any grouping of the 10 digits plus an optional IRN (unlabelled only when grouped
  or 11 digits); a checksum-valid ABN wins an unlabelled 11-digit collision.
- ABN accepts any whitespace/hyphen grouping of 11 digits with a valid checksum, or any 11 digits
  directly after an `ABN` label.
- A street line with an unknown street type is an address only when a `SUBURB STATE POSTCODE`
  follows it (same line after a comma, or the next line); the line above (e.g. a store name) is
  never included.

## User profile and memory (S1-S4, cloud routes only)

Order inside the cloud pass: S4 (memory tool results) -> S1/S3 per system-prompt text field ->
S2 deep scrub of the whole request -> the existing field redaction (user text, tool outputs).

- S1 block boundary: the header regex accepts the 46 x `═` separators as optional. The usage line
  `[NN% — current/limit chars]` holds the exact length of the joined entries; the block ends there
  if that position is the end of the text or a blank line. Otherwise (format change, edited block)
  it ends at the next separator line or the next blank line followed by a known host part
  (`Active Hermes profile`, `Conversation started:`, `## `, ...), else at the end of the text.
  The block is replaced by one fixed line, so output is deterministic for prompt caching.
- S2 fragment definition: entries split on `\n§\n` and stripped as the host does. Short entries
  (< 12 code points) match whole; when they start/end with an ASCII letter/digit the hit must not
  be glued to more ASCII letters/digits. Long entries contribute every 12-code-point window that
  holds at least 4 letters/digits/CJK characters; overlapping/touching hits merge and the merged span
  is trimmed of surrounding whitespace before replacement. Exact, case-sensitive, no Unicode
  normalisation. Strings under protocol keys (ids, roles, names, types, binary data) and tool
  schemas are skipped; JSON tool-call arguments are parsed and every string inside is scrubbed.
  `USER.md` is re-read when its path, mtime or size changes; results are cached by SHA-256.
- S2 failure policy: `USER.md` exists but cannot be read (permissions, invalid UTF-8, directory)
  -> every system-prompt text becomes `WITHHELD_MARKER`; the scrub raises -> every free-text string
  becomes `WITHHELD_MARKER`. Both are reported in the middleware `reason`. A missing file means
  there is nothing to scrub. `strip_user_profile: false` turns off S1 and S2.
- S3: MEMORY block entries (header and usage line kept) go through `PresidioRedactor(...,
  patterns_only=True)`: same pattern recognizers, `AuPiiRecognizer(include_person=False)`, no
  `SpacyRecognizer`, no ALL-CAPS PERSON pass; the spaCy pipeline of the main detector is shared.
  If it fails, the block's entries become `WITHHELD_MARKER`.
- S4: status is `ok`/`error` only from a top-level JSON boolean `success`, else `unknown`. Results
  whose call id cannot be mapped get ordinary tool-output redaction plus S2.

## Memory-write guard (S5, all routes)

`pre_tool_call` receives `tool_name`, `args`, `task_id`, `session_id`, `tool_call_id`, `turn_id`,
`api_request_id`, `middleware_trace`, `conversation_id` (hermes_cli/plugins.py). For `memory` it
checks `content`/`new_text` of every non-`remove` operation (batch `operations`, a JSON-string
`operations`, or the legacy single-action form). Heuristics live in `memory_guard.py` and
`secret_patterns.py`: labelled secrets, document shape (> 3 lines, > 400 chars, >= 3 currency
amounts), then pattern-only identifiers (card, IBAN, AU bank account, BSB, TFN, Medicare, driver
licence, ABN, ACN). Uninterpretable `operations` or a detector failure blocks the write and names
only the exception class.

Host verification (read-only, agent payload): the agent loop runs `_dispatch_pre_tool_call_hooks`
before resolving the inline `memory` executor in both the concurrent path
(`agent_runtime_helpers.invoke_tool` -> `_pre_tool_block_message`, then
`resolve_invoke_tool_executor`) and the sequential path (`tool_executor._dispatch_authorized_once`
-> `_pre_tool_block`); `tools/calls.py` covers registry dispatch. Background-review forks are
`AIAgent` instances running `run_conversation` under a thread tool whitelist that is checked inside
the same `pre_tool_call` directive function before plugin hooks run, so the hook fires for their
memory writes too. `pre_tool_call` is fail-closed on timeout (default 30 s), which also covers a
slow first detector load. Not covered: writes that do not go through the `memory` tool
(`agent/learning_mutations.py` edits, hand edits).

## Contracts retained

- The preparation hook returns `None` or a block directive; returning text would append it to the prompt.
- Middleware returns `{"request": ...}` without changing original history.
- Protocol keys, roles, tool names, call IDs, schemas and non-text parts are preserved. System
  prompts, instructions, assistant messages and tool-call arguments are preserved except for the
  S1-S3 changes and S2 profile-text replacement on cloud routes.
- `PresidioRedactor(language, model_name, score_threshold)` and `.redact(text) -> str` are stable.
- Invalid detector offsets raise; overlapping spans are fully covered.
- No presidio-anonymizer dependency.

## Residual gaps (cannot be closed by this plugin)

- If the host's own middleware pass raises or times out, the host sends the request unmodified.
  The `llm_execution` backstop covers this only when the host still runs execution middleware.
- `safe_worker` mode skips request middleware and hooks; whether execution middleware still runs
  there was not verified.
- Auxiliary calls (titling, compression, memory, background review) that bypass the main request
  middleware are not covered.
- Images, audio and other non-text parts are sent unchanged. Bedrock `json` tool-result blocks are
  not analysed.
- `pre_llm_call` cannot always know the route; then only the withhold layer applies.
- Detection is statistical: names and free-form addresses can be missed.
- S2 only catches profile text that matches `USER.md` verbatim (12-character runs); paraphrases,
  translations, or text that differs in case or Unicode normalisation are not caught. Generic
  12-character runs shared with a profile entry are also masked (over-masking).
- The MEMORY block is pattern-redacted only; free-text personal facts in it are sent.
- Memory writes that bypass the `memory` tool are not guarded.

## Person-name second pass (0.4)

- Pipeline: first pass (Presidio + AU recognizers + N3 guards in `guards.py`) -> `names_llm.NameSecondPass`
  on the masked output -> `<PERSON>` for accepted names. Pattern-only mode never builds the second pass.
- N3 guards: no numeric recognizer may cross a decimal amount, a currency, a gap of two or more spaces or
  a tab, or continue an alphanumeric reference code; PERSON spans followed (single-spaced) by a trade word
  (`X & Y Butchers`, `Given's Kitchen`, `Surname Family Bakery`, `O'Surname Tyres`) or a product noun
  (`<Name> apples`) are dropped. The same guards veto second-pass masks.
- The model must answer `{"person": [...], "business": [...], "product": [...], "place": [...], "other": [...]}`
  (JSON lists of strings, enforced with `response_format` json_schema). Non-person strings become protected
  spans. Chunks with no alphabetic token outside placeholders are skipped.
- Errors raise `LocalNameModelUnavailable(reason)` with reason in not_local / unreachable / timeout /
  http_error / model_missing / bad_output / no_model_loaded; the plugin withholds the text (existing
  marker path) and logs only the reason code. `pre_llm_call` runs a 2 s health check on non-local routes.
- Model (0.6): no built-in model name. With `name_llm_model` empty/`auto` (default), every request uses
  the model currently LOADED on LM Studio (`GET /api/v0/models`, list reused at most 2 s, health
  check always fresh). The selection rule and failure table are in [auto_model.md](auto_model.md). No
  suitable loaded model gives `no_model_loaded`, which is fail-closed like every other reason.
- The endpoint is validated with `routing.is_local_base_url` at construction and before every request;
  proxies are bypassed. Cache keys include the second-pass settings and RULES_VERSION.

### Evaluation-only environment overrides

Read once when `PresidioRedactor` is constructed; meant for the external harness, which calls
`PresidioRedactor("en", "en_core_web_sm", 0.4)` with the second pass ON by default.

| variable | effect |
|---|---|
| `HERMES_PII_NAME_SECOND_PASS=0\|1` | turn the second pass off/on when the constructor argument is not given |
| `HERMES_PII_SPACY_MODEL=<installed model>` | replaces the positional spaCy model name |
| `HERMES_PII_NAME_LLM_MODEL=<model id>` | pins the local model id when the setting/argument is empty (otherwise auto-selection) |

The test suite sets `HERMES_PII_NAME_SECOND_PASS=0` and replaces the HTTP client with a fake, so no
test needs the local server.

## Auxiliary-call guard (0.5)

Full design: [aux_guard.md](aux_guard.md).

- **Guarded:** auxiliary LLM calls, at the per-attempt seams `_relay_sync_completion`,
  `_relay_async_completion`, `_relay_sync_stream` (`agent.auxiliary_client`) and
  `agent.auxiliary_stream_recovery._open` (which has a MoA/Codex direct-create branch). Per attempt:
  local destination -> identity; anything else -> media withheld, `_protect_request`, and every text
  field through `_redact_text` (first pass + local-model name second pass); failures withhold.
- **Guard not installed:** status `failed:<reason>`; `pre_llm_call` retries the install and blocks
  known-cloud turns first, before the detector-readiness and name-model health checks. Local and
  unknown routes are not blocked. `guard_auxiliary_calls: false` disables the guard and this block.
- **After a Hermes update:** run `scripts/aux_probe.py`; confirm status `installed` and a clean table.
  The self-check catches renamed/re-shaped seams but not new send paths that bypass all of them.
- The plugin also records its detector import path at `register()` (`find_spec`, no import) and
  restores it before the lazy detector import, because a host `sys.path` rewrite was observed in the
  probe process (see aux_guard.md).

## Future work

- Recording HTTP-provider tests across streaming and auxiliary paths.
- Larger synthetic AU receipt/bill benchmark for PERSON recall and false positives.
