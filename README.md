# hermes-pii

Local PII redaction for Hermes Agent using Presidio and spaCy, with Australian identifiers and
addresses. Detection runs offline; no cloud service or LLM is used for detection. Redaction applies
only to requests that go to a **cloud** endpoint; local models receive the request unchanged.
This is not an anonymity guarantee.

## About this fork

This is a modified fork of [lukefx/hermes-pii](https://github.com/lukefx/hermes-pii) by Luca Simone (MIT).
This version is specifically tuned for Australian PII: it adds dedicated recognizers for TFN, ABN,
ACN, Medicare, BSB, AU bank accounts, driver licences, AU address formats and AU phone numbers,
all covered by automated tests that pass against the real offline detector.
Changes from the upstream version:

- Rewritten to a fail-closed, cloud-only core: local routes pass through unchanged, cloud routes
  redact user text and tool outputs, and detector failures block cloud turns instead of leaking text.
- Added Australian recognizers and data: TFN, ABN, ACN, Medicare, BSB, AU bank accounts,
  driver licences, AU addresses and AU phone numbers.
- System-prompt handling for the USER PROFILE and MEMORY blocks: profile-block removal with a
  known-string backstop, pattern-only masking of MEMORY, and withholding memory tool results on
  cloud routes.
- Memory-write guard (`pre_tool_call`): blocks writes containing card/bank/identity-document
  numbers, secrets or document-like content.
- Person-name second pass via a local model (temperature 0, fixed seed, JSON schema,
  fail-closed block messages in Traditional Chinese + English).
- Auxiliary-call guard for Hermes auxiliary LLM calls that bypass plugin hooks (titles,
  compression, vision, etc.), including stream-recovery paths, with an install-time self-check.
- Local model auto-selection from LM Studio's native loaded-model endpoint (no built-in model name).
- Version 0.2.0.dev1 → 0.6.0.dev1; expanded tests, docs and measurement scripts.

Known limitations include: images and other multimodal content are not analysed (name detection
is not a guarantee), auxiliary calls outside the guarded seams are not covered, and profile text
is only caught by exact match. See [Known gaps](#known-gaps) below.

## What this version changes: name second pass speed fix (Dec 2026)

Cloud replies were slow because name-dense text (file listings, source code, contact tables)
made the local name model use up its first 1500-token limit (about 9 s wasted) and then retry with
the server's default "high" reasoning effort and 6000 tokens (another 9–17 s). This version changes only how the
name second pass calls the local model; detection rules and masking are unchanged.

- **First attempt:** `reasoning_effort` `minimal` with `max_tokens` 3000
  (`FIRST_ATTEMPT_MAX_TOKENS`). On the tested local server, thinking cannot be switched off
  entirely, so `minimal` is the shortest setting that works.
- **One retry only:** on an unusable answer (truncated or not JSON), one retry at `low` effort,
  seed + 1, 3000 tokens (`RETRY_MAX_TOKENS`). No more fallback to the server default
  `high`/6000.
- **In-memory cache:** per-chunk answers are cached in memory only (`ANSWER_CACHE_ENTRIES` =
  4096, oldest dropped first). The key is a SHA-256 hash of prompt + chunk; the value is the
  model's parsed name lists for that chunk (so it does hold the names found, in memory). The chunk
  text itself is not stored, nothing is written to disk, only successful answers are kept, and
  the cache is cleared when the loaded model changes. Masking still runs on every use, so output is identical to an
  uncached run.
- **Parallel chunks:** up to 3 uncached chunks of one text are sent at the same time
  (`NAME_PASS_PARALLEL`).
- **Still fail-closed:** if the retry is also unusable, or on timeout, HTTP error or bad JSON,
  the whole text is withheld from the cloud model.

Details, measurements and benchmark scripts: [docs/name_pass_speed.md](docs/name_pass_speed.md).

**Known limitations of this version (not fixed):**

- **Chinese names are not masked.** In a test with invented names, names written in Chinese
  characters reached the cloud model unchanged. Phone numbers in the same text were still masked.
- **Names inside file names in a file listing are not masked** (for example
  `Invoice_Priya_Ramanathan_3.pdf` in an `ls -l` output). This was already the case before the
  speed fix.

## Installation

Install the default English model, `en_core_web_sm` 3.8.0, separately in the
Python environment used by Hermes before enabling the plugin. Hermes admits
named PyPI dependencies only; the model wheel is hosted on GitHub and cannot be
installed through the plugin dependency installer. Use the interpreter from
Hermes' managed environment (replace the path below):

```bash
uv pip install --python /path/to/hermes/environment/bin/python https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
/path/to/hermes/environment/bin/python -c "import spacy; spacy.load('en_core_web_sm')"
```

The plugin does not download models at runtime. If the model is missing, cloud-bound
text is **withheld** and known-cloud turns are **blocked** (see Failure policy).

For development:

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python "presidio-analyzer>=2.2,<3" "spacy>=3.8,<3.9" "tldextract>=5,<6" pytest
uv pip install --python .venv/bin/python https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
.venv/bin/python -m pytest -q
```

For the existing directory-plugin symlink in a Hermes profile, enable the plugin
through Hermes so dependency admission provisions its managed environment:

```bash
env -u UV_NATIVE_TLS UV_SYSTEM_CERTS=true hermes plugins enable hermes-pii
```

Restart Hermes after installing, updating code, or changing settings.

**Model licenses:** `en_core_web_sm` is MIT. The spaCy library has a separate license.

## Request flow

1. `pre_llm_call` prepares and self-tests one cached detector. It never analyzes or appends user
   text. If the turn is known to go to a cloud model and the detector is unusable, it blocks the turn.
2. `llm_request` checks the request's `base_url`:
   - **local** (`localhost`, `127.0.0.0/8`, `::1`, or a host in `local_hosts`): unchanged, no detector load;
   - **cloud** (anything else, including a missing or unparseable `base_url`): user text and tool
     outputs are redacted in a copy of the request, after the profile/memory steps below.
3. `llm_execution` redacts the request (including the profile steps) if the `llm_request` pass did
   not run for this plugin.
4. Original conversation history is unchanged.

## Settings

Settings live under `plugins.entries.hermes-pii.settings` and are read once at
registration. Restart Hermes after changing them.

| Key | Default | Purpose |
|---|---|---|
| `language` | `en` | Language supported by the selected model |
| `model_name` | `en_core_web_sm` | Installed model name or local model directory |
| `score_threshold` | `0.4` | Presidio detection threshold |
| `ner_entities` | `["PERSON"]` | spaCy entity types to redact (`PERSON`, `LOCATION`, `ORGANIZATION`) |
| `local_hosts` | `[]` | Extra hostnames/IPs/CIDRs treated as local (no redaction) |
| `redact_tool_outputs` | `true` | Also redact tool outputs on cloud routes |
| `strip_user_profile` | `true` | Cloud routes: remove the USER PROFILE block and withhold `USER.md` entry text anywhere in the request |
| `guard_memory_writes` | `true` | All routes: block `memory` writes holding card/bank/ID numbers, secrets or document content |

## What is redacted

Placeholders replace detected spans: `<PERSON>`, `<EMAIL_ADDRESS>`, `<PHONE_NUMBER>`,
`<AU_PHONE_NUMBER>`, `<AU_TFN>`, `<AU_ABN>`, `<AU_ACN>`, `<AU_MEDICARE>`, `<AU_BSB>`,
`<AU_BANK_ACCOUNT>`, `<AU_DRIVER_LICENCE>`, `<AU_ADDRESS>`, `<CREDIT_CARD>`, `<IBAN_CODE>`,
`<IP_ADDRESS>`.

Fields analysed on cloud routes:
- Chat Completions: `role: user` text; `role: tool` content (string or text parts).
- Anthropic Messages: user text blocks and `tool_result` content.
- Responses: string `input`, user input text, `function_call_output` / `*_call_output` output.
- Bedrock Converse: user text blocks and `toolResult` text.

Preserved unchanged: tool-call names and ids, schemas, images and other non-text parts, and the
system prompt apart from the profile/memory steps below. Assistant text and tool-call arguments are
not redacted by the detector, but known profile text in them is withheld.

Left unredacted on purpose: amounts, dates, times, store/brand/product names, invoice/receipt/order/
customer reference numbers, and 13/1300/1800 business numbers. ABNs and ACNs are always redacted,
including a merchant's. Details and trade-offs are in `docs/design.md`.

## User profile and memory on cloud routes

- **USER PROFILE block removed.** In every system-prompt field (Anthropic `system` string or text
  blocks, keeping `cache_control`; Chat `system`/`developer` messages; Responses `instructions` and
  `system`/`developer` input items) the whole block — separators, header, usage line and entries — is
  replaced by the fixed line `[hermes-pii: user profile withheld on cloud routes]`.
- **Known-string backstop.** `USER.md` (in `$HERMES_HOME/memories`, resolved with the host helper) is
  read locally and split into entries like the host does. Any whole short entry (< 12 characters) or
  any 12-character run of a longer entry found anywhere in the request — system prompt, user text,
  assistant text, tool outputs, tool-call arguments — becomes `[hermes-pii: profile text withheld]`.
  Matching is exact and case-sensitive (Chinese works). If `USER.md` exists but cannot be read, the
  whole system prompt is withheld; if the scrub itself fails, all text is withheld.
- **MEMORY block** stays, but its entries go through the detector in pattern-only mode (e-mail,
  phones, cards, IBAN, IP, all `AU_*` types; no NER), so tool and skill names are not damaged.
- **`memory` tool results** (which echo entry text) are replaced by
  `[hermes-pii: memory tool result withheld on cloud routes — the write status is: ok|error|unknown]`.

## Memory-write guard (all routes)

A `pre_tool_call` hook blocks `memory` tool writes (`add`, `patch`, `replace`; never `remove`) whose
text contains a credit card, IBAN, AU bank account, BSB, TFN, Medicare, driver licence, ABN/ACN,
a labelled passport or ID number, a labelled password/PIN/API key/token/secret, or looks like a
pasted document (more than 3 lines, more than 400 characters, or 3+ currency amounts). The block
message names the category only and restates the rule in English and Traditional Chinese. If the
check cannot run, the write is blocked. Background-review forks write through the same tool path.

## Failure policy (fail-closed)

- A detector, import, model or self-test error on a cloud route replaces the affected text with
  `[hermes-pii: content withheld — PII detection failed]`. An unexpected error withholds all user
  text and tool outputs in the request. The original text is not sent.
- `pre_llm_call` blocks the turn with an explanation when the route is known to be cloud and the
  detector cannot start. If the route cannot be determined it does not block; withholding still applies.
- Local routes are never blocked or withheld.
- Warnings contain only the exception class, never input, exception messages, or tracebacks.

## Escape hatch: every cloud message is blocked or withheld

This means the detector cannot start (usually the spaCy model is missing). Options:

1. Install the model into the Hermes environment (see Installation) and restart Hermes.
2. Switch to a local model (for example `http://localhost:1235/v1`); local routes are unaffected.
3. Disable the plugin and restart Hermes:

   ```bash
   hermes plugins disable hermes-pii
   ```

## Known gaps

The host sends requests unmodified if its own middleware pass fails or times out (the
`llm_execution` backstop covers this only when execution middleware still runs); `safe_worker`
mode skips middleware; auxiliary calls that bypass middleware are not covered; images and other
multimodal content are not analysed. Use only synthetic data for development and smoke tests.
Profile text is only caught when it is in the system-prompt block or matches `USER.md` verbatim
(paraphrases are not caught). Memory edits made outside the `memory` tool (for example the
host's own UI or a hand edit of `USER.md`/`MEMORY.md`) bypass the write guard.
Identity-document formats from countries other than Australia are not specifically recognised:
the Australian recognizers (TFN, ABN, ACN, Medicare, BSB, AU bank accounts, driver licences,
AU addresses, AU phone numbers) cover AU-specific patterns only. Non-AU identifier formats
are handled only by generic Presidio/spaCy recognizers and may be missed or misclassified.
Person names written in Chinese characters are not masked, and names inside file names in a
file listing are not masked (see the speed-fix section above).

## Verification

```bash
.venv/bin/python -m pytest -q
hermes plugins validate . --json
```

Tests cover offline detection of every Australian format, false-positive guards, local passthrough,
cloud redaction of each request shape and tool output, fail-closed behaviour, the pre-call block,
cache determinism, long-text chunking, and log hygiene. Socket connections are forbidden during
redaction tests. No remote LLM is contacted.

## Person-name second pass (0.4)

On cloud routes the first-pass output is sent to a **local** OpenAI-compatible model, which lists
the name-like strings still visible as person / business / product / place / other. Only `person`
strings that are literal substrings, contain no digits or placeholders, and are not part of a
business or product name are masked (all case-insensitive, token-bounded occurrences; given-name
or surname parts only when they stand alone, e.g. `Hi Bao,`). Requests use `temperature` 0, a fixed
`seed` and a strict JSON schema. Settings:

| setting | default | meaning |
|---|---|---|
| `name_second_pass` | `true` | enable the second pass |
| `name_llm_base_url` | `http://localhost:1235/v1` | must be loopback or in `local_hosts`; anything else is refused |
| `name_llm_model` | `""` (auto) | empty/`auto`: the model currently **loaded** on LM Studio, asked via `/api/v0/models` (see [docs/auto_model.md](docs/auto_model.md)); a model id pins it |
| `name_llm_timeout_s` | `120` | per request |
| `name_llm_max_chars` | `4000` | chunk size (line boundaries) |

Fail-closed: if the local server is not reachable, times out, returns an HTTP error, lacks the model,
or returns unparseable output after one retry, the affected text is withheld, and `pre_llm_call`
blocks cloud turns with a message (Traditional Chinese, then English) that names the reason and the
two ways out: switch to the local model, or `hermes plugins disable hermes-pii`. Start the local model
service and load the model to continue. Local routes are never blocked and never call the model; the
MEMORY block and the memory-write guard stay pattern-only. Measured cost: about 5 s per short document
and 88 s for a 100,000-character log on the development machine.

## Local model auto-selection (0.6)

The plugin has no built-in model name. For the name second pass, and for auxiliary calls Hermes sends
to the same LM Studio server, it uses the model that is **loaded** right now. It reads this from
LM Studio's native `GET /api/v0/models`, not from `/v1/models`, which lists every downloaded model.

- Eligible models are loaded `llm`/`vlm` entries. `model-extension-pack` helpers, embeddings and models
  loaded with less than 16384 tokens of context are excluded.
- Tie-break order: a `vlm` for requests with images, then the request's own model or the Hermes main
  model, then the largest context, then the id.
- If no suitable model is loaded or the query fails, cloud turns are blocked (reason
  `no_model_loaded` or the transport code) and text bound for the cloud is withheld.
- Setting `aux_auto_model` (default true) controls the auxiliary-call model rewrite. `config.yaml`
  needs no change.

Full rule and rationale: [docs/auto_model.md](docs/auto_model.md).

## Auxiliary-call guard (0.5)

Details: [docs/aux_guard.md](docs/aux_guard.md). Setting: `guard_auxiliary_calls` (default true).

- **What is guarded:** Hermes auxiliary LLM calls (titles, compression, approval, vision, review, MCP,
  session search, web extraction, cache warming, plugin side questions/forks, kanban estimates, MoA
  aggregation), which never reach plugin hooks or middleware. The plugin wraps the per-attempt seams in
  `agent.auxiliary_client` and `agent.auxiliary_stream_recovery._open`. Local destinations pass
  unchanged; anything else gets images withheld and all text of all roles redacted with the same
  pipeline as the main cloud path, including the person-name second pass. If redaction or the local
  name model fails, the text is withheld, never sent.
- **If the guard cannot be installed** (seam missing, signature changed, self-check failed, wrappers
  replaced later): `aux_guard_status()` reports `failed:<reason>`, the install is retried on the next
  turn, and turns on a known cloud route are blocked with a Traditional Chinese + English message.
  Local and unknown routes are not blocked.
- **After a Hermes update:** run `scripts/aux_probe.py` with the plugin's runtime interpreter and check
  that the status is `installed`, every row shows 0/5 raw PII and no image bytes at the cloud stand-in,
  and local requests are byte-identical. Also read docs/aux_guard.md "What to check after a Hermes
  update" for changes the self-check cannot notice (new direct `create` calls).
