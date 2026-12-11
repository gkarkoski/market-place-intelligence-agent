# Phase 3 — Read Tools and Agent Loop

## Components and contracts

The [application service](../src/marketplace_agent/application/agent/service.py) accepts a typed request and returns a typed result. The [public request, scope, budget, analysis, evidence and trace contracts](../src/marketplace_agent/application/agent/contracts.py) are Python dataclasses. The [read port](../src/marketplace_agent/application/interfaces/investigation_reads.py) extends the marketplace repository with cohort and conversation projections. Its [SQLite implementation](../src/marketplace_agent/infrastructure/persistence/investigation_reads.py) takes an already-open connection. The [tool registry and executor](../src/marketplace_agent/application/tools/marketplace.py) define the authorized tools, validate their arguments and produce bounded results. [The CLI](../src/marketplace_agent/investigation_cli.py) composes the dependencies. [The fake scripts](../src/marketplace_agent/investigation_demo.py) supply deterministic provider turns and leave data retrieval to the tools.

```mermaid
flowchart LR
    CLI --> S[InvestigationService]
    S --> P[LlmProvider]
    S --> T[ToolRegistry and ToolExecutor]
    T --> R[InvestigationReader]
    R --> D[(Read-only SQLite)]
    S --> O[Analysis, evidence, counters and trace]
    S -->|Phase 5.1 terminal snapshot| H[(Separate SQLite history)]
    T -->|Phase 5.2 optional read| H
```

The read `Protocol` serves the same architectural purpose as a repository interface injected into a .NET application service. The protocol is structural, so a compatible test double can implement its methods without inheriting from an infrastructure base class. The CLI acts as the composition root. The SQLite adapter applies explicit SQL projections as one might do with dedicated EF Core read projections or parameterized SQL, selecting exactly the fields and aggregate populations the use case needs.

## Scope and schemas

The application reads the dataset receipt and the requested listing before provider initialization. The fixed scope contains the listing, seller, category, family, condition, region, analysis window, UTC cutoff, response SLA and comparable sample minimum. Scoped listing projection uses the listing already read for authorization. The tool trace reports this as an executed projection. The initial authorization lookup has separate scope events. Runtime reads do not depend on the evaluation file.

The input schema for each tool below is `{"type":"object","properties":{},"additionalProperties":false}` except for the conversation tool.

| Tool | Authorized projection |
|---|---|
| `get_listing` | Scoped listing attributes in BRL cents, title up to 160 characters and description up to 480, with explicit truncation flags |
| `get_listing_metrics` | Single-listing views, contact and reply statistics, observed sales and coverage for the fixed window |
| `get_market_comparison` | Asking-price sample, distinct sellers, median and deviation for the same category, family, condition and region, excluding the subject and using publications strictly before the cutoff |
| `get_seller_metrics` | Current-window aggregate for the subject seller, with subject inclusion and counts of all and other eligible listings |
| `get_conversations` | Keyset page of openings and message excerpts within the listing's fixed scope |
| `get_category_metrics` | Category and comparable-segment aggregates excluding the subject. Includes current and prior periods, coverage and current-minus-prior differences |
| `get_previous_investigations` | Optional scoped background from up to two earlier runs. Available with the history store. Historical references and memory tool calls cannot be cited as current evidence. |

```json
{"type":"object","properties":{"cursor":{"type":"string","minLength":32,"maxLength":32},"limit":{"type":"integer","minimum":1,"maximum":5}},"additionalProperties":false}
```

Pagination defaults to three conversations. The application checks both cursor ownership and type, and rejects boolean limits. The adapter orders openings by `(started_at, id)` and messages by `(sent_at, id)`. Only messages strictly before the cutoff are visible. A result includes up to four messages per conversation and up to 240 Unicode characters per message. The executor can return fewer conversations to fit its byte budget and shorten the bodies in a single-conversation page. Body, count and byte-driven page truncation are visible. The next cursor always resumes after the last returned opening. Buyer keys are excluded. A page is a limited reading of short baseline-v1 conversations and has no claim to statistical representativeness.

The [Phase 5.2 memory contract](../ARCHITECTURE.md#phase-52--agent-memory) keeps historical context separate from current evidence. The lookup counts toward the same tool budget. A history-only batch adds no current evidence and cannot fill an assessment gap. Historical benchmark reports below describe the tools available when each experiment ran.

## Cohorts and calculations

The CTEs `population`, `views`, `contact_buyers`, `openings`, `replies` and `per_listing` reduce each source to one row per listing before totals are combined. The population is published strictly before the window end. Expected days start at the later of the window start and the first full UTC day after publication, including the publication day if published exactly at midnight. Response eligibility uses openings within the full window and retains the Phase 2 cutoff rules. See [the Phase 2 data model](phase-2-data-model.md#metric-definitions).

- Pooled contact rate is the sum of unique buyers **per listing** divided by the sum of corresponding views. The eligible population has complete view coverage, expected days and positive views. A buyer who contacts different listings counts once for each of them.
- Observed views sum every covered listing day in the cohort, including days on listings with undefined contact rates. `views_per_covered_listing_day` divides those observed views by days with views coverage for the same population. With a zero denominator the result is null. The value describes covered listing days only.
- Reply rates sum the eligible, on-time, late and no-reply counts before division. Eligibility requires the SLA deadline strictly before the cutoff. Only replies strictly before the cutoff are visible, and a reply exactly at the deadline counts on time. The four numerators are on-time, late, no reply and late plus no reply.
- The seller summary can include the subject. With zero other listings the summary contains no independent seller pattern evidence.
- The prior window has exactly the current window's duration, ends at the current start and uses its own end as cutoff. The output carries historical overlap, status, per-period listing counts and coverage. An unavailable period has null cohort objects. A partially available period reports observed data and expected denominators for the requested window. Deltas describe comparable fields of period-specific cohorts, which can contain different listings and exposure. A null observed-value delta stays unknown, and the same-day coverage caveats apply. These summaries cannot establish cause.

## Loop, budgets and stop reasons

The provider sees trusted instructions, the objective as a structured user message, and the six tool declarations once. Listing and conversation text remain tool data. Every batch is checked for coherent finish status, a fresh continuation, unique nonempty logical IDs and capacity before execution. Every admitted call consumes a slot, including invalid arguments and cache hits. Validation failures produce one compact error result per call. Only complete ordered batches advance the provider conversation. A deadline during a batch leaves completed reads and trace metadata available and ends the run without sending an incomplete batch.

By default a run permits eight `generate()` attempts, 12 tool calls, 120 seconds of cooperative elapsed time, a 20-second per-request timeout bounded by remaining time, 1,024 output tokens per request, 4,096 bytes per result, and 32,768 bytes cumulatively. Each attempt is counted before it starts. The final available call requests `ToolChoice.NONE` and still delivers pending results. A provider that requests tools anyway ends the run with `llm_budget` or `tool_budget`, as applicable. A provider that rejects the capability surfaces a normalized provider error. There are no automatic retries. SQLite has a busy timeout of at most 250 ms and a progress handler for cooperative query interruption.

Application bytes are the UTF-8 length of compact JSON with non-ASCII characters preserved. The initial object has `system_instruction`, `messages` (including the serialized trusted scope and objective), and `tools` (names, descriptions and schemas). Each continuation adds the UTF-8 byte length of its serialized tool result array, including the brackets, commas, IDs, names, status and payload. The initial content is charged once. Results replayed from cache are charged when sent again. Admission reserves space for an error envelope for every call, and byte fitting keeps later envelopes reserved. Individual tool results include the full serialized result object in their budget. If a summary exceeds its allowed size it returns an explicit error. Context counters count content offered to `generate()`, including attempts that error. SDK framing, model-generated content, provider-internal context and any retransmission internal to the adapter are outside these application bytes. Tokens are a separate provider measurement.

Cache keys are tool name and normalized arguments scoped to the executor's immutable investigation. Default page size is normalized, and cursor aliases resolve to their keyset position. Successful results can be reused with fresh call IDs and retain the original evidence ID. Errors are uncached. A round progresses when it returns a new successful summary or new conversation IDs. Cache-only, error-only and empty or overlapping pages with no new IDs do not advance it. Two consecutive admitted rounds without progress stop the run. The same provider instance is closed on cooperative exits and is discarded along with its context, cursor map and cache.

| Stop reason | Meaning |
|---|---|
| `completed` | Valid provisional JSON and evidence references |
| `invalid_request`, `listing_unavailable` | Cutoff or listing is outside the available scope |
| `read_failed` | The marketplace scope could not be resolved |
| `deadline` | The cooperative deadline or SQLite query interruption stopped the run |
| `llm_budget`, `tool_budget`, `context_budget` | Insufficient capacity for the requested operation or its protocol envelope |
| `no_progress` | Two admitted rounds added no new evidence |
| `provider_error`, `provider_limit`, `provider_blocked` | Provider failure, length limit or blocked generation |
| `invalid_protocol`, `invalid_final` | Invalid continuation or calls, incoherent response, or malformed final JSON and citations |

The final response requires `summary` (1–1,500 characters), `evidence_call_ids` (unique successful IDs from this run), and `uncertainties` (up to eight strings of 1–300 characters). A response without citations must include the uncertainty `insufficient_evidence`. Successful execution with cited evidence remains `unassessed` until semantic review exists. The result reports structured evidence excerpts, with text omitted for listing and conversation evidence and reusable IDs linked to the original read. The trace contains timings, counts, logical IDs, registered names, safe errors and reported usage. Each usage field is complete, partial or unavailable relative to the number of generation attempts. No raw messages, arguments, SDK continuation or credentials appear in the trace. The CLI emits the result to standard output, and `--trace` includes trace events.

## Limitations and review

The deadline is cooperative. A blocking operation can exceed the time remaining before control returns. Phase 7 can introduce a process supervisor, stronger cancellation, period budgets and stronger execution isolation. Phase 4 handles evaluation of claims against evidence. Phase 5 handles durable investigation state. The offline scripts exercise orchestration and actual SQLite reads. Experiments H and I cover live tool collection and structured synthesis. Full factual accuracy of the model's text remains unapproved.

## Validation evidence

On Windows with Python 3.12.10 and SQLite 3.49.1, `python -B -m pytest -q -p no:cacheprovider` passed 129 tests, including the existing 75. `python -m pip check` found no broken requirements. A separate run with an import guard that rejected Gemini imports completed successfully with the default fake provider.

| Offline CLI case | Exit | Generation attempts | Tools requested and executed in order | Observed evidence |
|---|---:|---:|---|---|
| Healthy baseline listing | 0 | 2 | `get_listing_metrics` | 379 views, 28 unique contacting buyers, 23 on-time replies among 27 SLA-eligible conversations |
| Price baseline listing | 0 | 3 | `get_listing_metrics`, then `get_market_comparison` and `get_seller_metrics` in one batch | 535 views, 18 unique contacting buyers, R$270.00 asking price versus R$205.90 median from 35 peers, and 14 SLA breaches out of 47 eligible conversations across the seller's three listings |

Both runs emitted `completed` with `unassessed` cited evidence. Application context measured 3,106 and 4,364 bytes, respectively. The fake provider did not report token counts. Local JSON captures include the full result and trace and are ignored by Git.

The baseline retained seed 42, generator version 1, reference date 2026-12-01, 1,000 listings, 250 sellers, eight categories, 28 families, 45,531 metric days, 49,234 conversations and 98,722 messages. SQLite `PRAGMA integrity_check` returned `ok`, `PRAGMA foreign_key_check` returned no rows, and all eight temporal checks returned zero violations. The recalculated logical fingerprint was `4f0ffe6ca2133839cbfd254ad5d653744d916fe47e3c031fe76896672553fe9e`. The physical SQLite SHA-256 before and after the demonstrations was `52cb2464264b2cf995b81c875cca553990a52fb7ed0b794a1f016f7458e6e8db`. The separate evaluation file also retained its pre-demonstration SHA-256.

## Live Gemini argument investigation

The maintainer reported two live runs with `gemini-3.1-flash-lite`. The jacket run `379f8cf3314247278abcd3006c8cf9be` rejected four calls with `invalid_arguments` and ended on a second-turn timeout. It reported 832 total tokens with partial coverage. The cavaquinho run `62c0b744fb764342911e108f2ab5d2b2` rejected five calls with the same code and produced a valid insufficient-evidence result. It reported 1,920 total tokens. Neither run executed a business tool. These are maintainer-reported observations.

### Local reproduction

The installed `google-genai 3.7.0` and `httpx2 2.18.0` were exercised with `MockTransport`. The registry's six JSON schemas reach the SDK as `types.FunctionDeclaration.parameters_json_schema`. The captured request retained `additionalProperties: false`, five empty `properties` objects and the schema for the two optional pagination properties. No tool has required fields. This confirms serialization to the local HTTP boundary. Server enforcement of those constraints remains unverified.

After adding diagnostics and regression fixtures, the full offline suite passed 140 tests on Windows with Python 3.12.10 and SQLite 3.49.1. The original fake CLI demonstrations completed again with exit code 0 and their original tool sequences. SQLite integrity and fingerprint checks passed, and both the database and the ground truth retained their pre-diagnostic SHA-256 values.

`types.FunctionCall.args` is an optional dictionary. The installed SDK converts compatible Python mappings to dictionaries and rejects non-object JSON shapes such as arrays or strings. The adapter maps both absent and null arguments to an empty dictionary, and leaves supplied dictionaries and the types of their values intact. The executor accepts all three empty forms after normalization. The fake provider starts from application `ToolCall` objects and skips SDK parsing, declaration serialization and native replay.

For a summary tool, a nonempty argument dictionary produces `invalid_arguments`. For `get_conversations`, extra properties or a `limit` that is outside 1–5 or is other than an integer produce the same code. A boolean and an integral-valued JSON float remain distinct from an integer and are rejected. With otherwise valid arguments, a malformed or unknown cursor produces `invalid_cursor`. Mocked calls reproduced rejections from an extra listing identifier, incompatible numeric types and out-of-scope cursors, and also executed valid calls against temporary SQLite. The earlier live traces contain only the shared error code. The exact properties of those calls and why Gemini generated them remain unknown.

### Sanitized diagnostics and recovery

Rejected tool events now include `argument_validation` when argument validation is responsible. The event carries the existing registered tool name and application call ID. The metadata records the rejection category, normalized argument type, property count, count of extra properties, missing required fields (empty for these contracts), type mismatches for declared fields, and declared fields whose bounds were violated. An unavailable cursor is classified separately. Diagnostics omit arbitrary property names, raw values, cursor contents, provider continuation, thought signatures and credentials.

The Gemini function response still carries the same error code and native association. The model can compare that code with the declaration to retry using the allowed argument shape, but the code alone cannot explain which constraint was violated. Trace diagnostics remain local so model-visible errors and context accounting stay stable during diagnosis.

### Second-turn timeout

With default settings, the loop takes the minimum of 20 seconds and the remaining cooperative deadline. The first observed turn finished after about 2.15 seconds. At the recorded second-turn start, roughly 117 seconds of a default 120-second run would remain, leaving the 20-second request timeout as the effective configured bound. The adapter converts seconds to SDK milliseconds. In the installed stack, the mocked second request had a timeout of 20 seconds for each transport operation (connect, read, write and pool) and an `X-Server-Timeout` header of `20`. These settings do not constitute one wall-clock timeout shared by every transport operation.

Offline continuations with only error results and with mixed results preserved ordering, native IDs and the supplied thought signature. The mock could complete after receiving multiple errors. Simulated connection and read timeouts and HTTP 504 all map to the public `timeout` code without a retry. HTTP 408 also maps to that code in the adapter. The real second turn took about 19.17 seconds. The normalized trace cannot identify the transport phase or server condition and does not establish a link between validation errors and the timeout. The timeout default and retry behavior are unchanged.

Repeat the live investigation only after maintainer authorization. Capture the CLI trace and compare `argument_validation` with the declared schemas. The original live failure remains open pending that evidence. See the [Gemini selection and commands](../README.md#optional-gemini).

## Provider availability and capability diagnostics

The maintainer reported that two Gemini 3.1 Flash-Lite investigations stopped at their first generation with `unavailable`. The smoke command reported `unavailable` for Gemini 3.1 Flash-Lite and Gemini 3 Flash Preview, and `unsupported_capability` for Gemini 2.5 Flash-Lite and Gemini 2.5 Flash. AI Studio showed three HTTP 503s and one HTTP 404. The old outputs did not associate each HTTP status with a specific invocation or stage. They also did not record the model actually resolved from configuration. No business tool was executed on these runs.

### Configuration resolution

| Command | Selection | Credentials |
|---|---|---|
| `provider-smoke` | Process environment overrides `.env` in the current working directory. `LLM_PROVIDER` defaults to `fake`. Gemini requires an explicit `--live` and a resolved model. | `GEMINI_API_KEY` from the same precedence chain |
| `investigate` | CLI provider, model and limits. Fake is the default. Gemini still requires `--live --provider gemini --model gemini-3.1-flash-lite`. | `GEMINI_API_KEY` from process environment, then `.env` |

A stale process `LLM_MODEL` wins over a later change to `.env` when running the smoke command. An empty process value also shadows the file. The live investigation formerly loaded and validated smoke-only options while retrieving its API key. For example, a malformed `LLM_TIMEOUT_SECONDS` could stop an investigation before the provider started despite a valid explicit CLI timeout. The investigation now resolves only its credential from this configuration source.

### Capability check

The smoke test issues `models.get` for the resolved model on the Gemini Developer API. The installed SDK maps `supportedGenerationMethods` to `Model.supported_actions`. The gate requires `generateContent`, the method used by the agent. It is independent of the Gemini family. It does not require another metadata capability or prove function calling. The following two smoke turns exercise the native tool call and continuation that the agent needs.

| Observation | Error code and diagnostic |
|---|---|
| HTTP 404 during lookup or generation | `unsupported_capability` with `http_error`, the actual stage and HTTP 404 |
| HTTP 501 | `unsupported_capability` with `http_error` and HTTP 501 |
| Returned metadata has a list without `generateContent` (including an empty list) | `unsupported_capability` at `capability_validation`, outcome `unsupported` |
| Metadata omits the list or provides null | Same gate and error code, outcome `unknown` |
| Returned metadata lists `generateContent` | Outcome `supported`, followed by the two smoke turns |

The distinction between missing metadata and explicit lack of the method is diagnostic. The gate still stops on missing evidence. Offline fixtures cannot establish whether a Gemini 2.5 or 3 model is currently available to the maintainer's project, or whether the service returned incomplete metadata in an earlier run.

### Reading the diagnostic

The smoke command writes JSON selection and diagnostic data to standard error and keeps its existing success line on standard output. The investigation includes the same provider-neutral diagnostic in the failing event when using `--trace`. Fields include the normalized error, stage, fixed exception category, original HTTP status if available, allowlisted structured provider status, a request ID when it comes from a recognized header and has a safe format, capability check result when applicable, retryability and retry delay. Unknown fields are null. Model IDs that resemble URLs, are outside the supported display format, or match the configured credential are suppressed. SDK objects, full headers, exception messages, prompts, response bodies and credentials stay out of these outputs.

With the maintainer's authorization, run one smoke with an explicit process-level model, then use the investigation trace for a separately authorized live run. The process setting makes the smoke's intended selection independent of edits to `.env`.

```powershell
$env:LLM_PROVIDER = 'gemini'
$env:LLM_MODEL = 'gemini-3.1-flash-lite'
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.main provider-smoke --live
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.main investigate --listing-id 038d4d5ec7475cf6979005a6438108d3 --live --provider gemini --model gemini-3.1-flash-lite --timeout-seconds 20 --trace
```

## Local Ollama adapter

### Selection and local preflight

The Ollama CLI path requires `--live --provider ollama --model <tag>` for both commands. It accepts `qwen2.5:7b`, `qwen3:4b` and `qwen3:8b`. Its URL precedence is `--ollama-url`, then `OLLAMA_BASE_URL` in the process, then `OLLAMA_BASE_URL` in the current directory's `.env`, then `http://localhost:11434`. The HTTP client accepts a loopback origin without credentials, a custom path, a proxy or redirect handling.

Before submitting chat history, the adapter calls `GET /api/version`, `GET /api/status` and `POST /api/show`. The current gate accepts the reviewed server version `0.40.21` and requires `cloud.disabled: true`. It rejects metadata that identifies a remote model and checks the capabilities required for the turn. The completion and tool capability names are `completion` and `tools`. An explicit thinking setting requires the same boolean in `thinking.values`. In auto mode the request omits `think`. Model metadata is checked once per provider instance. This preflight reads configuration and performs no generation.

### Native replay and final output

Each instance owns its history and reuses the existing `Conversation` continuation checks. The native assistant message, including `thinking` and `tool_calls`, stays inside the adapter and is replayed in order. The adapter associates the logical call ID with the original tool name and native ID when present. Results are reordered to the original calls by their logical IDs. A result for the wrong ID or name fails before HTTP. Duplicate native IDs within a batch or across turns fail before the application sees a tool call. Without a native ID, the correlation on the wire is the tool name and original order. Each tool message carries its logical `call_id`, `is_error` and `payload` in JSON, so the model can cite the logical ID in the final response. The application remains responsible for accepting citations to successful scoped results.

| Request or response | Adapter behavior |
|---|---|
| `AUTO` | Send native tool declarations and accept tool calls or a textual response |
| `NONE` | Omit tool declarations and reject tool calls returned in this turn |
| `REQUIRED` | Report unsupported capability before HTTP because native `/api/chat` has no required-tool selector |
| `stop` with calls | Return `TOOL_CALLS` |
| `stop` with nonblank text and no calls | Return `STOP` |
| `length` | Return `LIMIT` without text or callable tools, even if the server returned partial calls |

The smoke uses `AUTO` and checks that the fixture tool was actually called, then it completes with `NONE`. For investigations, the CLI injects the structural schema derived from the existing preliminary analysis contract. The adapter sends it as `format` only in `NONE`. The application continues to enforce reference validity, uniqueness and the insufficient-evidence rule for every final reply. Deterministic validation of factual claims belongs to Phase 4.

### Context and request deadline

The initial live tests used 4,096 context tokens. The production default is now 8,192 context tokens and temperature 0, configurable with `--ollama-context-tokens` and `--ollama-temperature`. The 1,024 output-token cap remains in place. Tool declarations, message templates and replay contribute tokens independently of the application's UTF-8 byte budget. Live validation at 8,192 tokens is pending.

Every chat request sets `truncate: false` and `shift: false`. In Ollama 0.40.21, the first skips removal of older messages when building the prompt and disables truncation on the completion path. The second disables sliding the context during generation. The adapter sends the entire accepted history and rejects an explicit context error or a model-reported serving context smaller than requested. The adapter does not infer full-history preservation from token counters. A version check and the flags reduce the risk of lost history. Verify the actual backend and model with an overflow probe before accepting the live integration. See [the pinned route](https://github.com/ollama/ollama/blob/v0.40.21/server/routes.go#L3139-L3195) and [the prompt builder](https://github.com/ollama/ollama/blob/v0.40.21/server/prompt.go).

One monotonic deadline covers connection, sending, headers and body reads. The first generation also shares its deadline with any pending metadata requests. The transport updates the socket timeout from the remaining time at these boundaries and before each bounded body read. A socket timeout applies to blocking socket operations. It is not a hard absolute cancellation for every path inside HTTP parsing, nor does closing the client prove the daemon has stopped model work. The investigation still has its 120-second cooperative deadline and checks it around provider calls. Process isolation is reserved for Phase 7.

| Trace or diagnostic | Meaning |
|---|---|
| `context_limit` | Explicit recognized context error, a reported serving limit below configuration, or an output allowance at least as large as the context |
| `provider_limit`, with LLM outcome `limit` | Server returned `done_reason: length`. This alone cannot identify which backend length constraint was reached. |
| `timeout` / `request_timeout` | The client request exhausted its budget or the server supplied an HTTP timeout status |
| Stop reason `deadline` | The investigation exceeded its cooperative elapsed-time budget |
| `unavailable` / `server_unavailable` | Connection refused or HTTP 502/503 |
| `invalid_configuration` / `model_not_found` | HTTP 404 explicitly identified the selected model as missing. Other 404s retain their generic HTTP diagnostic. |
| `unsupported_capability` | The requested behavior lacks support or sufficient capability metadata |
| `invalid_response` | Malformed HTTP/JSON, a broken reply shape or inconsistent calls |

Ollama's `prompt_eval_count`, `eval_count` and optional `prompt_eval_cached_count` populate input, output and cached input counts. Missing values are unknown. The adapter does not synthesize a reported total or a reasoning-token count.

### Offline validation

The focused Ollama suite passed 75 cases. The full offline suite passed 249 cases, including the existing 174. The integration fixtures used the real investigation service and a temporary SQLite database with simulated REST exchanges. Before and after implementation, the main SQLite and ground-truth hashes matched baseline v1. SQLite returned `ok` with zero foreign-key or temporal violations.

### Windows HTTP transport regression

A test server on an ephemeral loopback port reproduced Windows error 10038 with the original transport. It returned a complete body with `Content-Length` and `Connection: close`. CPython detached the socket from `HTTPConnection` after parsing the headers. The response's buffered stream kept the socket usable until the final body read released it. The old loop attempted another socket timeout update after that read. The corrected loop checks `HTTPResponse.isclosed()` before touching the socket and still rejects a short body or incomplete chunked framing. The 2 MiB body limit and monotonic request deadline remain in effect.

The preflight order is `GET /api/version`, `GET /api/status`, then `POST /api/show`. The cloud gate reads `cloud.disabled` from `/api/status` and requires the JSON boolean `true`. `/api/settings` is outside this flow. Transport diagnostics carry the known route, phase, exception type, OS codes and elapsed time. They retain the HTTP status once the response headers are available.

The default suite blocks socket connections. To exercise real CPython HTTP framing on a Windows host that permits loopback sockets, run the opt-in suite from CMD in the repository root. Its server runs only on an ephemeral loopback port and serves synthetic fixtures.

```bat
set "RUN_LOOPBACK_HTTP_TESTS=1" && .\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/integration/test_ollama_http_loopback.py
```

The loopback tests include keep-alive and close responses, fixed-length and chunked framing, early closure, a stalled body, a bounded body limit, and a complete metadata preflight with a large chunked response. Live Ollama smoke results are tracked separately.

### Approved integrated smoke evidence

The maintainer ran the integrated smoke in Windows CMD outside the sandbox after the HTTP transport correction. The maintainer approved the result. The smoke's pass condition requires a structured fixture call with valid arguments, a continuation carrying the correlated tool result, and the expected final response.

| Field | Maintainer-observed result |
|---|---|
| Server and cloud status | Ollama `0.40.21`, `cloud.disabled: true`, source `env` |
| Provider and model | `ollama`, `qwen2.5:7b` |
| Reported CLI configuration | Context setting 4,096, output budget 1,024, request timeout 20 seconds, thinking `auto` |
| Outcome and capability | `passed`, required capability `tools`, outcome `supported` |
| Model placement | 100% GPU, runner `llamacpp` |
| GPU VRAM after smoke | 4,648 of 8,151 MiB |

The maintainer reported that the timeout, context, prompt and contract required no adjustment during the smoke. The CLI did not expose token usage, per-turn or total latency, or native call IDs. The configured context in the smoke report is the requested setting. The post-run VRAM snapshot does not establish peak usage or a model-only allocation.

### Manual context-preservation probe

Run in Windows CMD from the repository root with Ollama `0.40.21` listening locally at `127.0.0.1:11434`, its cloud features disabled, and `qwen2.5:7b` installed.

```bat
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.diagnostics.ollama_context --live
echo %ERRORLEVEL%
```

The standalone utility instantiates the production `OllamaProvider` with 8,192 context tokens by default, temperature 0, 1,024 output tokens per request, a 20-second request timeout and thinking `auto`. The probe also accepts `--context-tokens 4096`, `16384` or `32768`, and explicit `--max-output-tokens` and `--timeout-seconds` overrides. Each synthetic case starts a fresh conversation, establishes an early marker with a short checkpoint and continues with eight history segments. The segments place a middle marker among filler records. The final user message provides a late marker and asks for all three values without repeating the first two. The marker values are fresh random strings and the output schema contains only their field names.

The control has 64 filler words. After it recalls all markers, a second conversation uses twice the selected context size in filler words, or 16,384 words at the default setting. The last message stays short so that a daemon that silently drops earlier messages can still produce a reply. The filler count describes the input construction. Per-turn usage and elapsed time are supporting measurements. A token count alone cannot establish which messages survived. The report prints marker matches, outcome codes, sanitized errors and metrics.

| Condition | Verdict and CMD exit code |
|---|---|
| Control recalls all markers and the overflow continuation receives an explicit context rejection from the daemon on `/api/chat` | `passed` (0) |
| The overflow continuation returns a completed answer despite the oversized input | `failed` (1). The probe reports `suspected_silent_truncation` if the late marker matches and an earlier marker does not. Other completed answers report `oversized_input_accepted`. |
| The control fails, the checkpoint fails, the server stops with `length`, the request times out, or the result is otherwise ambiguous | `inconclusive` (2) |

An earlier marker mismatch can also be a retrieval error, so the probe reports suspicion rather than inferring the daemon's internal behavior. A local or metadata context error cannot satisfy the acceptance rule. The probe exercises the two flags together on a prefill overflow in this configuration. It does not independently establish the behavior of context shifting during generation. The live result and listing investigations remain separate acceptance checks.

#### First live probe and HTTP 400 diagnosis

The maintainer first ran the probe in Windows CMD with a 4,096-token context and the daemon's sampling default. The control recovered all three markers. Its initial generation ended with `stop` in 7,604.841 ms. Its continuation ended with `stop` in 895.434 ms and reported 389 input and 55 output tokens. The overflow checkpoint ended with `stop` in 131.876 ms. The overflow continuation returned HTTP 400 in 14.141 ms. The CLI reported `invalid_request` at `/api/chat` and `response_status`, with an `inconclusive` verdict and exit code 2. The daemon log recorded the status without the error message. The cause of that specific response remains unverified.

The HTTP transport reads the bounded response body before status normalization. The previous adapter recognized other context-limit phrases and missed messages in the pinned sources. With shifting disabled, the Ollama runner can reject a prompt that leaves no space for output. The pinned llama.cpp runner can also report explicit input overflow. Ollama extracts the runner's error message and returns it in the top-level `error` field. The adapter now recognizes these verified messages for HTTP 400 on `/api/chat`. Other messages, including parameter validation errors, retain their status-based classification. A JSON decode failure adds only the exception type to the sanitized diagnostic. [Ollama runner and error extraction](https://github.com/ollama/ollama/blob/v0.40.21/llm/llama_server.go#L2507-L2529) · [Ollama chat endpoint](https://github.com/ollama/ollama/blob/v0.40.21/server/routes.go#L2830) · [Pinned llama.cpp overflow errors](https://github.com/ggml-org/llama.cpp/blob/b12973/tools/server/server-context.cpp#L3732-L3748)

If the standard probe still reports an inconclusive HTTP 400, use the explicit inspection flag in a local CMD window:

```bat
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.diagnostics.ollama_context --live --inspect-error
echo %ERRORLEVEL%
```

The flag emits at most one bounded error message per synthetic HTTP 400 continuation to stderr. It accepts a short, printable `error` string and withholds multiline or structured text and recognized echoes of probe content. A withheld or unparseable message is rendered as `null`. The summary remains on stdout with the same verdict rules. The utility writes no files. Run the inspection directly in the terminal without redirecting stderr to a file or a log collector. Production diagnostics never expose the message.

#### Approved context-probe rerun

The maintainer reran the probe in Windows CMD with Ollama `0.40.21`, provider `ollama`, model `qwen2.5:7b`, a 4,096-token context, a 1,024-token output cap, a 20-second request timeout, the daemon's sampling default and thinking `auto`. The verdict was `passed` with exit code 0.

| Case | Initial generation | Continuation | Outcome |
|---|---|---|---|
| Control, 64 filler words | `stop`, 5,893.816 ms | `stop`, 983.518 ms, 392 input tokens and 62 output tokens reported | `markers_preserved`. Early, middle and late markers all matched. |
| Overflow, 8,192 filler words | `stop`, 156.536 ms | HTTP 400 on `/api/chat`, 33.815 ms, error code and category `context_limit`, retryable `false` | `context_rejected` |

This approval applies to the tested prefill overflow and control with `truncate:false` and `shift:false` together. Context shifting during generation and other models, context sizes or history shapes are outside the scope of this evidence.

### Final context and investigation validation

Run from the repository root in Windows CMD with Ollama `0.40.21` at `127.0.0.1:11434`, cloud features disabled and `qwen2.5:7b` installed. Start with the synthetic context probe. A passing result requires the control to recover all three markers and the overflow continuation to receive an explicit context rejection. The check exercises prefill overflow. Context shifting during generation remains outside its scope.

```bat
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.diagnostics.ollama_context --live --context-tokens 8192
echo %ERRORLEVEL%
```

Both listings use the original Phase 2 SQLite snapshot and the same half-open 28-day window from `2026-11-03` to `2026-12-01`, with cutoff `2026-12-01T00:00:00Z`. The CLI keeps the existing neutral objective and the model chooses the reads. Record the database hash before and after the pair with `certutil -hashfile data\marketplace.sqlite3 SHA256`.

```bat
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.main investigate ^
  --listing-id 038d4d5ec7475cf6979005a6438108d3 ^
  --db "data\marketplace.sqlite3" ^
  --start 2026-11-03 --end 2026-12-01 --as-of 2026-12-01T00:00:00Z ^
  --live --provider ollama --model qwen2.5:7b --ollama-url http://127.0.0.1:11434 ^
  --ollama-context-tokens 8192 --ollama-temperature 0 --ollama-think auto ^
  --timeout-seconds 20 --deadline-seconds 120 --max-output-tokens 1024 ^
  --llm-calls 8 --tool-calls 12 --result-bytes 4096 --context-bytes 32768 --trace
echo %ERRORLEVEL%
```

```bat
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.main investigate ^
  --listing-id 12821af187295d35b0710cee980cb3bf ^
  --db "data\marketplace.sqlite3" ^
  --start 2026-11-03 --end 2026-12-01 --as-of 2026-12-01T00:00:00Z ^
  --live --provider ollama --model qwen2.5:7b --ollama-url http://127.0.0.1:11434 ^
  --ollama-context-tokens 8192 --ollama-temperature 0 --ollama-think auto ^
  --timeout-seconds 20 --deadline-seconds 120 --max-output-tokens 1024 ^
  --llm-calls 8 --tool-calls 12 --result-bytes 4096 --context-bytes 32768 --trace
echo %ERRORLEVEL%
```

| Review area | How to interpret the output |
|---|---|
| Tool choice and arguments | Review the registered tool names in `trace` and whether each choice serves the objective. Inspect `argument_validation` on validation failures. Any relevant subset of tools is acceptable. |
| Accounting and limits | Compare `counters.llm_calls` with 8 and `counters.tools_admitted` with 12. `tools_requested` can exceed 12 if a batch is rejected. Admitted cache hits and argument rejections consume slots. Compare `tools_executed`, `tools_rejected` and `tools_reused` with the corresponding trace events. An executed tool can return an error. |
| Correlation and history | Follow logical `call_id` values through `requested`, `executed`, `rejected` and `reused` events as applicable. For a reused result, `original_call_id` links to the original successful read. Later turns that use earlier evidence provide behavioral evidence of continuity. The sanitized trace omits native IDs and raw history. |
| Tokens and latency | Read `usage` and `reported_turns` alongside each `llm` event's `usage` and `duration_ms`, then check total `elapsed_ms`. Unknown usage stays unknown. The 20-second request timeout is bounded by the remaining 120-second cooperative deadline. `provider_settings.context_tokens_requested` records configuration. |
| Technical result | Exit 0 with `stop_reason: completed` means the provisional result passed structural and citation provenance checks. Verify `analysis.summary`, `analysis.evidence_call_ids` and `analysis.uncertainties`. Each citation must match successful `evidence` from this run. `insufficient_evidence` is valid when there are no citations. Exit 1 covers operational failures or policy stops. Exit 2 covers invalid configuration, scope or an unavailable listing. |
| Semantic quality | Review whether the summary's claims follow from the cited evidence, whether relevant gaps are acknowledged, and whether associations are presented without causal certainty. `evidence_status: unassessed` indicates cited evidence pending this review. Deterministic semantic validation belongs to Phase 4. |
| Dataset integrity | The CLI opens SQLite with `mode=ro` and `PRAGMA query_only=ON`. Use `certutil -hashfile data\marketplace.sqlite3 SHA256` before and after the run and compare the hashes. |

### Controlled tool-calling experiments

The first integrated Ollama investigation, reported by the maintainer as run `84c3140968c34c3cb95eadf27dc660c2`, stopped at `no_progress` after 13,298.757 ms. Two generations requested 12 tools. All were rejected for invalid arguments. No tool ran or collected evidence. The conversation tool also reported a cursor length violation in each batch. The SQLite SHA-256 was unchanged. Offline wire captures verified all six schemas for both adapters. The individual cause of the live argument failures remains unverified.

The standalone diagnostic reuses the investigation service, executor, final output schema, original SQLite snapshot, listing, 28-day window and provider. The runner checks the logical snapshot fingerprint before constructing the transport and opens SQLite read-only for every run. It never loads evaluation labels. Instruction and description variants reach the normal application byte accounting. Additional validation feedback is fitted into the existing error result and context budgets. The experimental arms retain their historical settings for comparison.

| Arm | Difference from A |
|---|---|
| A | Baseline. The request leaves temperature unset. |
| B | Sends `temperature: 0` to Ollama. |
| C | Appends explicit instructions about preauthorized scope, empty arguments, schema fields and cursor use to the system instruction. |
| D | Appends usage guidance to each description. Five tools document `{}` and fixed scope. The conversation tool documents the optional arguments, first page and opaque `next_cursor` rule. |
| E-current | The initial turn supplies a scripted invalid `get_conversations` call with an extra field and a short cursor. The existing validator rejects it. The actual model starts on the continuation with the current feedback. |
| E-actionable | Same scripted call as E-current. The continuation also includes the error category, allowed fields, a valid empty-object example and the pagination rules. Subsequent validation errors use the same feedback format. |
| F | Combines temperature 0, the C instruction, the D descriptions and actionable feedback. The model selects all calls in this arm. |

A through D and F do not prescribe a tool sequence. In E the synthetic first turn is included in the application's eight-turn budget and separated in the HTTP counters. The real model retains control of the continuation. The two E arms test correction after the same error and should be compared with each other. F measures the combined configuration and cannot isolate interactions between its changes.

From Windows CMD at the repository root, with Ollama `0.40.21` at `127.0.0.1:11434`, cloud features disabled and `qwen2.5:7b` installed:

```bat
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.diagnostics.ollama_tool_calling --help
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.diagnostics.ollama_tool_calling --live --experiment A
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.diagnostics.ollama_tool_calling --live --experiment E
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.diagnostics.ollama_tool_calling --live --experiment all
```

Select `A`, `B`, `C`, `D`, `E`, `F` or `all`. Each command runs three repetitions per selected arm, sequentially in the displayed order within each repetition. Every repetition starts a new provider, history, cursor map and cache. A single autonomous arm attempts at most 24 `/api/chat` calls plus 9 preflight HTTP requests. The E pair attempts at most 42 real `/api/chat` calls plus 18 preflight requests, with 6 synthetic turns. `all` runs 21 investigations and attempts at most 168 generation turns, including 6 synthetic turns, up to 162 `/api/chat` and 63 preflight requests to the daemon. The tool limit is 12 admitted calls per run. Each run requests a context of 4,096 tokens, an output ceiling of 1,024 tokens, a per-request timeout of up to 20 seconds and a 120-second cooperative deadline, with thinking `auto`.

The command writes the JSON report to stdout. An exit code of 0 means the report was emitted. Each run has its own `stop_reason`, including operational failures. The utility omits analysis text, evidence payloads, tool argument values and internal thinking. `--inspect-argument-names` adds at most four short ASCII identifier names per rejected known-tool call, with a maximum of twelve calls per run. Credential-like keywords and long hexadecimal names are suppressed. Inspect only synthetic runs and share the output with that flag only when the argument names are needed.

| Measure | Interpretation |
|---|---|
| Argument validity | Validated tool dispatches and cache hits divided by those calls plus explicit argument rejections. Unknown tools and calls skipped before validation are visible in counters and rejection categories and outside this denominator. `null` means no eligible calls. |
| Evidence collection | Counts distinct successful read origins. The per-execution rate divides those origins by dispatched reads, so cache hits do not inflate it. The arm also reports the proportion of runs with any evidence. An empty result can still be a successful read. |
| Correction after rejection | A rejected turn and tool count as one opportunity. The next generation attempt is the follow-up. Correction requires valid arguments for the same tool on that turn. The report separately counts corrections that produced evidence. Compare E by `controlled_recovery`, which measures only the scripted rejection. |
| Usage and completion | Compare stop reasons, token counts and reported turns, and elapsed time. Where usage was unavailable it stays unknown. E's synthetic turn has no reported tokens. A structurally completed result can still have insufficient evidence. |

Use A against B, C and D to compare the isolated changes in argument validity and evidence collection. Compare E-current against E-actionable on correction and evidence from the scripted error. Review the operational stops and token and latency cost alongside any change in these rates. Sample size, warm model caches, series order, inference runtime and stochastic sampling limit interpretation. No seed is sent in any arm so sampling stays unchanged in A, C and D and B changes only temperature. Temperature 0 does not guarantee identical results. Tool reads use the same facts and validation in all arms. The selected reads can differ and pagination cursor values are local to each run. Three repetitions per arm support an exploratory comparison for this listing and model. Semantic evaluation belongs to Phase 4.

#### Combined experiment and production configuration

The maintainer reported three manual runs of F at 4,096 context tokens. Across six model calls the runs requested 18 tools, executed 15 and rejected three (`unexpected_properties`). Argument validity was 83.33%. All three runs collected five valid evidence records each. All three stopped with `provider_error` and `context_limit` on the continuation, yielding zero completed investigations. Mean elapsed time was 8,035.329 ms. The application recorded 10,763 context bytes sent per run. Application bytes measure a different boundary from the model's token window.

The earlier integrated run had 0% valid arguments. The combined results show a preliminary improvement in argument validity and evidence collection for this configuration and listing. They leave reliability, recovery and successful completion unverified. The maintainer deferred the isolated arms, so the contribution of each change remains unknown.

Production now uses F's explicit scope instructions, argument and pagination descriptions, actionable feedback and default Ollama temperature 0. The new default context is 8,192 tokens. The final live acceptance checks are the context probe and two listing investigations documented above.

### Live prefill and generation-limit evidence

The maintainer reported that the 8,192-token synthetic probe passed with exit code 0. The control recalled all three markers. The overflow continuation returned HTTP 400 with non-retryable `context_limit`. This evidence covers prefill for the tested configuration. Generation-time shifting is outside the test.

Two live jacket investigations each requested six calls, executed five, rejected one and stopped at the second generation with `provider_limit`, no final analysis and exit code 1. The larger attempt was run `311698022b764d11875a37b00b693ab1` and sent 10,763 application context bytes. It reported 5,581 input, 4,509 output and 894 cached input tokens. Reasoning token counts were unavailable. The first turn took 14.917 s and reported 880 input and 413 output tokens. The continuation took 84.477 s. The smaller configuration used the existing defaults, and the larger configuration also raised other limits, so this comparison does not isolate the effect of output size.

| Requested context | Output cap | Continuation input | Continuation output | Full run |
|---:|---:|---:|---:|---:|
| 8,192 | 1,024 | 4,557 | 1,024 | about 21.7 s |
| 32,768 | 4,096 | 4,701 | 4,096 | 99.753 s |

The larger run read the listing, listing metrics, conversations, seller metrics and category metrics. A duplicate request for listing details was rejected for three unexpected properties. Conversation read coverage was limited to the first page, and the model did not request price comparison. The snapshot exposed the asking price, views, contacts, sales coverage and response rates, along with seller and segment context. These were successful reads in an incomplete investigation. Neither run produced a conclusion about the listing. The actual limited text from those runs was unavailable.

The earlier `invalid_configuration` result with an 8,192-token output budget came from the application's 4,096 limit, before any model request. The investigation layer now permits output budgets up to 32,768 tokens, with a default of 1,024. The Gemini CLI limit stays at 4,096. The Ollama smoke accepts the expanded output and request-timeout bounds also used by the investigation, with its original defaults. `investigate --help` lists the defaults and ranges. Output tokens must be strictly below the selected Ollama context size. The adapter rejects a smaller server-reported serving window when available and sends the requested context and output budget unchanged. Rendered prompt and replay size depend on the daemon's tokenizer and template. The daemon may cap generation to the available space without shifting, so use reported metrics and finish status alongside the requested values. [Pinned Ollama runner](https://github.com/ollama/ollama/blob/v0.40.21/llm/llama_server.go#L338-L349)

When Ollama returns `done_reason: length`, the adapter retains token usage and converts the reply to `FinishReason.LIMIT` with empty text, zero calls and no continuation. The agent maps that to `provider_limit` and keeps the evidence gathered earlier. Partial calls remain outside the executor. The provider limit alone does not identify repetition, malformed JSON, tool-call shape or a template issue.

### Experiment G

Start with the jacket for direct comparison with the previous run. Use the cavaquinho afterward to check another listing. The configuration below changes the output cap from 4,096 to 8,192 tokens and explicitly enables diagnostics. The other operational settings and the Phase 2 snapshot window are the same.

```bat
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.main investigate ^
  --listing-id 038d4d5ec7475cf6979005a6438108d3 --db "data\marketplace.sqlite3" ^
  --start 2026-11-03 --end 2026-12-01 --as-of 2026-12-01T00:00:00Z ^
  --live --provider ollama --model qwen2.5:7b --ollama-url http://127.0.0.1:11434 ^
  --ollama-context-tokens 32768 --ollama-temperature 0 --ollama-think auto ^
  --timeout-seconds 300 --deadline-seconds 1800 --max-output-tokens 8192 ^
  --llm-calls 32 --tool-calls 64 --result-bytes 4096 --context-bytes 131072 ^
  --trace --ollama-limit-diagnostics --ollama-capture-limited-text
echo %ERRORLEVEL%
```

```bat
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.main investigate ^
  --listing-id 12821af187295d35b0710cee980cb3bf --db "data\marketplace.sqlite3" ^
  --start 2026-11-03 --end 2026-12-01 --as-of 2026-12-01T00:00:00Z ^
  --live --provider ollama --model qwen2.5:7b --ollama-url http://127.0.0.1:11434 ^
  --ollama-context-tokens 32768 --ollama-temperature 0 --ollama-think auto ^
  --timeout-seconds 300 --deadline-seconds 1800 --max-output-tokens 8192 ^
  --llm-calls 32 --tool-calls 64 --result-bytes 4096 --context-bytes 131072 ^
  --trace --ollama-limit-diagnostics --ollama-capture-limited-text
echo %ERRORLEVEL%
```

`--ollama-limit-diagnostics` adds a sanitized summary for an Ollama reply marked `length`. It shows field presence and sizes, tool-call shape counts, JSON and repetition hints, and reported tokens and durations. Generation speed is output tokens divided by the reported evaluation duration. Missing values stay `null`. These signals describe the reply before normalization. `--trace` remains sanitized.

`--ollama-capture-limited-text` additionally saves up to 4,096 UTF-8 bytes from the start of `message.content` under the ignored `data/diagnostics/ollama-limit-<run_id>.json` path. It requires the verified original synthetic snapshot. The filter withholds excerpts containing common credential markers, email addresses or explicit reasoning delimiters. Capture handles assistant text only. Headers, prompts, tool arguments, tool results and the separate `thinking` field stay out of the artifact. The report identifies the path or the reason the excerpt was unavailable. Remove the individual file when the diagnostic is no longer needed, for example `del "data\diagnostics\ollama-limit-<run_id>.json"` with the actual run ID.

Run `nvidia-smi -l 1` in another CMD window to observe device-wide GPU use and VRAM. Use `ollama ps` during generation to record `PROCESSOR`, `CONTEXT` and `RUNNER`, when available. `taskmgr` opens Task Manager for checking process and system RAM. Capture the process split and serving context while the model is loaded. Device-wide memory also includes unrelated allocations.

Keep the exit code, stop reason, analysis, evidence and call counters. Review argument validation and use the trace for per-turn elapsed time and tokens. Compare the sanitized limited-reply summary, local excerpt when available and hardware observations. End-to-end acceptance requires `completed`, exit 0, a valid analysis with traceable citations, explicit uncertainties when warranted and conclusions supported by the cited reads. A successful read can contribute evidence to a failed run. If G hits the limit again, use the observed output to assess the next change. A bounded, explicit synthesis turn over the collected evidence is a candidate when generation stalls while choosing more tools. It preserves autonomous evidence selection and adds one application-level stage where the model synthesizes without tools under the same output and citation checks.

### Experiment H — Separate collection and synthesis

The maintainer reported that run `8cc09fa418544ef0989c2867e3c75c78` executed five reads and rejected one call. In the continuation, Ollama reported `length` with 4,702 input tokens, 8,192 output tokens and 515 tool-call entries. It returned no assistant text and no separate thinking field. The adapter discarded the limited response and the run stopped after 177.43 s with `provider_limit`, exit 1 and no analysis. The diagnostic counts tool-call shapes. It does not establish whether the calls were duplicates or valid for the marketplace. Raising the output allowance again is outside Experiment H.

`--collection-rounds 2` enables the separate path for a live Ollama investigation. The model selects tools through the normal scoped executor. The first batch that adds new usable evidence under the existing progress rule triggers synthesis. One further collection turn is available if the first batch makes no progress and the budgets permit it. Empty conversation pages alone do not count as progress. The same loop stops collection when the model returns no calls or when the collection allowance is exhausted. Provider errors, blocked replies and limited generations remain terminal failures.

The application closes the collection conversation and opens a fresh one for synthesis with the same model and configuration. It passes the original scope and successful read results with their logical evidence IDs. Opaque pagination cursors, rejected calls and assistant tool-call history stay out of synthesis. The synthesis request uses `ToolChoice.NONE` and the existing Ollama structured output schema. It cannot execute tools. A returned analysis uses the original structure and citation validator. In this mode the service reports `insufficient_evidence` and exits with 1 when evidence is insufficient, even if it can return a structurally valid account of the limitations. Claims still require review against the cited evidence.

Both stages charge the same call, tool, elapsed time and application context budgets. Collection reserves one generation for synthesis, keeps a time allowance of up to one request timeout or half the deadline, whichever is smaller, and reserves space for the current synthesis input. If the complete synthesis input does not fit after a read, the run reports `context_budget`. Ollama receives `truncate:false` and `shift:false` in both stages. When the limit diagnostic identifies `initial_generation`, the `synthesis` event in the application trace identifies whether that generation started the dedicated synthesis conversation.

Run the jacket first from Windows CMD at the repository root:

```bat
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.main investigate ^
  --listing-id 038d4d5ec7475cf6979005a6438108d3 --db "data\marketplace.sqlite3" ^
  --start 2026-11-03 --end 2026-12-01 --as-of 2026-12-01T00:00:00Z ^
  --live --provider ollama --model qwen2.5:7b --ollama-url http://127.0.0.1:11434 ^
  --ollama-context-tokens 8192 --ollama-temperature 0 --ollama-think auto ^
  --max-output-tokens 2048 --timeout-seconds 120 --deadline-seconds 300 ^
  --llm-calls 6 --tool-calls 12 --result-bytes 4096 --context-bytes 32768 ^
  --collection-rounds 2 --trace --ollama-limit-diagnostics
echo %ERRORLEVEL%
```

```bat
.\.venv\Scripts\python.exe -B -X utf8 -m marketplace_agent.main investigate ^
  --listing-id 12821af187295d35b0710cee980cb3bf --db "data\marketplace.sqlite3" ^
  --start 2026-11-03 --end 2026-12-01 --as-of 2026-12-01T00:00:00Z ^
  --live --provider ollama --model qwen2.5:7b --ollama-url http://127.0.0.1:11434 ^
  --ollama-context-tokens 8192 --ollama-temperature 0 --ollama-think auto ^
  --max-output-tokens 2048 --timeout-seconds 120 --deadline-seconds 300 ^
  --llm-calls 6 --tool-calls 12 --result-bytes 4096 --context-bytes 32768 ^
  --collection-rounds 2 --trace --ollama-limit-diagnostics
echo %ERRORLEVEL%
```

Keep the exit code, stop reason, trace, analysis and evidence. Success requires a useful final analysis with valid citations and warranted uncertainties, supported by the actual reads. Context fit at 8,192 tokens and model behavior remain checks for the live run.

### Experiment I — Scoped facts and evidence sufficiency

The maintainer completed both H investigations at 8,192 context tokens. The jacket run `5ecceacc5418408dbdd1d0e678d3d64d` took 14.222 s, executed five reads and reported 3,489 input and 344 output tokens. The cavaquinho run `0007eb4773fa4f56b6b7c16cfd7d5177` took 6.775 s, executed six reads and reported 3,791 input and 349 output tokens. Each used two LLM calls and returned `completed` and exit 0. All 11 tool calls executed, with no timeouts, generation limits or paid API calls. Both results remained `unassessed`. That status reflected format and citation checks, with factual quality still subject to review.

Manual review found reversed contact-rate ordering and a missed SLA breach for the jacket. The cavaquinho analysis attributed seller and category rates to other scopes and described unavailable sales as absent. I prepares compact facts from the same successful reads. Python labels listing, seller, category and segment metrics separately, compares reported rates, distinguishes missing coverage from observed zero, and exposes SLA breach and market-sample availability. Each fact retains the original call ID. Price differences can support hypotheses about conversion while the causal effect remains uncertain.

The separate synthesis path now requires an available listing contact rate and a cited reference from the same run before returning `completed`. The reference can provide a comparable contact rate or a usable market price comparison. A seller comparison must include another listing. The final result must cite both the listing metrics and a usable reference. Without that basis, the run returns `insufficient_evidence`, even if it can describe individual observations such as late replies. Passing the check establishes a minimum basis for the conversion assessment. The free-text findings still require factual review.

For I, use the two Windows CMD commands in [experiment H](#experiment-h--separate-collection-and-synthesis) with all options unchanged.

#### Live results and technical acceptance

| Listing | Run ID | Result | Time | Input / output tokens | Tools executed / rejected |
|---|---|---|---:|---:|---:|
| Jaqueta sarja Horizonte | `c70f06cc39f74024a84ba7496489c8f9` | `completed`, exit 0 | 10.411 s | 2,346 / 256 | 5 / 0 |
| Cavaquinho Estação C3 | `3bcf19035fd54510a0e549be214a2234` | `insufficient_evidence`, exit 1 as expected | 5.427 s | 2,848 / 288 | 6 / 0 |

The maintainer approved the architecture, execution, autonomous collection and deterministic evidence sufficiency for the technical proof of concept. Full semantic accuracy remains unapproved. The jacket synthesis contained incorrect and contradictory comparisons. Review also found residual confusion about which entities owned reply metrics, omissions of relevant facts and evidence references, and incomplete factual verification of the generated text.

Phase 3 is complete as a functional technical proof of concept with these limitations. Phase 4 added direct presentation of deterministic facts with their source IDs and availability, and dedicated synthesis of hypotheses and recommendations.

## Phase 4 integrated validation

The final manual checks used the same synthetic listings and 28-day window as Experiment I, from November 3 to December 1, 2026, with the December 1 00:00 UTC cutoff. Both used local Ollama with `qwen2.5:7b`, an 8,192-token requested context, temperature 0, thinking `auto`, and up to 2,048 output tokens per generation. The app allowed at most two collection rounds. The elapsed times and token counts below come from the final CLI reports.

| Listing | Run ID | Result | Elapsed | Input / output tokens | LLM calls | Tools executed / rejected |
|---|---|---|---:|---:|---:|---:|
| Jaqueta sarja Horizonte | `5a97fd281a1745a29c6b12002079f2b9` | `completed` | 17.793 s | 2,748 / 577 | 2 | 3 / 0 |
| Cavaquinho Estação C3 | `171f8fd4c340471abe2362f65bca83b8` | `insufficient_evidence` | 10.494 s | 6,293 / 564 | 3 | 4 / 0 |

- **Jaqueta.** The model gathered listing, seller, and category metrics in one batch. Four checks accepted the decimal representation of the two category and segment contact rates with `matched_with_tolerance`. The other two proposals had no structured checks and remained `inconclusive`. The prose incorrectly described the listing's on-time reply rate as lower than the category and segment. The structured facts show 88.89% for the listing, above 64.21% for the category and 68.73% for the segment.
- **Cavaquinho.** Collection ended with an open gap after two rounds. View coverage was absent, so the listing contact rate was unavailable. Four malformed premises were isolated with `invalid_fact_check_field`, and all four affected proposals were `not_supported`. Two additional checks used a field absent from the fact index and remained `inconclusive`. The generated text called the unavailable contact rate low and attributed it to poor visibility. The observed data could not establish that cause.

Phase 4 is approved for deterministic fact output, autonomous collection, and structured premise validation. A `supported` basis confirms only the cited structured premises. The status of the run covers operational completion and evidence sufficiency, while written explanations, causal conclusions, and action suitability still require semantic review. These two live runs confirm the corrections for these cases. General semantic accuracy and performance remain unmeasured.

### Local model benchmarks after Phase 4

The four local `data/diagnostics/benchmark-*.json` reports use the same November 3–December 1 window and cutoff as the final checks above. Each requested 8,192 context tokens, temperature 0, a 120-second request timeout and 2,048 output tokens per generation. Times and token counts are per run. No tool request was rejected.

| Model | Listing | Thinking requested | Result | Elapsed | Input / output tokens | LLM calls | Tools executed |
|---|---|---|---|---:|---:|---:|---:|
| `qwen3:8b` | Jaqueta | auto | `completed` | 46.072 s | 1,916 / 1,859 | 2 | 2 |
| `qwen3:8b` | Cavaquinho | auto | `insufficient_evidence` | 48.409 s | 4,157 / 2,341 | 3 | 4 |
| `qwen3-vl:8b` | Jaqueta | auto | `provider_limit` | 85.582 s | 995 / 2,048 | 1 | 0 |
| `qwen3-vl:8b` | Jaqueta | off | `provider_limit` | 80.903 s | 993 / 2,048 | 1 | 0 |

I prefer `qwen3:8b` locally for its structured premises in this small sample. Both runs took longer than the corresponding `qwen2.5:7b` runs above. The latter remains an explicit alternative. Tool choices varied, and one run per listing cannot establish general superiority.

- **Jaqueta.** All six proposal bases were `supported`. The model still expressed cent amounts as whole reais. The asking price was BRL 270.00 and the median BRL 205.90. It called a 3.36% contact rate low without collecting a contact-rate benchmark. Partial sales coverage cannot establish unmet demand.
- **Cavaquinho.** Four proposal bases were `supported` and one was `inconclusive` because the listing contact rate was unavailable. Seven distinct buyers had made contact. Missing views prevent a rate calculation and do not establish poor engagement. The seller's partial coverage is distinct from the listing's absent coverage. The four comparable listings fell short of the required five.
- **VL.** Both initial generations ended with `done_reason=length`, empty content and no tool calls. The diagnostics reported thinking present even with `off` requested. Neither attempt reached synthesis. The cause and the model's ability to investigate under other settings remain inconclusive. The experimental tag was removed from the allowlist.

These reports predate durable storage. They remain local and are not imported into history. A supported premise never certifies the wording, units, causal explanation or proposed action.

## Phase 5.2 integrated validation

Six manual `qwen3:8b` runs used the same November 3–December 1, 2026 window and December 1 UTC cutoff in an isolated SQLite copy. The second run for each listing had one eligible prior investigation. The third had two eligible prior investigations and ran after the availability flag was added. SQLite reported six executions, six investigations, 16 evidence records, an `ok` integrity check and zero foreign key violations.

| Run | Outcome | Evidence records | Supported premises | Memory requests |
|---|---|---:|---:|---:|
| Jaqueta 1 | `completed` | 2 | 8 / 8 | 0 |
| Jaqueta 2 | `insufficient_evidence` | 2 | 4 / 4 | 0 |
| Cavaquinho 1 | `insufficient_evidence` | 3 | 4 / 12 | 0 |
| Cavaquinho 2 | `insufficient_evidence` | 3 | 10 / 10 | 0 |
| Jaqueta 3 | `completed` | 2 | 15 / 15 | 0 |
| Cavaquinho 3 | `insufficient_evidence` | 4 | 12 / 12 | 0 |

The first two jacket runs produced identical deterministic facts and cited the same usable listing and seller metrics. The second emitted the exact `insufficient_evidence` marker and stopped as insufficient under the previous rule. The third completed with listing metrics and a usable price reference. All three cavaquinho runs lacked an operational basis and reported insufficient evidence.

Operational sufficiency uses the deterministic basis and validated current citations. The synthesis preserves the model's uncertainty. The initial `eligible_history` flag and the tool description guide optional recall. Offline tests validated scoped retrieval and exclusion from current evidence. With zero history calls across six live runs, autonomous use by this model remains inconclusive, including after the flag was introduced.

The last two runs matched all 27 structured premises. In Jaqueta 3, the synthesis called the 3.36% contact rate low without a contact-rate benchmark, described zero observed sales without qualifying the partial coverage, and speculated about effects of price and SLA breaches. In Cavaquinho 3, the synthesis associated an undefined contact rate with weak engagement despite seven observed contacting buyers and absent views coverage. The supported rating applies to each structured premise. Descriptions, comparisons in prose and causal claims still require judgment.

## Phase 5.3 integrated validation

Two manual local Ollama runs with `qwen3:8b` reused the Phase 5.2 experimental history, the 28-day synthetic window and its December 1, 2026 UTC cutoff. Both chose to request human review. Neither trace contained a call to `get_previous_investigations`.

| Run | Source run ID | Outcome | Supported premises | Review disposition |
|---|---|---|---:|---|
| Jaqueta 4 | `e5eb79afb3b547e0a49d950bd1c6b1f3` | `completed` | 15 | `pending` |
| Cavaquinho 4 | `70d7c7167d1341f88ae5c681e9d667d7` | `insufficient_evidence` | 3 | `rejected` by local test operator |

The operator resolved the Cavaquinho request through the CLI with a reviewer label and note explicitly marked as test data. The identical replay produced byte-for-byte equal JSON, including the original resolution timestamp. The operator reported that a replay with a different note was rejected. SQLite reported schema v2, eight investigations, 22 evidence records, `ok` integrity and zero foreign key violations.

There were 18 supported structured premises. The Jaqueta synthesis still described a 3.36% contact rate as low without a contact-rate benchmark and generalized zero observed sales from partial sales coverage. The Cavaquinho correctly reported missing contact-rate coverage and four comparable listings against a minimum of five. Its description of improved seller responsiveness suggests a change over time that the current cohort comparison cannot establish. The autonomous review requests and the recorded disposition demonstrate the workflow. Assessing the prose and any causal claims still requires judgment.

## Phase 5.4 integrated validation

The procedure called for one Jaqueta 5 run and one Cavaquinho 5 run. SQLite contains two successive pairs. The remaining `jaqueta-5.json` and `cavaquinho-5.json` match the second pair by run ID. The first pair's terminal snapshots, evidence, reviews and follow-up records remain in SQLite, with no matching standalone JSON reports among the saved artifacts. All four persisted runs used Ollama with `qwen3:8b` and the November 3–December 1, 2026 window with a December 1 UTC cutoff. The saved JSONs confirm the requested provider settings for the second pair.

| Sequence | Listing | Run ID | Outcome | Evidence records | Follow-up |
|---:|---|---|---|---:|---|
| 9 | Jaqueta | `2b4539c7849c4ceab8fa6d27ef6e99e2` | `completed` | 4 | `pending` |
| 10 | Cavaquinho | `796ce018a82f4d1e8fcee77b12da04bc` | `insufficient_evidence` | 4 | `pending` |
| 11 | Jaqueta | `abab98b0c6554350a34d6739e58fe7e2` | `completed` | 2 | `duplicate`, linked to sequence 9 |
| 12 | Cavaquinho | `854d0e5374da4039b58fc160934ab7d8` | `invalid_final` | 4 | None persisted |

The three autonomous proposals shared a due time of December 15, 2026 at 00:00 UTC. The two listings retained distinct pending tasks. The second Jaqueta proposal had a different reason and cited evidence but shared the first Jaqueta task's dataset, listing, due time and idempotency key. Its duplicate record preserved its own source and references. This demonstrates deduplication with real model output.

The last Cavaquinho trace recorded `invalid_evidence_reference` at `$.review_request.evidence_call_ids[1]`. The human review validator requires each item to be a string in the final analysis's validated current citations. The trace identifies the failing field. It omits the rejected value, so it cannot distinguish a non-string value from a string outside that set. The investigation retained its four evidence records and facts. Final analysis, review and follow-up were absent. This behavior follows the existing Phase 5.3 validation rule before follow-up validation.

The final database reported schema v3, 12 executions, 12 investigations, 36 evidence records and five human reviews. SQLite integrity was `ok` with zero foreign key violations. The before and after exports of the first two reviews were byte-for-byte identical and matched the database. Jaqueta 4 remained pending and Cavaquinho 4 retained its experimental rejection.

The three targeted offline tests passed. The previous full offline suite passed 431 tests with 11 opt-in loopback tests skipped. The Jaqueta synthesis still called its contact rate low without a contact-rate benchmark in the second pair. The first Cavaquinho synthesis treated missing coverage as a possible explanation for weak buyer engagement. The collected facts recorded seven contacting buyers and an undefined contact rate. These observations leave causal and interpretive accuracy subject to review. The two archived traces contain zero memory requests. The first pair's counters and evidence records account for four marketplace reads per run. Autonomous recall by the live model remains inconclusive.
