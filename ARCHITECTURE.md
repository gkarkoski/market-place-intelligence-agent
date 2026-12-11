# Marketplace Intelligence Agent — Architecture

## 1. Context and goals
A fictional marketplace has more listings than analysts can manually investigate. The agent proactively identifies underperforming listings, investigates potential causes, generates evidence-backed recommendations and schedules reassessment. The MVP uses 1,000 synthetic listings and runs locally at a target monetary cost of zero (provider quotas and hardware constraints apply). The long-term goal is unattended 24/7 operation with measurable productivity, quality and reliability. A 10x–50x improvement is an aspirational business target, not a guaranteed result.

## 2. Approved decisions
| Decision | Choice | Rationale |
|---|---|---|
| Language | Python 3.11+ | Learn agent internals and ecosystem |
| Orchestration | Python-native loop | Transparent control, no agent framework |
| LLM | Fake by default, Gemini or local Ollama by explicit selection | Free-tier target, portable architecture |
| Persistence | SQLite | Low setup cost, local MVP |
| Interface | CLI first, API later | Validate core behavior before transport |
| Autonomy | Controlled | Evidence gathering and bounded internal actions |
| Dataset | 1,000 synthetic listings | Reproducible experiments |

No cloud deployment, vector database, multi-agent system or external marketplace integration is required for the MVP. Revisit only with demonstrated need and owner approval.

## 3. Logical architecture
```mermaid
flowchart TD
  CLI[CLI / future API] --> APP[Application services]
  S[Scheduler] --> Q[(SQLite task queue)]
  Q --> W[Worker]
  W --> APP
  APP --> A[Agent orchestrator]
  A --> P[LLM provider interface]
  P --> G[Gemini adapter]
  P --> L[Local adapter]
  A --> T[Validated tool registry]
  T --> R[Read repositories]
  R --> DB[(Read-only marketplace SQLite)]
  A --> V[Result validation and policy]
  V --> APP
  APP --> I[(SQLite investigation history)]
  APP --> Q
  APP --> H[Human review records]
  A --> O[Logs and evaluation]
```
Domain owns entities and invariants. Application owns use cases, ports, policies and orchestration. Infrastructure implements provider, persistence and scheduler ports. CLI is a thin composition root. Evaluation is separate from runtime decision-making. Dependencies point inward.

Target layout (create directories only as needed):
```text
src/marketplace_agent/
  domain/
  application/
    agent/
    tools/
    interfaces/
  infrastructure/
    llm/
    persistence/
    scheduling/
  evaluation/
  config.py
  main.py
tests/unit/
tests/integration/
data/
docs/
pyproject.toml
.env.example
.gitignore
README.md
```

## 4. Domain and synthetic data
| Entity | Purpose |
|---|---|
| Listing, Category, Seller | Listing attributes, category and seller identity |
| ProductFamily | Comparable product specifications within a category |
| ListingMetrics | Time-windowed views, contacts and known sales (if available) |
| Conversation, Message | Synthetic buyer/seller interactions and timestamps |
| Investigation, Finding, Recommendation | Evidence-backed analysis and proposed actions |
| AgentExecution | Run state, provider, timing, usage and failure metadata |
| HumanReview | Review reason, status and disposition |
| Task | Investigation or follow-up job, due time, idempotency key, lease and attempts |

Use deterministic seeded generation, stable identifiers, valid foreign keys and coherent timestamps. Include healthy controls, overpriced listings, unanswered conversations, incomplete listings, low traffic, mixed causes and insufficient evidence. Keep ground-truth scenario labels separate from runtime-accessible data. Use fictional identifiers and text; no personal data. Seed exactly 1,000 listings, with related records as needed. Do not claim the synthetic distribution represents OLX.

Contact rate is unique contacting buyers divided by views for a consistent window with complete view coverage and positive views. Response metrics distinguish on-time replies, late replies, no reply observed before the cutoff, and SLA breaches. The denominator is conversations whose SLA deadline strictly precedes the cutoff. Each rate is undefined when the denominator is zero. Price deviation is `(listing price - comparable median) / comparable median` when the sample meets its configured minimum and the median is positive. Phase 2 compares offers published before the cutoff in the same product family, category, condition and region, excluding the subject listing. A product family represents equivalent specifications within a category. Price comparisons use static snapshot asking prices. Sales coverage is independent from view coverage, and a buyer contact does not establish a sale. See [the Phase 2 data model](docs/phase-2-data-model.md) for the full metric contract.

## 5. Agent loop and provider contract
Use a typed provider-neutral request/response contract: messages/context, tool specifications and limits in; assistant content, normalized tool calls with unique IDs, finish reason and usage metadata out. Preserve provider-specific continuation metadata inside the adapter when required. Capability differences must be explicit; never silently fake tool support. Use native function calling where supported. A fake provider is mandatory for tests. Gemini model name is configuration, not a hard-coded assumption; verify available models and free-tier access before a live smoke test. Ollama and llama.cpp are distinct runtimes; implement the selected local adapter only after testing tool-call compatibility.

Execution:
1. Receive a task with listing ID, objective and execution budget.
2. Build trusted instructions and scoped context; optionally load previous validated investigations.
3. Ask the provider for a next tool call or final structured result.
4. Validate tool name, schema, scope and budget; execute permitted read tools and return bounded results linked to call IDs.
5. Repeat until a valid final result, a policy stop or exhausted budget. No predetermined all-tools sequence.
6. Validate result structure, evidence references and whether the evidence supports the conclusions. Persist the investigation, review request and follow-up through application services transactionally and idempotently.
7. Record metrics and terminal status. Route invalid or inconclusive results to review, not fabricated conclusions.

Set a configurable LLM call limit per investigation and cap both LLM calls and investigation counts over a configurable period. Proposed defaults for a run are 8 model turns, 12 tool calls and 120 seconds. Start with one concurrent worker, bounded output size and configurable provider token/request budgets. No unlimited loops. If token usage or pricing is unavailable, record unknown rather than zero. Enforce timeouts at I/O boundaries.

Phase 3 implements the single-run, read-only path through a provider-neutral application service. It resolves an immutable scope from one listing before creating the provider. Six registered tools receive permissions from that scope, and the application validates requested batches before reading. One provider instance, cursor map and cache belong to each run. The last available generation is sent with tool choice `NONE`, including pending results in their original order through the Phase 1 continuation contract. The provisional final result contains a summary, successful evidence IDs and uncertainties. Structural validity and citation provenance are checked in Phase 3. Semantic verification and durable actions arrive in later phases.

Phase 3 defaults to 8 generations, 12 admitted tool calls, a 120-second cooperative deadline, a per-request timeout of 20 seconds, 1,024 output tokens per generation, 4 KiB per tool result and 32 KiB of serialized application-controlled context. Provider-maintained history is outside application byte accounting. SQLite uses read-only connections with a short busy timeout and a deadline-aware progress handler. Process supervision, robust cancellation and execution isolation are Phase 7 decisions. See [Phase 3 technical notes](docs/phase-3-agent-loop.md) for the implemented contracts, accounting and failure modes.

The investigation instruction and tool descriptions tell the model that the application has already authorized scope. Empty-argument tools receive `{}`. Conversation pagination accepts an optional page size and the opaque cursor issued by that tool in this run. The same application validators reject invalid calls for each provider. Corrective feedback derives from validation metadata and fixed guidance, and fits within the existing result and context byte limits.

The Ollama CLI can separate autonomous collection and synthesis. The application switches once the collected facts provide a usable conversion assessment basis or collection stops within its existing bounds. It builds a fresh no-tools request from the authorized scope and successful reads. The stages share one investigation budget and use the same model and adapter. After successful synthesis and validation, operational completion requires a deterministic assessment basis and citations to both current sources that form it. The application preserves every validated uncertainty in the analysis, including the `insufficient_evidence` marker. Interpretive or causal uncertainty remains possible even with an operationally sufficient basis.

Phase 4.1 adds `facts` to the investigation result. The application projects the sanitized successful reads through the existing deterministic fact preparation and includes the authorized window and original call IDs. `facts` carries the canonical metrics, comparisons, coverage and availability states in both investigation modes.

Phase 4.2 guides the model toward relevant reads and discourages repeated reads and unnecessary pagination. Dedicated collection reports the effective round allowance, including the current round, and encourages batches of independent, relevant reads. A continuation can carry the updated allowance and a compact hint about missing listing metrics, unavailable listing contact rate or missing usable references. The model chooses the next tools or stops. The application keeps actual tool results intact, omits the hint if it would exceed byte budgets and reuses cached results for identical successful reads. Cache hits still count against the tool-call limit. The trace records `ended_with_open_gap` with the reason for ending collection and the outstanding gap when handing off to synthesis without a usable assessment basis.

The `analysis` contract retains its summary, citation list and uncertainties. Dedicated synthesis adds `interpretation` with separate hypotheses and recommendations, each citing original evidence IDs from the same run. Citation and shape checks establish provenance.

Phase 4.3 checks structured `fact_checks` from dedicated synthesis against the canonical facts already published in the result. `checkable_fields` groups available field paths by their original evidence IDs in the synthesis input, using the same fact index as the validator. A premise names a scoped field and its expected value. The model supplies checks for relevant premises and can leave the list empty when no premise is checkable. A benchmark comparison requires both original calls, while a listing or cohort metric requires its own origin. A proposal's `basis_status` is `not_supported` if a check is rejected, contradicts the facts or omits a required citation. A basis is `supported` when every supplied check matches and at least one was supplied. Otherwise it is `inconclusive`. Unknown fields, unavailable values and legacy proposals without checks can yield inconclusive results. Missing measurements and measured zero remain distinct.

Continuous ratios and averages allow `math.isclose` with `rel_tol=1e-12` and `abs_tol=1e-15` to absorb decimal serialization differences. Counts, prices in cents, booleans, comparison directions and other categorical values use exact equality. A malformed premise within a valid list is replaced in place by a sanitized rejection containing its code and field path. The remaining premises and proposals are still evaluated. Invalid list structure, list limits and citation integrity are enforced at their existing boundaries.

`decision_validation.model_text_status` marks generated prose as inconclusive in both investigation modes. A `supported` basis covers only the structured premises supplied with the proposal. Semantic alignment with the model's sentence, causal conclusions and action suitability still require review. A rejected final response produces an `invalid_final` trace event with a fixed diagnostic code and a schema-based field path. A rejected individual premise produces `fact_check_rejected` with the same diagnostic fields. Malformed JSON uses the root path `$`. The diagnostics contain no rejected model text or values. Validation uses only in-memory facts from the current run and makes no provider calls or writes. The investigation status describes execution and evidence sufficiency. [Phase 4 integrated validation](docs/phase-3-agent-loop.md#phase-4-integrated-validation)

Ollama is an explicitly selected local REST adapter for Phase 3. Its defaults are a configurable 8,192-token context and temperature 0. The application permits an explicit output budget up to 32,768 tokens, with provider-specific configuration checks at the CLI boundary. The CLI composes Ollama with the same investigation service, tool executor and final-output contract. The adapter owns the local HTTP exchange, model capability checks, ordered message replay and native call identifiers. The application retains authorization and evidence validation. Ollama tool selection and context guarantees are recorded in the [local adapter contract](docs/phase-3-agent-loop.md#local-ollama-adapter).

## 6. Tool contracts and permission boundary
| Tool / capability | Contract and permission |
|---|---|
| get_listing | Read scoped listing attributes |
| get_listing_metrics | Read metrics for a bounded window |
| get_market_comparison | Read aggregate statistics and sample size for listings allowed by the investigation's comparability policy |
| get_seller_metrics | Read permitted response aggregates for the investigated listing's seller |
| get_conversations | Read bounded, synthetic conversation data |
| get_category_metrics | Read permitted benchmark aggregates and sample size for the investigated listing's category |
| get_previous_investigations | Read bounded historical context for the authorized listing and dataset, subject to the analysis cutoff |
| save_investigation | Application-mediated validated write |
| request_human_review | Optional structured review proposal. The application validates it and creates one pending request per investigation. |
| schedule_follow_up | Optional proposal for a future investigation of the scoped listing. The application validates and deduplicates the task. |

The final three capabilities use structured action proposals followed by deterministic policy enforcement. Each read tool declares its access scope. Reject out-of-scope listing requests, invalid dates, arbitrary SQL, unregistered functions and excessive data requests. Aggregate permissions authorize only the stated summaries and sample sizes. No real seller contact, price change, deletion or external action.

A final result includes the listing ID, verifiable observations with supporting evidence IDs, hypotheses, recommendations, uncertainties, a review reason if applicable and an optional follow-up proposal. Validate whether cited evidence supports each conclusion. LLM confidence scores alone cannot authorize actions.

## 7. Persistence, scheduling and 24/7 operation
Use SQLite with explicit versioned schema migrations, foreign keys, short transactions, busy timeout and WAL where supported. Store timestamps in UTC. Keep synthetic data separate from evaluation labels at the access layer.

### Phase 5.1 — Persistent investigation storage

The CLI injects an [InvestigationStore](src/marketplace_agent/application/interfaces/investigation_store.py) into the application service. The [SQLite adapter](src/marketplace_agent/infrastructure/persistence/investigations.py) owns a separate file next to the marketplace. Its application ID and schema version distinguish it from the seed database. The six marketplace tools keep their read-only connection. The application controls writes and diagnostic runners can omit the store.

After provider cleanup and result validation, one short `BEGIN IMMEDIATE` transaction commits the terminal snapshot across three tables or rolls it all back.

| Table | Content |
|---|---|
| `executions` | Unique run ID, dataset fingerprint, listing, UTC recording time, SLA, sample minimum, provider, model, elapsed time, stop reason, counters, reported usage and normalized failure details |
| `investigation_evidence` | Ordered scoped excerpts and cached aliases. A composite foreign key resolves each alias within the same run. |
| `investigations` | Structured JSON for facts including the window, analysis and uncertainties, hypotheses and recommendations under `interpretation`, and aligned `decision_validation` results |

The service checks citations and premises before saving. Unsupported and inconclusive proposals retain their status for inspection. Storage grants no action authority. A scoped failure retains any evidence collected before termination and leaves missing analysis or validation null. Requests rejected before scope resolution create no history. The elapsed time covers the investigation through finalization, excluding the subsequent database write.

The repository serializes competing writes before checking the unique run ID and SHA-256 digest of the durable fields. An identical replay succeeds without writing another row. A different snapshot or scope with the same ID raises a conflict. A fresh invocation creates another run, even for the same listing and window. Both history queries require the seed receipt fingerprint and listing ID. The repository orders entries by insertion sequence. The fingerprint identifies the seed snapshot and is not recomputed on every run.

Committed records survive process restarts. In-flight work, provider conversations, prompts, credentials, tool arguments, full conversation bodies, trace events and diagnostic captures stay outside history. There is no automatic history retrieval, interrupted-run resumption or follow-up execution in this increment.

### Phase 5.2 — Agent Memory

The registry offers `get_previous_investigations` when a history store is configured. The executor receives only a scoped read callback. The model can request `{}` or skip the read. The [history projection](src/marketplace_agent/application/tools/history.py) reuses `list_run_ids` and `get` with the dataset receipt fingerprint and authorized listing ID. The query filters by the saved UTC analysis cutoff before limiting the newest commits. Recording time tracks wall-clock execution separately from the synthetic observation window. Earlier runs with the same cutoff remain eligible.

When the tool is available, the initial context carries `eligible_history`. The application checks the same listing, dataset and cutoff with a one-ID lookup and sends only the resulting `true` or `false`. A lookup error produces `null` and a trace event. The tool description gives examples of when recall can guide an investigation. Loading snapshots remains an optional tool action.

The response contains up to two prior runs. It preserves the recording time, window, run ID, stop reason, evidence status, SLA and sample minimum. Selected historical metrics are separate from generated hypotheses and recommendations. Each proposal keeps its citations and original `basis_status`. The saved `model_text_status` applies to the prose. A prior `supported` rating only confirms the prior structured premises. No previous text grants authority or counts as a current measurement.

Historical references use `run_id/call_id` to prevent collisions with current calls. The projection retains the original source of cited cache aliases. The tool call itself and any cache hit are excluded from current evidence, deterministic facts, checkable fields and sufficiency checks. Dedicated synthesis receives a separate `historical_context` only after a successful request. The next durable result does not recursively embed that context. The model can still misinterpret prior material in its prose.

The tool shares the existing call, time, result and context budgets. A third eligible ID signals `has_more` without loading another snapshot. When space is tight, the executor first drops the older entry and flags `has_more`, then removes whole proposals or metrics with `details_truncated`. If the minimum envelope cannot fit, it returns `result_too_large`. A failed lookup returns `read_failed` and an empty history returns a successful empty list.

### Phase 5.3 — Human Review

With a store configured, the final response can include an optional `review_request` with `reason` and `evidence_call_ids`. The model chooses whether human judgment would help, including for unresolved discrepancies and data gaps. Citations must come from the validated current analysis. An empty list is valid when a review concerns a gap with no supporting citation. The final validator rejects review objects with unknown fields, blank or oversized reasons, and invalid or duplicate references. A request can be accepted with either `completed` or `insufficient_evidence`, following successful synthesis and validation.

An invalid action citation causes `invalid_final`. The collected facts and evidence remain in the durable record. Final analysis and proposed actions require a valid final response.

The application commits the pending request in the same transaction as its source investigation, using the run ID as a unique key and foreign key. The request keeps its original reason, evidence references and UTC timestamp. Replaying the same investigation preserves its request and any human disposition. The history database migrates to schema v2 on write. Existing v1 history is readable before migration.

Local operators use `review list`, `review show` and `review resolve`. The CLI derives the dataset fingerprint from the selected marketplace, and detail and resolution require the source listing and run IDs. A resolution records `approved` or `rejected`, an operator name, a note and the UTC resolution time. The first committed resolution is final. An identical replay returns the stored result and a conflicting replay gets an error. The recorded reviewer name is local operator attribution. A disposition records a human judgment for audit purposes.

### Phase 5.4 — Scheduled Follow-up

The final response can include an optional `follow_up_request` with `reason`, `evidence_call_ids` and `due_date`. The model chooses whether a future investigation would help. The reason must be nonblank and at most 300 characters. Citations must be unique and drawn from the validated current analysis. An uncited data gap can use an empty list. A request can be accepted after successful validation when the investigation ends as `completed` or `insufficient_evidence`.

`due_date` is a calendar date in `YYYY-MM-DD` format and schedules a task from 00:00 UTC that day. It must be strictly later than both the current UTC date and the source analysis cutoff date. The model receives the later of those dates as `follow_up_after`. The store checks the date again when writing a new proposal.

Schema v3 stores the proposal and source investigation in one transaction. The application derives the idempotency key from the dataset fingerprint, listing ID and UTC due time. One pending task is allowed per key. A duplicate proposal from a different run retains its reason and source for audit and references the original task with status `duplicate`. An identical replay of a saved run preserves the original task and timestamps. History from schema v1 and v2 stays readable before the write migration.

`follow-up list --listing-id ID` reports scoped tasks and duplicate audit records in due-time order. The optional `--db` parameter selects the dataset and its corresponding history. Pending tasks are reserved for Phase 6 consumption.

In the [integrated validation](docs/phase-3-agent-loop.md#phase-54-integrated-validation), independent runs proposed the same due date for the same listing and dataset. The second proposal retained its own reason and source, shared the original idempotency key and linked to the original pending task. A different listing with the same due date retained a distinct pending task.

### Planned scheduler and worker

Phase 6 adds worker consumption, atomic claims with leases, expiration and recovery. A task proceeds from pending to running to succeeded. A transient failure returns it to pending with the next due time. Exhausted attempts and permanent failures move it to a reviewable failed state. Track attempts and use claim token and fencing checks to prevent stale workers from committing results. Persist the result and terminal task state atomically where feasible. At-least-once delivery requires protection from duplicate business effects. Keep model calls outside SQLite write transactions.

The scheduler periodically scans listings and creates deduplicated tasks using deterministic configurable rules (minimum sample, benchmark gap, cooldown). Candidate discovery makes no LLM calls. The worker consumes and processes queued investigations and due follow-ups. It polls with bounded idle delay, shuts down gracefully and retries transient errors with bounded exponential backoff and jitter. Respect quotas, backpressure and budget exhaustion. Start with a single worker; SQLite is not a distributed queue.

The Phase 6 unattended demonstration runs locally for a bounded duration with the fake LLM provider. Continuous operation with a real provider requires owner approval of the Phase 7 reliability criteria. Continuous availability requires a running host/process supervisor; laptop sleep or shutdown stops execution. Docker is a later packaging step, not a guarantee of uptime.

## 8. Evaluation and observability
Structured logs: run/task/listing IDs, provider/model, tool name, durations, outcome, retry count, usage and error category. Avoid secrets and full prompts by default. Record wall-clock latency, throughput, failure rate, escalation rate, evidence validity, diagnosis precision/recall on held-out synthetic cases, and cost per successful investigation where known. Compare with a deterministic baseline and timed manual sample under equivalent quality requirements. Report throughput multiplier separately from human-hours saved; include review time, quotas, errors and cost assumptions. Do not infer causal impact from synthetic data or promise 10x–50x.

## 9. Interface and evolution
Proposed CLI commands: `seed`, `investigate --listing-id`, `scan`, `worker`, `review`, `evaluate`. Exact syntax may be refined during implementation. API later wraps existing use cases (no duplicate business logic), with input validation and explicit authorization before exposure. Local-only by default. Future migration to PostgreSQL, managed queue, cloud worker, RAG or multi-agent orchestration requires a documented bottleneck and owner approval.
