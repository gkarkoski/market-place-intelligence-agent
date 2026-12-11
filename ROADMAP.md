# Marketplace Intelligence Agent — Roadmap

The owner authorizes one phase at a time. Phases without a recorded status are pending. Each phase requires tests, a demonstration, a report of limitations and explicit owner approval before proceeding.

## Phase 0 — Repository and environment
**Status:** awaiting review. Verified on Windows PowerShell with the installed CPython 3.12.10: editable installation, CLI help, offline pytest smoke test and Git ignore rules.

**Deliverables:** inspect existing repo; initialize only if necessary; create minimal installable Python package, pyproject.toml, pinned development constraints, .gitignore, .env.example, README with setup commands, pytest smoke test and CLI help. Keep AGENTS.md, ARCHITECTURE.md and ROADMAP.md tracked in Git. No real API calls or credentials.
**Acceptance:** local virtual environment setup documented for Windows PowerShell; package installs; CLI help works; pytest passes offline; secrets and generated artifacts ignored. Explain package layout and dependency choices.

## Phase 1 — Provider abstraction and Gemini smoke test
**Status:** approved (completed). The offline suite was rerun on Windows with Python 3.12.10 and passed all 43 tests. The fake provider smoke was previously verified without the SDK. The maintainer ran the live smoke test with `gemini-3.1-flash-lite` and reported `Provider smoke passed (gemini).` The command and observed output are recorded in the [README](README.md#phase-1-smoke-test-evidence).

**Deliverables:** typed provider interface and normalized tool-call/result contracts, deterministic fake provider, Gemini adapter with configurable model, timeout and error mapping; optional opt-in live smoke command. Verify available free-tier model and SDK behavior before choosing a model. Never enable billing. If unavailable, report blocker and propose Ollama or llama.cpp with tool-capable model; do not silently switch.
**Acceptance:** fake provider tests pass; malformed responses and provider failures handled; optional live test result explicitly reported as passed, failed or not run. No API key in source or logs. Explain provider abstraction and native tool calling.

## Phase 2 — Domain, SQLite and synthetic marketplace
**Status:** approved (completed). The full offline suite passed 75 tests on Windows with Python 3.12.10 and SQLite 3.49.1. The maintainer verified seed reuse, listing reads, metrics, and the comparable-sample threshold through the CLI. Final validation covered the four response rates, exclusive SLA and historical cutoffs, reasons for undefined contact rates, benchmark population context, and seed constraints. Baseline v1 remains seed 42 at the 2026-12-01 UTC cutoff, with 1,000 listings, 250 sellers, eight categories, 56 days of history and 52 comparable segments. The runtime database retained fingerprint `4f0ffe6ca2133839cbfd254ad5d653744d916fe47e3c031fe76896672553fe9e` and passed SQLite, foreign-key and temporal checks. The quality report and evaluation observations were refreshed, preserving all 1,000 original listing-to-label associations. See the [acceptance evidence and limitations](docs/phase-2-data-model.md#phase-2-acceptance-evidence).

**Deliverables:** domain entities, versioned schema, repositories, deterministic seed with exactly 1,000 listings and related metrics/conversations; healthy controls and multiple known failure patterns; separate evaluation labels. CLI seed command and basic read queries.
**Acceptance:** repeatable seed; no duplicates on safe rerun; foreign keys valid; metric calculations tested including zero denominators and missing data; no real data; evaluation labels inaccessible to runtime tools. Explain data model and metric definitions.

## Phase 3 — Read tools and agent loop
**Status:** complete as a functional technical proof of concept with known limitations. In Experiment I, the jacket completed and the cavaquinho correctly returned `insufficient_evidence`. The maintainer approved execution, autonomous collection and deterministic evidence sufficiency. Full semantic accuracy remains unapproved. See the [live results and limitations](docs/phase-3-agent-loop.md#live-results-and-technical-acceptance).

**Deliverables:** typed tool registry, scoped read tools for listing, metrics, comparables, seller, conversations and category; bounded provider-driven loop; evidence identifiers and structured final response. CLI investigate command. Use fake provider first; live run optional.
**Acceptance:** scripted fake-provider tests show different tool sequences based on evidence; invalid arguments, unknown tools, out-of-scope listing access, malformed output and iteration exhaustion handled; seller, category and comparable-listing aggregates require explicit scope permissions; no fixed all-tools pipeline; no unmediated writes. Demonstrate one healthy and one underperforming listing. Explain model/tool/application responsibilities.

## Phase 4 — Investigation policy and validated decisions
**Status:** approved (completed). The final live Ollama runs confirmed autonomous collection, deterministic fact output, numeric premise tolerance and isolation of invalid premises. Generated prose and causal conclusions still require review. See the [integrated validation results](docs/phase-3-agent-loop.md#phase-4-integrated-validation).

**Deliverables:** objective-specific prompt, evidence validation, configurable benchmark/sample rules, structured observations, hypotheses, recommendations and uncertainties, and review criteria. Treat tool content as untrusted. Use structured proposals for internal actions, not unrestricted write tools.
**Acceptance:** tests cover multiple plausible causes, insufficient evidence, contradictory data and prompt injection attempts. Reject invalid evidence references, mark unsupported structured premises, and flag generated prose for semantic review. LLM confidence scores alone cannot authorize actions. No marketplace mutation. Explain why deterministic policy is outside the model.

### Phase 4.1 — Deterministic Output

**Status:** approved (completed). The CLI emits `facts` from scoped tool results with original call IDs, entity labels, comparison directions, coverage and availability states. The existing `analysis` field carries the model's interpretation. Offline regressions exercise the jacket's comparison and SLA cases, the cavaquinho's missing coverage, and fact output when synthesis fails.

### Phase 4.2 — Investigation Policy

**Status:** approved (completed). The standard loop guides the model toward relevant, non-redundant reads. Dedicated collection can continue within its existing budget when the conversion assessment lacks a usable basis. Dedicated synthesis separates cited hypotheses and recommendations from deterministic facts and explicit uncertainties. Offline coverage includes alternate reference choices, repeated reads, unavailable coverage, context limits and invalid citations.

### Phase 4.3 — Decision Validation

**Status:** approved (completed). The application checks explicit proposal premises against scoped facts and their original citations. Offline regressions cover reversed comparisons, mixed scopes, response SLA, zero versus missing sales, insufficient samples and invalid evidence references. `supported` confirms only structured premises. Generated text still requires semantic review.

**Integrated validation:** the jacket completed with `matched_with_tolerance` for numeric premises. The cavaquinho preserved its synthesis and returned `insufficient_evidence`, with four malformed premises isolated and their affected proposals marked `not_supported`. [Evidence and semantic limitations](docs/phase-3-agent-loop.md#phase-4-integrated-validation)

## Phase 5 — Persistent memory and internal actions
**Status:** approved (completed). Integrated validation covered durable history, human review, autonomous follow-up proposals and deduplication. Offline tests validated scoped memory retrieval. Voluntary recall by the live model remains inconclusive, and generated prose still requires semantic review. The [local benchmarks](docs/phase-3-agent-loop.md#local-model-benchmarks-after-phase-4) informed the preference for `qwen3:8b`. Explicit selection remains mandatory, with `qwen2.5:7b` available as an alternative.

**Deliverables:** store executions, evidence, investigations, recommendations and human review records; retrieve previous investigations; persist approved follow-up proposals as tasks with a due time and an idempotency key; transactional idempotent writes. CLI review listing and history retrieval.
**Acceptance:** restart retains history; duplicate execution/task does not duplicate business effects; invalid proposals rejected; history scoped to listing; no vector database unless separately approved. Explain working state versus persistent memory.

### Phase 5.1 — Persistent Investigation Storage

**Status:** approved (completed). The CLI saves scoped terminal results in a separate SQLite file. Offline checks cover restart recovery, dataset and listing isolation, concurrent replay, conflicting IDs, rollback and failed synthesis. See the [storage contract](ARCHITECTURE.md#phase-51--persistent-investigation-storage).

**Scope:** executions, evidence, deterministic facts, analysis, hypotheses, recommendations and validation outcomes. The marketplace remains read-only during investigation.

**Verification:** 383 offline tests passed and 11 opt-in loopback tests were skipped. A separate Python process recovered the Fake provider's completed price investigation and all three evidence entries after the CLI exited, using a temporary copy of the seed database. The original dataset and evaluation file retained their SHA-256 hashes.

### Phase 5.2 — Agent Memory

**Status:** approved (completed with an experimental limitation). The agent may request `get_previous_investigations` within its existing budgets. Only prior runs for the same dataset and listing with an eligible cutoff can supply context. The application keeps historical references and prior interpretations separate from current evidence. See the [memory contract](ARCHITECTURE.md#phase-52--agent-memory).

**Scope:** optional read-only recall.

**Verification:** six manual `qwen3:8b` runs persisted six investigations and 16 evidence records with zero foreign key violations. Jaqueta 3 completed and Cavaquinho 3 reported insufficient evidence. All 27 premises in those two runs were supported, with semantic limitations in the generated text. Offline tests validated memory retrieval. The model made zero history calls across all six runs, so autonomous live recall remains inconclusive. [Integrated observations and correction](docs/phase-3-agent-loop.md#phase-52-integrated-validation)

**Offline revalidation:** 402 tests passed and 11 opt-in loopback cases were skipped. Regression coverage checks equivalent facts and citations with different model caveats, history eligibility by listing, dataset and cutoff, and recovery when the availability lookup fails.

### Phase 5.3 — Human Review

**Status:** approved (completed). The model can propose internal review in a final structured result. The application validates the reason and citations and stores at most one pending request atomically with its source investigation. Local operators can list, inspect and resolve scoped requests through the CLI. [Review contract](ARCHITECTURE.md#phase-53--human-review)

**Scope:** durable internal review requests and one auditable manual disposition per run.

**Verification:** 414 offline tests passed and 11 opt-in loopback tests were skipped. Two live Ollama runs generated two autonomous review requests and 18 supported premises. The Cavaquinho request was resolved manually and the Jaqueta request remained pending. The identical resolution replay was byte-for-byte equal and the operator reported that the conflicting replay was rejected. Schema v2 retained eight investigations and 22 evidence records with zero foreign key violations. [Integrated validation and limitations](docs/phase-3-agent-loop.md#phase-53-integrated-validation)

### Phase 5.4 — Scheduled Follow-up

**Status:** approved (completed). The agent can propose a future investigation of the same listing. The application validates the date and current citations, then commits an auditable pending task or duplicate record with the source investigation. The CLI provides scoped listing of follow-up records. [Follow-up contract](ARCHITECTURE.md#phase-54--scheduled-follow-up)

**Verification:** Four live `qwen3:8b` runs produced three follow-up proposals. Two became pending tasks and one was linked to the original task as a duplicate. Schema v3 contained 12 investigations, 36 evidence records and five reviews, with SQLite integrity `ok` and zero foreign key violations. The two earlier reviews were preserved byte for byte. The last Cavaquinho result returned `invalid_final` because a review citation failed the existing validation rule. The three targeted offline tests passed, and the previous full suite passed 431 tests with 11 opt-in loopback tests skipped. [Integrated validation and limitations](docs/phase-3-agent-loop.md#phase-54-integrated-validation)

## Phase 6 — Proactive scheduler and worker (24/7 design)
**Deliverables:** scheduler for periodic deterministic candidate scans and task creation without LLM calls; worker to consume the durable SQLite queue and process investigations and due follow-ups; atomic claims, leases, expiration, fencing, recovery, bounded retries and graceful shutdown; CLI scan and worker commands. Single worker initially.
**Acceptance:** new work discovered without user prompt or LLM calls; simulated crash and expired lease recover; stale worker cannot commit; duplicates suppressed; transient failures retry, permanent failures become reviewable; quotas and idle behavior respected. Demonstrate unattended local execution for a bounded duration with the fake LLM provider and document that host uptime is required. Explain at-least-once semantics.

## Phase 7 — Reliability, guardrails and observability
**Deliverables:** centralized budgets with configurable LLM call ceilings per investigation and per period, and an investigation ceiling per period; timeouts, retry policy, structured logs, run/task correlation, provider usage and rate-limit handling; review and failure inspection; secure configuration.
**Acceptance:** offline tests cover timeout, per-investigation and per-period budget exhaustion, malformed calls, injection, duplicate tasks, retry limits and graceful shutdown; no secrets in logs; failures visible and recoverable; unknown costs reported as unknown. Demonstrate failure scenarios and explain operational tradeoffs. Continuous operation with a real provider requires owner approval of these reliability criteria.

## Phase 8 — Evaluation, productivity and ROI
**Deliverables:** held-out synthetic evaluation cases, deterministic baseline, optional bounded live evaluation, quality metrics, latency, throughput, human review time and cost tracking. CLI evaluate command and reproducible report.
**Acceptance:** report sample size, scenario distribution, provider/model, quality metrics, failure rate, escalation, throughput and assumptions; distinguish synthetic/fake/live results; compare equivalent-quality tasks; measure or clearly label estimated human time and costs. No fabricated 10x–50x claims. Explain bottlenecks and limitations.

## Phase 9 — Packaging, documentation and future API
**Deliverables:** Dockerfile and local run instructions, final English README with architecture, example runs, evaluation results and limitations. Propose API contract after CLI is stable; implement thin local FastAPI adapter only with owner approval of dependency and exposure policy. No cloud deployment by default.
**Acceptance:** documented clean setup works where tested; container build/run status reported accurately; persistence survives restart when volume configured; README distinguishes current functionality from future work; API, if approved, reuses use cases and validates input. Provide demo script and interview-ready explanation.

## Phase completion report template
- Phase and status: pending / in progress / awaiting review / approved / blocked.
- Scope implemented and files changed.
- Design decisions and deviations requiring approval.
- Exact commands executed and actual results; checks not run.
- Manual demonstration instructions and expected behavior.
- Known limitations, risks, costs and unresolved issues.
- Learning notes for the owner.
- Next phase proposal (do not start without authorization).
