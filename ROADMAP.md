# Marketplace Intelligence Agent — Roadmap

All phases are initially pending. The architectural decisions are approved; implementation has not started. The owner authorizes one phase at a time. Do not interpret this roadmap as permission to implement everything. Each phase requires tests, a demonstration, a report of limitations and explicit owner approval before proceeding.

## Phase 0 — Repository and environment
**Deliverables:** inspect existing repo; initialize only if necessary; create minimal installable Python package, pyproject.toml, .gitignore, .env.example, README with setup commands, pytest smoke test and CLI help. Preserve the three planning documents. No real API calls or credentials.
**Acceptance:** local virtual environment setup documented for Windows PowerShell; package installs; CLI help works; pytest passes offline; secrets and generated artifacts ignored. Explain package layout and dependency choices.

## Phase 1 — Provider abstraction and Gemini smoke test
**Deliverables:** typed provider interface and normalized tool-call/result contracts, deterministic fake provider, Gemini adapter with configurable model, timeout and error mapping; optional opt-in live smoke command. Verify available free-tier model and SDK behavior before choosing a model. Never enable billing. If unavailable, report blocker and propose Ollama or llama.cpp with tool-capable model; do not silently switch.
**Acceptance:** fake provider tests pass; malformed responses and provider failures handled; optional live test result explicitly reported as passed, failed or not run. No API key in source or logs. Explain provider abstraction and native tool calling.

## Phase 2 — Domain, SQLite and synthetic marketplace
**Deliverables:** domain entities, versioned schema, repositories, deterministic seed with exactly 1,000 listings and related metrics/conversations; healthy controls and multiple known failure patterns; separate evaluation labels. CLI seed command and basic read queries.
**Acceptance:** repeatable seed; no duplicates on safe rerun; foreign keys valid; metric calculations tested including zero denominators and missing data; no real data; evaluation labels inaccessible to runtime tools. Explain data model and metric definitions.

## Phase 3 — Read tools and agent loop
**Deliverables:** typed tool registry, scoped read tools for listing, metrics, comparables, seller, conversations and category; bounded provider-driven loop; evidence identifiers and structured final response. CLI investigate command. Use fake provider first; live run optional.
**Acceptance:** scripted fake-provider tests show different tool sequences based on evidence; invalid arguments, unknown tools, cross-listing access, malformed output and iteration exhaustion handled; no fixed all-tools pipeline; no unmediated writes. Demonstrate one healthy and one underperforming listing. Explain model/tool/application responsibilities.

## Phase 4 — Investigation policy and validated decisions
**Deliverables:** objective-specific prompt, evidence validation, configurable benchmark/sample rules, findings and recommendations, explicit uncertainty and review criteria. Treat tool content as untrusted. Use structured proposals for internal actions, not unrestricted write tools.
**Acceptance:** tests cover multiple plausible causes, insufficient evidence, contradictory data and prompt injection attempts; invalid evidence references rejected; recommendations do not claim causation without evidence; no marketplace mutation. Explain why deterministic policy is outside the model.

## Phase 5 — Persistent memory and internal actions
**Deliverables:** store executions, evidence, investigations, recommendations and human review records; retrieve previous investigations; persist follow-up proposals as due tasks; transactional idempotent writes. CLI review listing and history retrieval.
**Acceptance:** restart retains history; duplicate execution/task does not duplicate business effects; invalid proposals rejected; history scoped to listing; no vector database unless separately approved. Explain working state versus persistent memory.

## Phase 6 — Proactive scheduler and worker (24/7 design)
**Deliverables:** deterministic candidate scan, durable SQLite queue, atomic claims with leases and fencing, worker polling, bounded retries, recovery and graceful shutdown; CLI scan and worker commands; due follow-ups. Single worker initially.
**Acceptance:** new work discovered without user prompt; simulated crash and expired lease recover; stale worker cannot commit; duplicates suppressed; transient failures retry, permanent failures become reviewable; quotas and idle behavior respected. Demonstrate unattended local execution and document that host uptime is required. Explain at-least-once semantics.

## Phase 7 — Reliability, guardrails and observability
**Deliverables:** centralized budgets, timeouts, retry policy, structured logs, run/task correlation, provider usage and rate-limit handling; review and failure inspection; secure configuration. Add any remaining safeguards required by earlier phases before enabling unattended runs.
**Acceptance:** offline tests cover timeout, budget exhaustion, malformed calls, injection, duplicate tasks, retry limits and graceful shutdown; no secrets in logs; failures visible and recoverable; unknown costs reported as unknown. Demonstrate failure scenarios and explain operational tradeoffs.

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
