# Marketplace Intelligence Agent

I built this project to explore how an agent can investigate conversion bottlenecks in a marketplace. A low contact rate can coincide with incomplete listing details, atypical asking prices, slow replies or limited data coverage. I use a fictional Brazilian marketplace to test how the agent gathers evidence, proposes explanations and communicates uncertainty.

The CLI reads a reproducible synthetic marketplace and saves each scoped investigation in a separate SQLite history file. I use a shared provider contract for Fake, Ollama and Gemini. The model chooses which permitted reads to request. The application fixes the scope, checks the budgets and validates each tool call before execution.

## Architecture

This diagram shows the Ollama path with separate collection and synthesis, enabled by `--collection-rounds 2`. Fake and Gemini use the standard investigation loop.

```mermaid
---
config:
  flowchart:
    nodeSpacing: 30
    rankSpacing: 40
    padding: 18
    diagramPadding: 15
    wrappingWidth: 200
    htmlLabels: false
---
flowchart TD
    CLI["CLI"]

    subgraph SERVICE["Investigation Service"]
        direction TB

        CONTROL["Budget and Scope Control"]
        COLLECTION["Autonomous Evidence Collection"]
        TOOLS["Validate and Execute Scoped Reads"]
        FACTS["Deterministic Fact Preparation"]
        SYNTHESIS["Dedicated LLM Synthesis"]
        VALIDATION["Output Shape and Citation Checks"]
        SUFFICIENCY["Cited Evidence Sufficiency"]
        REVIEW["Deterministic Premise Checks"]

        CONTROL --> COLLECTION
        COLLECTION --> TOOLS
        TOOLS --> FACTS
        FACTS -. Relevant gap and budget available .-> COLLECTION
        FACTS -->|Sufficient basis or collection stops| SYNTHESIS
        SYNTHESIS --> VALIDATION
        VALIDATION --> SUFFICIENCY
        SUFFICIENCY --> REVIEW
        FACTS --> REVIEW
    end

    CLI --> CONTROL

    PROVIDER["Provider Protocol"]
    OLLAMA["Ollama"]
    GEMINI["Gemini"]
    FAKE["Fake"]
    DB[("Synthetic SQLite")]

    COLLECTION <-->|Tool calling| PROVIDER

    PROVIDER --> OLLAMA
    PROVIDER --> GEMINI
    PROVIDER --> FAKE

    TOOLS <-->|Read-only| DB
    SYNTHESIS <-.->|No tools| PROVIDER

    FACTS -->|Structured facts| RESULT["Facts, Analysis, Evidence, Decision Validation and Optional Trace"]
    REVIEW --> RESULT
    RESULT -->|Save terminal result| HISTORY[("SQLite investigation history")]
    TOOLS <-->|Optional scoped history read| HISTORY
classDef orchestration fill:#c2410c,stroke:#fb923c,color:#ffffff,stroke-width:1.5px;
    classDef collection fill:#17365d,stroke:#60a5fa,color:#dbeafe,stroke-width:1.5px;
    classDef deterministic fill:#163d2a,stroke:#4ade80,color:#dcfce7,stroke-width:1.5px;
    classDef llm fill:#38265e,stroke:#a78bfa,color:#ede9fe,stroke-width:1.5px;
    classDef storage fill:#493719,stroke:#fbbf24,color:#fef3c7,stroke-width:1.5px;
    classDef io fill:#30343b,stroke:#9ca3af,color:#f3f4f6,stroke-width:1.5px;

    class CONTROL orchestration;
    class COLLECTION,TOOLS collection;
    class FACTS,VALIDATION,SUFFICIENCY,REVIEW deterministic;
    class SYNTHESIS,PROVIDER,OLLAMA,GEMINI,FAKE llm;
    class DB,HISTORY storage;
    class CLI,RESULT io;

    style SERVICE fill:#64748b,fill-opacity:0.06,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
```

**Legend**

🟧 Orchestration  
🟦 Evidence Collection & Tool Execution  
🟩 Deterministic Processing  
🟪 LLM Processing  
🟨 Data Source  
⬜ Input / Output

- `domain` owns marketplace entities, date windows and metric definitions.
- `application` owns the investigation phases, provider contracts, tool validation and sufficiency check. The same budgets apply through collection and synthesis.
- `infrastructure` handles SQLite reads, transactional history storage, provider transport and conversation replay. Dedicated synthesis starts a fresh conversation with the same Ollama model and receives the scope and prepared facts.
- Six marketplace tools cover listing attributes, listing metrics, comparable asking prices, seller metrics, conversation excerpts and category aggregates. A seventh read tool lets the agent consult prior investigations. The provisional analysis contains a summary, evidence IDs and uncertainties.

See the [architecture](ARCHITECTURE.md), [metric definitions](docs/phase-2-data-model.md#metric-definitions) and [agent implementation](docs/phase-3-agent-loop.md).

## Install and run offline

Use Python 3.11 or newer. In Windows PowerShell from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements-dev.lock -e '.[dev]'
.\.venv\Scripts\python.exe -m marketplace_agent.main --help
.\.venv\Scripts\python.exe -m marketplace_agent.main provider-smoke
```

On macOS or Linux, create the environment with `python3 -m venv .venv` and use `.venv/bin/python` for the remaining commands. The Python module entry point works without activation. The first installation needs access to dependencies. The default Fake provider runs offline and works without a model or API key.

### Generate and explore the dataset

```powershell
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main seed --seed 42 --reference-date 2026-12-01
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main listings --limit 3
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main metrics --listing-id 038d4d5ec7475cf6979005a6438108d3
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main dataset-quality --output data/dataset-quality.json
```

The seed generates 1,000 listings, 250 sellers, eight categories and 56 days of synthetic history. Titles and conversations use Brazilian Portuguese. Prices use BRL cents. The runtime database is `data/marketplace.sqlite3`. The evaluation labels are exported separately to `data/evaluation/ground-truth.json`. Repeating the seed verifies the fingerprint and reuses the database. The runtime reads only the SQLite dataset. Metrics use the 28 days before the snapshot by default, with an exclusive UTC cutoff.

### Inspect a deterministic investigation

```powershell
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main investigate --listing-id 0886e8ead08b5f189cc6e71f79003d75 --trace
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main investigate --listing-id 038d4d5ec7475cf6979005a6438108d3 --fake-scenario price --trace
```

These examples use scripted model turns and actual SQLite reads. Read `facts` for the analysis window, collected metrics by entity, comparison directions and data limitations. The facts come from successful tool results and retain their original call IDs. A missing value is `null`, while an observed zero applies to the covered days. The application preserves these facts even if synthesis fails or the run reports insufficient evidence.

`analysis` carries the model's summary, citations and uncertainties. In dedicated synthesis, `interpretation` lists hypotheses and recommended next checks with evidence IDs and structured premises. `decision_validation` reviews those items in the same order. `supported` applies only to the structured premises that match their cited facts. `not_supported` flags a rejected premise, a contradiction or a missing source citation. `inconclusive` covers missing checks or unavailable values. For example, a premise about `listing.sla.late` must cite listing metrics. A comparison against the seller also needs the seller metrics call.

`decision_validation.model_text_status` marks the prose as inconclusive. The written conclusion, causal claims and the suitability of actions still require review. In dedicated synthesis, the application determines operational sufficiency from the deterministic basis and valid citations to the current listing metrics and a usable reference. The model's `uncertainties` remain in the analysis. Exit code `0` indicates operational completion. Other operational stops exit with `1`, and invalid input or scope exits with `2`. With `--trace`, `ended_with_open_gap` identifies a collection stop that left an assessment gap. `fact_check_rejected` identifies an isolated invalid premise, and `invalid_final` identifies a rejected synthesis. Both rejection events provide a diagnostic code and a field path. Unreported token usage remains unknown.

### Inspect saved investigations

The examples above create `data/marketplace.sqlite3.investigations.sqlite3` beside the read-only dataset. With a custom `--db`, the CLI appends `.investigations.sqlite3` to that filename. The directory must be writable. To inspect a saved result from another process after the offline price example, run this from the repository root.

```powershell
@'
from json import dumps
from pathlib import Path
from marketplace_agent.infrastructure.persistence.investigations import SQLiteInvestigationStore
from marketplace_agent.infrastructure.synthetic.marketplace import SYNTHETIC_BASELINE_FINGERPRINT as fp

store = SQLiteInvestigationStore(Path("data/marketplace.sqlite3.investigations.sqlite3"))
listing = "038d4d5ec7475cf6979005a6438108d3"
ids = store.list_run_ids(fp, listing)
print(dumps(store.get(fp, listing, ids[0]), indent=2) if ids else "No saved runs")
'@ | .\.venv\Scripts\python.exe -X utf8 -
```

Each new CLI investigation gets a fresh `run_id`. Replaying the same terminal record leaves its original timestamp, evidence and decisions intact. Reusing its ID for a different result fails. The application also records scoped failures and insufficient evidence. A storage failure exits with code 1 and `history_unavailable`. See the [storage contract](ARCHITECTURE.md#phase-51--persistent-investigation-storage).

### How the agent uses memory

I let the model decide whether to call `get_previous_investigations` with `{}`. The application can return up to two recent results for the same listing and dataset with an analysis cutoff no later than the current one. The initial context includes only the availability flag `eligible_history`. The model can request the contents to revisit a recurring gap or guide a current check. The scripted CLI examples above exercise storage without requesting memory.

Historical observations can suggest what to investigate. Prior hypotheses and recommendations keep their original premise ratings and remain unverified text. For example, a previous high asking price cannot establish today's price or explain a current decline in contacts. Only current marketplace reads can supply evidence IDs and satisfy the current assessment. I use `--trace` to see whether the model requested history. The [memory contract](ARCHITECTURE.md#phase-52--agent-memory) describes the limits and reference format.

I verified retrieval offline. In six live `qwen3:8b` runs, the model made zero history requests, including after it received the availability flag. The live experiment verified persistence and left voluntary recall inconclusive. [Phase 5.2 results](docs/phase-3-agent-loop.md#phase-52-integrated-validation)

### Review requests

An investigation can include `review_request` when the agent decides that human judgment would help. The request starts as `pending` and stores its reason and current evidence citations alongside the originating run. The model can also finish the investigation without a request.

Run these commands in CMD from the repository root. Set `REVIEW_RUN_ID` to a run ID returned by `review list`, then inspect the investigation first. Add the same `--db` argument to each command when using a copy of the dataset.

```cmd
set "LISTING_ID=038d4d5ec7475cf6979005a6438108d3"
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main review list --listing-id "%LISTING_ID%"
set /p "REVIEW_RUN_ID=Enter a run ID from the list: "
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main review show --listing-id "%LISTING_ID%" --run-id "%REVIEW_RUN_ID%"
```

To record your decision, run `review resolve` with the same listing and run IDs, `--disposition approved` or `--disposition rejected`, `--reviewer` with your name and `--note` with your reason. The disposition is a local audit record. Repeating the same disposition, reviewer and note returns the saved resolution. [Review contract](ARCHITECTURE.md#phase-53--human-review)

Both live `qwen3:8b` runs chose to request review. I recorded an experimental disposition for the cavaquinho and left the jacket pending. Replaying the same decision returned a byte-for-byte identical response. [Phase 5.3 results and limitations](docs/phase-3-agent-loop.md#phase-53-integrated-validation)

### Scheduled follow-ups

The agent can propose a future investigation when a later check would help. The final result includes an optional `follow_up_request` with a reason, current evidence references when available and a future UTC calendar date. Accepted tasks become due at 00:00 UTC on that date.

```cmd
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main follow-up list --listing-id 038d4d5ec7475cf6979005a6438108d3
```

Use the same `--db` path as the investigation when working with a copied dataset. The output includes the source run ID, due time, idempotency key and status. Records marked `duplicate` point to the original task for the same dataset, listing and due date. The CLI provides inspection of the durable queue. [Follow-up contract](ARCHITECTURE.md#phase-54--scheduled-follow-up)

I observed three proposals in four live `qwen3:8b` runs. Two became pending tasks, and the repeated jacket proposal was preserved as a duplicate linked to the original. The final cavaquinho run retained its evidence and reported `invalid_final` after rejecting a human review citation. These runs validated persistence and deduplication. I still review the generated prose against the deterministic facts, and voluntary live memory recall remains inconclusive. [Phase 5.4 results](docs/phase-3-agent-loop.md#phase-54-integrated-validation)

## Providers

| Provider | Setup and use |
|---|---|
| Fake | Default for smoke checks and investigations. Scripted runs exercise tool validation, evidence and stopping rules offline. |
| Ollama | Native REST adapter using the Python standard library. Live commands explicitly select a model and a loopback daemon with cloud features disabled. |
| Gemini | Optional `google-genai` SDK. Native calls and continuation metadata stay inside the adapter. Live calls require explicit selection and a local API key. |

### Local Ollama

I prefer `qwen3:8b` for local investigations. I keep `qwen2.5:7b` as an explicit alternative. Both require a local Ollama `0.40.21` daemon with cloud features disabled (`OLLAMA_NO_CLOUD=1` in the daemon's environment). The adapter checks the daemon version, cloud status and model capability before generation. The project uses a configurable 8,192-token context and temperature 0. `--ollama-context-tokens`, `--ollama-temperature` and `--ollama-think` control Ollama generation settings. The CLI requires an explicit live model and never switches models automatically.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main provider-smoke --live --provider ollama --model qwen3:8b
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main investigate --listing-id 038d4d5ec7475cf6979005a6438108d3 --live --provider ollama --model qwen3:8b --collection-rounds 2 --timeout-seconds 120 --max-output-tokens 2048 --trace
```

The endpoint defaults to loopback. Set `OLLAMA_BASE_URL` locally or use `--ollama-url` to select another loopback URL. The investigation example uses the request timeout and output cap from the [local benchmarks](docs/phase-3-agent-loop.md#local-model-benchmarks-after-phase-4). My earlier smoke and context checks and [Experiment I](docs/phase-3-agent-loop.md#experiment-i--scoped-facts-and-evidence-sufficiency) used `qwen2.5:7b`.

### Optional Gemini

Install the optional dependencies with:

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements-dev.lock -e '.[dev,gemini]'
```

Copy `.env.example` to `.env`. For the smoke test, set `LLM_PROVIDER=gemini`, an explicit `LLM_MODEL` and `GEMINI_API_KEY`. Check function calling, availability and free-tier quota for the selected model in [Google AI Studio](https://aistudio.google.com/). Model availability and quota depend on the project. Process environment values override `.env`.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main provider-smoke --live
```

#### Phase 1 smoke test evidence

I ran the smoke test with `gemini-3.1-flash-lite` and got `Provider smoke passed (gemini).` To use the same model for an investigation, pass `--live --provider gemini --model gemini-3.1-flash-lite`. In earlier live investigations, I ran into tool argument and availability errors. See the [Gemini diagnostic results](docs/phase-3-agent-loop.md#live-gemini-argument-investigation).

## Security and operational limits

- Reads are scoped to one application-authorized listing, seller, category, comparable product family and UTC window. The marketplace connection opens in read-only mode. Only the application writes to the separate history file. Listing text and tool results are treated as untrusted data.
- Invalid arguments are rejected before reads. The model receives sanitized feedback describing which arguments are accepted. The trace shows logical call IDs, counts, timings and normalized diagnostics. Raw prompts, tool argument values and credentials stay out of it.
- The default investigation permits eight model turns and 12 admitted tool calls. The cooperative deadline is 120 seconds, with each request limited to at most 20 seconds. The default output budget is 1,024 tokens per generation, each tool result is limited to 4,096 bytes and application context to 32,768 bytes. The Ollama CLI accepts explicit output budgets up to 32,768 tokens when the configured window is larger. The application byte budget and model context window are independent.
- Ollama uses `truncate:false` and `shift:false`. A provider error stops the run with the available diagnostics. Calls require explicit live selection. The application uses one provider and model per run.
- `.env`, generated databases, evaluation exports, virtual environments and caches are ignored. Use `.env.example` as the tracked configuration template.

## Tests

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/integration/test_investigation_storage.py
.\.venv\Scripts\python.exe -m pip check
```

The default suite uses deterministic fixtures, mock transports and temporary SQLite databases. To see the jacket and cavaquinho regression outcomes, run `python -m pytest -q tests/integration/test_ollama_investigation.py -k cli_facts_come_from_scoped_reads` in the virtual environment. The Gemini adapter tests run when its optional extra is installed. The [local HTTP integration tests](docs/phase-3-agent-loop.md#windows-http-transport-regression) use an opt-in ephemeral loopback fixture.

## Phase 4 results and limitations

I exposed deterministic facts and their call IDs in the CLI, added gap guidance to autonomous collection, and separated cited hypotheses and recommendations from the facts. The validator checks structured premises against the collected evidence, allows tiny decimal differences for continuous metrics, and isolates malformed premises while preserving the remaining synthesis.

I closed Phase 4 after two live checks with Ollama and `qwen2.5:7b`. Jaqueta sarja Horizonte returned `completed`, with `matched_with_tolerance` on four checks covering two contact rates. Cavaquinho Estação C3 returned `insufficient_evidence`, with four malformed premises isolated and their proposals marked `not_supported`. [Phase 4 validation results](docs/phase-3-agent-loop.md#phase-4-integrated-validation)

I still review the model's prose against `facts`. In the final runs, the jacket's summary reversed an on-time reply comparison, and the cavaquinho's summary described an unavailable contact rate as low. In later checks, `qwen3:8b` reproduced both terminal outcomes but confused cents with reais despite matching the structured premises. Both `qwen3-vl:8b` attempts reached the generation limit before requesting a tool. The VL results are inconclusive. [Benchmark details](docs/phase-3-agent-loop.md#local-model-benchmarks-after-phase-4)

Blocking operations can outlast the cooperative deadline. Review workflows, scheduling, unattended operation and API packaging remain on the [roadmap](ROADMAP.md).
