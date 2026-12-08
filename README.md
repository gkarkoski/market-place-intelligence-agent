# Marketplace Intelligence Agent

I built this project to explore how an agent can investigate conversion bottlenecks in a marketplace. A low contact rate can coincide with incomplete listing details, atypical asking prices, slow replies or limited data coverage. I use a fictional Brazilian marketplace to test how the agent gathers evidence, proposes explanations and communicates uncertainty.

The CLI runs a read-only investigation against a reproducible synthetic SQLite dataset. I use a shared provider contract for Fake, Ollama and Gemini. The model chooses which permitted reads to request. The application fixes the scope, checks the budgets and validates each tool call before execution.

## Architecture

This diagram shows the live Ollama path I validated in the proof of concept. `--collection-rounds 2` enables separate collection and synthesis. The standard investigation loop remains available and is the path used by Fake and Gemini.

```mermaid
---
config:
  flowchart:
    nodeSpacing: 45
    rankSpacing: 65
    padding: 25
    diagramPadding: 30
    wrappingWidth: 220
    htmlLabels: false
---
flowchart LR
    CLI["CLI"]

    subgraph SERVICE["Investigation Service"]
        direction TB

        CONTROL["Budget and Scope Control"]
        COLLECTION["Autonomous Evidence Collection"]
        TOOLS["Validate and Execute Scoped Reads"]
        FACTS["Deterministic Fact Preparation"]
        SYNTHESIS["Dedicated LLM Synthesis"]
        VALIDATION["Output and Evidence Validation"]
        SUFFICIENCY["Evidence Sufficiency Assessment"]

        CONTROL --> COLLECTION
        COLLECTION -->|Tool requests| TOOLS
        TOOLS -.->|More reads| COLLECTION
        TOOLS -->|Evidence| FACTS
        FACTS --> SYNTHESIS
        SYNTHESIS --> VALIDATION
        VALIDATION --> SUFFICIENCY
    end

    subgraph INFRA["Infrastructure"]
        direction TB

        PROVIDER["Provider Protocol"]
        FAKE["Fake"]
        OLLAMA["Ollama"]
        GEMINI["Gemini"]
        DB[("Synthetic SQLite")]

        PROVIDER --> FAKE
        PROVIDER --> OLLAMA
        PROVIDER --> GEMINI
    end

    CLI --> CONTROL

    COLLECTION <-->|Tool calling| PROVIDER
    SYNTHESIS <-->|No tools| PROVIDER
    TOOLS <-->|Read-only| DB

    SUFFICIENCY --> RESULT["Analysis, Evidence, Status and Optional Trace"]

    subgraph LEGEND["Legend"]
        direction TB
        L1["Orchestration"]
        L2["Evidence Collection"]
        L3["Deterministic Processing"]
        L4["LLM Processing"]
        L5["Data Storage"]
        L6["Input / Output"]
    end

    classDef orchestration fill:#263449,stroke:#94a3b8,color:#f1f5f9,stroke-width:1.5px;
    classDef collection fill:#17365d,stroke:#60a5fa,color:#dbeafe,stroke-width:1.5px;
    classDef deterministic fill:#163d2a,stroke:#4ade80,color:#dcfce7,stroke-width:1.5px;
    classDef llm fill:#38265e,stroke:#a78bfa,color:#ede9fe,stroke-width:1.5px;
    classDef storage fill:#493719,stroke:#fbbf24,color:#fef3c7,stroke-width:1.5px;
    classDef io fill:#30343b,stroke:#9ca3af,color:#f3f4f6,stroke-width:1.5px;

    class CONTROL,L1 orchestration;
    class COLLECTION,TOOLS,L2 collection;
    class FACTS,VALIDATION,SUFFICIENCY,L3 deterministic;
    class SYNTHESIS,PROVIDER,FAKE,OLLAMA,GEMINI,L4 llm;
    class DB,L5 storage;
    class CLI,RESULT,L6 io;

    style SERVICE fill:#64748b,fill-opacity:0.08,stroke:#64748b,stroke-width:2px,stroke-dasharray:5 5
    style INFRA fill:#64748b,fill-opacity:0.08,stroke:#64748b,stroke-width:2px,stroke-dasharray:5 5
    style LEGEND fill:none,stroke:#64748b,stroke-dasharray:3 3


```

- `domain` owns marketplace entities, date windows and metric definitions.
- `application` owns the investigation phases, provider contracts, tool validation and sufficiency check. The same budgets apply through collection and synthesis.
- `infrastructure` handles SQLite reads, provider transport and conversation replay. Dedicated synthesis starts a fresh conversation with the same Ollama model and receives the scope and prepared facts.
- The six read tools cover listing attributes, listing metrics, comparable asking prices, seller metrics, conversation excerpts and category aggregates. The provisional analysis contains a summary, evidence IDs and uncertainties.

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

These examples use scripted model turns and actual SQLite reads. Inspect `stop_reason`, `analysis`, `evidence`, `counters` and `trace`. An exit code of `0` means the provisional response passed structure and citation checks. Operational stops exit with `1`, and invalid input or scope exits with `2`. The application records unreported token usage as unknown.

## Providers

| Provider | Setup and use |
|---|---|
| Fake | Default for smoke checks and investigations. Scripted runs exercise tool validation, evidence and stopping rules offline. |
| Ollama | Native REST adapter using the Python standard library. Live commands explicitly select a model and a loopback daemon with cloud features disabled. |
| Gemini | Optional `google-genai` SDK. Native calls and continuation metadata stay inside the adapter. Live calls require explicit selection and a local API key. |

### Local Ollama

Run a local Ollama `0.40.21` daemon with cloud features disabled (`OLLAMA_NO_CLOUD=1` in the daemon's environment) and the `qwen2.5:7b` model available. The adapter checks the daemon version, cloud status and model capability before generation. The project uses a configurable 8,192-token context and temperature 0. `--ollama-context-tokens`, `--ollama-temperature` and `--ollama-think` control Ollama generation settings. Settings apply only to explicitly selected Ollama runs.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main provider-smoke --live --provider ollama --model qwen2.5:7b
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main investigate --listing-id 038d4d5ec7475cf6979005a6438108d3 --live --provider ollama --model qwen2.5:7b --collection-rounds 2 --trace
```

The endpoint defaults to loopback. Set `OLLAMA_BASE_URL` locally or use `--ollama-url` to select another loopback URL. I verified the two-turn smoke test at 4,096 tokens and ran the synthetic context-overflow probe at both 4,096 and 8,192 tokens. I recorded the full investigation configuration and live results in [Experiment I](docs/phase-3-agent-loop.md#experiment-i--scoped-facts-and-evidence-sufficiency).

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

- Reads are scoped to one application-authorized listing, seller, category, comparable product family and UTC window. SQLite opens in read-only mode. Listing text and tool results are treated as untrusted data.
- Invalid arguments are rejected before reads. The model receives sanitized feedback describing which arguments are accepted. The trace shows logical call IDs, counts, timings and normalized diagnostics. Raw prompts, tool argument values and credentials stay out of it.
- The default investigation permits eight model turns and 12 admitted tool calls. The cooperative deadline is 120 seconds, with each request limited to at most 20 seconds. The default output budget is 1,024 tokens per generation, each tool result is limited to 4,096 bytes and application context to 32,768 bytes. The Ollama CLI accepts explicit output budgets up to 32,768 tokens when the configured window is larger. The application byte budget and model context window are independent.
- Ollama uses `truncate:false` and `shift:false`. A provider error stops the run with the available diagnostics. Calls require explicit live selection. The application uses one provider and model per run.
- `.env`, generated databases, evaluation exports, virtual environments and caches are ignored. Use `.env.example` as the tracked configuration template.

## Tests

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m pip check
```

The default suite uses deterministic fixtures, mock transports and temporary SQLite databases. The Gemini adapter tests run when its optional extra is installed. The [local HTTP integration tests](docs/phase-3-agent-loop.md#windows-http-transport-regression) use an opt-in ephemeral loopback fixture.

## Known limitations and roadmap

In Experiment I, I completed a live investigation of the jacket listing and verified that the cavaquinho investigation correctly returned `insufficient_evidence`. Those results were enough for me to close Phase 3 as a functional technical proof of concept. I still found contradictory comparisons, response metrics attributed to the wrong entity, and missing facts or references. Blocking operations can also run past the cooperative deadline.

For Phase 4, I plan to show deterministic facts and their sources directly in the interface and use the LLM to propose hypotheses and recommendations. Durable investigations, review workflows, scheduling, unattended operation and API packaging remain on the [roadmap](ROADMAP.md).
