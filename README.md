# Marketplace Intelligence Agent

Marketplace teams need to explain why some listings attract views and conversations while others convert poorly. A low contact rate can coincide with incomplete listing details, atypical asking prices, slow replies or limited data coverage. This project investigates those signals in a fictional Brazilian marketplace and returns a preliminary analysis with evidence references and explicit uncertainties.

The current implementation is a Python CLI with a read-only investigation loop, a deterministic synthetic SQLite dataset and three interchangeable LLM adapters. The model chooses which permitted reads to request. The application resolves scope, validates every call and controls what executes.

## Architecture

```mermaid
flowchart LR
    CLI[CLI] --> Agent[Investigation service]
    Agent --> LLM[Provider protocol]
    LLM --> Fake[Fake]
    LLM --> Ollama[Ollama]
    LLM --> Gemini[Gemini]
    Agent --> Tools[Validate and execute scoped reads]
    Tools --> SQLite[(Synthetic SQLite)]
    Agent --> Result[Analysis, evidence and optional trace]
```

- `domain` owns marketplace entities, date windows and metric definitions.
- `application` owns the agent loop, provider contracts, tool registry and validation. The loop can ask the provider for more reads or finish with a structured result.
- `infrastructure` owns the SQLite reads and provider-specific transport, response normalization and conversation replay. A fresh provider instance holds each investigation's temporary state.
- The six read tools cover listing attributes, listing metrics, comparable asking prices, seller metrics, conversation excerpts and category aggregates. The final result carries a summary, evidence IDs and uncertainties.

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
.\.venv\Scripts\python.exe -X utf8 -m marketplace_agent.main investigate --listing-id 038d4d5ec7475cf6979005a6438108d3 --live --provider ollama --model qwen2.5:7b --trace
```

The endpoint defaults to loopback. Set `OLLAMA_BASE_URL` locally or use `--ollama-url` to select another loopback URL. The maintainer verified the two-turn smoke and the synthetic prefill-overflow probe at 4,096 and 8,192 tokens. [Experiment I](docs/phase-3-agent-loop.md#experiment-i--scoped-facts-and-evidence-sufficiency) uses `--collection-rounds 2` to bound collection and synthesize entity-scoped facts in a separate conversation without tools.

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

The maintainer ran the smoke command above with `gemini-3.1-flash-lite` and observed `Provider smoke passed (gemini).` The investigation command selects Gemini through `--live --provider gemini --model gemini-3.1-flash-lite`. Prior live investigation attempts encountered tool-argument and availability errors. See the [Gemini diagnostic results](docs/phase-3-agent-loop.md#live-gemini-argument-investigation).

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

The data is synthetic. In Experiment I, the jacket investigation completed and the cavaquinho correctly returned insufficient evidence. The maintainer approved the technical proof of concept. Generated text can still contain contradictory comparisons, attribute response metrics to the wrong entity, or omit relevant facts and references. Factual accuracy remains under review. Cooperative cancellation can overrun the deadline during blocking operations.

The current CLI reads and reports. Phase 3 is complete as a functional technical proof of concept. Phase 4 proposes showing deterministic facts directly in the interface and using the LLM for hypotheses and recommendations. Durable investigations, review workflows, scheduling, unattended operation and API packaging remain on the [roadmap](ROADMAP.md).
