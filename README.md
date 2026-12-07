# Marketplace Intelligence Agent

A portfolio project for investigating conversion bottlenecks in a fictional marketplace using synthetic data. The current release provides a provider-neutral LLM contract and a two-turn smoke command. Investigation features are planned in `ROADMAP.md`.

## Setup on Windows PowerShell

Use Python 3.11 or newer. The commands below select Python 3.12. If you use another supported version, change the launcher selector. If your interpreter is not registered with the Windows launcher, use its executable path in place of `py -3.12`.

From the repository root, run:

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c .\requirements-dev.lock -e '.[dev]'
.\.venv\Scripts\python.exe -m marketplace_agent.main --help
.\.venv\Scripts\python.exe -m pytest -q
```

The CLI should display `usage: marketplace-agent`. The examples invoke the module through Python so they also work when Windows Application Control blocks the generated console executable. Initial installation uses a package index. To install from predownloaded wheels, add `--no-index --find-links <wheel-directory>` to the install command. The test suite runs offline. In a base installation, pytest skips the Gemini adapter tests because the optional SDK is absent.

## Offline provider smoke test

```powershell
$env:LLM_PROVIDER = 'fake'
.\.venv\Scripts\python.exe -m marketplace_agent.main provider-smoke
```

Expect `Provider smoke passed (fake).` The fake uses a scripted response and a synthetic fixture. It requires no model, Google package or API key. Use `Remove-Item Env:LLM_PROVIDER` in PowerShell to let a subsequent command read the provider from `.env` again.

## Explicit Gemini smoke test

1. In [Google AI Studio](https://aistudio.google.com/rate-limit), verify that the project for the key is on the Free tier and the chosen model has active quota. Confirm that the [model catalog](https://aistudio.google.com/docs/models) documents function calling and that the [pricing page](https://aistudio.google.com/docs/pricing) lists standard generation in the Free tier. Model availability and quota depend on the project. Use an explicitly selected model and a free-tier project.
2. Install the optional SDK and run the full offline suite.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -c .\requirements-dev.lock -e '.[dev,gemini]'
   .\.venv\Scripts\python.exe -m pytest -q
   ```

3. Copy `.env.example` to `.env`, set `LLM_PROVIDER=gemini`, and fill in `LLM_MODEL` and `GEMINI_API_KEY`. Process environment variables override `.env`. Keep the key out of shell history, logs and source control.
4. Start the real smoke test only when authorized to contact Google.

   ```powershell
   .\.venv\Scripts\python.exe -m marketplace_agent.main provider-smoke --live
   ```

Expect `Provider smoke passed (gemini).` The command checks the selected model's generation method with one metadata request and makes at most two generation requests. It uses a fixed synthetic fixture and stops on errors. The SDK's automatic function execution and HTTP retries are disabled. Model metadata does not verify billing tier or quota. The command reports a failure if the model cannot complete the expected flow and never substitutes another model.

| Setting | Default | Details |
|---|---|---|
| `LLM_PROVIDER` | `fake` | `fake` or `gemini`. Gemini also requires `--live`. |
| `LLM_MODEL` | Unset | Explicit model ID required for Gemini. |
| `LLM_TIMEOUT_SECONDS` | `20` | Per-request transport timeout, greater than 0 and at most 60 seconds for the smoke command. |
| `LLM_MAX_OUTPUT_TOKENS` | `1024` | Output limit for each generation request, from 1 through 4096. |
| `GEMINI_API_KEY` | Unset | Required only for Gemini. |

### Phase 1 smoke test evidence

The maintainer ran the command below with `LLM_PROVIDER=gemini` and `LLM_MODEL=gemini-3.1-flash-lite` and reported the following result. Latency and token usage were not recorded.

```powershell
.\.venv\Scripts\python.exe -m marketplace_agent.main provider-smoke --live
```

```text
Provider smoke passed (gemini).
```

## Provider contract and conversation state

- A provider instance owns one conversation and handles one turn at a time. `generate()` sends a single turn. `close()` releases the context and prevents further turns on that instance. The context is held in memory and is lost when the process exits.
- A tool call received from the model is data. Provide one `ToolResult` per pending call using its logical ID and tool name. The provider validates the set and sends results in the original call order. Pass the latest continuation to reply to tool calls or send a subsequent message. Continuations are private to their original instance and become invalid after the next successful turn or after closing the conversation.
- Gemini's original response parts remain in its adapter, including native call IDs and thought signatures when supplied. The application receives plain DTOs. Gemini is tested with JSON objects, string properties and required fields. The application will validate tool permissions and business arguments when business tools are introduced.
- Errors expose a sanitized category, whether the failure might be retryable and a retry delay when available. Missing token counts remain unknown. The smoke command does not schedule retries.

## Package and dependencies

- `src/marketplace_agent/` contains the installed package. The `src` layout lets tests import the package through the editable installation. `argparse` provides CLI help through the standard library.
- `pyproject.toml` declares the `marketplace-agent` entry point. `python-dotenv` handles local settings; `google-genai` and its HTTP transport are installed with the `gemini` extra. `requirements-dev.lock` pins the resolved development and SDK dependency versions.
- The tests exercise the fake provider, CLI, settings and Gemini's wire requests. Gemini adapter tests inject a mock HTTP transport and the suite blocks socket connections.

The repository tracks `AGENTS.md`, `ARCHITECTURE.md`, `ROADMAP.md` and the placeholder-only `.env.example`. Keep local credentials in `.env`.
