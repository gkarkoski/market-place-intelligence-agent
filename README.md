# Marketplace Intelligence Agent

A portfolio project for investigating conversion bottlenecks in a fictional marketplace using synthetic data. Phase 0 provides the installable Python package and CLI help. Investigation features are planned in `ROADMAP.md`.

## Setup on Windows PowerShell

Use Python 3.11 or newer. The commands below select Python 3.12. If you use another supported version, change the launcher selector. If your interpreter is not registered with the Windows launcher, use its executable path in place of `py -3.12`.

From the repository root, run:

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c .\requirements-dev.lock -e '.[dev]'
.\.venv\Scripts\marketplace-agent.exe --help
.\.venv\Scripts\python.exe -m pytest -q
```

The CLI should display `usage: marketplace-agent` and pytest should report one passing smoke test. Initial installation uses a package index. To install from predownloaded wheels, add `--no-index --find-links <wheel-directory>` to the install command. The CLI and tests run offline after installation. Phase 0 requires no environment variables or API keys.

## Package and dependencies

- `src/marketplace_agent/` contains the installed package. The `src` layout lets tests import the package through the editable installation. `argparse` provides CLI help through the standard library.
- `pyproject.toml` declares the `marketplace-agent` entry point and pins `setuptools` for builds and `pytest` for development. `requirements-dev.lock` constrains the test runner and its transitive dependencies. The installed CLI has no third-party runtime dependencies.
- `tests/unit/test_cli.py` checks the help output and successful exit status.

The repository tracks `AGENTS.md`, `ARCHITECTURE.md`, `ROADMAP.md` and the placeholder-only `.env.example`. Keep local credentials in `.env`.
