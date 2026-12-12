# 🧭 Case Resolver

[![CI](https://github.com/sivakkumar-code/case-resolver/actions/workflows/ci.yml/badge.svg)](https://github.com/sivakkumar-code/case-resolver/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue)
![Type checked: mypy strict](https://img.shields.io/badge/types-mypy%20strict-informational)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Describe a problem in your own words. Case Resolver works out what is wrong and opens a case with the right team.**

> 🚧 **In progress.** Working today: project setup, model access and CI. See [Progress](#progress).

The finished flow:

```mermaid
flowchart LR
    R[💬 Problem report] --> U[🔎 Understand<br/>category, priority, evidence]
    U -->|details missing| Q[❓ Ask the reporter]
    Q --> U
    U --> D[🧬 Look for an existing case]
    D --> P{⚖️ Routing rules<br/>in code}
    P -->|confident| C[🎫 Case with the right team]
    P -->|unsure| H[👤 Human review queue]
    H --> C
```

The model reads and understands the report. Plain, tested code decides where the case goes, so each routing decision
can be explained and checked.

## Works with your model

Set `CASERESOLVER_MODEL` to `provider:model` and add that provider's key. No code changes.

| Provider | `CASERESOLVER_MODEL` | Key |
|---|---|---|
| Google Gemini (default) | `google_genai:<model>` | `GOOGLE_API_KEY` |
| OpenAI | `openai:<model>` | `OPENAI_API_KEY` |
| Anthropic Claude | `anthropic:<model>` | `ANTHROPIC_API_KEY` |
| Another service with an OpenAI-compatible API | `openai:<its model name>` | `OPENAI_API_KEY`, plus `OPENAI_BASE_URL` |

Development uses Gemini. The other providers are covered by tests that build the model without calling it.

## Quickstart

```bash
python3 -m venv .venv                 # Python 3.12 or newer
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q                   # needs no API key

cp .env.example .env                  # then add your key
.venv/bin/caseresolver ask "In one sentence: what is a support case?"
```

## Development

```bash
.venv/bin/pre-commit install    # once: run the checks below automatically on every commit

.venv/bin/ruff check .          # lint
.venv/bin/ruff format .         # format
.venv/bin/mypy                  # strict type check
.venv/bin/pytest --cov          # tests + coverage (must stay ≥ 90%)
```

CI runs the same checks on every push and pull request, on Python 3.12 and 3.14. The tests use fake models, so CI
needs no API keys.

## How this repo is built: one step per branch

Each step lives on its own branch (`step-00-…`, `step-01-…`) and builds on the one before, so you can see what was
added and why. `main` is the latest finished step.

## Progress

| Step | What it added |
|---|---|
| ✅ 00 | Python project, typed settings, one model factory for every provider, first model call, tests without an API key |
| ✅ 01 | Quality gates: ruff, mypy (strict), coverage ≥ 90%, pre-commit, GitHub Actions CI |

## License

MIT
