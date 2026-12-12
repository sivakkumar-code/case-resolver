# 🧭 Case Resolver

**Describe a problem in your own words. Case Resolver works out what is wrong and opens a case with the right team.**

> 🚧 **In progress.** Working today: project setup and model access. See [Progress](#progress).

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

## How this repo is built: one step per branch

Each step lives on its own branch (`step-00-…`, `step-01-…`) and builds on the one before, so you can see what was
added and why. `main` is the latest finished step.

## Progress

| Step | What it added |
|---|---|
| 00 | Python project, typed settings, one model factory for every provider, first model call, tests without an API key |

## License

MIT
