# 🧭 Case Resolver

[![CI](https://github.com/sivakkumar-code/case-resolver/actions/workflows/ci.yml/badge.svg)](https://github.com/sivakkumar-code/case-resolver/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue)
![Type checked: mypy strict](https://img.shields.io/badge/types-mypy%20strict-informational)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**A customer email, comment or query comes in. Case Resolver works out what it says and acts on it: a problem becomes a
case for the right team, praise becomes a post on the company's Celebrate All Wins page.**

> 🚧 **In progress.** Working today: a message is split into items (kind, team, priority, recipient, feeling) with
> quotes checked against the message. Cases and win posts come next. See [Progress](#progress).

The finished flow:

```mermaid
flowchart LR
    M[📨 Email, comment<br/>or query] --> U[🔎 Understand<br/>split into items]
    U -->|too vague| Q[❓ Ask the sender]
    Q --> U
    U --> P{⚖️ Rules in code}
    P -->|issue, refund,<br/>cancellation, complaint| C[🎫 Case for the right team]
    P -->|appreciation| W[🎉 Draft win post] --> A[👤 Approved by a person] --> WP[Celebrate All Wins]
    P -->|question| K[📚 Answer from help articles]
    P -->|feature request| F[💡 Product feedback list]
    P -->|unsure| H[👤 Human review queue]
```

One message can contain several things. "Hana fixed my sign-in quickly, thank you! But my invoice still shows 12 seats"
becomes a win post for Hana **and** a case for Billing.

| Kind | What happens |
|---|---|
| issue | a case for the team that owns it |
| refund request | a case for Billing |
| cancellation | a high-priority case for Customer Success |
| complaint | a case for Customer Success |
| appreciation | a draft post for Celebrate All Wins (who gave it, to whom, how they feel, a summary), published once a person approves it |
| question | an answer from help articles, or a case if none answers it |
| feature request | an entry in the product feedback list |
| other | nothing; the reason is recorded |

The model reads and understands the message. Plain, tested code decides what happens next, so every decision can be
explained and checked.

## Demo company

A fictional software company with seven teams (Billing, Identity & Access, Platform, Product Engineering, Integrations,
Security, Customer Success), 15 staff, and 36 labelled test messages (`src/caseresolver/demo/`). The messages include
mixed, vague, spam, Hindi-English and prompt-injection examples, and two staff members called Alex. Each one records
the items it should be split into: the expected kind, team, priority, or the person or team being praised.

```bash
.venv/bin/caseresolver examples               # list them
.venv/bin/caseresolver examples --id msg-022  # one in full, with its expected items
```

Another company uses the same three files (`teams.json`, `people.json`, `messages.json`) in its own folder.

## Understanding a message

```bash
.venv/bin/caseresolver analyse --id msg-026                 # a demo message, shown next to its expected items
.venv/bin/caseresolver analyse "The app crashes when I open a report. Also, Jordan on support was lovely."
.venv/bin/caseresolver analyse --id msg-026 --json          # the analysis as JSON
```

```text
2 item(s)

1. appreciation → integrations · feels: grateful and happy  (confidence: high)
   The customer praises the Integrations team for the new Salesforce sync feature.
   "Integrations team, great job on the new Salesforce sync, it saves us hours every week!"

2. issue → integrations · normal  (confidence: high)
   Contacts with accents in their names arrive garbled through the Salesforce sync.
   "contacts with accents in their names (like Åsa or José) arrive garbled."

Expected: appreciation → integrations + issue → integrations · normal
```

One model call returns a typed `Analysis`. Code then checks what the schema can't: every quote must really be in the
message (ignoring case, spacing and curly vs straight quote marks), and every team must exist. If the answer breaks
the schema or a check, the model is told exactly what is wrong and answers once more. The message is passed as data,
inside `<message>` tags, and the prompt says instructions inside it are ignored.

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
| ✅ 02 | Domain models (`Message`, `Sender`, `Team`, `Person`, `Directory`, labels), the demo company's teams and staff, 36 labelled test messages covering all 8 kinds; data files are checked on load (unknown fields, teams and people); `caseresolver examples` |
| ✅ 03 | Understanding a message: one structured model call splits it into items (kind, summary, quotes, team, priority, recipient, feeling, confidence); code checks every quote is in the message and every team exists, and sends problems back once; works the same way for every provider; `caseresolver analyse` |

## License

MIT
