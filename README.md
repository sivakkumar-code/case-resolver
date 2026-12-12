# 🧭 Case Resolver

[![CI](https://github.com/sivakkumar-code/case-resolver/actions/workflows/ci.yml/badge.svg)](https://github.com/sivakkumar-code/case-resolver/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue)
![Type checked: mypy strict](https://img.shields.io/badge/types-mypy%20strict-informational)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**A customer email, comment or query comes in. Case Resolver works out what it says and acts on it: a problem becomes a
case for the right team, praise becomes a post on the company's Celebrate All Wins page.**

> 🚧 **In progress.** Working today: a message is split into items with quotes checked against the message; problems
> become cases routed by rules in code, praise becomes win posts approved by a person, feature requests go to a
> feedback list, a message too vague to act on waits for the sender to answer one or two questions, a repeat of an
> open problem is linked to it, and questions are answered from help articles with citations. Measured by evals in CI.
> See [Progress](#progress).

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

## Opening cases

```bash
.venv/bin/caseresolver process --id msg-025      # analyse a message and open its cases
.venv/bin/caseresolver cases                     # every case
.venv/bin/caseresolver cases --team billing      # one team's queue
.venv/bin/caseresolver cases --review            # cases waiting for a person to check them
.venv/bin/caseresolver cases --number 1          # one case in full, as JSON
```

```text
msg-025: 2 case(s) created

CASE-0001  cancellation → customer-success · high · open
  The customer wants to close their account immediately instead of at the end of the month.
  why: a cancellation always goes to customer-success

CASE-0002  refund_request → billing · normal · open
  The customer is requesting a refund for three unused months of service they have already paid for.
  why: a refund_request always goes to billing
```

The model suggests a team and priority; **routing rules in code decide**, and every case records why
(`routing.json`, next to the teams, so another company changes the file, not the code):

| Rule | Example |
|---|---|
| some kinds always go to one team | refunds → Billing; cancellations and complaints → Customer Success |
| minimum priority per kind | a cancellation is at least high |
| a person checks it first (`needs_review`) | too vague to act on, the model's confidence is low, or it mentions a security word (`phish`, `hack`, `breach`, …) but isn't routed to Security |

## Celebrate All Wins

Praise becomes a **draft** post. A person approves it (optionally editing the summary or choosing the recipient) or
rejects it with a reason; who and when is recorded, and only approved posts are on the page.

```bash
.venv/bin/caseresolver wins --pending                                  # drafts waiting for approval
.venv/bin/caseresolver approve-win 2 --by maria --to-person alex-moreno
.venv/bin/caseresolver reject-win 5 --by maria --reason "Not a team win"
.venv/bin/caseresolver wins                                            # the page: approved posts, newest first
```

```text
WIN-0002  appreciation → (recipient to be chosen) · pending
   from Ben Carter · feels: grateful and happy
   The customer thanks Alex and expresses appreciation for their help.
   "Thanks Alex, you're a star!"
   recipient: 2 people are called 'Alex': Alex Moreno (Identity & Access), Alex Chen (Product Engineering); choose one
```

- **The recipient is matched in code, never guessed.** The model gives the name as written and a team if the message
  states one; code matches it against the staff directory. "Priya" → Priya Raman; "Alex on the identity side" → Alex
  Moreno; a plain "Alex" is held until the approver chooses.
- **Only that item's words.** In "Hana fixed my login, thanks! But my invoice is wrong", the post is about Hana; the
  invoice goes to a Billing case.
- **Internal, but still a publication.** Posts show the customer's name and company, never their email address, and
  email addresses and phone numbers in the text are masked.

Feature requests go to the product feedback list (`caseresolver feedback`).

## Asking the sender

When a problem is too vague to act on ("Something's wrong with our billing"), nothing is created yet. The model writes
one or two questions for the sender, and the message waits:

```text
$ caseresolver process --id msg-028
msg-028: too vague to act on yet; waiting for the sender's reply

Questions for the sender:
   1. What specific issue are you experiencing with your billing?
   2. Could you provide your invoice number or account details so we can investigate?

$ caseresolver reply msg-028 "Invoice INV-20512 charged us for 25 seats but we only have 18 users since November."
msg-028: processed

   asked: What specific issue are you experiencing with your billing?
   asked: Could you provide your invoice number or account details so we can investigate?
   reply: Invoice INV-20512 charged us for 25 seats but we only have 18 users since November.

1. CASE-0009  issue → billing · normal · open
   The customer was incorrectly charged for 25 seats on invoice INV-20512 instead of their actual 18 users.
```

- The reply is read together with the message; quotes may come from the reply, never from our questions.
- **We ask once.** If the reply is still vague, the case goes to a person (needs review), so a sender is never stuck in
  a loop of questions.
- **No reply?** `caseresolver continue msg-028` acts on the first reading without analysing the message again; vague
  problems go to review.
- The message is acted on as a whole, so praise in it waits for the reply too.
- The questions never ask for passwords, card numbers or codes; if the model's questions are unusable, a safe default
  question is asked instead.
- `caseresolver waiting` lists the messages waiting for a reply.

## The same problem, reported again

Ten emails about one outage are one problem. A new issue is compared with its team's **open** issue cases from the
last 14 days (the 20 most recent), and the model says which one, if any, is the same fault. The case is still created
(each sender gets their own case), and it records the link:

```text
CASE-0019  issue → platform · urgent · open
   The entire service is down for the team as every page returns a 503 Service Unavailable error.
   why: platform owns it (the model's choice)
   why: same problem as CASE-0013: Case 13 describes the exact same fault where the entire team receives Error 503 on every page.
```

- **No search index.** A plain model call works with every provider (some have no embeddings API) and matches
  different wording. For teams with thousands of open cases, a keyword or vector prefilter would come first.
- **A similar topic isn't the same problem:** "the CSV export misses a column" and "the PDF export fails" stay separate
  (checked with real messages).
- **Cases waiting for review aren't compared:** a vague case ("it's not working") doesn't say what the fault is.
- A repeat of a repeat links to the first report, while that case is still open.
- **Linking never costs a case:** if the check fails (a rate limit, say), the case is stored without a link and says
  the check couldn't be done. No open cases in the team means no model call.

## Answers from the help articles

The company's help articles (`demo/help/*.md`, 12 articles, 26 sections) answer questions, and suggest fixes on issue
cases:

```text
msg-016: processed

1. ANS-0002  question → answered from the help articles
   The user wants to know if the projects endpoint in the API supports pagination.
   answer: Yes, the projects endpoint supports pagination by returning 100 results per page and providing a next_cursor value to retrieve subsequent pages.
   sources: api > Pagination
```

1. **Search:** BM25 keyword ranking in plain Python over the sections (title, a `Keywords:` line of synonyms, heading,
   text). No embeddings, so it works with every provider, costs nothing and gives the same result every run.
   `caseresolver help-search "text"` shows what a text matches.
2. **Answer:** the model sees only the best 4 sections and must answer from them, cite the sections it used, and copy
   the sentences that support its answer. Code checks that the cited sections were shown to it and that every copied
   sentence is really in them.
3. **No guessing:** if the sections don't answer it, or the checks fail, there is no answer. The question becomes a
   case for the team named in `routing.json` (`unanswered_question_team`: Customer Success in the demo).
4. **Suggested fixes:** an issue case gets one when an article covers it, for example "Notifications stopped" for a
   Slack channel that stopped getting notifications.
5. A failed lookup (a rate limit, say) is noted on the case and never loses it.

Retrieval on 18 test questions (`demo/help/retrieval.json`): the right article first for 18 of 18. This is checked in
CI on every push (search is deterministic). The questions and articles were written together, so expect lower on real
questions: keyword search matches words, not meaning.

## Storage

Everything is stored in SQLite (`.caseresolver-data/cases.db`) behind a `Store` interface. Every processed message
gets a record (the model's analysis) saved in the same transaction as its cases, posts and feedback: all or nothing.
A message is processed once: one that was processed before isn't sent to the model again, and the check and the
writes happen in one write transaction, with unique keys as a backstop (tested with 8 writers at once). A message
waiting for the sender is kept in the same database and stops waiting in the transaction that stores its result. The
database has a schema version (now 5) and upgrades an older one step by step when opened, all in one transaction.

## When the model fails

- **Retries, in one place.** Every model call goes through `resilience.structured()`: rate limits, timeouts,
  connection and server errors are retried with a growing wait (about 5 s, 10 s, 20 s; 4 attempts; settings in
  `.env.example`). A bad key or a bad request isn't retried. The providers' own retries are switched off, so the two
  layers don't multiply the requests (measured: the OpenAI and Claude clients otherwise make 3 per call).
- **A message is never lost.** If the model still fails, or keeps giving unusable answers, the message (and the
  sender's reply, if that step failed) is **held**: `caseresolver held` lists them, `caseresolver retry MSG` tries
  again, and the command exits with code 2. Lookups that only add information (help answers, the same-problem check)
  never hold a message: the failure is noted on the case.

```text
$ caseresolver process "Our Slack alerts for overdue tasks stopped arriving in the #ops channel..."
cli-f2b2350fb3ae: held, not processed: the model failed on the message (GoogleModelNotFoundError), 1 time so far.
It is kept, nothing is lost. Try again later:  caseresolver retry cli-f2b2350fb3ae
```

- **JSON logs** on stderr (`CASERESOLVER_LOG_LEVEL=INFO`), one object per line, with ids, kinds, counts and error
  types, never message text:

```text
{"time": "2026-12-12T21:53:22.545+00:00", "level": "WARNING", "event": "model.call_failed", "error": "OpenAIRateLimitError", "retryable": true}
```

- **LangSmith tracing** (optional, `LANGSMITH_TRACING=true` and a key): one trace per processed message, reply,
  continue or retry, with every model call nested in it. A trace contains the prompts, so keep it off for data that
  mustn't leave your machine.

Known limit: retries don't read the provider's suggested wait. A daily quota (Gemini's free tier: 500 requests a day
per model) is retried for about 35 seconds before the message is held, which is pointless but harmless.

## HTTP API

```bash
export CASERESOLVER_API_KEYS="web:$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
.venv/bin/caseresolver serve                      # http://127.0.0.1:8000, interactive docs at /docs

KEY=...   # the part after "web:"
curl -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"channel": "query", "body": "How do I invite a colleague?"}' http://127.0.0.1:8000/v1/messages
```

| Route | What it does |
|---|---|
| `POST /v1/messages` | process a message: returns `processed` (cases, win posts, answers, feedback), `waiting` (questions for the sender) or `held`; sent again, it returns the first result without using the model |
| `GET /v1/messages/{id}` | what is stored about a message |
| `POST /v1/messages/{id}/reply`, `/continue`, `/retry` | the sender's answer; continue without it; try a held message again |
| `GET /v1/cases?team=&status=` | cases; `status=needs_review` is the human review queue |
| `GET /v1/wins?status=` | win posts (`approved`, the default, is the Celebrate All Wins page) |
| `POST /v1/wins/{n}/approve`, `/reject` | decide on a post; the API key's name is recorded as who decided |
| `GET /v1/answers`, `/v1/feedback`, `/v1/waiting`, `/v1/held`, `/v1/usage` | the other lists, and today's use of the model key |
| `GET /health`, `/ready` | no key needed |

- **Named API keys** (`X-API-Key`), compared in constant time. The web app calls the API from its server, so the key
  never reaches a browser.
- **Model keys:** the server's own key by default, within daily caps (UTC days, counted in the database, overall
  and per visitor via `X-Visitor-Id`). A caller can send its own key instead (`X-Model-Key`, optionally
  `X-Model: provider:model`): used for that request only, never stored or logged, and not capped. A use is counted
  when it is attempted, so failing requests can't get around the cap.
- **Errors** are JSON `{"error": {"code", "message", "request_id"}}` with the right status (401, 404, 409 for a
  conflict with the current state, 422 invalid input, 429 rate or daily limit with `Retry-After`, 500 without
  details); every response has an `X-Request-ID`.
- Requests per minute per key (`CASERESOLVER_API_REQUESTS_PER_MINUTE`, in memory) and a 10,000-character limit on a
  message.

## Evals: measured, not guessed

The 36 labelled messages are the answer key. `caseresolver eval` runs them through the real model and scores **what
the product decides**: the team after the routing rules, the recipient after matching the name to the directory.

```bash
.venv/bin/caseresolver eval --rounds 2           # each message twice: model answers vary between runs
.venv/bin/caseresolver eval --gate               # exit 1 unless the scores meet the quality bar
.venv/bin/caseresolver eval --ids msg-022,msg-034
```

Results with `gemini-3.5-flash-lite` (2026-12-13, two evals of 2 rounds each, 72 runs per eval):

| Measure | Eval 1 | Eval 2 | Gate bar |
|---|---|---|---|
| messages split into exactly the expected items | 90% | 86% | ≥ 75% |
| expected items found | 98% | 96% | ≥ 90% |
| team (after routing rules) | 95% | 95% | ≥ 90% |
| priority | 89% | 93% | ≥ 80% |
| recipient of praise (after matching) | 100% | 100% | ≥ 90% |
| vague messages flagged correctly | 100% | 100% | (reported) |
| valid analyses (quotes and teams pass the checks) | 100% | 100% | ≥ 95% |
| security issues missed (not routed to Security or review) | 0 | 0 | 0 |

Each bar sits below the lower result by about twice the change between the two evals, so normal variation passes and
a real drop fails. Missing a security issue fails the gate outright. Runs hit by provider errors (rate limits) aren't
scored, and the gate is inconclusive if more than a quarter are.

**Known weak spots** (from the reports): a Hindi-English refund request ("ek payment wapas karo") is read as an issue;
a whole customer team locked out is rated urgent instead of high; a typo on the pricing page goes to Billing instead
of Product Engineering; "Is that on your roadmap?" adds a question to a feature request.

Each eval writes a markdown report (scores, the gate, a kind confusion table, every mistake with its count) and a
JSON file with every run to `.caseresolver-data/evals/`. In CI, `.github/workflows/evals.yml` runs
`caseresolver eval --gate --rounds 2` **by hand** ("Run workflow" in the Actions tab), before `main` moves to a change
in what the product decides (prompt, routing, recipient matching, models, labels). It needs the `GOOGLE_API_KEY`
repository secret. It isn't run on every push: one eval is ~80–100 model requests, and Gemini's free tier allows 500
a day for the model.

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
| ✅ 04 | Cases: routing rules in code from `routing.json` (fixed teams per kind, minimum priority, review for vague, low-confidence or security-sounding items), every decision explained; `CaseStore` interface and SQLite store, numbered cases (`CASE-0001`), no duplicates for a repeated message even with parallel writers; `caseresolver process`, `caseresolver cases` |
| ✅ 05 | Celebrate All Wins: praise becomes a draft post (customer name and company, recipient matched to the staff directory in code, feeling, summary, only that item's words, contact details masked); approve (with edits) or reject with a reason, recorded, no double decisions; feature requests → feedback list; a record for every processed message, saved with its results in one transaction; schema version 2 with an automatic upgrade; `wins`, `approve-win`, `reject-win`, `feedback` |
| ✅ 06 | Evals: the product's decisions on the 36 labelled messages scored (exact items, items found, team, priority, vague flags, recipient, valid analyses, security misses), several rounds, provider errors left out; kind confusion table and a list of mistakes; markdown and JSON reports; a quality gate from two baseline evals; `caseresolver eval`; an eval workflow in CI |
| ✅ 07 | Asking the sender: a message with a problem too vague to act on waits, with one or two model-written questions (a safe default if they're unusable); the reply is read with the message; one round only; continue without a reply; schema version 3 with upgrades applied step by step; `waiting`, `reply`, `continue` |
| ✅ 08 | The same problem, reported again: a new issue is compared with its team's recent open issue cases by the model and linked to the first report of the same fault; vague cases aren't compared; a failed check never costs the case; `cases` shows the link |
| ✅ 09 | Answers from help articles: BM25 keyword search over article sections (no embeddings), answers written only from the sections found with citations and supporting sentences checked in code, no answer rather than a guess; unanswered questions become cases for a team set in `routing.json`; suggested fixes on issue cases; schema version 4; `answers`, `help-search` |
| ✅ 10 | Failures: retries for retryable provider errors in one place, provider SDK retries off; a message whose processing fails is held (with the sender's reply, if any), never lost, and retried with `retry` (exit code 2); JSON logs without message text; optional LangSmith tracing, one trace per operation; schema version 5; `held`, `retry` |
| ✅ 11 | HTTP API (FastAPI): every operation of the command line; named API keys; the server's model key within daily caps (overall and per visitor, counted in the database) or a caller's own key per request, never stored; per-minute rate limit; JSON errors with request ids; schema version 6; `caseresolver serve` |

## License

MIT
