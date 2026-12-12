"""Command line.

- `caseresolver ask "question"` checks the whole chain: config -> model -> answer.
- `caseresolver examples` lists the demo company's labelled test messages; `--id msg-007` shows one in full.
- `caseresolver analyse --id msg-022` (or `analyse "your own text"`) splits a message into items with the model.
- `caseresolver process --id msg-025` acts on a message: cases, draft win posts, feedback.
- `caseresolver cases`, `wins` (the Celebrate All Wins page), `approve-win` / `reject-win`, `feedback`.
- `caseresolver waiting`, `reply MSG "answer"`, `continue MSG`: messages too vague to act on wait for the sender.
- `caseresolver answers` lists questions answered from the help articles; `help-search "text"` shows what matches.
- `caseresolver held`, `retry MSG`: messages kept because the model failed (exit code 2), and trying them again.
- `caseresolver eval [--rounds N] [--gate]` scores the model on the labelled messages.
- `caseresolver serve` runs the HTTP API.
"""

import argparse
import hashlib
import sys
from collections.abc import Sequence
from datetime import UTC, datetime

import uvicorn
from langchain_core.exceptions import ModelError
from pydantic import ValidationError

from caseresolver import __version__
from caseresolver.api.app import create_app
from caseresolver.config import Settings
from caseresolver.dataset import load_company, load_directory, load_examples, load_policy
from caseresolver.domain import Directory, LabelledMessage, Message, Sender
from caseresolver.errors import CaseResolverError
from caseresolver.evals.gate import check_gate
from caseresolver.evals.runner import render_report, run_messages, summary_lines, write_report
from caseresolver.evals.scoring import Run, score
from caseresolver.llm import build_chat_model
from caseresolver.logs import configure_logging
from caseresolver.processing import answer, continue_without_reply, process_message, retry_held
from caseresolver.resilience import Retries
from caseresolver.resilience import configure as configure_retries
from caseresolver.store import SQLiteStore
from caseresolver.tracing import configure_tracing, flush_traces
from caseresolver.understand import analyse
from caseresolver.views import (
    answer_row,
    case_row,
    feedback_row,
    held_row,
    render_analysis,
    render_outcome,
    render_win,
    render_wins_page,
    waiting_row,
)
from caseresolver.wins import approve, reject


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="caseresolver", description="Turns a plain-language problem report into a case for the right team."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="send one question to the configured model (checks your key works)")
    ask.add_argument("question", help="the question, in quotes")
    examples = commands.add_parser("examples", help="list the demo company's labelled test messages")
    examples.add_argument("--id", help="show one message in full, with its expected items")
    analyse_cmd = commands.add_parser("analyse", help="split a message into items with the model")
    source = analyse_cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?", help="your own message text, in quotes")
    source.add_argument("--id", help="a demo message id, e.g. msg-022 (its expected items are shown too)")
    analyse_cmd.add_argument("--channel", choices=["email", "comment", "query"], default="query")
    analyse_cmd.add_argument("--json", action="store_true", help="print the analysis as JSON")
    process = commands.add_parser("process", help="analyse a message and act on it (cases, win posts, feedback)")
    process_source = process.add_mutually_exclusive_group(required=True)
    process_source.add_argument("text", nargs="?", help="your own message text, in quotes")
    process_source.add_argument("--id", help="a demo message id, e.g. msg-025")
    process.add_argument("--channel", choices=["email", "comment", "query"], default="query")
    cases = commands.add_parser("cases", help="list stored cases")
    cases.add_argument("--team", help="only this team's cases, e.g. billing")
    cases.add_argument("--review", action="store_true", help="only cases waiting for a person to check them")
    cases.add_argument("--number", type=int, help="show one case in full, e.g. 7 for CASE-0007")
    wins = commands.add_parser("wins", help="the Celebrate All Wins page (approved posts)")
    wins_status = wins.add_mutually_exclusive_group()
    wins_status.add_argument(
        "--pending", action="store_const", const="pending", dest="status", help="posts waiting for approval instead"
    )
    wins_status.add_argument(
        "--rejected", action="store_const", const="rejected", dest="status", help="rejected posts instead"
    )
    approve_cmd = commands.add_parser("approve-win", help="approve a win post, optionally editing it")
    approve_cmd.add_argument("number", type=int, help="e.g. 3 for WIN-0003")
    approve_cmd.add_argument("--by", required=True, help="who is approving it")
    approve_cmd.add_argument("--summary", help="replace the summary")
    recipient = approve_cmd.add_mutually_exclusive_group()
    recipient.add_argument("--to-person", help="a person id from the directory, e.g. alex-moreno")
    recipient.add_argument("--to-team", help="a team id, e.g. platform")
    reject_cmd = commands.add_parser("reject-win", help="reject a win post")
    reject_cmd.add_argument("number", type=int, help="e.g. 3 for WIN-0003")
    reject_cmd.add_argument("--by", required=True, help="who is rejecting it")
    reject_cmd.add_argument("--reason", required=True, help="why it shouldn't be posted")
    commands.add_parser("feedback", help="the product feedback list (feature requests)")
    commands.add_parser("waiting", help="messages waiting for the sender to answer our questions")
    commands.add_parser("answers", help="questions answered from the help articles")
    commands.add_parser("held", help="messages kept because the model failed, waiting to be retried")
    serve = commands.add_parser("serve", help="run the HTTP API (needs CASERESOLVER_API_KEYS); docs at /docs")
    serve.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1 (this machine only)")
    serve.add_argument("--port", type=int, default=8000)
    retry = commands.add_parser("retry", help="try a held message again")
    retry.add_argument("message_id", help="e.g. msg-001")
    search = commands.add_parser("help-search", help="the help article sections a text matches (no model call)")
    search.add_argument("text", help="the text to search for, in quotes")
    reply = commands.add_parser("reply", help="the sender's answer to our questions; processing continues")
    reply.add_argument("message_id", help="e.g. msg-027")
    reply.add_argument("text", help="their answer, in quotes")
    resume = commands.add_parser("continue", help="continue a waiting message without the sender's reply")
    resume.add_argument("message_id", help="e.g. msg-027")
    evals = commands.add_parser("eval", help="run the labelled messages through the model and score the results")
    evals.add_argument("--rounds", type=int, default=1, help="how many times to run each message (default 1)")
    evals.add_argument("--ids", help="only these messages, comma-separated, e.g. msg-001,msg-022")
    evals.add_argument(
        "--pause", type=float, default=4.5, help="seconds between model calls (default 4.5: under 15 a minute)"
    )
    evals.add_argument("--gate", action="store_true", help="exit 1 unless the scores meet the quality bar")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command. Exit codes: 0 it worked; 1 it failed, with a one-line error on stderr; 2 the model failed and
    the message is held, to be retried (`caseresolver retry`)."""
    args = build_parser().parse_args(argv)
    try:
        _start(Settings())
        return _run(args)
    except ValidationError as error:  # a setting has a value of the wrong kind, e.g. a timeout of "abc"
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
        print(f"error: invalid setting: {problems}", file=sys.stderr)
        return 1
    except CaseResolverError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except ModelError as error:  # the provider refused or failed: bad key, rate limit, timeout, ...
        print(f"error: the model call failed ({type(error).__name__})", file=sys.stderr)
        return 1
    finally:
        flush_traces()


def _start(settings: Settings) -> None:
    """Logging, retries and tracing, from the settings, before any command runs."""
    configure_logging(settings.log_level)
    configure_retries(
        Retries(
            attempts=settings.model_attempts,
            initial_wait=settings.retry_first_wait_seconds,
            max_wait=settings.retry_longest_wait_seconds,
        )
    )
    configure_tracing(settings)


def _run(args: argparse.Namespace) -> int:
    """Dispatch to the command. Errors are turned into messages and exit codes by main()."""
    if args.command == "examples":
        return _examples(args.id)
    if args.command == "analyse":
        return _analyse(args.text, args.id, args.channel, as_json=args.json)
    if args.command == "process":
        return _process(args.text, args.id, args.channel)
    if args.command == "cases":
        return _cases(args.team, args.review, args.number)
    if args.command == "wins":
        return _wins(args.status)
    if args.command in {"approve-win", "reject-win"}:
        return _decide_win(args.number, args.command.removesuffix("-win"), args.by, args)
    if args.command == "feedback":
        return _feedback()
    if args.command == "waiting":
        return _waiting()
    if args.command == "answers":
        return _answers()
    if args.command == "help-search":
        return _help_search(args.text)
    if args.command in {"reply", "continue"}:
        return _follow_up(args.message_id, args.text if args.command == "reply" else None)
    if args.command == "eval":
        return _eval(args.rounds, args.ids, args.pause, gate=args.gate)
    if args.command == "held":
        return _held()
    if args.command == "retry":
        return _retry(args.message_id)
    if args.command == "serve":
        return _serve(args.host, args.port)
    print(build_chat_model(Settings()).invoke(args.question).text)
    return 0


def _examples(message_id: str | None) -> int:
    examples = load_examples(load_directory())
    if message_id is None:
        for example in examples:
            message = example.message
            kinds = " + ".join(item.kind for item in example.expected)
            print(f"{message.id}  {message.channel:<7}  {kinds}")
        print(f"\n{len(examples)} messages. Show one: caseresolver examples --id {examples[0].message.id}")
        return 0
    for example in examples:
        if example.message.id == message_id:
            print(example.model_dump_json(indent=2, exclude_defaults=True))
            return 0
    print(f"error: no example message with id {message_id!r}", file=sys.stderr)
    return 1


def _pick_message(
    text: str | None, message_id: str | None, channel: str, directory: Directory
) -> tuple[Message, LabelledMessage | None]:
    """A demo message by id (with its labels), or the user's own text as a new message."""
    if message_id is not None:
        example = next((e for e in load_examples(directory) if e.message.id == message_id), None)
        if example is None:
            raise CaseResolverError(f"no example message with id {message_id!r}")
        return example.message, example
    # the id comes from the content, so sending the same text twice is recognised as the same message
    digest = hashlib.sha256(f"{channel}\n{text}".encode()).hexdigest()[:12]
    message = Message.model_validate(
        {"id": f"cli-{digest}", "channel": channel, "sender": Sender(), "body": text, "received_at": datetime.now(UTC)}
    )
    return message, None


def _analyse(text: str | None, message_id: str | None, channel: str, *, as_json: bool) -> int:
    directory = load_directory()
    message, example = _pick_message(text, message_id, channel, directory)
    analysis = analyse(build_chat_model(Settings()), message, directory)
    if as_json:
        print(analysis.model_dump_json(indent=2, exclude_defaults=True))
    else:
        print(render_analysis(analysis, example))
    return 0


def _process(text: str | None, message_id: str | None, channel: str) -> int:
    settings = Settings()
    company = load_company()
    message, _ = _pick_message(text, message_id, channel, company.directory)
    outcome = process_message(
        message, model=build_chat_model(settings), company=company, store=SQLiteStore(settings.store_db)
    )
    print(render_outcome(outcome, company.directory))
    return 2 if outcome.held is not None else 0


def _cases(team: str | None, review: bool, number: int | None) -> int:
    store = SQLiteStore(Settings().store_db)
    if number is not None:
        case = store.get_case(number)
        if case is None:
            raise CaseResolverError(f"no case number {number}")
        print(case.model_dump_json(indent=2, exclude_defaults=True))
        return 0
    cases = store.list_cases(team=team, status="needs_review" if review else None)
    for case in cases:
        print(case_row(case))
    print(f"{len(cases)} case(s)")
    return 0


def _wins(status: str | None) -> int:
    store = SQLiteStore(Settings().store_db)
    directory = load_directory()
    if status is None:
        print(render_wins_page(store.list_wins(status="approved"), directory))
        return 0
    posts = store.list_wins(status="pending" if status == "pending" else "rejected")
    for post in posts:
        print(render_win(post, directory) + "\n")
    print(f"{len(posts)} {status} post(s)")
    return 0


def _decide_win(number: int, verdict: str, by: str, args: argparse.Namespace) -> int:
    store = SQLiteStore(Settings().store_db)
    directory = load_directory()
    post = store.get_win(number)
    if post is None:
        raise CaseResolverError(f"no win post number {number}")
    now = datetime.now(UTC)
    if verdict == "approve":
        decided = approve(
            post, directory, by=by, now=now, summary=args.summary, person=args.to_person, team=args.to_team
        )
    else:
        decided = reject(post, by=by, reason=args.reason, now=now)
    print(render_win(store.update_win(decided), directory))
    return 0


def _waiting() -> int:
    waiting = SQLiteStore(Settings().store_db).list_waiting()
    for clarification in waiting:
        print(waiting_row(clarification))
    print(f"{len(waiting)} message(s) waiting for a reply")
    return 0


def _follow_up(message_id: str, reply: str | None) -> int:
    settings = Settings()
    company = load_company()
    store = SQLiteStore(settings.store_db)
    model = build_chat_model(settings)
    if reply is None:
        outcome = continue_without_reply(message_id, model=model, company=company, store=store)
    else:
        outcome = answer(message_id, reply, model=model, company=company, store=store)
    print(render_outcome(outcome, company.directory))
    return 2 if outcome.held is not None else 0


def _held() -> int:
    held = SQLiteStore(Settings().store_db).list_held()
    for message in held:
        print(held_row(message))
    print(f"{len(held)} held message(s)")
    return 0


def _retry(message_id: str) -> int:
    settings = Settings()
    company = load_company()
    model = build_chat_model(settings)
    outcome = retry_held(message_id, model=model, company=company, store=SQLiteStore(settings.store_db))
    print(render_outcome(outcome, company.directory))
    return 2 if outcome.held is not None else 0


def _answers() -> int:
    answers = SQLiteStore(Settings().store_db).list_answers()
    for entry in answers:
        print(answer_row(entry))
    print(f"{len(answers)} answered question(s)")
    return 0


def _help_search(query: str) -> int:
    hits = load_company().help.search(query)
    for hit in hits:
        print(f"{hit.score:5.2f}  {hit.section.ref}")
    print(f"{len(hits)} section(s)")
    return 0


def _serve(host: str, port: int) -> int:
    app = create_app(Settings())  # fails here, with a clear message, if the API keys aren't set
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


def _feedback() -> int:
    entries = SQLiteStore(Settings().store_db).list_feedback()
    for entry in entries:
        print(feedback_row(entry))
    print(f"{len(entries)} feature request(s)")
    return 0


def _eval(rounds: int, ids: str | None, pause: float, *, gate: bool) -> int:
    if rounds < 1:
        raise CaseResolverError("--rounds must be at least 1")
    settings = Settings()
    directory = load_directory()
    policy = load_policy(directory)
    examples = load_examples(directory)
    if ids is not None:
        wanted = [i.strip() for i in ids.split(",") if i.strip()]
        unknown = sorted(set(wanted) - {e.message.id for e in examples})
        if unknown:
            raise CaseResolverError(f"no example message with id {', '.join(map(repr, unknown))}")
        examples = tuple(e for e in examples if e.message.id in wanted)

    def progress(run: Run) -> None:
        state = {None: "scored", "invalid": "no valid analysis", "provider": f"provider error ({run.error_text})"}
        print(f"round {run.round}  {run.message_id}  {state[run.error]}", file=sys.stderr)

    runs = run_messages(
        examples,
        model=build_chat_model(settings),
        directory=directory,
        policy=policy,
        rounds=rounds,
        pause_seconds=pause,
        on_run=progress,
    )
    labels = {e.message.id: e.expected for e in examples}
    scores = score(runs, labels, policy.security.team if policy.security else None)
    result = check_gate(scores) if gate else None
    when = datetime.now(UTC)
    report = render_report(scores, result, model_name=settings.model, rounds=rounds, when=when)
    path = write_report(settings.data_dir / "evals", report, runs, when)
    print("\n".join(summary_lines(scores)))
    if result is not None:
        print(f"\ngate: {'passed' if result.passed else 'FAILED'}")
        print("\n".join(result.lines))
    print(f"\nreport: {path}")
    return 0 if result is None or result.passed else 1
