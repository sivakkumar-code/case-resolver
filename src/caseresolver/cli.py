"""Command line.

- `caseresolver ask "question"` checks the whole chain: config -> model -> answer.
- `caseresolver examples` lists the demo company's labelled test messages; `--id msg-007` shows one in full.
- `caseresolver analyse --id msg-022` (or `analyse "your own text"`) splits a message into items with the model.
"""

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime

from langchain_core.exceptions import ModelError
from pydantic import ValidationError

from caseresolver import __version__
from caseresolver.config import Settings
from caseresolver.dataset import load_directory, load_examples
from caseresolver.domain import Analysis, ExpectedItem, Item, LabelledMessage, Message, Sender
from caseresolver.errors import CaseResolverError
from caseresolver.llm import build_chat_model
from caseresolver.understand import analyse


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command. Returns 0 if it worked, 1 if it failed with a one-line error on stderr."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "examples":
            return _examples(args.id)
        if args.command == "analyse":
            return _analyse(args.text, args.id, args.channel, as_json=args.json)
        print(build_chat_model(Settings()).invoke(args.question).text)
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


def _analyse(text: str | None, message_id: str | None, channel: str, *, as_json: bool) -> int:
    directory = load_directory()
    example: LabelledMessage | None = None
    if message_id is not None:
        example = next((e for e in load_examples(directory) if e.message.id == message_id), None)
        if example is None:
            print(f"error: no example message with id {message_id!r}", file=sys.stderr)
            return 1
        message = example.message
    else:
        message = Message.model_validate(
            {"id": "cli", "channel": channel, "sender": Sender(), "body": text, "received_at": datetime.now(UTC)}
        )

    analysis = analyse(build_chat_model(Settings()), message, directory)
    if as_json:
        print(analysis.model_dump_json(indent=2, exclude_defaults=True))
    else:
        print(render_analysis(analysis, example))
    return 0


def render_analysis(analysis: Analysis, example: LabelledMessage | None = None) -> str:
    lines = [f"{len(analysis.items)} item(s)"]
    for number, item in enumerate(analysis.items, start=1):
        lines += ["", f"{number}. {_headline(item)}  (confidence: {item.confidence})", f"   {item.summary}"]
        lines += [f'   "{quote}"' for quote in item.quotes]
    if example is not None:
        lines += ["", "Expected: " + " + ".join(_expected(item) for item in example.expected)]
    return "\n".join(lines)


def _headline(item: Item) -> str:
    parts: list[str] = [item.kind]
    if item.team or item.priority:
        parts.append(f"→ {item.team or '(team unclear)'} · {item.priority}")
    if item.needs_details:
        parts.append("· needs details")
    if item.kind == "appreciation":
        to = " / ".join(x for x in (item.recipient_name, item.recipient_team) if x) or "the whole company"
        parts.append(f"→ {to}")
    if item.feeling:
        parts.append(f"· feels: {item.feeling}")
    return " ".join(parts)


def _expected(item: ExpectedItem) -> str:
    text: str = item.kind
    if item.team or item.priority:
        text += f" → {item.team or '(team unclear)'} · {item.priority}"
    if item.kind == "appreciation":
        text += f" → {item.recipient_person or item.recipient_team or 'nobody specific'}"
    return text + (" · needs details" if item.needs_details else "")
