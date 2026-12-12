"""Command line.

- `caseresolver ask "question"` checks the whole chain: config -> model -> answer.
- `caseresolver examples` lists the demo company's labelled test messages; `--id msg-007` shows one in full.
"""

import argparse
import sys
from collections.abc import Sequence

from langchain_core.exceptions import ModelError
from pydantic import ValidationError

from caseresolver import __version__
from caseresolver.config import Settings
from caseresolver.dataset import load_directory, load_examples
from caseresolver.errors import CaseResolverError
from caseresolver.llm import build_chat_model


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command. Returns 0 if it worked, 1 if it failed with a one-line error on stderr."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "examples":
            return _examples(args.id)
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
