"""Command line: `caseresolver ask "question"` checks the whole chain, config -> model -> answer."""

import argparse
import sys
from collections.abc import Sequence

from langchain_core.exceptions import ModelError
from pydantic import ValidationError

from caseresolver import __version__
from caseresolver.config import Settings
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command. Returns 0 if it worked, 1 if it failed with a one-line error on stderr."""
    args = build_parser().parse_args(argv)
    try:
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
