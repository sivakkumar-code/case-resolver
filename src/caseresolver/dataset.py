"""Loads a company's directory (teams, people), routing rules, help articles and labelled test messages.

The demo company's files are in `caseresolver/demo/`. Another company uses the same file formats in its own folder.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from caseresolver.domain import Directory, LabelledMessage
from caseresolver.errors import CaseResolverError
from caseresolver.help import HelpIndex, load_help
from caseresolver.routing import RoutingPolicy

DEMO_DIR = Path(__file__).parent / "demo"


class DataError(CaseResolverError):
    """A data file is missing or wrong. The message names the file and the problem."""


@dataclass(frozen=True)
class Company:
    """Everything about one company that processing needs: its people, its routing rules, its help articles."""

    directory: Directory
    policy: RoutingPolicy
    help: HelpIndex


def load_company(folder: Path = DEMO_DIR) -> Company:
    """The company's files: teams.json, people.json, routing.json, and help/*.md (optional: no help, no answers)."""
    directory = load_directory(folder)
    help_folder = folder / "help"
    sections = load_help(help_folder) if help_folder.is_dir() else ()
    return Company(directory=directory, policy=load_policy(directory, folder), help=HelpIndex(sections))


def load_directory(folder: Path = DEMO_DIR) -> Directory:
    """Read `teams.json` and `people.json` from the folder."""
    teams = _read_json(folder / "teams.json")
    people = _read_json(folder / "people.json")
    return _validate(Directory, {"teams": teams, "people": people}, f"{folder / 'teams.json'} or people.json")


def load_policy(directory: Directory, folder: Path = DEMO_DIR) -> RoutingPolicy:
    """Read `routing.json` and check every team it names exists."""
    path = folder / "routing.json"
    policy = _validate(RoutingPolicy, _read_json(path), str(path))
    unknown = sorted(policy.team_ids - directory.team_ids)
    if unknown:
        raise DataError(f"{path}: unknown team(s): {', '.join(unknown)}")
    return policy


def load_examples(directory: Directory, folder: Path = DEMO_DIR) -> tuple[LabelledMessage, ...]:
    """Read `messages.json`, a list of labelled messages, and check every team and person it names exists."""
    path = folder / "messages.json"
    entries = _read_json(path)
    if not isinstance(entries, list):
        raise DataError(f"{path}: expected a list of labelled messages")

    examples: list[LabelledMessage] = []
    seen: set[str] = set()
    for number, entry in enumerate(entries, start=1):
        where = f"{path}, entry {number}"
        example = _validate(LabelledMessage, entry, where)
        if example.message.id in seen:
            raise DataError(f"{where}: duplicate message id {example.message.id!r}")
        seen.add(example.message.id)
        _check_references(example, directory, where)
        examples.append(example)
    return tuple(examples)


def _check_references(example: LabelledMessage, directory: Directory, where: str) -> None:
    for item in example.expected:
        for team in (item.team, item.recipient_team):
            if team is not None and team not in directory.team_ids:
                raise DataError(f"{where}: unknown team {team!r}")
        if item.recipient_person is not None and item.recipient_person not in directory.person_ids:
            raise DataError(f"{where}: unknown person {item.recipient_person!r}")


def _read_json(path: Path) -> Any:  # noqa: ANN401 - any JSON value; the caller validates it
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DataError(f"{path}: file not found") from None
    except json.JSONDecodeError as error:
        raise DataError(f"{path}: not valid JSON (line {error.lineno}: {error.msg})") from None


def _validate[M: BaseModel](model: type[M], data: object, where: str) -> M:
    try:
        return model.model_validate(data)
    except ValidationError as error:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'value'}: {e['msg']}" for e in error.errors()[:3])
        more = f" (and {error.error_count() - 3} more)" if error.error_count() > 3 else ""
        raise DataError(f"{where}: {problems}{more}") from None
