"""Celebrate All Wins: appreciation becomes a draft post, and a person approves (or rejects) it before it is shown.

The model only gives the name as written ("Alex") and a team if the message states one. Code matches that against
the staff directory, so an ambiguous name is never guessed: it is left for the approver to choose.
"""

import re
from dataclasses import dataclass
from datetime import datetime

from caseresolver.domain import Analysis, Directory, Message, WinDecision, WinDraft, WinPost
from caseresolver.errors import CaseResolverError


class WinError(CaseResolverError):
    """A win post can't be approved or rejected as asked. The message says why."""


class WinAlreadyDecidedError(WinError):
    """The post was already approved or rejected."""


@dataclass(frozen=True)
class Recipient:
    person: str | None
    team: str | None
    needs_choice: bool
    note: str


def resolve_recipient(name: str | None, team: str | None, directory: Directory) -> Recipient:
    """Match the praised name (and team, if the message gave one) to the directory."""
    teams = {t.id: t.name for t in directory.teams}
    if not name:
        if team is not None:
            return Recipient(None, team, False, f"praise for the {teams[team]} team")
        return Recipient(None, None, False, "praise for the whole company")

    # "Priya" matches Priya Raman; "Priya Raman" too; "Raman" alone doesn't (people are thanked by first name)
    wanted = name.casefold().split()
    named = [p for p in directory.people if p.name.casefold().split()[: len(wanted)] == wanted]
    in_team = [p for p in named if p.team == team]
    candidates = in_team or named  # the team narrows the match; a wrong team doesn't hide the only match
    if len(candidates) == 1:
        person = candidates[0]
        how = ", the one in the team the message names" if len(named) > 1 else ""
        return Recipient(person.id, None, False, f"{name!r} matched {person.name} ({teams[person.team]}){how}")
    if candidates:
        options = ", ".join(f"{p.name} ({teams[p.team]})" for p in candidates)
        return Recipient(None, None, True, f"{len(candidates)} people are called {name!r}: {options}; choose one")
    if team is not None:
        return Recipient(
            None,
            team,
            False,
            f"nobody called {name!r} is in the directory; posted for the {teams[team]} team, which the message names",
        )
    return Recipient(None, None, True, f"nobody called {name!r} is in the directory; choose a recipient")


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
_PHONE = re.compile(r"\+?\(?\d[\d\s().-]{7,}\d")  # optional + or (, then 9+ characters: digits, spaces, ( ) . -


def mask_contact_details(text: str) -> str:
    """The wins page is internal but still a publication: no email addresses or phone numbers on it."""
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))


def draft_wins(message: Message, analysis: Analysis, directory: Directory) -> list[WinDraft]:
    """One draft post per appreciation item. Only that item's own words go on it, never the rest of the message."""
    drafts = []
    for number, item in enumerate(analysis.items, start=1):
        if item.kind != "appreciation":
            continue
        recipient = resolve_recipient(item.recipient_name, item.recipient_team, directory)
        drafts.append(
            WinDraft(
                message_id=message.id,
                item_number=number,
                giver_name=message.sender.name,
                giver_company=message.sender.company,
                recipient_person=recipient.person,
                recipient_team=recipient.team,
                needs_recipient=recipient.needs_choice,
                recipient_note=recipient.note,
                feeling=mask_contact_details(item.feeling) if item.feeling else None,
                summary=mask_contact_details(item.summary),
                quotes=tuple(mask_contact_details(q) for q in item.quotes),
            )
        )
    return drafts


def approve(
    post: WinPost,
    directory: Directory,
    *,
    by: str,
    now: datetime,
    summary: str | None = None,
    person: str | None = None,
    team: str | None = None,
) -> WinPost:
    """The approved post, with any edits. The approver can rewrite the summary and choose or change the recipient."""
    _require_pending(post)
    changes: dict[str, object] = {}
    edited: list[str] = []
    if person is not None or team is not None:
        if person is not None and team is not None:
            raise WinError("choose a person or a team, not both")
        if person is not None and person not in directory.person_ids:
            raise WinError(f"unknown person {person!r}")
        if team is not None and team not in directory.team_ids:
            raise WinError(f"unknown team {team!r}")
        changes |= {
            "recipient_person": person,
            "recipient_team": team,
            "needs_recipient": False,
            "recipient_note": f"chosen by {by} (before: {post.recipient_note})",
        }
        edited.append("recipient")
    if summary is not None:
        if not summary.strip():
            raise WinError("the summary can't be empty")
        changes["summary"] = mask_contact_details(summary.strip())
        edited.append("summary")
    if post.needs_recipient and "recipient" not in edited:
        raise WinError(f"{post.ref} needs a recipient first: {post.recipient_note}")
    decision = WinDecision(verdict="approved", by=by, at=now, edited=tuple(edited))
    return WinPost.model_validate({**post.model_dump(), **changes, "status": "approved", "decision": decision})


def reject(post: WinPost, *, by: str, reason: str, now: datetime) -> WinPost:
    _require_pending(post)
    if not reason.strip():
        raise WinError("give a reason for rejecting it")
    decision = WinDecision(verdict="rejected", by=by, at=now, reason=reason.strip())
    return WinPost.model_validate({**post.model_dump(), "status": "rejected", "decision": decision})


def _require_pending(post: WinPost) -> None:
    if post.status != "pending":
        raise WinAlreadyDecidedError(f"{post.ref} was already {post.status}")
