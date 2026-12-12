"""Help articles: load them, split them into sections, and find the sections that match a question.

Search is BM25 keyword ranking in plain Python: no embeddings, so it works with every model provider (some have no
embeddings API), costs nothing, and gives the same results every run, which makes it testable in CI. Each article
can list extra search words on a "Keywords:" line (synonyms people use: "add user" for "invite").

Its limit: it matches words, not meaning. A question that shares no words with the right article won't find it.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from caseresolver.errors import CaseResolverError


class HelpError(CaseResolverError):
    """A help article is missing a title or sections."""


@dataclass(frozen=True)
class Section:
    article: str  # the file name without .md, e.g. "two-factor"
    title: str
    heading: str
    text: str
    keywords: str = ""

    @property
    def ref(self) -> str:
        """How answers cite it, e.g. "two-factor > Lost your phone"."""
        return f"{self.article} > {self.heading}"


def load_help(folder: Path) -> tuple[Section, ...]:
    """Every `*.md` in the folder: "# Title", an optional "Keywords:" line, then "## Section" headings."""
    sections: list[Section] = []
    for path in sorted(folder.glob("*.md")):
        sections += _sections(path)
    return tuple(sections)


def _sections(path: Path) -> list[Section]:
    lines = path.read_text(encoding="utf-8").splitlines()
    title = next((line[2:].strip() for line in lines if line.startswith("# ")), None)
    if not title:
        raise HelpError(f"{path}: no '# Title' line")
    keywords = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("Keywords:")), "")
    found: list[Section] = []
    heading: str | None = None
    body: list[str] = []
    for line in [*lines, "## "]:  # the sentinel closes the last section
        if line.startswith("## "):
            if heading is not None and " ".join(body).strip():
                found.append(Section(path.stem, title, heading, " ".join(" ".join(body).split()), keywords))
            heading, body = line[3:].strip(), []
        elif heading is not None:
            body.append(line)
    if not found:
        raise HelpError(f"{path}: no '## Section' with text")
    return found


_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
        "us",
        "get",
        "got",
    ]
)


def tokens(text: str) -> list[str]:
    """Lowercase words without common words; a light suffix trim, so "invites" and "invited" match "invite"."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_trim(word) for word in words if word not in _STOPWORDS]


def _trim(word: str) -> str:
    """invite, invites, invited, inviting -> invit; charge, charged -> charg; seats -> seat."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


@dataclass(frozen=True)
class Hit:
    section: Section
    score: float


class HelpIndex:
    """BM25 over sections. A section's searchable text: its article title and keywords, heading, and body."""

    def __init__(self, sections: tuple[Section, ...], k1: float = 1.5, b: float = 0.75) -> None:
        self.sections = sections
        self.k1, self.b = k1, b
        self._docs = [Counter(tokens(f"{s.title} {s.keywords} {s.heading} {s.text}")) for s in sections]
        self._lengths = [sum(doc.values()) for doc in self._docs]
        self._average = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        frequency = Counter(word for doc in self._docs for word in doc)
        count = len(self._docs)
        self._idf = {word: math.log(1 + (count - n + 0.5) / (n + 0.5)) for word, n in frequency.items()}

    def search(self, query: str, limit: int = 4) -> list[Hit]:
        """The best matching sections, best first; only sections that share at least one word with the query."""
        words = set(tokens(query))
        hits = []
        for section, doc, length in zip(self.sections, self._docs, self._lengths, strict=True):
            score = 0.0
            for word in words & doc.keys():
                tf = doc[word]
                score += (
                    self._idf[word]
                    * tf
                    * (self.k1 + 1)
                    / (tf + self.k1 * (1 - self.b + self.b * length / self._average))
                )
            if score > 0:
                hits.append(Hit(section, score))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:limit]
