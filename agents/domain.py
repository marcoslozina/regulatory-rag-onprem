"""Types and contracts of the agent run. No framework, no model, no I/O."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class Step(StrEnum):
    RESEARCH = "research"
    VERIFY = "verify"
    FINISH = "finish"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class Evidence:
    text: str
    source: str
    page: int


@dataclass(frozen=True)
class Finding:
    """What one research attempt produced. `draft` is None when there was no answer."""

    evidence: tuple[Evidence, ...]
    draft: str | None


@dataclass(frozen=True)
class Verdict:
    approved: bool
    reason: str = ""


@dataclass(frozen=True)
class RunState:
    question: str
    max_attempts: int = 2
    attempts: int = 0
    finding: Finding | None = None
    verdict: Verdict | None = None
    trail: tuple[Step, ...] = ()


@dataclass(frozen=True)
class Outcome:
    """`answer` is None when the run abstained."""

    answer: str | None
    evidence: tuple[Evidence, ...]
    trail: tuple[Step, ...]


class Researcher(Protocol):
    def research(self, question: str, attempt: int, feedback: str) -> Finding: ...


class Verifier(Protocol):
    def verify(self, question: str, finding: Finding) -> Verdict: ...
