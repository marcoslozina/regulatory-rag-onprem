"""Supervisor policy: picks the next step from the run state (ADR-0002)."""
from __future__ import annotations

from agents.domain import RunState, Step


def next_step(state: RunState) -> Step:
    if state.verdict is not None and state.verdict.approved:
        return Step.FINISH
    if state.finding is not None:
        if not state.finding.evidence:
            # Retrieval is deterministic: asking again would find nothing again.
            return Step.ABSTAIN
        if state.finding.draft is not None and state.verdict is None:
            return Step.VERIFY
    return Step.RESEARCH if state.attempts < state.max_attempts else Step.ABSTAIN
