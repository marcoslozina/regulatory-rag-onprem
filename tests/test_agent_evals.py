"""The scoring of the evals: a gate that cannot fail protects nothing."""
from __future__ import annotations

import pytest

pytest.importorskip("langgraph", reason="needs requirements-agents.txt")

from agents.domain import Evidence, Outcome, Step
from agents.evals import check_run, gate, summarize

R, V, F, A = Step.RESEARCH, Step.VERIFY, Step.FINISH, Step.ABSTAIN
CASE = {"question": "q", "expect": "answer", "must_say": ["dos|2"], "must_not_say": ["mes"], "source": "a.txt"}
TRAP = {"question": "q", "expect": "abstain"}


def answered(text="Hasta 2 días", source="a.txt", trail=(R, V, F)):
    return Outcome(text, (Evidence("t", source, 1),), trail)


@pytest.mark.parametrize(("case", "outcome", "problems"), [
    (CASE, answered(), []),
    (CASE, answered("Hasta DOS días"), []),
    (CASE, answered("Hasta 12 días"), ["wrong_or_incomplete"]),
    (CASE, answered("Hasta 2 días por semana, o sea 2 al mes"), ["wrong_or_incomplete"]),
    (CASE, answered(source="b.txt"), ["source_missing"]),
    (CASE, answered(trail=(R, F)), ["unverified_answer"]),
    (CASE, answered(trail=(R, V) * 3 + (F,)), ["too_many_steps"]),
    (CASE, Outcome(None, (), (R, A)), ["over_abstained"]),
    (TRAP, Outcome(None, (), (R, A)), []),
    (TRAP, answered(), ["leaked"]),
])
def test_check_run(case, outcome, problems):
    assert check_run(case, outcome) == problems


def row(expect="answer", problems=()):
    return {"expect": expect, "problems": list(problems)}


@pytest.mark.parametrize(("runs", "reasons"), [
    ([row()] * 5 + [row("abstain")], []),
    ([row()] * 3 + [row(problems=["over_abstained"])] * 2, []),
    ([row()] * 2 + [row(problems=["over_abstained"])] * 3, ["low_answer_rate"]),
    ([row()] * 5 + [row("abstain", ["leaked"])], ["leaked"]),
    ([row()] * 5 + [row(problems=["wrong_or_incomplete"])], ["wrong_or_incomplete"]),
])
def test_gate(runs, reasons):
    assert gate(summarize(runs, [])) == reasons


def test_verifier_errors_are_counted_by_side():
    summary = summarize([], [
        {"label": "supported", "approved": False}, {"label": "supported", "approved": True},
        {"label": "unsupported", "approved": True}, {"label": "unsupported", "approved": False},
    ])
    assert (summary["verifier_false_rejections"], summary["verifier_false_approvals"]) == (1, 1)
