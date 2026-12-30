"""Supervisor, graph and agents. No model and no network: both agents are fakes or stubs."""
from __future__ import annotations

import pytest

pytest.importorskip("langgraph", reason="needs requirements-agents.txt")

import backends
import generation
import rag
from agents import graph
from agents.domain import Evidence, Finding, RunState, Step, Verdict
from agents.policy import next_step
from agents.rag_agents import (
    GroundingVerifier,
    RagResearcher,
    named_versions,
    unsupported_periods,
)
from ragconfig import REFUSAL_PHRASE
from retrieval import RetrievedChunk

EVIDENCE = (Evidence("Teletrabajo hasta dos (2) días por semana.", "reglamento.txt", 1),)
DRAFT = Finding(EVIDENCE, "Hasta 2 días por semana.")
NO_DRAFT = Finding(EVIDENCE, None)
NOTHING = Finding((), None)
OK, REJECTED = Verdict(True), Verdict(False, "dato sin respaldo")
R, V, F, A = Step.RESEARCH, Step.VERIFY, Step.FINISH, Step.ABSTAIN


class FakeResearcher:
    def __init__(self, *findings: Finding) -> None:
        self._findings = list(findings)
        self.calls: list[tuple[int, str]] = []

    def research(self, question: str, attempt: int, feedback: str) -> Finding:
        self.calls.append((attempt, feedback))
        return self._findings.pop(0)


class FakeVerifier:
    def __init__(self, *verdicts: Verdict) -> None:
        self._verdicts = list(verdicts)

    def verify(self, question: str, finding: Finding) -> Verdict:
        return self._verdicts.pop(0)


@pytest.mark.parametrize(("attempts", "finding", "verdict", "expected"), [
    (0, None, None, R),
    (1, DRAFT, None, V),
    (2, DRAFT, None, V),       # the last attempt still gets verified
    (1, DRAFT, OK, F),
    (1, DRAFT, REJECTED, R),
    (2, DRAFT, REJECTED, A),
    (1, NOTHING, None, A),     # nothing relevant: a retry would find nothing again
    (1, NO_DRAFT, None, R),
    (2, NO_DRAFT, None, A),
])
def test_policy_picks_next_step(attempts, finding, verdict, expected):
    state = RunState("q", max_attempts=2, attempts=attempts, finding=finding, verdict=verdict)
    assert next_step(state) is expected


@pytest.mark.parametrize(("findings", "verdicts", "answer", "trail"), [
    ([DRAFT], [OK], DRAFT.draft, (R, V, F)),
    ([DRAFT, DRAFT], [REJECTED, OK], DRAFT.draft, (R, V, R, V, F)),
    ([DRAFT, DRAFT], [REJECTED, REJECTED], None, (R, V, R, V, A)),
    ([NOTHING], [], None, (R, A)),
    ([NO_DRAFT, NO_DRAFT], [], None, (R, R, A)),
])
def test_run_follows_expected_trail(findings, verdicts, answer, trail):
    outcome = graph.run("q", FakeResearcher(*findings), FakeVerifier(*verdicts))
    assert (outcome.answer, outcome.trail) == (answer, trail)
    assert bool(outcome.evidence) == (answer is not None)  # abstaining never cites


def test_retry_receives_the_rejection_reason():
    researcher = FakeResearcher(DRAFT, DRAFT)
    graph.run("q", researcher, FakeVerifier(REJECTED, OK))
    assert researcher.calls == [(1, ""), (2, "dato sin respaldo")]


def test_agent_outage_propagates_instead_of_abstaining():
    class Down:
        def research(self, question: str, attempt: int, feedback: str) -> Finding:
            raise backends.BackendError("down")

    with pytest.raises(backends.BackendError):
        graph.run("q", Down(), FakeVerifier())


def test_run_refuses_hosted_tracing(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    with pytest.raises(RuntimeError, match="LANGSMITH_TRACING"):
        graph.run("q", FakeResearcher(DRAFT), FakeVerifier(OK))


@pytest.mark.parametrize(("reply", "approved"), [
    ("SI", True), ("Sí.", True), ("NO", False), ("", False), ("No sé", False), ("SINO", False),
])
def test_verifier_only_accepts_a_clear_yes(monkeypatch, reply, approved):
    monkeypatch.setattr(backends, "chat", lambda *a, **k: reply)
    assert GroundingVerifier().verify("¿Cuántos días?", DRAFT).approved is approved


def test_verifier_rejects_invented_number_without_calling_the_model(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the model should not be called")

    monkeypatch.setattr(backends, "chat", fail)
    verdict = GroundingVerifier().verify(
        "¿Cuántos días?", Finding(EVIDENCE, "Hasta 5 días por semana."))
    assert not verdict.approved and "5" in verdict.reason


def test_researcher_widens_search_and_passes_feedback_on_retry(monkeypatch):
    seen = {}

    def fake_gate(question, top_k, *args):
        seen["top_k"] = top_k
        return rag._Gate([RetrievedChunk("texto", "a.txt", 1, 0.1)], 0.1, "ok", None)

    def fake_generate(question, chunks, system=None):
        seen["system"] = system
        return REFUSAL_PHRASE

    monkeypatch.setattr(rag, "_retrieve_and_gate", fake_gate)
    monkeypatch.setattr(generation, "generate_answer", fake_generate)
    finding = RagResearcher(top_k=4).research("q", attempt=2, feedback="falta el plazo")
    assert seen["top_k"] == 8 and "falta el plazo" in seen["system"]
    assert finding.draft is None and finding.evidence  # a refusal is not a draft


@pytest.mark.parametrize(("draft", "unsupported"), [
    ("Hasta dos días por semana.", []),
    ("Dos días de teletrabajo al mes.", ["mes"]),
    ("Un tope mensual y otro anual.", ["mes", "año"]),
    ("La jornada diaria es de siete horas.", []),
    ("Hay varias mesas de trabajo.", []),
])
def test_period_missing_from_the_evidence_is_unsupported(draft, unsupported):
    context = "Siete (7) horas diarias. Teletrabajo hasta dos (2) días por semana."
    assert unsupported_periods(draft, context) == unsupported


@pytest.mark.parametrize(("question", "kept"), [
    ("¿Qué dice el reglamento 2023?", ["r_v2023.txt"]),
    ("¿Qué cambió entre 2023 y 2024?", ["r_v2023.txt", "r_v2024.txt"]),
    ("¿Qué dice el reglamento?", ["r_v2023.txt", "r_v2024.txt"]),
    ("¿Qué dice el reglamento 2019?", ["r_v2023.txt", "r_v2024.txt"]),
])
def test_only_the_named_version_is_used(question, kept):
    chunks = [RetrievedChunk("t", s, 1, 0.1) for s in ("r_v2023.txt", "r_v2024.txt")]
    assert [c.source for c in named_versions(question, chunks)] == kept
