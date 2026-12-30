"""LangGraph runtime for the run. The only module that imports LangGraph (ADR-0001)."""
from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

import tracing
from agents.domain import (
    Evidence,
    Finding,
    Outcome,
    Researcher,
    RunState,
    Step,
    Verifier,
)
from agents.policy import next_step

_HOSTED_TRACING_VARS = (
    "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2",
)


class _GraphState(TypedDict):
    run: RunState


def assert_no_hosted_tracing() -> None:
    """LangGraph installs LangSmith, which sends prompts to a hosted service when one of
    these variables is on. This system must not send documents out, so it refuses to run."""
    enabled = [v for v in _HOSTED_TRACING_VARS
               if os.environ.get(v, "").strip().lower() in ("1", "true", "yes", "on")]
    if enabled:
        raise RuntimeError(f"Hosted tracing is not allowed on-premise. Unset: {', '.join(enabled)}")


def run(question: str, researcher: Researcher, verifier: Verifier, max_attempts: int = 2) -> Outcome:
    """Answer `question`, or abstain. Errors from the agents propagate: an outage must not
    look like "the documents do not say"."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    assert_no_hosted_tracing()

    def research(state: _GraphState) -> _GraphState:
        run = state["run"]
        feedback = run.verdict.reason if run.verdict else ""
        attempt = run.attempts + 1
        with tracing.span("invoke_agent researcher", "AGENT", {
                "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "researcher",
                "rag.agent.attempt": attempt}) as span:
            finding = researcher.research(run.question, attempt, feedback)
            span.set({"rag.draft.produced": finding.draft is not None,
                      **_source_attrs(finding.evidence)})
        return {"run": replace(run, attempts=attempt, finding=finding, verdict=None,
                               trail=(*run.trail, Step.RESEARCH))}

    def verify(state: _GraphState) -> _GraphState:
        run = state["run"]
        assert run.finding is not None  # the policy only verifies an existing draft
        with tracing.span("invoke_agent verifier", "AGENT", {
                "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "verifier",
                "rag.agent.attempt": run.attempts}) as span:
            verdict = verifier.verify(run.question, run.finding)
            span.set({"rag.verifier.approved": verdict.approved})
        return {"run": replace(run, verdict=verdict, trail=(*run.trail, Step.VERIFY))}

    def route(state: _GraphState) -> str:
        return next_step(state["run"]).value

    routes: dict[Any, str] = {
        Step.RESEARCH.value: "research", Step.VERIFY.value: "verify",
        Step.FINISH.value: END, Step.ABSTAIN.value: END,
    }
    graph = StateGraph(_GraphState)
    graph.add_node("research", research)
    graph.add_node("verify", verify)
    for origin in (START, "research", "verify"):
        graph.add_conditional_edges(origin, route, routes)

    # The policy already bounds the run; this limit is a second net if the policy has a bug.
    with tracing.span("invoke_agent supervisor", "AGENT", {
            "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "supervisor"},
            root=True) as span:
        if span.recording:
            span.set({"rag.query.id": tracing.query_id(question)})
        final = graph.compile().invoke(
            {"run": RunState(question=question, max_attempts=max_attempts)},
            config={"recursion_limit": 2 * max_attempts + 2},
        )["run"]
        outcome = _outcome(final)
        span.set({"rag.agent.trail": [step.value for step in outcome.trail],
                  "rag.abstained": outcome.answer is None,
                  "rag.abstention.cause": _abstention_cause(final) if outcome.answer is None else None,
                  **_source_attrs(outcome.evidence)})
        return outcome


def _source_attrs(evidence: tuple[Evidence, ...]) -> dict[str, Any]:
    return {"rag.sources.count": len(evidence),
            "rag.sources.documents": sorted({e.source for e in evidence})}


def _abstention_cause(state: RunState) -> str:
    if state.finding is None or not state.finding.evidence:
        return "no_relevant_evidence"
    return "draft_refused" if state.finding.draft is None else "verifier_rejected"


def _outcome(state: RunState) -> Outcome:
    last = next_step(state)
    trail = (*state.trail, last)
    finding = state.finding or Finding(evidence=(), draft=None)
    if last is Step.FINISH:
        return Outcome(answer=finding.draft, evidence=finding.evidence, trail=trail)
    return Outcome(answer=None, evidence=(), trail=trail)
