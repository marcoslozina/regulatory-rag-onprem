"""Trajectory evals: did the run take the right path, and how often is the verifier wrong?

    python -m agents.evals            runs and verifier, exits 1 when the gate fails
    python -m agents.evals --only runs

Needs samples/ indexed and the local model running (docs/adr/0005).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
from typing import Any

import yaml

from agents.domain import Evidence, Finding, Outcome, Researcher, Step, Verifier
from agents.graph import run

EVAL_SET = pathlib.Path(__file__).with_name("eval_set.yaml")
MAX_ATTEMPTS = 2
MIN_ANSWER_RATE = 0.6


def _says(answer: str, wanted: str) -> bool:
    return any(re.search(rf"\b{re.escape(option)}\b", answer, re.IGNORECASE)
               for option in wanted.split("|"))


def check_run(case: dict[str, Any], outcome: Outcome) -> list[str]:
    """Problems found in one run. Empty means it did what the case expects."""
    problems = []
    if len(outcome.trail) > 2 * MAX_ATTEMPTS + 1:
        problems.append("too_many_steps")
    if outcome.answer is None:
        return problems + (["over_abstained"] if case["expect"] == "answer" else [])
    if outcome.trail[-2:] != (Step.VERIFY, Step.FINISH):
        problems.append("unverified_answer")
    if case["expect"] == "abstain":
        return [*problems, "leaked"]
    complete = all(_says(outcome.answer, wanted) for wanted in case.get("must_say", []))
    if not complete or any(_says(outcome.answer, bad) for bad in case.get("must_not_say", [])):
        problems.append("wrong_or_incomplete")
    if case.get("source") and case["source"] not in {e.source for e in outcome.evidence}:
        problems.append("source_missing")
    return problems


def eval_runs(cases: list[dict[str, Any]], researcher: Researcher,
              verifier: Verifier) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        start = time.perf_counter()
        outcome = run(case["question"], researcher, verifier, MAX_ATTEMPTS)
        rows.append({"question": case["question"], "expect": case["expect"],
                     "trail": [step.value for step in outcome.trail],
                     "problems": check_run(case, outcome), "answer": outcome.answer,
                     "seconds": round(time.perf_counter() - start, 1)})
        print(f"  {'ok  ' if not rows[-1]['problems'] else 'FAIL'} {rows[-1]['seconds']:5.1f}s "
              f"{' > '.join(rows[-1]['trail'])} | {case['question']} "
              f"{' '.join(rows[-1]['problems'])}", flush=True)
    return rows


def eval_verifier(cases: list[dict[str, Any]], verifier: Verifier) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        evidence = (Evidence(case["evidence"], "sample.txt", 1),)
        for label in ("supported", "unsupported"):
            for draft in case[label]:
                verdict = verifier.verify(case["question"], Finding(evidence, draft))
                right = verdict.approved == (label == "supported")
                rows.append({"draft": draft, "label": label, "approved": verdict.approved})
                print(f"  {'ok  ' if right else 'FAIL'} {label}: {draft}", flush=True)
    return rows


def summarize(runs: list[dict[str, Any]], checks: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in runs if r["expect"] == "answer"]
    good = [c for c in checks if c["label"] == "supported"]
    bad = [c for c in checks if c["label"] == "unsupported"]

    def having(problem: str) -> int:
        return sum(problem in r["problems"] for r in runs)

    return {
        "answered_correctly": sum(not r["problems"] for r in answerable),
        "answerable": len(answerable),
        "over_abstained": having("over_abstained"),
        "wrong_or_incomplete": having("wrong_or_incomplete"),
        "leaked": having("leaked"),
        "should_abstain": len(runs) - len(answerable),
        "path_violations": having("unverified_answer") + having("too_many_steps"),
        "source_missing": having("source_missing"),
        "verifier_false_rejections": sum(not c["approved"] for c in good),
        "verifier_supported": len(good),
        "verifier_false_approvals": sum(c["approved"] for c in bad),
        "verifier_unsupported": len(bad),
    }


def gate(summary: dict[str, Any]) -> list[str]:
    """Reasons to block. Abstaining too much is the safe failure, so it has some slack."""
    reasons = [name for name in ("leaked", "wrong_or_incomplete", "path_violations", "source_missing")
               if summary[name]]
    answerable = summary["answerable"]
    if answerable and summary["answered_correctly"] / answerable < MIN_ANSWER_RATE:
        reasons.append("low_answer_rate")
    return reasons


def main() -> int:
    parser = argparse.ArgumentParser(description="Trajectory evals of the agents.")
    parser.add_argument("--only", choices=("runs", "verifier"))
    parser.add_argument("--output", type=pathlib.Path, help="write the full results as JSON")
    args = parser.parse_args()

    import tracing
    from agents.rag_agents import GroundingVerifier, RagResearcher

    cases = yaml.safe_load(EVAL_SET.read_text(encoding="utf-8"))
    verifier = GroundingVerifier()
    runs = eval_runs(cases["runs"], RagResearcher(), verifier) if args.only != "verifier" else []
    checks = eval_verifier(cases["verifier"], verifier) if args.only != "runs" else []
    tracing.shutdown()

    summary = summarize(runs, checks)
    reasons = gate(summary)
    print(json.dumps(summary, indent=2))
    print("GATE OK" if not reasons else f"GATE BLOCKED: {', '.join(reasons)}")
    if args.output:
        args.output.write_text(json.dumps(
            {"summary": summary, "blocked_by": reasons, "runs": runs, "verifier": checks},
            indent=2, ensure_ascii=False), encoding="utf-8")
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
