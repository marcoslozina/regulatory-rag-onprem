# ADR-0005: Trajectory evals that can block a change

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

Unit tests use fake agents, so they prove the routing and nothing about the answers. We need to
know whether the real run takes the right path, answers correctly, and abstains when it should.

## Options

- **An LLM as judge.** Flexible, but our local model is the thing under test, and a hosted judge
  would break the zero-egress rule.
- **Labelled cases with checks in code.** Cheap and repeatable. It only catches what we wrote down.

## Decision

Labelled cases with checks in code (`agents/eval_set.yaml`, `agents/evals.py`), run in two places:

- **Every change:** tests with fake agents.
- **Changes to the agents or the pipeline:** the same evals with the real model.

The gate blocks on any leak, wrong answer, unverified answer or missing source. Abstaining too much
is the safe failure, so it blocks only below 60% of answerable questions.

## Results

Local run, `qwen2.5:1.5b` on CPU, documents in `samples/`:

- Answerable questions: 4 of 5 correct, 1 abstained when it should have answered.
- Questions to abstain on: 6 of 6.
- Verifier alone: 0 of 6 supported drafts rejected, 0 of 7 unsupported drafts approved.

## What the evals missed at first

The first run passed with a wrong answer in it. Reading the answers by hand showed two errors:

- "Two days a week" became "two days a month" in the last sentence. The verifier approved it.
  Verifying one sentence at a time did not catch it either, and rejected a correct sentence. The
  fix is a check in code: a period the evidence never mentions rejects the draft.
- An answer about the 2023 rules included a benefit that only the 2024 version has. When the
  question names a year, the researcher now keeps only the files of that year.

Both are now cases in the set.

## Consequences

- 24 cases show that it works on these documents. They are not a measure of general quality.
- The two fixes are narrow. The period check misses "two days a week" against evidence that
  mentions weeks elsewhere, and the year filter depends on file names.
- The same question gave different answers in different runs, even at temperature 0, so one green run is weak evidence.
- Known miss: the question about how long records are kept abstains at the relevance threshold.
- GitHub only refuses the merge if the repository marks the check as required.
