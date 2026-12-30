# ADR-0003: The verifier fails closed

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

The pipeline already has an optional verifier (`verifier.py`) that fails open: if the model is
down or its reply is unclear, the answer goes through. In the agent run, the verifier's approval is
what allows an answer to be returned.

## Options

- **Reuse the existing verifier.** Less code, but an unclear reply would count as approval.
- **Fail closed.** Only a clear yes approves. Some correct answers will be rejected.

## Decision

Fail closed. A deterministic check for unsupported numbers and entities runs first, because it is
free. Then the model answers yes or no. If the model is down, the error reaches the caller: an
outage must not look like "the documents do not say".

## Consequences

- More false rejections. `verifier.py` reports about 7% for the 1.5b model with a similar prompt;
  the rate for this one has not been measured yet.
- Writer and verifier use the same model, so they can share blind spots.
- Each verified answer needs a second LLM call.
