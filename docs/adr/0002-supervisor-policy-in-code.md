# ADR-0002: The supervisor routes with code, not with the model

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

A common design lets an LLM supervisor choose the next agent. Our models must run locally, on CPU.
Before building on that, we measured it: 14 routing cases, output constrained by a JSON schema,
temperature 0 (`spikes/supervisor_routing.py`).

| Router | Correct | Median | Slowest |
|---|---|---|---|
| Plain-Python policy | 11/14 | n/a | n/a |
| qwen2.5:1.5b | 5/14 | 1.77 s | 9.76 s |
| qwen2.5:3b | 7/14 | 3.44 s | 26.13 s |

The 1.5b model never chose `research` or `abstain`: it answered `verify` in 12 cases and `finish`
in the two approved ones. The 3b model sent two of the three unverified drafts back to research,
and asked to verify again one of the two approved drafts. The policy missed only the three
off-topic questions, because it does not read the question.

Limits of this test: 14 hand-written cases, one prompt, no few-shot examples, and a machine short
on memory, so the latencies are pessimistic. It shows these models are unreliable with this
prompt. It does not show that LLM routing is a bad idea in general.

## Options

- **LLM supervisor.** Flexible with many agents. Here it is slower and less accurate.
- **Code policy.** Predictable, free and testable. Needs a change for every new agent.
- **Hybrid.** Code owns transitions and limits; the model is used only where language matters.

## Decision

Hybrid. Code decides the next step, the attempt limit and the safe exit. The model drafts answers
and checks them. Off-topic questions are left to the existing relevance gate in retrieval. Run
against the four sample documents, it stopped all three off-topic cases before any LLM call.

## Consequences

- The run always ends, and no prompt injection can skip the verifier, because the model does not
  choose the route.
- Every route can be unit-tested without a model.
- With more agents or a larger model, rerun the spike before changing this.
