# ADR-0001: LangGraph for agent orchestration

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

The RAG pipeline answers in one pass: retrieve, gate, generate. We want two agents with separate
jobs, a researcher that drafts a cited answer and a verifier that checks it against the evidence,
plus a bounded retry when the verifier rejects the draft. Everything must run on-premise.

## Options

- **LangGraph.** State, transitions and loops are explicit and testable. Adds a dependency.
- **Plain Python.** No dependency, and enough for this size. We would write our own state
  handling, step limit and per-step hooks.
- **Microsoft Agent Framework.** Good fit for Azure and .NET shops. Not evaluated hands-on here,
  and this project has no Azure dependency to justify it.

## Decision

Use LangGraph, only as the runtime. Agents are plain functions behind small interfaces, and no
domain module imports LangGraph.

## Consequences

- The graph can be tested with fake agents, without a model.
- LangGraph installs LangSmith, which sends prompts to a hosted service when an environment
  variable turns it on. The runtime refuses to start in that case, to keep the zero-egress rule.
- Replacing LangGraph means rewriting one module.
- For a flow this small, plain Python would also work. If the graph never grows past this loop,
  the dependency is not paying for itself and this decision should be revisited.
