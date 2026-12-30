# ADR-0006: The agent run gets its own endpoint, off by default

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

The agent run (ADR-0001 to ADR-0005) only ran from the evals. To use it, a client needs it over
HTTP, with the same guarantees as `POST /query`: roles, tenant isolation, an audit row per query,
and a 503 when the model is down. Three facts shape the design:

- LangGraph is optional (`requirements-agents.txt`) and is not in the Docker image.
- The researcher does not apply `/query`'s filters (`fuente`, `materia`, `excluir_derogadas`,
  `historial`).
- One run makes up to four model calls (two drafts, two checks), against one for `/query`.

## Options

| Option | Trade-off |
|---|---|
| A flag on `/query` | One endpoint, but its contract changes and `eval.py` would measure two paths |
| **A separate endpoint** | `/query` stays exactly as it is; a client opts in by calling another URL |

## Decision

`POST /query/agents`, in `agents_api.py`:

- **Off by default.** It answers 404 unless `RAG_AGENTS_ENABLED=1` and LangGraph is installed.
- **Same roles and tenant as `/query`.** The researcher is built for the caller's tenant.
- **Only `pregunta`.** Any other field is a 422. Ignoring a filter would be worse: the caller
  would believe the answer was filtered.
- **Its own rate limit,** `RAG_AGENTS_RATELIMIT_PER_MIN`, 10 by default, with the key prefix
  `agents:`. With Redis both limiters store `rl:<key>`, so without the prefix they would share
  one counter.
- **A model outage is a 503,** never an abstention (ADR-0003). The client gets a generic message;
  the host and model names stay in the server log. `/query` still returns the raw error text;
  that is left for a separate change.
- **One audit row per answered or abstained query,** with the evidence documents. A 503 writes no
  row, as in `/query`.
- **The response** has `/query`'s fields (`respuesta`, `abstuvo`, `fuentes`) plus `recorrido`
  (the steps, for example `research → verify → finish`) and `intentos`.

## Consequences

- The tests (`tests/test_agents_api.py`) use fake agents and run in CI on every change. Each
  guarantee above has a test that fails when it is removed (checked by removing it).
- It was not run against a real model in this change. `python -m agents.evals` covers the agents
  themselves; the endpoint only adds the HTTP layer.
- The audit row does not say whether `/query` or `/query/agents` answered. Adding that changes the
  audit schema, so it is left for a separate change.
- No streaming and no filters. A run waits for the verifier, so streaming would have to send the
  draft before it is approved.
