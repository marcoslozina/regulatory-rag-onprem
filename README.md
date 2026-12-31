# On-Premise Regulatory RAG

> A retrieval-augmented Q&A system for internal regulations and legal documents, built to run **entirely inside an organization's own server** — no data ever leaves the network, and the system **refuses to answer** rather than guess.

[![CI](https://github.com/marcoslozina/regulatory-rag-onprem/actions/workflows/ci.yml/badge.svg)](https://github.com/marcoslozina/regulatory-rag-onprem/actions/workflows/ci.yml)
[![Agent evals](https://github.com/marcoslozina/regulatory-rag-onprem/actions/workflows/agent-evals.yml/badge.svg)](https://github.com/marcoslozina/regulatory-rag-onprem/actions/workflows/agent-evals.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agents-1C3C3C)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-000000)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![pgvector](https://img.shields.io/badge/pgvector-RAG%20store-336791)
![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-425CC7?logo=opentelemetry&logoColor=white)
![Keycloak](https://img.shields.io/badge/Keycloak-OIDC%20%2B%20RBAC-4D4D4D?logo=keycloak&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-rate%20limiting-DC382D?logo=redis&logoColor=white)
![Traefik](https://img.shields.io/badge/Traefik-HTTPS-24A1C1?logo=traefikproxy&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)

`100% on-premise` · `zero egress` · `citation-grounded` · `abstains when unsure` · `zero software licensing cost`

### At a glance

| | |
|---|---|
| **Answers from** | Only the documents you load; every claim cites document + page |
| **Refuses when** | No retrieved chunk is close enough: the LLM is never called |
| **Runs on** | One server, fully offline (Ollama + PostgreSQL + pgvector) |
| **Measured** | Included eval run: **13 of 13** out-of-corpus trap questions abstained (`eval_records.json`) |
| **Demo** | The hosted demo is offline for now. Run it locally: [Running it](#running-it) |

## Quick start

Needs Python 3.12+ and [Ollama](https://ollama.com) running (`ollama serve`).

```bash
git clone https://github.com/marcoslozina/regulatory-rag-onprem && cd regulatory-rag-onprem
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:1.5b && ollama pull nomic-embed-text   # once, ~1.2 GB
python ingest.py --docs-dir samples
RAG_ALLOW_INSECURE=1 uvicorn api:app --port 8088           # API + UI at http://localhost:8088
```

```bash
curl -s localhost:8088/query -H 'content-type: application/json' \
  -d '{"pregunta": "¿Qué dice el manual sobre la debida diligencia de clientes?"}'
```

The API refuses to start without authentication unless you set `RAG_ALLOW_INSECURE=1`, which is
meant for local development only. Production runs with `RAG_AUTH_MODE=jwt` (see
[Running it](#running-it)). More options in [Local development](#local-development).

---

## The problem

Public LLM assistants (ChatGPT and similar) can search an organization's documents — but two things make that unacceptable for regulated data: **the documents leave the building** (data-residency and privacy law, e.g. Argentina's Ley 25.326 / GDPR-equivalent regimes), and **the model invents answers** when it doesn't actually know. For citizen data or compliance-sensitive regulation, both failure modes are disqualifying.

## The approach

A RAG (Retrieval-Augmented Generation) pipeline that runs **entirely inside the organization's own infrastructure**. It answers strictly from the documents that were loaded, **cites its source** (document + page) for every claim, and **abstains when it doesn't have the answer** — it does not fill the gap with a plausible-sounding guess. No cloud calls, no external APIs, no egress.

## Architecture

<details>
<summary><b>Architecture diagram</b> (expand)</summary>

```mermaid
flowchart TB
    user(["👤 User<br/>(browser)"])

    subgraph server["🏛️ Organization's own server — 100% on-premise · NO egress"]
        traefik["🔒 Reverse proxy<br/>HTTPS · Let's Encrypt<br/>CSP + secure headers"]

        subgraph appl["Application"]
            api["⚙️ API + web UI (FastAPI)<br/>login · chat · status · docs"]
            gate{"🛡️ Anti-hallucination gate<br/>distance above threshold → abstain"}
        end

        kc["🔑 Keycloak<br/>OIDC/JWT + RBAC<br/>private, 127.0.0.1 only"]

        subgraph dataset["State"]
            pg[("🗄️ PostgreSQL + pgvector<br/>vectors + audit trail")]
            redis[("⏱️ Redis<br/>rate limiting")]
        end

        subgraph modelos["Local inference · Ollama · CPU"]
            llm["🧠 qwen2.5:1.5b<br/>generation · Apache 2.0"]
            emb["🔡 nomic-embed-text<br/>embeddings · Apache 2.0"]
        end

        ops["🔭 watchdog + backup<br/>(cron, on-prem)"]
    end

    user -->|HTTPS| traefik --> api
    api -->|validates token| kc
    api -->|"1 · embed the question"| emb
    api -->|"2 · retrieve similar chunks"| pg
    api --> gate
    gate -->|"relevant context found"| llm
    gate -.->|"no context → LLM never called"| api
    llm -->|"answer + citation (doc, page)"| api
    api -->|rate-limit| redis
    api -->|"audit: who / what / when"| pg
    ops -.->|health checks| api
```

</details>

Everything runs on **one server**. Ollama and PostgreSQL are local processes — there is no external network dependency once the models are downloaded.

## How it works

1. **Ingestion** — Reads the organization's PDFs, extracts text, chunks it, and embeds it locally with `nomic-embed-text`. Vectors go into **PostgreSQL + pgvector**, inside the same server.
2. **Query** — The question gets embedded, the most relevant chunks are retrieved, and they're passed as context to the LLM (`qwen2.5:1.5b` via Ollama), which answers **using only that context** and **cites the source** for every claim.
3. **Anti-hallucination gate** — If no retrieved chunk is close enough to the question, the system **abstains without ever calling the model**. No matching data → no answer.

## Why it doesn't make things up

The no-hallucination guarantee is **architectural, not a model property**:

- **Distance gate** — automatic abstention when the closest retrieved chunk exceeds a similarity threshold.
- **Mandatory citation** — every claim in an answer references a document + page.
- **Anti-fabrication instruction** — the prompt explicitly forbids filling in missing specifics.
- **Determinism** — `temperature=0` + a fixed seed → reproducible answers.

Ask it something out of scope (*"who won the 2022 World Cup?"*) and it abstains — that refusal is the trust signal.

A **reliability gate** (`gate.py`) turns this from a manual eyeball check into a hard PASS/BLOCK contract that runs after any corpus or code change, before you'd ever trust a deploy:

- trap-question abstention rate == **100%** (the system must never invent outside the corpus)
- contradictions == **0**
- citation rate on answered questions == **100%**
- answer rate >= a configurable floor (retrieval didn't silently break)

`eval.py` measures it (including an LLM-as-judge faithfulness check); `gate.py` enforces it and exits non-zero on any violation.

## Stack

| Layer | Technology | License |
|---|---|---|
| Generation (LLM) | `qwen2.5:1.5b` via **Ollama** (CPU) — swappable for `qwen2.5:7b` with a GPU | Apache 2.0 |
| Embeddings | `nomic-embed-text` | Apache 2.0 |
| Vector store | **PostgreSQL + pgvector** | PostgreSQL License |
| API + UI | **FastAPI** (self-contained web UI, no CDNs) | MIT |
| Agents (optional) | **LangGraph**: researcher, verifier, rule-based supervisor | MIT |
| Tracing | **OpenTelemetry**, metadata only | Apache 2.0 |
| Identity | **Keycloak** (OIDC/JWT + RBAC, multi-tenant) | Apache 2.0 |
| Rate limiting | **Redis** *(or Valkey for a fully OSI-licensed stack)* | RSALv2 / *BSD* |
| Reverse proxy / HTTPS | **Traefik** + Let's Encrypt | MIT |

## Security & compliance

- **HTTPS** enforced, strict **CSP**, security headers, HSTS.
- **Auth + RBAC** (admin / consultant / read-only) via Keycloak; the identity provider itself stays private.
- **Append-only audit log**: who queried what, and when.
- **Zero egress**: no query and no document ever leaves the server.
- **Air-gap friendly**: works fully offline; patches applied through a controlled channel.
- Multi-tenant Keycloak setup for organizations that need to isolate data per department or per client (`deploy/keycloak/`).

## Running it

```bash
cp deploy/env.example .env               # fill in secrets + domain
RAG_TRAEFIK=1 ./deploy/deploy.sh up       # behind an existing Traefik
#   or without a proxy in front:  RAG_EDGE=1 ./deploy/deploy.sh up   (Caddy + automatic HTTPS)
./deploy/deploy.sh models                 # pull the Ollama models (once)
docker compose ... run --rm api python ingest.py   # ingest the sample docs in samples/
```

Automatic HTTPS, backups and a watchdog run via cron. For a GPU box: `RAG_COMPOSE=deploy/docker-compose.full.yml` (vLLM + TEI).

### Local development

You need [Ollama](https://ollama.com) installed and running (`ollama serve`) on the same machine.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:1.5b && ollama pull nomic-embed-text   # once, ~1.2 GB
python ingest.py --docs-dir samples                        # index the sample docs
RAG_ALLOW_INSECURE=1 uvicorn api:app --port 8088           # dev only: no auth; API + UI at http://localhost:8088
```

The vector store is PostgreSQL + pgvector, also when running locally. A throwaway one:

```bash
docker run -d --name rag-pg -e POSTGRES_PASSWORD=rag -p 127.0.0.1:5433:5432 pgvector/pgvector:pg17
export RAG_PG_DSN=postgresql://postgres:rag@127.0.0.1:5433/postgres
```

Set `RAG_PG_DSN` before running `ingest.py`. An index built with an earlier Chroma version is not
read any more: rebuild it with `python ingest.py --reindex`.

To measure it, run `python eval.py` (abstention, citations, faithfulness) and `python gate.py`
(exits non-zero when a reliability rule fails). The bundled `eval_set.yaml` asks about real Argentine
laws that are **not** in `samples/`: ingest those documents first, or write your own question set.

## Agents: researcher, verifier and supervisor

An optional agent run on top of the pipeline: one agent searches and drafts, another checks the
draft against the evidence, and a supervisor written in code picks the next step, allows one retry
and abstains when no draft is approved. Over HTTP it is `POST /query/agents`, off unless
`RAG_AGENTS_ENABLED=1`: same roles, tenant isolation and audit as `/query`, its own rate limit,
and only the `pregunta` field (ADR-0006).

```bash
pip install -r requirements-agents.txt
python ingest.py --docs-dir samples
python -m agents.evals                                     # the agent evals

RAG_ALLOW_INSECURE=1 RAG_AGENTS_ENABLED=1 uvicorn api:app --port 8088
curl -s localhost:8088/query/agents -H 'content-type: application/json' \
  -d '{"pregunta": "¿Qué dice el manual sobre la debida diligencia de clientes?"}'
# → "recorrido": ["research", "verify", "finish"], "intentos": 1, with its sources
```

Each decision, with the numbers behind it, is in [`docs/adr/`](docs/adr/): LangGraph as the runtime,
why the supervisor is not an LLM, the fail-closed verifier, metadata-only OpenTelemetry traces,
the evals, including the errors they missed at first, and the HTTP endpoint.

## Documentation

| Doc | What it covers |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Component map + failure modes (what breaks, how it's handled) |
| [`deploy/keycloak/README.md`](deploy/keycloak/README.md) | Multi-tenant identity setup |
| [`deploy/monitoring/README.md`](deploy/monitoring/README.md) | Prometheus + Grafana |

## Sample data

`samples/` holds synthetic example documents (an internal policy manual, an AML/CFT compliance manual, both in two versions) used to demonstrate ingestion and version comparison — no real organization's documents are included in this repository.

---

**Privacy:** no query and no document is ever sent to the internet. The system works fully offline once the models are downloaded.
