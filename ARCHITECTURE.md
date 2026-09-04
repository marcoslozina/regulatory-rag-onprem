# Component architecture + failure modes

> A map of the system and what can break. The core is `rag.py`; everything else wraps it with replaceable seams.

## Component diagram

```
┌──────────────────────────────────────────────────────────────────────────┐
│ CLIENTS                                                                    │
│  ┌─────────────────┐          ┌──────────────────────────────────────┐    │
│  │ app.py          │          │ api.py   (HTTP / JSON)                │    │
│  │ Streamlit (UI)  │          │   ├─ auth.py      JWT + RBAC (401/403)│    │
│  │                 │          │   ├─ ratelimit.py token bucket (429)  │    │
│  │                 │          │   └─ audit.py     append-only log     │    │
│  └────────┬────────┘          └───────────────────┬──────────────────┘    │
└───────────┼───────────────────────────────────────┼───────────────────────┘
            │            rag.answer_question()        │
            └───────────────────┬─────────────────────┘
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ CORE — rag.py                                                              │
│                                                                            │
│  question ─► embed ─► retrieve ─► 🚪 GATE ─► hybrid ─► generate ─► answer  │
│                │         │      (dist <      (BM25 +      │     + sources │
│                │         │       MAX_DIST?)    vector)      │              │
│                ▼         ▼         │ NO →                   ▼              │
│           backends   vectorstore   └─ ABSTAIN           backends           │
│             .py         .py           (no LLM call)        .py            │
└────────────────┬──────────────┬───────────────────────────┬───────────────┘
                 ▼              ▼                            ▼
          ┌────────────┐ ┌──────────────┐            ┌────────────┐
          │ OLLAMA     │ │ pgvector     │            │ OLLAMA     │
          │ nomic-embed│ │ Postgres     │            │ qwen2.5    │
          │ (vectors)  │ │ (index)      │            │ (LLM)      │
          └────────────┘ └──────────────┘            └────────────┘

 INGESTION (offline, runs when documents are loaded):
   docs/*.pdf ─► ingest.py ─► corpus.jsonl   (layer 1: portable chunks, model-agnostic)
                           └► embeddings ──► pgvector   (layer 2: vectors, tied to the model)

 DIAGNOSTICS:  eval.py ─► EVAL_REPORT.md   (measures abstention / citation / keywords / faithfulness)
```

Everything runs on **one server**, with no egress. Ollama and PostgreSQL are local processes.

---

## Failure modes (what can break)

Legend: 🔴 hard crash (service goes down) · 🟡 **silent degradation** (answers badly without saying so — the worst case for a regulated org) · 🟢 already handled by the system.

### Ollama (model runtime) — cause #1
| Failure | Type | Symptom | Handling |
|---|---|---|---|
| Ollama not running | 🔴 | "could not connect to Ollama" | Surfaces as `OllamaUnavailableError` → API returns **503** (not 500). Restart it. |
| OOM (model doesn't fit in RAM) | 🔴 | process killed | Use the small model (qwen 1.5b); size the box to the RAM available. |
| Model not pulled | 🔴 | missing-model error | `setup.sh` pulls it at install time (fully offline after that). |
| Slow under concurrency | 🟡 | high latency / timeouts | Use a batching backend (vLLM/TEI), see `deploy/`. |

### Index / corpus — the DANGEROUS failures
| Failure | Type | Symptom | Handling |
|---|---|---|---|
| Empty index | 🟡→🟢 | abstains from EVERYTHING | `/ready` returns 503; `verify_coverage` catches it. |
| Incomplete index (ingestion cut short) | 🟡→🟢 | abstains from info that DOES exist | `verify_coverage` reports it; re-ingest (idempotent). |
| Stale index (source docs changed) | 🟡 | outdated answers | Re-ingest. No automatic staleness detection yet. |
| Corrupted/deleted vector store | 🔴 | query errors out | Re-ingest from `corpus.jsonl` or the source PDFs. **Back it up.** |

### Calibration — subtle and serious
| Failure | Type | Symptom | Handling |
|---|---|---|---|
| Swapping the EMBEDDING model without recalibrating | 🟡 | gate breaks: lets traps through, or over-abstains | Recalibrate `MAX_DISTANCE` + rerun `eval.py`. Documented. |

### Generation / quality
| Failure | Type | Symptom | Handling |
|---|---|---|---|
| Model invents within the retrieved context | 🟡 | plausible-sounding but unsupported claim | Gate + prompt + `eval.py` measure it; use a larger model. |
| Model emits the refusal phrase inside a real answer | 🟡→🟢 | false "abstention" | `rag.is_refusal` requires the refusal phrase to dominate, not just appear as a substring. |
| Run-to-run variance | 🟢 | eval score wobbles ±1-2 questions | temp=0 + fixed seed; the 3B judge model is indicative, not exact. |

### API / resource layer
| Failure | Type | Symptom | Handling |
|---|---|---|---|
| Auth misconfigured (missing secret/JWKS) | 🔴 | 500 | Clear error message; check the `RAG_*` env vars. |
| BM25 held in RAM with a huge corpus | 🔴 | OOM rebuilding the lexical index | Native hybrid backend (pgvector/Qdrant) is the fix; the seam already exists. |
| Disk full (index/audit/logs) | 🔴 | upsert/write fails | Monitor disk; rotate logs. |
| Audit log without write permission | 🔴 | audit call fails | Check permissions (append-only `chattr +a`). |
| Using the system Python instead of `.venv` | 🔴 | ImportError (opentelemetry) | Always run via `.venv/bin/python`. |

---

## The key idea behind operating this

Most 🔴 failures are **operational** (restart, re-ingest). The 🟡 **silent** ones are the genuinely dangerous ones for a regulated organization — a wrong answer that looks right — which is why the system carries explicit defenses against them: `verify_coverage` (index health), `/ready` (not-ready signaling), the **gate** (relevance), and `eval.py` (measurement). Run the eval whenever in doubt — it's the thermometer that tells you whether the system is healthy.
