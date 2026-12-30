"""POST /query/agents: the agent run (researcher, verifier, supervisor in code) over HTTP.

Off unless RAG_AGENTS_ENABLED=1, and only with requirements-agents.txt installed; otherwise
the route answers 404. It keeps /query untouched: same roles, tenant isolation, audit and
503 on a model outage, with its own lower rate limit. Decisions in docs/adr/0006.
"""
from __future__ import annotations

import os
import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, ConfigDict, Field

import audit
import auth
import logging_setup
import ratelimit
from agents.domain import Researcher, Verifier
from backends import BackendError
from ragconfig import REFUSAL_PHRASE, OllamaUnavailableError

log = logging_setup.get_logger("agents_api")
router = APIRouter()

# Same roles as /query.
Reader = Annotated[auth.Principal, Depends(auth.require_role("admin", "consultor", "readonly"))]

AGENT_QUERIES = Counter("rag_agent_queries_total", "Agent runs by result", ["resultado"])
AGENT_LATENCY = Histogram("rag_agent_query_seconds", "Latency of /query/agents in seconds")


class AgentQueryRequest(BaseModel):
    # The researcher does not apply /query's filters yet. Rejecting them (422) is better
    # than ignoring them: the caller would believe the answer was filtered.
    model_config = ConfigDict(extra="forbid")

    pregunta: str = Field(..., min_length=1, max_length=4000,
                          description="Consulta en lenguaje natural.")


class AgentSource(BaseModel):
    documento: str
    pagina: int
    texto: str


class AgentQueryResponse(BaseModel):
    respuesta: str
    abstuvo: bool
    fuentes: list[AgentSource]
    recorrido: list[str] = Field(description="Pasos del run, p. ej. research → verify → finish.")
    intentos: int = Field(description="Cuántas veces buscó y redactó el investigador.")


def enabled() -> bool:
    return os.environ.get("RAG_AGENTS_ENABLED", "").strip() == "1"


def build_agents(tenant: str) -> tuple[Researcher, Verifier]:
    """The real agents, scoped to the caller's tenant. Tests replace this function."""
    from agents.rag_agents import GroundingVerifier, RagResearcher

    return RagResearcher(tenant=tenant), GroundingVerifier()


@router.post("/query/agents", response_model=AgentQueryResponse)
def query_agents(
    req: AgentQueryRequest,
    principal: Reader,
) -> AgentQueryResponse:
    """Pregunta → respuesta verificada contra la evidencia, o abstención."""
    if not enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    try:
        from agents import graph
    except ImportError:
        log.warning("/query/agents is enabled but requirements-agents.txt is not installed")
        raise HTTPException(status_code=404, detail="Not Found")

    # Own bucket and key prefix: with Redis, both limiters would otherwise share rl:<user>.
    if not ratelimit.get_agents_limiter().allow(f"agents:{principal.usuario}"):
        AGENT_QUERIES.labels(resultado="rate_limit").inc()
        raise HTTPException(status_code=429, detail="límite de consultas excedido")

    consulta = req.pregunta.strip()
    researcher, verifier = build_agents(principal.tenant)
    t0 = time.perf_counter()
    try:
        outcome = graph.run(consulta, researcher, verifier)
    except (OllamaUnavailableError, BackendError) as exc:
        # An outage is not an abstention (ADR-0003). Details stay in the server log.
        AGENT_QUERIES.labels(resultado="backend").inc()
        log.error("503 on /query/agents | usuario=%s: %s", principal.usuario, exc)
        raise HTTPException(status_code=503, detail="el modelo no está disponible")
    AGENT_LATENCY.observe(time.perf_counter() - t0)

    abstuvo = outcome.answer is None
    AGENT_QUERIES.labels(resultado="abstencion" if abstuvo else "respuesta").inc()
    audit.write_audit(audit.make_entry(
        usuario=principal.usuario, rol=principal.rol, tenant=principal.tenant,
        consulta=consulta, abstuvo=abstuvo, sources=outcome.evidence,
    ))
    return AgentQueryResponse(
        respuesta=REFUSAL_PHRASE if abstuvo else (outcome.answer or ""),
        abstuvo=abstuvo,
        fuentes=[AgentSource(documento=e.source, pagina=e.page, texto=e.text)
                 for e in outcome.evidence],
        recorrido=[step.value for step in outcome.trail],
        intentos=sum(1 for step in outcome.trail if step.value == "research"),
    )
