"""POST /query/agents contract. No model and no index: the agents are fakes (docs/adr/0006)."""
from __future__ import annotations

import importlib
import json
import sys

import jwt
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("langgraph", reason="needs requirements-agents.txt")

import agents_api
import auth
import ratelimit
from agents.domain import Evidence, Finding, Verdict
from backends import BackendError
from ragconfig import REFUSAL_PHRASE, OllamaUnavailableError

api = importlib.import_module("api")
client = TestClient(api.app)

JWT_SECRET = "test-secret-fase-1.2-rag-onpremise-32b+"
EVIDENCE = (Evidence("Teletrabajo hasta dos (2) días por semana.", "reglamento_2024.txt", 1),)
DRAFT = Finding(EVIDENCE, "Hasta 2 días por semana.")


class FakeResearcher:
    def __init__(self, *findings: Finding) -> None:
        self._findings = list(findings)

    def research(self, question: str, attempt: int, feedback: str) -> Finding:
        return self._findings.pop(0)


class FakeVerifier:
    def __init__(self, *verdicts: Verdict) -> None:
        self._verdicts = list(verdicts)

    def verify(self, question: str, finding: Finding) -> Verdict:
        return self._verdicts.pop(0)


class DownVerifier:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def verify(self, question: str, finding: Finding) -> Verdict:
        raise self._exc


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AUDIT_LOG", str(tmp_path / "audit.log"))
    monkeypatch.setenv("RAG_AUTH_MODE", "disabled")
    monkeypatch.setenv("RAG_AGENTS_ENABLED", "1")
    monkeypatch.setenv("RAG_AGENTS_RATELIMIT_PER_MIN", "1000")
    ratelimit.reset_limiter()
    yield
    ratelimit.reset_limiter()
    api.app.dependency_overrides.clear()


def _use(monkeypatch, researcher, verifier) -> list[str]:
    """Replace the real agents and record the tenant they were built for."""
    tenants: list[str] = []

    def build(tenant: str):
        tenants.append(tenant)
        return researcher, verifier

    monkeypatch.setattr(agents_api, "build_agents", build)
    return tenants


def _audit_rows(tmp_path) -> list[dict]:
    return [json.loads(line) for line in (tmp_path / "audit.log").read_text().splitlines()]


def test_approved_answer_returns_sources_and_trail(monkeypatch):
    _use(monkeypatch, FakeResearcher(DRAFT), FakeVerifier(Verdict(True)))
    r = client.post("/query/agents", json={"pregunta": "¿Cuántos días de teletrabajo?"})
    assert r.status_code == 200
    body = r.json()
    assert body["respuesta"] == "Hasta 2 días por semana."
    assert body["abstuvo"] is False
    assert body["fuentes"] == [{"documento": "reglamento_2024.txt", "pagina": 1,
                                "texto": EVIDENCE[0].text}]
    assert body["recorrido"] == ["research", "verify", "finish"]
    assert body["intentos"] == 1


def test_rejected_twice_abstains_without_sources(monkeypatch):
    rejected = Verdict(False, "dato sin respaldo")
    _use(monkeypatch, FakeResearcher(DRAFT, DRAFT), FakeVerifier(rejected, rejected))
    r = client.post("/query/agents", json={"pregunta": "¿Cuántos días de teletrabajo?"})
    assert r.status_code == 200
    body = r.json()
    assert body["abstuvo"] is True
    assert body["respuesta"] == REFUSAL_PHRASE
    assert body["fuentes"] == []
    assert body["recorrido"] == ["research", "verify", "research", "verify", "abstain"]
    assert body["intentos"] == 2


def test_off_by_default_answers_404(monkeypatch):
    monkeypatch.delenv("RAG_AGENTS_ENABLED")
    tenants = _use(monkeypatch, FakeResearcher(DRAFT), FakeVerifier(Verdict(True)))
    r = client.post("/query/agents", json={"pregunta": "hola"})
    assert r.status_code == 404
    assert tenants == []  # no agent was built


def test_without_langgraph_answers_404(monkeypatch):
    # As if langgraph were missing: the import of agents.graph fails.
    monkeypatch.delattr(sys.modules["agents"], "graph", raising=False)
    monkeypatch.setitem(sys.modules, "agents.graph", None)
    _use(monkeypatch, FakeResearcher(DRAFT), FakeVerifier(Verdict(True)))
    r = client.post("/query/agents", json={"pregunta": "hola"})
    assert r.status_code == 404


def test_filters_are_rejected_not_ignored(monkeypatch):
    _use(monkeypatch, FakeResearcher(DRAFT), FakeVerifier(Verdict(True)))
    r = client.post("/query/agents", json={"pregunta": "hola", "materia": "ambiental"})
    assert r.status_code == 422


@pytest.mark.parametrize("exc", [
    OllamaUnavailableError("ollama down at http://10.0.0.5:11434"),
    BackendError("backend OpenAI-chat (http://vllm:8000/v1) falló"),
])
def test_model_outage_is_503_not_an_abstention(monkeypatch, tmp_path, exc):
    _use(monkeypatch, FakeResearcher(DRAFT), DownVerifier(exc))
    r = client.post("/query/agents", json={"pregunta": "¿Cuántos días de teletrabajo?"})
    assert r.status_code == 503
    assert r.json() == {"detail": "el modelo no está disponible"}  # no internal hosts
    assert not (tmp_path / "audit.log").exists()


def test_runs_on_the_callers_tenant(monkeypatch):
    tenants = _use(monkeypatch, FakeResearcher(DRAFT), FakeVerifier(Verdict(True)))
    api.app.dependency_overrides[auth.get_principal] = (
        lambda: auth.Principal(usuario="ana", rol="consultor", tenant="orgA"))
    r = client.post("/query/agents", json={"pregunta": "¿Cuántos días de teletrabajo?"})
    assert r.status_code == 200
    assert tenants == ["orgA"]


def test_writes_one_audit_row(monkeypatch, tmp_path):
    _use(monkeypatch, FakeResearcher(DRAFT), FakeVerifier(Verdict(True)))
    client.post("/query/agents", json={"pregunta": "  ¿Cuántos días de teletrabajo?  "})
    rows = _audit_rows(tmp_path)
    assert len(rows) == 1
    assert rows[0]["consulta"] == "¿Cuántos días de teletrabajo?"
    assert rows[0]["abstuvo"] is False
    assert rows[0]["fuentes"] == [{"documento": "reglamento_2024.txt", "pagina": 1}]


def test_has_its_own_rate_limit(monkeypatch):
    monkeypatch.setenv("RAG_AGENTS_RATELIMIT_PER_MIN", "1")
    ratelimit.reset_limiter()
    _use(monkeypatch, FakeResearcher(DRAFT, DRAFT), FakeVerifier(Verdict(True), Verdict(True)))
    assert client.post("/query/agents", json={"pregunta": "a"}).status_code == 200
    assert client.post("/query/agents", json={"pregunta": "a"}).status_code == 429
    assert ratelimit.get_limiter().allow("anonimo")  # /query's bucket was not spent


def test_requires_a_token_when_auth_is_on(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    _use(monkeypatch, FakeResearcher(DRAFT), FakeVerifier(Verdict(True)))
    assert client.post("/query/agents", json={"pregunta": "a"}).status_code == 401
    token = jwt.encode({"preferred_username": "ana", "realm_access": {"roles": ["readonly"]}},
                       JWT_SECRET, algorithm="HS256")
    r = client.post("/query/agents", json={"pregunta": "a"},
                    headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200


def test_rate_limit_key_does_not_collide_with_query(monkeypatch):
    """With Redis both limiters keep rl:<key>, so this one must use its own prefix."""
    keys: list[str] = []

    class Recorder:
        def allow(self, key: str) -> bool:
            keys.append(key)
            return True

    monkeypatch.setattr(ratelimit, "get_agents_limiter", lambda: Recorder())
    _use(monkeypatch, FakeResearcher(DRAFT), FakeVerifier(Verdict(True)))
    client.post("/query/agents", json={"pregunta": "a"})
    assert keys == ["agents:anonimo"]
