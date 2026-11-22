"""Tests del adapter pgvector (Fase 2.1 — escala).

Se SALTEAN si no hay `RAG_PG_DSN` (necesitan un Postgres+pgvector real):

    docker run -d --rm --name ragpg -e POSTGRES_PASSWORD=test -e POSTGRES_DB=ragtest \\
        -p 5433:5432 pgvector/pgvector:pg16
    RAG_PG_DSN=postgresql://postgres:test@localhost:5433/ragtest .venv/bin/python -m pytest tests/test_pgvector.py

Validan lo crítico: upsert + query con distancia coseno, aislamiento por tenant
(vectorial y híbrido nativo).
"""
import os

import pytest

DSN = os.environ.get("RAG_PG_DSN")
pytestmark = pytest.mark.skipif(
    not DSN, reason="RAG_PG_DSN no seteado (necesita Postgres+pgvector)"
)


def _fresh_store():
    import pgvector_store

    s = pgvector_store.PgVectorStore(dsn=DSN, dim=3)
    # Limpieza para idempotencia del test.
    with s._psycopg.connect(DSN) as c:
        c.execute("DELETE FROM chunks")
        c.commit()
    return s


def _seed(s):
    s.upsert(
        ids=["a1", "a2", "b1"],
        documents=["el congreso se compone", "datos sensibles", "congreso provincia B"],
        embeddings=[[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.1, 0.0, 0.0]],
        metadatas=[
            {"source": "a.pdf", "page": 1, "tenant": "A"},
            {"source": "a.pdf", "page": 2, "tenant": "A"},
            {"source": "b.pdf", "page": 1, "tenant": "B"},
        ],
    )


def test_upsert_y_count():
    s = _fresh_store()
    _seed(s)
    assert s.count() == 3


def test_query_aisla_por_tenant():
    s = _fresh_store()
    _seed(s)
    # b1 tiene el MISMO embedding que a1, pero es tenant B → no debe venir.
    hits = s.query([0.1, 0.0, 0.0], top_k=5, where={"tenant": "A"})
    assert hits and all(h.metadata["tenant"] == "A" for h in hits)
    assert all(h.metadata["source"] == "a.pdf" for h in hits)


def test_hybrid_query_nativo_aisla_por_tenant():
    s = _fresh_store()
    _seed(s)
    hyb = s.hybrid_query([0.1, 0.0, 0.0], "congreso", top_k=5, where={"tenant": "A"})
    assert hyb and all(h.metadata["tenant"] == "A" for h in hyb)


def test_lexical_search_operador_requerido_exige_ambos():
    s = _fresh_store()
    _seed(s)
    # a1="el congreso se compone" (sin "datos"); a2="datos sensibles" (ambos).
    hits = s.lexical_search("+datos +sensibles", top_k=5, where={"tenant": "A"})
    assert hits and all(h.metadata["source"] == "a.pdf" and h.metadata["page"] == 2 for h in hits)


def test_lexical_search_operador_excluir():
    s = _fresh_store()
    _seed(s)
    # a1="congreso" sin "provincia"; b1="congreso provincia B" con "provincia".
    hits = s.lexical_search("congreso -provincia", top_k=5, where={"tenant": ["A", "B"]})
    assert hits and all(h.metadata["source"] == "a.pdf" and h.metadata["page"] == 1 for h in hits)


def test_lexical_search_prefijo():
    s = _fresh_store()
    _seed(s)
    hits = s.lexical_search("cong*", top_k=5, where={"tenant": ["A", "B"]})
    assert {h.metadata["source"] for h in hits} == {"a.pdf", "b.pdf"}


@pytest.fixture
def synonym_group(monkeypatch):
    """Grupo de sinónimos de prueba aislado, sin depender del sinonimos.yaml real."""
    import vectorstore

    group = frozenset({"aaip", "agencia de acceso a la información pública"})
    monkeypatch.setattr(vectorstore, "_SYNONYM_GROUPS", [group])
    monkeypatch.setattr(vectorstore, "_SYNONYM_INDEX", {"aaip": group})
    return group


def _seed_siglas(s):
    s.upsert(
        ids=["s1", "s2"],
        documents=["la AAIP dictó una resolución", "la Agencia de Acceso a la Información Pública informó"],
        embeddings=[[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
        metadatas=[
            {"source": "sigla.pdf", "page": 1, "tenant": "A"},
            {"source": "nombre.pdf", "page": 1, "tenant": "A"},
        ],
    )


def test_lexical_search_sigla_encuentra_doc_con_nombre_completo(synonym_group):
    s = _fresh_store()
    _seed_siglas(s)
    hits = s.lexical_search("aaip", top_k=5, where={"tenant": "A"})
    assert {h.metadata["source"] for h in hits} == {"sigla.pdf", "nombre.pdf"}


def test_lexical_search_requerido_con_sinonimo_ok_con_cualquier_variante(synonym_group):
    s = _fresh_store()
    _seed_siglas(s)
    hits = s.lexical_search("+aaip", top_k=5, where={"tenant": "A"})
    assert {h.metadata["source"] for h in hits} == {"sigla.pdf", "nombre.pdf"}
