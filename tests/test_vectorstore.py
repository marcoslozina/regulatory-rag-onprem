"""Tests de la abstracción VectorStore (Fase 2.1).

Herméticos: el factory get_store y el cableado del híbrido, sin base. El adapter
pgvector se prueba contra un Postgres real en test_pgvector_store.py.
"""
import pytest

import generation
import rag
import retrieval
import vectorstore


def test_pgvector_tenant_list_normaliza_str_y_lista():
    import pgvector_store
    assert pgvector_store._tenant_list({"tenant": "default"}) == ["default"]
    assert pgvector_store._tenant_list({"tenant": ["default", "orgA"]}) == ["default", "orgA"]
    assert pgvector_store._tenant_list({}) == ["default"]  # default defensivo


def test_el_backend_por_default_es_pgvector(monkeypatch):
    monkeypatch.delenv("RAG_VECTOR_STORE", raising=False)
    monkeypatch.delenv("RAG_PG_DSN", raising=False)
    assert rag.active_vector_store() == "pgvector"


def test_get_store_sin_dsn_avisa_que_falta(monkeypatch):
    pytest.importorskip("psycopg")
    monkeypatch.delenv("RAG_VECTOR_STORE", raising=False)
    monkeypatch.delenv("RAG_PG_DSN", raising=False)
    with pytest.raises(RuntimeError, match="RAG_PG_DSN"):
        rag.get_store()


def test_get_store_backend_desconocido_es_error(monkeypatch):
    monkeypatch.setenv("RAG_VECTOR_STORE", "qdrant")
    with pytest.raises(ValueError):
        rag.get_store()


def test_answer_question_usa_hibrido_nativo_si_el_store_lo_soporta(monkeypatch):
    """Si el store expone hybrid_query (pgvector), answer_question lo usa en vez
    del BM25-en-RAM. Lockea el cableado de la deuda saldada."""
    usado = {}

    class HybridStore:
        def count(self):
            return 5

        def query(self, emb, top_k, where=None):
            return [vectorstore.QueryHit("doc", {"source": "x.pdf", "page": 1, "tenant": "default"}, 0.1)]

        def hybrid_query(self, emb, q, top_k, where=None):
            usado["nativo"] = True
            return [vectorstore.QueryHit("doc híbrido", {"source": "x.pdf", "page": 1, "tenant": "default"}, 0.1)]

    monkeypatch.setattr(retrieval, "get_store", lambda: HybridStore())
    monkeypatch.setattr(retrieval, "embed_text", lambda q, prefix="": [0.1])
    monkeypatch.setattr(generation, "generate_answer", lambda q, chunks: "respuesta")
    rag.answer_question("algo", tenant="default")
    assert usado.get("nativo") is True
