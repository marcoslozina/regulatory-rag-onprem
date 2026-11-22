"""Tests de la abstracción VectorStore (Fase 2.1).

Herméticos: el ChromaVectorStore se prueba contra una colección falsa, verificando
el mapeo a QueryHit / all_records / count / ids / upsert. El factory get_store se
prueba con monkeypatch (sin conectar a un Chroma real).
"""
import pytest

import generation
import rag
import retrieval
import vectorstore


class FakeCollection:
    def __init__(self):
        self.upserted = None

    def count(self):
        return 2

    def get(self, include=None):
        if include == []:
            return {"ids": ["a", "b"]}
        return {
            "ids": ["a", "b"],
            "documents": ["doc a", "doc b"],
            "metadatas": [{"source": "x.pdf", "page": 1}, {"source": "y.pdf", "page": 2}],
        }

    def query(self, query_embeddings, n_results, where, include):
        assert query_embeddings == [[0.1]]
        return {
            "documents": [["doc a"]],
            "metadatas": [[{"source": "x.pdf", "page": 1}]],
            "distances": [[0.2]],
        }

    def upsert(self, ids, documents, embeddings, metadatas):
        self.upserted = (ids, documents, embeddings, metadatas)


def test_chroma_where_traduce_lista_a_in():
    # Un tenant str → igualdad; una lista (base + privado) → $in.
    assert vectorstore._chroma_where({"tenant": "default"}) == {"tenant": "default"}
    assert vectorstore._chroma_where({"tenant": ["default", "orgA"]}) == {
        "tenant": {"$in": ["default", "orgA"]}
    }
    # Con 2+ claves usa $and y cada valor-lista se envuelve en $in.
    w = vectorstore._chroma_where({"tenant": ["default", "orgA"], "source": "x.pdf"})
    assert {"tenant": {"$in": ["default", "orgA"]}} in w["$and"]
    assert {"source": "x.pdf"} in w["$and"]


def test_pgvector_tenant_list_normaliza_str_y_lista():
    import pgvector_store
    assert pgvector_store._tenant_list({"tenant": "default"}) == ["default"]
    assert pgvector_store._tenant_list({"tenant": ["default", "orgA"]}) == ["default", "orgA"]
    assert pgvector_store._tenant_list({}) == ["default"]  # default defensivo


def test_query_mapea_a_queryhit():
    store = vectorstore.ChromaVectorStore(FakeCollection())
    hits = store.query([0.1], top_k=1)
    assert len(hits) == 1
    assert hits[0].document == "doc a"
    assert hits[0].metadata["source"] == "x.pdf"
    assert hits[0].distance == 0.2


def test_all_records_e_ids_y_count():
    store = vectorstore.ChromaVectorStore(FakeCollection())
    ids, docs, metas = store.all_records()
    assert ids == ["a", "b"]
    assert docs[0] == "doc a" and metas[1]["page"] == 2
    assert store.count() == 2
    assert store.ids() == ["a", "b"]


def test_upsert_pasa_through():
    fc = FakeCollection()
    store = vectorstore.ChromaVectorStore(fc)
    store.upsert(["a"], ["d"], [[0.1]], [{"source": "z"}])
    assert fc.upserted[0] == ["a"] and fc.upserted[1] == ["d"]


def test_get_store_default_es_chroma(monkeypatch):
    monkeypatch.delenv("RAG_VECTOR_STORE", raising=False)
    monkeypatch.delenv("RAG_PG_DSN", raising=False)
    monkeypatch.setattr(retrieval, "get_collection", lambda: FakeCollection())
    assert isinstance(rag.get_store(), vectorstore.ChromaVectorStore)


def test_default_inteligente_pgvector_si_hay_postgres(monkeypatch):
    monkeypatch.delenv("RAG_VECTOR_STORE", raising=False)
    monkeypatch.delenv("RAG_PG_DSN", raising=False)
    assert rag.active_vector_store() == "chroma"  # sin Postgres → demo
    monkeypatch.setenv("RAG_PG_DSN", "postgresql://x@h/db")
    assert rag.active_vector_store() == "pgvector"  # con Postgres → producción
    monkeypatch.setenv("RAG_VECTOR_STORE", "chroma")
    assert rag.active_vector_store() == "chroma"  # explícito siempre manda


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
