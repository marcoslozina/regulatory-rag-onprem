"""Tests de aislamiento multi-tenant (Fase 2.2).

La garantía crítica: un tenant NUNCA recupera documentos de otro — ni por la vía
vectorial ni por la léxica (BM25). Herméticos: VectorStore falso que respeta el
filtro `where={'tenant': X}`, sin Ollama ni Chroma real.
"""
import generation
import rag
import retrieval
import vectorstore


class TenantStore:
    """VectorStore falso con chunks de varios tenants que respeta el filtro."""

    def __init__(self, records):  # records: [(id, text, meta), ...]
        self.records = records

    def count(self):
        return len(self.records)

    def ids(self):
        return [r[0] for r in self.records]

    def query(self, embedding, top_k, where=None):
        # Respeta el contrato real: where['tenant'] puede ser str o LISTA (scope
        # base + privado del organismo). Filtra por membresía.
        allowed = (where or {}).get("tenant")
        if isinstance(allowed, str):
            allowed = [allowed]
        out = []
        for _id, text, meta in self.records:
            if allowed is not None and meta.get("tenant") not in allowed:
                continue
            out.append(vectorstore.QueryHit(document=text, metadata=meta, distance=0.1))
        return out[:top_k]

    def all_records(self):
        return (
            [r[0] for r in self.records],
            [r[1] for r in self.records],
            [r[2] for r in self.records],
        )


def _two_tenants():
    return [
        ("a1", "el congreso se compone de dos camaras", {"source": "a.pdf", "page": 1, "tenant": "A"}),
        ("b1", "el congreso de la provincia B", {"source": "b.pdf", "page": 2, "tenant": "B"}),
    ]


def test_retrieve_solo_devuelve_chunks_del_tenant(monkeypatch):
    monkeypatch.setattr(retrieval, "get_store", lambda: TenantStore(_two_tenants()))
    monkeypatch.setattr(retrieval, "embed_text", lambda q, prefix="": [0.1])
    assert [c.source for c in rag.retrieve("algo", top_k=8, tenant="A")] == ["a.pdf"]
    assert [c.source for c in rag.retrieve("algo", top_k=8, tenant="B")] == ["b.pdf"]


def test_hybrid_rerank_no_filtra_lexico_de_otro_tenant(monkeypatch):
    monkeypatch.setattr(retrieval, "get_store", lambda: TenantStore(_two_tenants()))
    rag._BM25_CACHE.clear()
    # Contexto vectorial sólo de A; "congreso" matchea léxicamente en B también.
    vc = [rag.RetrievedChunk(text="el congreso se compone de dos camaras",
                             source="a.pdf", page=1, distance=0.1)]
    out = rag.hybrid_rerank("congreso", vc, top_k=4, tenant="A")
    assert out and all(c.source != "b.pdf" for c in out)  # nada del tenant B


def test_answer_question_aisla_el_tenant(monkeypatch):
    monkeypatch.setattr(retrieval, "get_store", lambda: TenantStore(_two_tenants()))
    monkeypatch.setattr(retrieval, "embed_text", lambda q, prefix="": [0.1])
    monkeypatch.setattr(generation, "generate_answer", lambda q, chunks: "respuesta")
    rag._BM25_CACHE.clear()
    ans = rag.answer_question("congreso", tenant="A")
    assert ans.sources and all(c.source == "a.pdf" for c in ans.sources)


# --- Modelo "base general + privados por organismo" (tenant_scope) ------------


def _base_plus_orgs():
    return [
        ("base1", "ley nacional de procedimiento", {"source": "base.pdf", "page": 1, "tenant": "default"}),
        ("a1", "ordenanza privada de A", {"source": "a.pdf", "page": 1, "tenant": "orgA"}),
        ("b1", "ordenanza privada de B", {"source": "b.pdf", "page": 1, "tenant": "orgB"}),
    ]


def test_tenant_scope_arma_base_mas_privado():
    import ragconfig
    assert ragconfig.tenant_scope("default") == ["default"]          # base sola
    assert set(ragconfig.tenant_scope("orgA")) == {"default", "orgA"}  # privado + base
    assert "orgB" not in ragconfig.tenant_scope("orgA")               # nunca otro organismo


def test_list_detailed_marca_base_y_propio(monkeypatch):
    import corpus
    chunks = [
        corpus.make_chunk("1", "base.pdf", 1, "t", tenant="default"),
        corpus.make_chunk("2", "priv.pdf", 1, "t", tenant="orgA"),
        corpus.make_chunk("3", "otro.pdf", 1, "t", tenant="orgB"),
    ]
    monkeypatch.setattr(corpus, "load", lambda *a, **k: chunks)
    out = {d["documento"]: d for d in rag.list_documents_detailed(tenant="orgA")}
    # orgA ve su privado + la base, NUNCA el privado de orgB.
    assert set(out) == {"base.pdf", "priv.pdf"}
    assert out["base.pdf"]["visibilidad"] == "base" and out["base.pdf"]["propio"] is False
    assert out["priv.pdf"]["visibilidad"] == "privado" and out["priv.pdf"]["propio"] is True


def test_organismo_ve_base_mas_su_privado_y_no_el_de_otro(monkeypatch):
    monkeypatch.setattr(retrieval, "get_store", lambda: TenantStore(_base_plus_orgs()))
    monkeypatch.setattr(retrieval, "embed_text", lambda q, prefix="": [0.1])
    # orgA: ve la base + su privado, NUNCA el privado de orgB.
    srcs_a = {c.source for c in rag.retrieve("algo", top_k=8, tenant="orgA")}
    assert srcs_a == {"base.pdf", "a.pdf"}
    # orgB: base + su privado, nada de A.
    srcs_b = {c.source for c in rag.retrieve("algo", top_k=8, tenant="orgB")}
    assert srcs_b == {"base.pdf", "b.pdf"}
    # un usuario de la base sola: solo la base.
    srcs_base = {c.source for c in rag.retrieve("algo", top_k=8, tenant="default")}
    assert srcs_base == {"base.pdf"}
