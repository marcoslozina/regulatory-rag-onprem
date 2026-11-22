"""Tests de contrato HTTP de los add-ons: /search, /summarize, /compare,
/documents, /stats y el modo conversacional de /query. Herméticos: mockean la capa
rag/audit, no dependen de Ollama ni de un índice real. Verifican shape JSON, mapeo
y RBAC.
"""
import importlib

import jwt
import pytest
from fastapi.testclient import TestClient

import audit
import ratelimit
import rag

api = importlib.import_module("api")
client = TestClient(api.app)

JWT_SECRET = "test-secret-fase-1.2-rag-onpremise-32b+"


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AUDIT_LOG", str(tmp_path / "audit.log"))
    monkeypatch.setenv("RAG_AUTH_MODE", "disabled")
    monkeypatch.setenv("RAG_RATELIMIT_PER_MIN", "1000")
    ratelimit.reset_limiter()
    yield
    ratelimit.reset_limiter()


def _token(rol, usuario="jperez", secret=JWT_SECRET):
    return jwt.encode(
        {"preferred_username": usuario, "realm_access": {"roles": [rol]}},
        secret,
        algorithm="HS256",
    )


def _chunk(source="c.pdf", page=1, text="texto", distance=0.2):
    return rag.RetrievedChunk(text=text, source=source, page=page, distance=distance)


# --- /search -----------------------------------------------------------------


def test_search_devuelve_total_y_agregaciones(monkeypatch):
    hits = [
        _chunk("a.pdf", 1, "Artículo 7.- menciona X"),
        _chunk("a.pdf", 2, "Artículo 7.- otra mención de X"),
        _chunk("b.pdf", 3, "texto general con X"),
    ]
    monkeypatch.setattr(rag, "search_documents", lambda q, **k: hits)
    r = client.post("/search", json={"consulta": "X", "limite": 50})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 3
    assert body["por_documento"] == {"a.pdf": 2, "b.pdf": 1}
    assert body["por_articulo"]["a.pdf · art 7"] == 2  # agregación por artículo
    assert body["por_articulo"]["b.pdf · (general)"] == 1
    assert body["resultados"][0]["documento"] == "a.pdf"


def test_search_consulta_vacia_es_422():
    assert client.post("/search", json={"consulta": ""}).status_code == 422


def test_search_fallback_semantico_cuando_lexico_vacio(monkeypatch):
    # Léxico no encuentra "privacidad" (no figura textual) → fallback a retrieve()
    monkeypatch.setattr(rag, "search_documents", lambda q, **k: [])
    monkeypatch.setattr(rag, "retrieve", lambda q, **k: [_chunk("ley.pdf", 5, "datos sensibles")])
    r = client.post("/search", json={"consulta": "privacidad"})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 1
    assert "concepto" in body["nota"].lower()


def test_search_sin_coincidencias_nota(monkeypatch):
    monkeypatch.setattr(rag, "search_documents", lambda q, **k: [])
    monkeypatch.setattr(rag, "retrieve", lambda q, **k: [])
    r = client.post("/search", json={"consulta": "xyzinexistente"})
    assert r.json()["total"] == 0 and "Sin coincidencias" in r.json()["nota"]


# --- /summarize --------------------------------------------------------------


def test_summarize_mapea_respuesta_y_fuentes(monkeypatch):
    fake = rag.Answer(text="Resumen citado (Fuente: a.pdf, pág. 1).", sources=[_chunk("a.pdf", 1)])
    monkeypatch.setattr(rag, "summarize", lambda t, **k: fake)
    r = client.post("/summarize", json={"pregunta": "régimen de licencias"})
    assert r.status_code == 200
    body = r.json()
    assert body["abstuvo"] is False
    assert body["fuentes"][0]["documento"] == "a.pdf"


def test_summarize_abstencion(monkeypatch):
    monkeypatch.setattr(rag, "summarize", lambda t, **k: rag.Answer(text=rag.REFUSAL_PHRASE, sources=[]))
    r = client.post("/summarize", json={"pregunta": "algo inexistente"})
    assert r.json()["abstuvo"] is True


# --- /compare + /documents ---------------------------------------------------


def test_compare_passthrough(monkeypatch):
    fake = {"documento_a": "v1.pdf", "documento_b": "v2.pdf",
            "agregados": ["art 4"], "eliminados": ["art 3"],
            "modificados": [{"articulo": "art 2", "antes": "viejo", "despues": "nuevo"}],
            "sin_cambios": 1}
    monkeypatch.setattr(rag, "compare_documents", lambda a, b, **k: fake)
    r = client.post("/compare", json={"documento_a": "v1.pdf", "documento_b": "v2.pdf"})
    assert r.status_code == 200
    assert r.json()["agregados"] == ["art 4"]
    assert r.json()["modificados"][0]["articulo"] == "art 2"


def test_documents_lista(monkeypatch):
    monkeypatch.setattr(rag, "list_documents", lambda **k: ["a.pdf", "b.pdf"])
    r = client.get("/documents")
    assert r.status_code == 200
    assert r.json()["documentos"] == ["a.pdf", "b.pdf"]


# --- /query conversacional ---------------------------------------------------


def test_query_pasa_historial(monkeypatch):
    captured = {}

    def fake(q, **k):
        captured["history"] = k.get("history")
        return rag.Answer(text="ok", sources=[_chunk()])

    monkeypatch.setattr(rag, "answer_question", fake)
    r = client.post("/query", json={"pregunta": "¿y en ese caso?", "historial": ["tema previo"]})
    assert r.status_code == 200
    assert captured["history"] == ["tema previo"]


# --- /stats (RBAC: solo admin) -----------------------------------------------


def test_stats_consultor_es_403(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    r = client.get("/stats", headers={"Authorization": f"Bearer {_token('consultor')}"})
    assert r.status_code == 403


def test_stats_admin_ok(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    monkeypatch.setattr(audit, "stats", lambda *a, **k: {"total": 5, "tasa_abstencion": 20.0})
    r = client.get("/stats", headers={"Authorization": f"Bearer {_token('admin')}"})
    assert r.status_code == 200
    assert r.json()["total"] == 5


def test_summarize_cachea_no_regenera(monkeypatch):
    """El 2do resumen del MISMO tema se sirve del cache (no vuelve a llamar al LLM).
    Es la clave del prewarm de los showcases de 'Resumir'."""
    import cache
    import generation
    import retrieval
    monkeypatch.setenv("RAG_CACHE", "1")
    cache.clear()
    monkeypatch.setattr(retrieval, "retrieve", lambda t, **k: [_chunk("ley.pdf", 1, "x", 0.1)])
    monkeypatch.setattr(retrieval, "get_store", lambda: object())          # sin hybrid_query
    monkeypatch.setattr(retrieval, "hybrid_rerank",
                        lambda t, vc, **k: [_chunk("ley.pdf", 1, "x", 0.1)])
    n = {"gen": 0}

    def _gen(topic, chunks, **kw):
        n["gen"] += 1
        return "Resumen citado del tema."

    monkeypatch.setattr(generation, "generate_answer", _gen)
    a1 = rag.summarize("tema de prueba unico xyz", tenant="default")
    a2 = rag.summarize("tema de prueba unico xyz", tenant="default")
    assert a1.text == a2.text == "Resumen citado del tema."
    assert n["gen"] == 1                                                    # 2do vino del cache


# --- /documents/download (descargar la ley) ----------------------------------


def test_download_documento_txt(monkeypatch):
    monkeypatch.setattr("corpus.reconstruct_document", lambda src, **k: "TEXTO COMPLETO DE LA LEY")
    r = client.get("/documents/download?source=ley_x.htm&fmt=txt")
    assert r.status_code == 200
    assert r.content.decode() == "TEXTO COMPLETO DE LA LEY"
    assert 'filename="ley_x.txt"' in r.headers.get("content-disposition", "")


def test_download_documento_pdf_por_defecto(monkeypatch):
    monkeypatch.setattr("corpus.reconstruct_document", lambda src, **k: "ARTICULO 1.- texto de la norma")
    r = client.get("/documents/download?source=ley_x.htm")
    assert r.status_code == 200
    assert r.headers.get("content-type", "").startswith("application/pdf")
    assert r.content[:4] == b"%PDF"                       # es un PDF real
    assert 'filename="ley_x.pdf"' in r.headers.get("content-disposition", "")


def test_download_documento_inexistente_404(monkeypatch):
    monkeypatch.setattr("corpus.reconstruct_document", lambda src, **k: "")
    r = client.get("/documents/download?source=no-existe.pdf")
    assert r.status_code == 404


# --- /feedback (👍/👎) -------------------------------------------------------


def test_feedback_registra_voto(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_FEEDBACK_STORE", str(tmp_path / "fb.jsonl"))
    r = client.post("/feedback", json={"voto": "up", "pregunta": "¿que es X?",
                                       "respuesta": "X es...", "fuentes": ["a.pdf"]})
    assert r.status_code == 200 and r.json()["ok"] is True
    import feedback
    assert feedback.resumen(path=str(tmp_path / "fb.jsonl"))["up"] == 1


def test_feedback_voto_invalido_422():
    r = client.post("/feedback", json={"voto": "maybe", "pregunta": "q"})
    assert r.status_code == 422


# --- /novedades/feed ---------------------------------------------------------


def test_novedades_feed_solo_no_vigentes_y_confirmadas(monkeypatch):
    monkeypatch.setattr("relaciones.load", lambda *a, **k: [])
    monkeypatch.setattr(rag, "list_documents_detailed", lambda **k: [
        {"documento": "vieja.pdf", "vigencia": "derogada", "materia": "x"},
        {"documento": "actual.pdf", "vigencia": "vigente", "materia": "y"},
    ])
    r = client.get("/novedades/feed")
    assert r.status_code == 200
    body = r.json()
    assert body["total_cambios"] == 0
    assert [d["documento"] for d in body["no_vigentes"]] == ["vieja.pdf"]
