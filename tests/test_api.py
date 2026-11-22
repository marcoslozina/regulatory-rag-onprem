"""Tests de contrato de la API (Fase 1.1).

Herméticos: mockean `rag.answer_question` / `rag.get_collection`, así NO dependen
de Ollama ni de un índice real. Verifican el CONTRATO HTTP (códigos, shape JSON,
mapeo de abstención y fuentes), no el motor RAG (eso lo cubre eval.py).
"""
import importlib

import jwt
import pytest
from fastapi.testclient import TestClient

import audit
import auth
import cache
import ingest
import ratelimit
import rag

api = importlib.import_module("api")
client = TestClient(api.app)

JWT_SECRET = "test-secret-fase-1.2-rag-onpremise-32b+"


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Aísla cada test: audit a archivo temporal, auth off por defecto, limiter
    reseteado y alto. Los tests que necesitan auth/limit lo sobreescriben."""
    monkeypatch.setenv("RAG_AUDIT_LOG", str(tmp_path / "audit.log"))
    monkeypatch.setenv("RAG_AUTH_MODE", "disabled")
    monkeypatch.setenv("RAG_RATELIMIT_PER_MIN", "1000")
    ratelimit.reset_limiter()
    yield
    ratelimit.reset_limiter()


def _token(rol, usuario="jperez", secret=JWT_SECRET):
    """Emite un JWT HS256 de prueba (sin Keycloak), formato Keycloak."""
    return jwt.encode(
        {"preferred_username": usuario, "realm_access": {"roles": [rol]}},
        secret,
        algorithm="HS256",
    )


def _answer(text, sources):
    return rag.Answer(text=text, sources=sources)


def _chunk(source="c.pdf", page=1, text="texto del chunk", distance=0.2, vigencia="vigente"):
    return rag.RetrievedChunk(text=text, source=source, page=page, distance=distance, vigencia=vigencia)


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_version_expone_el_sha(monkeypatch):
    """`/version` devuelve el SHA inyectado en build-time (auditar el deploy sin
    token ni entrar al contenedor). Abierto como /health: no exige auth."""
    monkeypatch.setattr(api, "GIT_SHA", "abc1234")
    r = client.get("/version")
    assert r.status_code == 200
    assert r.json() == {"service": "rag-api", "git_sha": "abc1234"}


# --- Fail-closed de auth -----------------------------------------------------


def test_auth_fail_closed_sin_opt_in_aborta(monkeypatch):
    """Sin auth y sin opt-in explícito → la API se niega a arrancar."""
    monkeypatch.setenv("RAG_AUTH_MODE", "disabled")
    monkeypatch.delenv("RAG_ALLOW_INSECURE", raising=False)
    with pytest.raises(RuntimeError):
        auth.assert_secure_startup()


def test_auth_disabled_con_opt_in_explicito_ok(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "disabled")
    monkeypatch.setenv("RAG_ALLOW_INSECURE", "1")
    auth.assert_secure_startup()  # no levanta


def test_auth_jwt_siempre_arranca(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.delenv("RAG_ALLOW_INSECURE", raising=False)
    auth.assert_secure_startup()  # no levanta


# --- Rate-limit de /login (anti fuerza bruta) --------------------------------


def test_login_rate_limit_por_ip(monkeypatch):
    monkeypatch.setenv("RAG_LOGIN_RATELIMIT_PER_MIN", "2")
    ratelimit.reset_limiter()
    # Sin IdP en tests, cada intento da 503; tras 2, el limiter corta con 429.
    r1 = client.post("/login", json={"usuario": "a", "password": "b"})
    client.post("/login", json={"usuario": "a", "password": "b"})
    r3 = client.post("/login", json={"usuario": "a", "password": "b"})
    assert r1.status_code in (401, 503)  # pasó el rate-limit, falló por IdP ausente
    assert r3.status_code == 429         # el 3º intento se frena


def test_query_respuesta_con_fuentes(monkeypatch):
    fake = _answer(
        "La capital es Posadas (Fuente: c.pdf, pág. 1).",
        [_chunk(source="constitucion.pdf", page=50)],
    )
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: fake)
    r = client.post("/query", json={"pregunta": "¿Cuál es la capital?"})
    assert r.status_code == 200
    body = r.json()
    assert body["respuesta"].startswith("La capital")
    assert body["abstuvo"] is False
    assert body["fuentes"][0]["documento"] == "constitucion.pdf"
    assert body["fuentes"][0]["pagina"] == 50


def test_query_incluye_razon_por_fuente(monkeypatch):
    """P1 explicabilidad (feedback ago-2026): cada fuente trae una `razon` legible,
    calculada aparte (rag.explain_sources) sin tocar el pipeline de retrieval/gate."""
    fake = _answer("ok (Fuente: c.pdf, pág. 1).", [_chunk(source="c.pdf", page=1)])
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: fake)
    monkeypatch.setattr(rag, "explain_sources", lambda chunks, q, t: ["porque sí" for _ in chunks])
    r = client.post("/query", json={"pregunta": "¿algo?"})
    assert r.json()["fuentes"][0]["razon"] == "porque sí"


def test_query_razon_best_effort_no_rompe_la_respuesta_si_falla(monkeypatch):
    """Si explain_sources explota, /query sigue respondiendo 200 con razon=None
    (best-effort: la explicación nunca debe tumbar la respuesta principal)."""
    fake = _answer("ok (Fuente: c.pdf, pág. 1).", [_chunk(source="c.pdf", page=1)])
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: fake)

    def _boom(chunks, q, t):
        raise RuntimeError("boom")

    monkeypatch.setattr(rag, "explain_sources", _boom)
    r = client.post("/query", json={"pregunta": "¿algo?"})
    assert r.status_code == 200
    assert r.json()["fuentes"][0]["razon"] is None


def test_query_abstencion_marca_abstuvo_y_sin_fuentes(monkeypatch):
    fake = _answer(rag.REFUSAL_PHRASE, [])
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: fake)
    r = client.post("/query", json={"pregunta": "¿receta de pizza?"})
    assert r.status_code == 200
    body = r.json()
    assert body["abstuvo"] is True
    assert body["fuentes"] == []


def test_query_respuesta_que_menciona_la_frase_no_es_abstencion(monkeypatch):
    """Regresión 'Capital de Misiones': responde con fuentes Y menciona la frase
    → es RESPUESTA, no abstención (la API usa rag.is_refusal, no substring)."""
    fake = _answer(
        "La capital es Posadas (Fuente: c.pdf, pág. 1). " + rag.REFUSAL_PHRASE,
        [_chunk()],
    )
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: fake)
    r = client.post("/query", json={"pregunta": "¿capital?"})
    assert r.json()["abstuvo"] is False


def test_query_stream_emite_deltas_y_done_con_fuentes(monkeypatch):
    def fake_stream(q, out=None, **k):
        out.text = "La capital es Posadas (Fuente: c.pdf, pág. 1)."
        out.sources = [_chunk(source="constitucion.pdf", page=50)]
        yield "La capital "
        yield "es Posadas."

    monkeypatch.setattr(rag, "answer_question_stream", fake_stream)
    r = client.post("/query/stream", json={"pregunta": "¿Cuál es la capital?"})
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    body = r.text
    assert '"delta": "La capital "' in body
    assert '"delta": "es Posadas."' in body
    assert '"done": true' in body
    assert '"abstuvo": false' in body
    assert "constitucion.pdf" in body  # las fuentes viajan en el evento final


def test_query_stream_incluye_razon_por_fuente(monkeypatch):
    def fake_stream(q, out=None, **k):
        out.text = "ok (Fuente: constitucion.pdf, pág. 50)."
        out.sources = [_chunk(source="constitucion.pdf", page=50)]
        yield "ok"

    monkeypatch.setattr(rag, "answer_question_stream", fake_stream)
    monkeypatch.setattr(rag, "explain_sources", lambda chunks, q, t: ["porque sí" for _ in chunks])
    r = client.post("/query/stream", json={"pregunta": "¿algo?"})
    assert '"razon": "porque s\\u00ed"' in r.text or "porque sí" in r.text


def test_query_stream_razon_best_effort_no_rompe_el_stream_si_falla(monkeypatch):
    def fake_stream(q, out=None, **k):
        out.text = "ok (Fuente: c.pdf, pág. 1)."
        out.sources = [_chunk()]
        yield "ok"

    def _boom(chunks, q, t):
        raise RuntimeError("boom")

    monkeypatch.setattr(rag, "answer_question_stream", fake_stream)
    monkeypatch.setattr(rag, "explain_sources", _boom)
    r = client.post("/query/stream", json={"pregunta": "¿algo?"})
    assert r.status_code == 200
    assert '"done": true' in r.text
    assert '"razon": null' in r.text


def test_query_stream_abstencion_sin_fuentes(monkeypatch):
    def fake_stream(q, out=None, **k):
        out.text = rag.REFUSAL_PHRASE
        out.sources = []
        yield rag.REFUSAL_PHRASE

    monkeypatch.setattr(rag, "answer_question_stream", fake_stream)
    r = client.post("/query/stream", json={"pregunta": "¿receta de pizza?"})
    assert r.status_code == 200
    body = r.text
    assert '"abstuvo": true' in body
    assert '"fuentes": []' in body


def test_query_stream_cierra_el_generador_del_core(monkeypatch):
    """El endpoint debe agotar/cerrar el generador del core (corre su finally →
    cierra el stream de Ollama y libera el slot). Regresión del bug de orphans."""
    cerrado = {"v": False}

    def fake_stream(q, out=None, **k):
        out.text = "ok (Fuente: c.pdf, pág. 1)."
        out.sources = [_chunk()]
        try:
            yield "ok "
            yield "(Fuente: c.pdf, pág. 1)."
        finally:
            cerrado["v"] = True

    monkeypatch.setattr(rag, "answer_question_stream", fake_stream)
    r = client.post("/query/stream", json={"pregunta": "¿algo?"})
    assert r.status_code == 200
    assert '"done": true' in r.text
    assert cerrado["v"] is True  # el finally del generador corrió → recursos liberados


def test_query_stream_backend_caido_emite_evento_error(monkeypatch):
    def boom(q, out=None, **k):
        raise rag.OllamaUnavailableError("backend caído")
        yield  # pragma: no cover (lo vuelve generador)

    monkeypatch.setattr(rag, "answer_question_stream", boom)
    r = client.post("/query/stream", json={"pregunta": "¿algo?"})
    assert r.status_code == 200  # el stream ya arrancó: el error va por evento
    assert '"error"' in r.text


def test_query_pregunta_vacia_es_422():
    r = client.post("/query", json={"pregunta": ""})
    assert r.status_code == 422  # viola min_length=1


def test_query_ollama_caido_es_503(monkeypatch):
    def boom(q, **k):
        raise rag.OllamaUnavailableError("ollama down")

    monkeypatch.setattr(rag, "answer_question", boom)
    r = client.post("/query", json={"pregunta": "algo válido"})
    assert r.status_code == 503


def test_ready_indice_vacio_es_503(monkeypatch):
    monkeypatch.setattr(rag, "get_store", lambda: type("S", (), {"count": lambda self: 0})())
    r = client.get("/ready")
    assert r.status_code == 503


def test_ready_con_indice_ok(monkeypatch):
    monkeypatch.setattr(rag, "get_store", lambda: type("S", (), {"count": lambda self: 727})())
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["chunks"] == 727


def test_ready_no_filtra_el_error_crudo_al_cliente(monkeypatch):
    """El detalle interno (host/topología) va al log, no al cliente."""
    def boom():
        raise RuntimeError("connection refused host=postgres port=5432 password=SECRETO")

    monkeypatch.setattr(rag, "get_store", boom)
    r = client.get("/ready")
    assert r.status_code == 503
    assert "SECRETO" not in r.text and "postgres" not in r.text  # no filtra internals
    assert "vector store no disponible" in r.json()["detail"]


# --- Fase 1.2: auth (RBAC), auditoría, rate-limiting -------------------------


def test_auth_jwt_sin_token_es_401(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: _answer("x", []))
    r = client.post("/query", json={"pregunta": "algo"})
    assert r.status_code == 401


def test_auth_token_invalido_es_401(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: _answer("x", []))
    r = client.post(
        "/query",
        json={"pregunta": "algo"},
        headers={"Authorization": "Bearer no-es-un-jwt"},
    )
    assert r.status_code == 401


def test_auth_rol_insuficiente_es_403(monkeypatch):
    """consultor NO puede ver el audit log (solo admin)."""
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    r = client.get(
        "/audit/tail", headers={"Authorization": f"Bearer {_token('consultor')}"}
    )
    assert r.status_code == 403


def test_auth_rol_correcto_es_200(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    r = client.get(
        "/audit/tail", headers={"Authorization": f"Bearer {_token('admin')}"}
    )
    assert r.status_code == 200
    assert "entries" in r.json()


def test_query_con_token_consultor_ok_y_audita(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: _answer("ok (Fuente: c.pdf, pág. 1).", [_chunk()]))
    r = client.post(
        "/query",
        json={"pregunta": "¿algo?"},
        headers={"Authorization": f"Bearer {_token('consultor', usuario='jperez')}"},
    )
    assert r.status_code == 200
    e = audit.tail_audit()[-1]
    assert e["usuario"] == "jperez" and e["rol"] == "consultor"


def test_query_escribe_fila_de_auditoria(monkeypatch):
    fake = _answer("La capital es Posadas (Fuente: c.pdf, pág. 1).", [_chunk(source="c.pdf", page=1)])
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: fake)
    r = client.post("/query", json={"pregunta": "¿capital?"})
    assert r.status_code == 200
    entries = audit.tail_audit()
    assert len(entries) == 1
    e = entries[0]
    assert e["consulta"] == "¿capital?"
    assert e["abstuvo"] is False
    assert e["fuentes"] == [{"documento": "c.pdf", "pagina": 1}]
    assert e["usuario"] == "anonimo" and e["rol"] == "consultor"  # modo disabled
    assert "ts" in e


def test_auditoria_registra_abstencion(monkeypatch):
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: _answer(rag.REFUSAL_PHRASE, []))
    client.post("/query", json={"pregunta": "¿pizza?"})
    e = audit.tail_audit()[-1]
    assert e["abstuvo"] is True
    assert e["fuentes"] == []


def test_rate_limit_excedido_es_429(monkeypatch):
    monkeypatch.setenv("RAG_RATELIMIT_PER_MIN", "2")
    ratelimit.reset_limiter()
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: _answer("ok", []))
    codes = [client.post("/query", json={"pregunta": "q"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_metrics_expone_prometheus(monkeypatch):
    monkeypatch.delenv("RAG_METRICS_TOKEN", raising=False)
    monkeypatch.setenv("RAG_METRICS_PUBLIC", "1")  # opt-in explícito (dev/firewall)
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: _answer("ok (Fuente: c.pdf, pág. 1).", [_chunk()]))
    client.post("/query", json={"pregunta": "¿algo?"})  # genera una métrica
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "rag_queries_total" in r.text and "rag_query_seconds" in r.text


def test_metrics_fail_closed_sin_token_ni_optin(monkeypatch):
    """Sin RAG_METRICS_TOKEN y sin RAG_METRICS_PUBLIC → cerrado (403)."""
    monkeypatch.delenv("RAG_METRICS_TOKEN", raising=False)
    monkeypatch.delenv("RAG_METRICS_PUBLIC", raising=False)
    assert client.get("/metrics").status_code == 403


def test_cache_endpoints_admin(monkeypatch):
    """/cache (stats) y /cache/clear responden (admin; auth disabled en tests)."""
    monkeypatch.setenv("RAG_CACHE", "1")
    cache.reset_stats()
    r = client.get("/cache")
    assert r.status_code == 200 and "entries" in r.json()
    rc = client.post("/cache/clear")
    assert rc.status_code == 200 and "borradas" in rc.json()


def test_documents_upload_indexa(monkeypatch):
    monkeypatch.setattr(rag, "get_store", lambda: object())
    monkeypatch.setattr(ingest, "ingest_file", lambda store, path, force=False, nivel="otro", vigencia="vigente", materia="general", provincia="", municipio="", tenant=None, fuente="", fuente_url="", anio="", tipo_norma="", numero="": 5)
    r = client.post("/documents/upload", files={"file": ("reglamento.txt", b"Articulo 1. Texto.", "text/plain")})
    assert r.status_code == 200
    body = r.json()
    assert body["documento"] == "reglamento.txt" and body["chunks"] == 5


def test_documents_upload_con_nivel(monkeypatch):
    captured = {}
    monkeypatch.setattr(rag, "get_store", lambda: object())
    monkeypatch.setattr(ingest, "ingest_file",
                        lambda store, path, force=False, nivel="otro", vigencia="vigente", materia="general", provincia="", municipio="", tenant=None, fuente="", fuente_url="", anio="", tipo_norma="", numero="": (captured.update(nivel=nivel, materia=materia, provincia=provincia, municipio=municipio, tenant=tenant) or 4))
    r = client.post("/documents/upload",
                    data={"nivel": "municipal", "materia": "Laboral", "provincia": "Misiones", "municipio": "Posadas"},
                    files={"file": ("ordenanza.txt", b"x", "text/plain")})
    assert r.status_code == 200 and r.json()["nivel"] == "municipal" and r.json()["materia"] == "laboral"
    assert r.json()["provincia"] == "misiones" and r.json()["municipio"] == "posadas"
    # los geográficos se normalizan (minúsculas) y llegan a la ingesta
    assert captured["provincia"] == "misiones" and captured["municipio"] == "posadas"
    # default visibilidad=privado → al tenant del principal (default en tests = base)
    assert captured["tenant"] == "default"


def test_upload_privado_va_al_tenant_del_organismo(monkeypatch):
    # Un admin de organismo (tenant=orgA) que sube privado → el doc va a 'orgA'.
    captured = {}
    monkeypatch.setattr(rag, "get_store", lambda: object())
    monkeypatch.setattr(ingest, "ingest_file",
                        lambda store, path, force=False, nivel="otro", vigencia="vigente", materia="general", provincia="", municipio="", tenant=None, fuente="", fuente_url="", anio="", tipo_norma="", numero="": (captured.update(tenant=tenant) or 3))
    api.app.dependency_overrides[auth.get_principal] = lambda: auth.Principal(usuario="a", rol="admin", tenant="orgA")
    try:
        r = client.post("/documents/upload", data={"visibilidad": "privado"},
                        files={"file": ("ord.txt", b"x", "text/plain")})
        assert r.status_code == 200 and r.json()["visibilidad"] == "privado"
        assert captured["tenant"] == "orgA"
    finally:
        api.app.dependency_overrides.clear()


def test_upload_organismo_no_puede_publicar_a_la_base(monkeypatch):
    # SEGURIDAD: un admin de organismo que intenta publicar a la base → 403.
    monkeypatch.setattr(rag, "get_store", lambda: object())
    monkeypatch.setattr(ingest, "ingest_file", lambda *a, **k: 1)
    api.app.dependency_overrides[auth.get_principal] = lambda: auth.Principal(usuario="a", rol="admin", tenant="orgA")
    try:
        r = client.post("/documents/upload", data={"visibilidad": "base"},
                        files={"file": ("ord.txt", b"x", "text/plain")})
        assert r.status_code == 403 and "base" in r.json()["detail"].lower()
    finally:
        api.app.dependency_overrides.clear()


def test_upload_curador_base_publica_a_la_base(monkeypatch):
    # El curador (tenant = base) SÍ puede publicar a la base compartida.
    captured = {}
    monkeypatch.setattr(rag, "get_store", lambda: object())
    monkeypatch.setattr(ingest, "ingest_file",
                        lambda store, path, force=False, nivel="otro", vigencia="vigente", materia="general", provincia="", municipio="", tenant=None, fuente="", fuente_url="", anio="", tipo_norma="", numero="": (captured.update(tenant=tenant) or 9))
    api.app.dependency_overrides[auth.get_principal] = lambda: auth.Principal(usuario="root", rol="admin", tenant=rag.BASE_TENANT)
    try:
        r = client.post("/documents/upload", data={"visibilidad": "base"},
                        files={"file": ("ley.txt", b"x", "text/plain")})
        assert r.status_code == 200 and r.json()["visibilidad"] == "base"
        assert captured["tenant"] == rag.BASE_TENANT
    finally:
        api.app.dependency_overrides.clear()


def test_export_docx():
    payload = {
        "pregunta": "¿Qué derechos asegura el Artículo 14 bis?",
        "respuesta": "El Artículo 14 bis asegura condiciones dignas de labor.",
        "fuentes": [{"documento": "constitucion.pdf", "pagina": 14, "texto": "trabajo en sus diversas formas"}],
    }
    r = client.post("/export", json=payload)
    assert r.status_code == 200
    assert "wordprocessingml" in r.headers["content-type"]
    assert "attachment" in r.headers.get("content-disposition", "")
    assert r.content[:2] == b"PK" and len(r.content) > 500  # .docx es un zip no vacío


def test_documents_detailed(monkeypatch):
    monkeypatch.setattr(rag, "list_documents_detailed", lambda **k: [{"documento": "a.pdf", "nivel": "nacional"}])
    r = client.get("/documents/detailed")
    assert r.status_code == 200 and r.json()["documentos"][0]["nivel"] == "nacional"


def test_documents_set_nivel(monkeypatch):
    rec = {}
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: "default")
    monkeypatch.setattr(rag, "set_document_nivel", lambda doc, nivel, tenant=None: (rec.update(doc=doc, nivel=nivel) or 3))
    r = client.post("/documents/nivel", json={"documento": "a.pdf", "nivel": "Provincial"})
    assert r.status_code == 200 and r.json()["nivel"] == "provincial"
    assert rec["nivel"] == "provincial"


def test_documents_set_fuente(monkeypatch):
    # El endpoint normaliza al vocabulario controlado y pasa fuente + URL al setter.
    rec = {}
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: "default")
    monkeypatch.setattr(rag, "set_document_fuente",
                        lambda doc, fuente, fuente_url="", tenant=None: (rec.update(doc=doc, fuente=fuente, url=fuente_url) or 7))
    r = client.post("/documents/fuente",
                    json={"documento": "ley.pdf", "fuente": "Boletin Oficial", "fuente_url": "https://boletinoficial.gob.ar/x"})
    assert r.status_code == 200
    assert r.json()["fuente"] == "boletin_oficial" and r.json()["chunks"] == 7
    assert rec["fuente"] == "boletin_oficial" and rec["url"].endswith("/x")
    # un valor fuera del vocabulario controlado se colapsa a "otro" (no se pierde)
    r2 = client.post("/documents/fuente", json={"documento": "ley.pdf", "fuente": "wikipedia"})
    assert r2.status_code == 200 and r2.json()["fuente"] == "otro"


def test_documents_set_anio(monkeypatch):
    # El endpoint normaliza (trim) y pasa el año/versión al setter.
    rec = {}
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: "default")
    monkeypatch.setattr(rag, "set_document_anio",
                        lambda doc, anio, tenant=None: (rec.update(doc=doc, anio=anio) or 5))
    r = client.post("/documents/anio", json={"documento": "ley.pdf", "anio": "  t.o. 1998  "})
    assert r.status_code == 200
    assert r.json()["anio"] == "t.o. 1998" and r.json()["chunks"] == 5
    assert rec["anio"] == "t.o. 1998"


def test_upload_captura_fuente(monkeypatch):
    # El linaje declarado en la subida llega normalizado a la ingesta.
    captured = {}
    monkeypatch.setattr(rag, "get_store", lambda: object())
    monkeypatch.setattr(ingest, "ingest_file",
                        lambda store, path, force=False, nivel="otro", vigencia="vigente", materia="general", provincia="", municipio="", tenant=None, fuente="", fuente_url="", anio="", tipo_norma="", numero="": (captured.update(fuente=fuente, url=fuente_url) or 2))
    r = client.post("/documents/upload",
                    data={"fuente": "InfoLeg", "fuente_url": "https://infoleg.gob.ar/y"},
                    files={"file": ("norma.txt", b"x", "text/plain")})
    assert r.status_code == 200
    assert r.json()["fuente"] == "infoleg" and r.json()["fuente_url"].endswith("/y")
    assert captured["fuente"] == "infoleg" and captured["url"].endswith("/y")


def test_recategorizar_doc_ajeno_es_403(monkeypatch):
    # SEGURIDAD: un organismo NO puede recategorizar un doc de la base (read-only).
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: "default")
    api.app.dependency_overrides[auth.get_principal] = lambda: auth.Principal(usuario="a", rol="admin", tenant="orgA")
    try:
        r = client.post("/documents/nivel", json={"documento": "base.pdf", "nivel": "provincial"})
        assert r.status_code == 403
    finally:
        api.app.dependency_overrides.clear()


def test_recategorizar_doc_propio_ok(monkeypatch):
    rec = {}
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: "orgA")
    monkeypatch.setattr(rag, "set_document_nivel", lambda doc, nivel, tenant=None: (rec.update(t=tenant) or 2))
    api.app.dependency_overrides[auth.get_principal] = lambda: auth.Principal(usuario="a", rol="admin", tenant="orgA")
    try:
        r = client.post("/documents/nivel", json={"documento": "o.pdf", "nivel": "provincial"})
        assert r.status_code == 200 and rec["t"] == "orgA"
    finally:
        api.app.dependency_overrides.clear()


def test_borrar_doc_ajeno_es_403(monkeypatch):
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: "default")
    api.app.dependency_overrides[auth.get_principal] = lambda: auth.Principal(usuario="a", rol="admin", tenant="orgA")
    try:
        r = client.post("/documents/delete", json={"documento": "base.pdf"})
        assert r.status_code == 403
    finally:
        api.app.dependency_overrides.clear()


def test_doc_inexistente_es_404(monkeypatch):
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: None)
    r = client.post("/documents/nivel", json={"documento": "fantasma.pdf", "nivel": "nacional"})
    assert r.status_code == 404


def test_documents_set_provincia(monkeypatch):
    rec = {}
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: "default")
    monkeypatch.setattr(rag, "set_document_provincia", lambda doc, prov, tenant=None: (rec.update(doc=doc, prov=prov) or 7))
    r = client.post("/documents/provincia", json={"documento": "ord.pdf", "valor": " Misiones "})
    assert r.status_code == 200 and r.json()["provincia"] == "misiones" and r.json()["chunks"] == 7
    assert rec["prov"] == "misiones"  # normalizado (trim + minúsculas)


def test_documents_set_municipio_acepta_vacio(monkeypatch):
    # "" es válido: limpia la subcategoría (p. ej. al recategorizar a nacional).
    rec = {}
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: "default")
    monkeypatch.setattr(rag, "set_document_municipio", lambda doc, muni, tenant=None: (rec.update(muni=muni) or 2))
    r = client.post("/documents/municipio", json={"documento": "x.pdf", "valor": ""})
    assert r.status_code == 200 and r.json()["municipio"] == ""
    assert rec["muni"] == ""


def test_documents_set_nivel_invalido():
    r = client.post("/documents/nivel", json={"documento": "a.pdf", "nivel": "galaxia"})
    assert r.status_code == 400


def test_documents_set_vigencia(monkeypatch):
    rec = {}
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: "default")
    monkeypatch.setattr(rag, "set_document_vigencia", lambda doc, vig, tenant=None: (rec.update(v=vig) or 2))
    r = client.post("/documents/vigencia", json={"documento": "a.pdf", "vigencia": "Derogada"})
    assert r.status_code == 200 and r.json()["vigencia"] == "derogada" and rec["v"] == "derogada"


def test_documents_set_vigencia_invalida():
    r = client.post("/documents/vigencia", json={"documento": "a.pdf", "vigencia": "caput"})
    assert r.status_code == 400


def test_set_vigencia_invalida_cache_global_si_base(monkeypatch):
    # Curador (tenant=base, default en tests) cambia un doc base → limpieza GLOBAL.
    cleared = {}
    monkeypatch.setattr(rag, "document_owner", lambda s, tenant=None: "default")
    monkeypatch.setattr(rag, "set_document_vigencia", lambda d, v, tenant=None: 2)
    monkeypatch.setattr(api.cache, "clear", lambda tenant=None: cleared.update(t=tenant) or 0)
    r = client.post("/documents/vigencia", json={"documento": "base.pdf", "vigencia": "derogada"})
    assert r.status_code == 200 and "t" in cleared and cleared["t"] is None  # global


def test_set_materia_invalida_cache_por_tenant_si_privado(monkeypatch):
    # Admin de organismo cambia su doc privado → limpieza SOLO de su tenant.
    cleared = {}
    monkeypatch.setattr(rag, "document_owner", lambda s, tenant=None: "orgA")
    monkeypatch.setattr(rag, "set_document_materia", lambda d, m, tenant=None: 1)
    monkeypatch.setattr(api.cache, "clear", lambda tenant=None: cleared.update(t=tenant) or 0)
    api.app.dependency_overrides[auth.get_principal] = lambda: auth.Principal(usuario="a", rol="admin", tenant="orgA")
    try:
        r = client.post("/documents/materia", json={"documento": "priv.pdf", "materia": "laboral"})
        assert r.status_code == 200 and cleared["t"] == "orgA"  # solo su organismo
    finally:
        api.app.dependency_overrides.clear()


def test_query_anota_vigencia_de_la_fuente(monkeypatch):
    # La vigencia viene anotada en el chunk por el gate; /query la propaga a la fuente.
    fake = _answer("La ley X (Fuente: vieja.pdf, pág. 1).",
                   [_chunk(source="vieja.pdf", page=1, vigencia="derogada")])
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: fake)
    r = client.post("/query", json={"pregunta": "¿algo?"})
    assert r.json()["fuentes"][0]["vigencia"] == "derogada"


def test_documents_set_materia(monkeypatch):
    rec = {}
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: "default")
    monkeypatch.setattr(rag, "set_document_materia", lambda doc, mat, tenant=None: (rec.update(m=mat) or 3))
    r = client.post("/documents/materia", json={"documento": "a.pdf", "materia": "  Derecho Laboral  "})
    assert r.status_code == 200 and r.json()["materia"] == "derecho laboral"  # normaliza
    assert rec["m"] == "derecho laboral"


def test_query_pasa_materia_al_core(monkeypatch):
    captured = {}
    fake = _answer("ok", [])
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: (captured.update(k) or fake))
    r = client.post("/query", json={"pregunta": "¿algo laboral?", "materia": "laboral"})
    assert r.status_code == 200 and captured["materia"] == "laboral"


def test_query_pasa_excluir_derogadas_al_core(monkeypatch):
    captured = {}
    fake = _answer("ok", [])
    monkeypatch.setattr(rag, "answer_question", lambda q, **k: (captured.update(k) or fake))
    r = client.post("/query", json={"pregunta": "¿qué rige hoy?", "excluir_derogadas": True})
    assert r.status_code == 200 and captured["excluir_derogadas"] is True
    # default: false
    captured.clear()
    client.post("/query", json={"pregunta": "x"})
    assert captured["excluir_derogadas"] is False


def test_documents_upload_formato_no_soportado():
    r = client.post("/documents/upload", files={"file": ("malware.exe", b"x", "application/octet-stream")})
    assert r.status_code == 415


def test_documents_delete(monkeypatch):
    called = {}
    monkeypatch.setattr(rag, "document_owner", lambda source, tenant=None: "default")
    monkeypatch.setattr(rag, "delete_document", lambda doc, tenant=None: called.update(doc=doc))
    r = client.post("/documents/delete", json={"documento": "viejo.pdf"})
    assert r.status_code == 200 and r.json()["borrado"] == "viejo.pdf"
    assert called["doc"] == "viejo.pdf"


def test_documentos_page_y_js_servidos():
    assert client.get("/documentos").status_code == 200
    js = client.get("/documentos.js")
    assert js.status_code == 200 and "/documents/upload" in js.text and "/documents/delete" in js.text


def test_webui_app_tiene_markdown_y_accesibilidad():
    """Regresión UX (Fase 2): el render de Markdown y la a11y siguen presentes."""
    js = client.get("/app.js")
    assert js.status_code == 200
    assert "function mdToHtml" in js.text and "function srcCard" in js.text
    assert "AbortController" in js.text  # botón Detener
    assert "function renderExamples" in js.text and "var EXAMPLES" in js.text  # showcases embebidos
    page = client.get("/app")
    assert "aria-live" in page.text and 'id="stop-btn"' in page.text
    # Showcases en 2 paneles (izq/der), cada uno grilla de 2 columnas masonry.
    assert 'id="examples-left"' in page.text and 'id="examples-right"' in page.text


def test_security_headers_presentes():
    """La app emite CSP y headers de seguridad por sí misma (defense-in-depth)."""
    r = client.get("/health")
    assert "Content-Security-Policy" in r.headers
    assert "script-src 'self'" in r.headers["Content-Security-Policy"]
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"


def test_metrics_protegido_con_token(monkeypatch):
    monkeypatch.setenv("RAG_METRICS_TOKEN", "metrics-secreto")
    assert client.get("/metrics").status_code == 401  # sin token
    assert client.get("/metrics", headers={"Authorization": "Bearer mal"}).status_code == 401
    ok = client.get("/metrics", headers={"Authorization": "Bearer metrics-secreto"})
    assert ok.status_code == 200


# --- /confiabilidad: reporte de calidad (admin) -------------------------------
def test_confiabilidad_admin_descarga_reporte(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    r = client.get("/confiabilidad", headers={"Authorization": f"Bearer {_token('admin')}"})
    assert r.status_code == 200
    assert "text/markdown" in r.headers["content-type"]
    assert "attachment" in r.headers.get("content-disposition", "")
    assert "Prueba de Control de Calidad" in r.text


def test_confiabilidad_consultor_tambien_puede(monkeypatch):
    """El consultor también genera el reporte (lo usa en demos ante el organismo)."""
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    r = client.get("/confiabilidad", headers={"Authorization": f"Bearer {_token('consultor')}"})
    assert r.status_code == 200
    assert "Prueba de Control de Calidad" in r.text


def test_confiabilidad_readonly_es_403(monkeypatch):
    """readonly (el rol más bajo) sigue sin acceso: el endpoint no queda abierto."""
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    r = client.get("/confiabilidad", headers={"Authorization": f"Bearer {_token('readonly')}"})
    assert r.status_code == 403


def test_confiabilidad_formato_json(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    r = client.get("/confiabilidad?formato=json",
                   headers={"Authorization": f"Bearer {_token('admin')}"})
    assert r.status_code == 200
    assert "config" in r.json()  # datos crudos, no el markdown


def test_confiabilidad_formato_pdf(monkeypatch):
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    r = client.get("/confiabilidad?formato=pdf",
                   headers={"Authorization": f"Bearer {_token('admin')}"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert ".pdf" in r.headers.get("content-disposition", "")
    assert r.content[:4] == b"%PDF"  # binario PDF válido
