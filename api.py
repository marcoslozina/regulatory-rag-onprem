"""Capa API (FastAPI) sobre el núcleo RAG — Fase 1.1 de la migración.

Envuelve `rag.answer_question` SIN tocar el core: expone el pipeline por HTTP/JSON
para clientes multi-usuario (el paso de "1 proceso Streamlit" a "servicio"). El
comportamiento —gate de abstención, citación con fuente, determinismo— es el del
core; esta capa sólo traduce a HTTP. Por eso el `eval.py` sigue intacto: no
cambiamos el motor, le ponemos una puerta.

Levantar:  .venv/bin/python -m uvicorn api:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import datetime
import json
import os
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from io import BytesIO

import anyio
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

import agents_api
import audit
import auth
import cache
import ingest
import logging_setup
import ratelimit
import rag
import relaciones
import webui

log = logging_setup.get_logger("api")

# SHA del commit desplegado, inyectado en build-time (Dockerfile ARG → ENV). En un
# checkout local sin build cae a "unknown". Sirve para auditar QUÉ código corre en
# prod sin entrar al contenedor: `curl /version`. Se lee una sola vez al importar.
GIT_SHA = os.environ.get("RAG_GIT_SHA", "unknown").strip() or "unknown"

# --- Métricas Prometheus (observabilidad, Fase transversal) ------------------
# Clave en producción: tasa de ABSTENCIÓN real (si sube, algo se rompió en
# retrieval), latencia p95 y errores. Se exponen en GET /metrics.
QUERIES = Counter("rag_queries_total", "Consultas procesadas", ["resultado"])
QUERY_LATENCY = Histogram("rag_query_seconds", "Latencia de /query en segundos")
ERRORS = Counter("rag_errors_total", "Errores por tipo", ["tipo"])


# --- Contratos (Pydantic) ----------------------------------------------------


class QueryRequest(BaseModel):
    pregunta: str = Field(
        ..., min_length=1, max_length=4000, description="Consulta en lenguaje natural."
    )
    historial: list[str] | None = Field(
        None, max_length=20,
        description="Turnos previos (modo conversacional) para resolver repreguntas.",
    )
    fuente: str | None = Field(
        None, max_length=300,
        description="Opcional: acota la consulta a un único documento (su 'source').",
    )
    materia: str | None = Field(
        None, max_length=60,
        description="Opcional: acota la consulta a un área temática (p. ej. 'ambiental').",
    )
    excluir_derogadas: bool = Field(
        False,
        description="Opcional: si es true, excluye del retrieval la normativa DEROGADA "
                    "(solo considera vigente/modificada). Útil para 'qué rige hoy'.",
    )


class Fuente(BaseModel):
    documento: str
    pagina: int
    texto: str
    vigencia: str = "vigente"  # vigente | derogada | modificada
    # Explicación legible de por qué esta fuente entró en la respuesta (P1
    # feedback usuarios ago-2026, "¿por qué esta fuente?"). Opcional/aditivo:
    # None si no se pudo calcular, nunca rompe a un cliente que lo ignora.
    razon: str | None = None


class QueryResponse(BaseModel):
    respuesta: str
    abstuvo: bool
    fuentes: list[Fuente]


# --- App ---------------------------------------------------------------------


@asynccontextmanager
async def _lifespan(_app):
    """Fail-closed: ABORTA el arranque si la API correría sin autenticación sin
    opt-in explícito (RAG_ALLOW_INSECURE=1). Ver auth.assert_secure_startup."""
    auth.assert_secure_startup()
    yield


app = FastAPI(
    title="RAG Normativa — API on-premise",
    description="Consulta de normativa interna 100% on-premise. Envuelve el núcleo RAG.",
    version="1.0.0",
    lifespan=_lifespan,
    # Swagger/ReDoc por defecto cargan JS desde un CDN → rotos bajo CSP/air-gap.
    # Servimos docs propias self-contained en /docs (webui). OpenAPI crudo sigue activo.
    docs_url=None,
    redoc_url=None,
)

# Interfaz web self-contained (landing, /status, /docs, /app + /login). CSP/air-gap safe.
app.include_router(webui.router)
# POST /query/agents: agent run with verifier. Off unless RAG_AGENTS_ENABLED=1 (docs/adr/0006).
app.include_router(agents_api.router)


# Cabeceras de seguridad emitidas por la PROPIA app (defense-in-depth: no dependen
# del proxy). La CSP refleja el diseño del webui: JS propio ('self'), CSS inline
# ('unsafe-inline'), fetch al mismo origen ('self'), sin recursos externos (air-gap).
_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
    "base-uri 'self'; form-action 'self'"
)


@app.middleware("http")
async def _security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("Content-Security-Policy", _CSP)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    return resp


@app.get("/health")
def health() -> dict:
    """Liveness: el proceso responde. No toca dependencias (para el orquestador)."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    """Readiness: hay índice con documentos. 503 si está vacío o no disponible.

    Distinto de /health: un proceso vivo pero con índice vacío NO está listo para
    recibir tráfico (se abstendría de todo). El orquestador no debe rutear acá.
    """
    try:
        count = rag.get_store().count()  # respeta el backend activo (chroma/pgvector)
    except Exception as exc:  # noqa: BLE001 - cualquier fallo del store = no listo
        # Detalle al log (server-side), genérico al cliente (no filtrar topología interna).
        log.error("/ready: vector store no disponible: %s", exc, exc_info=True)
        raise HTTPException(status_code=503, detail="vector store no disponible")
    if count == 0:
        raise HTTPException(
            status_code=503, detail="índice vacío: no hay documentos indexados"
        )
    return {"status": "ready", "chunks": count}


@app.get("/version")
def version() -> dict:
    """Identidad del build desplegado: el SHA del commit que corre AHORA.

    Abierto como /health y /ready (es metadato de ops, no topología sensible): el
    valor es auditar el deploy con un `curl`, sin token ni entrar al contenedor.
    "unknown" si la imagen se buildeó sin inyectar RAG_GIT_SHA (build local).
    """
    return {"service": "rag-api", "git_sha": GIT_SHA}


@app.post("/query", response_model=QueryResponse)
def query(
    req: QueryRequest,
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> QueryResponse:
    """Pregunta → respuesta citada (o abstención). Envuelve rag.answer_question.

    Requiere rol RBAC válido (admin/consultor/readonly), aplica rate-limiting por
    identidad y deja una fila de auditoría append-only por cada consulta.
    """
    # Rate-limiting por identidad (usuario autenticado, o "anonimo" en dev).
    if not ratelimit.get_limiter().allow(principal.usuario):
        ERRORS.labels(tipo="rate_limit").inc()
        raise HTTPException(status_code=429, detail="límite de consultas excedido")

    consulta = req.pregunta.strip()
    t0 = time.perf_counter()
    try:
        # Aislamiento multi-tenant: sólo recupera documentos del organismo del usuario.
        answer = rag.answer_question(
            consulta, tenant=principal.tenant, history=req.historial,
            source=req.fuente, materia=req.materia,
            excluir_derogadas=req.excluir_derogadas,
        )
    except rag.OllamaUnavailableError as exc:
        # Dependencia caída ≠ error del cliente: 503, no 500.
        ERRORS.labels(tipo="backend").inc()
        log.error("503 en /query (backend caído) | usuario=%s: %s", principal.usuario, exc)
        raise HTTPException(status_code=503, detail=str(exc))
    QUERY_LATENCY.observe(time.perf_counter() - t0)

    abstuvo = rag.is_refusal(answer.text)
    QUERIES.labels(resultado="abstencion" if abstuvo else "respuesta").inc()
    # Auditoría (requisito Art. 9 Ley 25.326): quién, qué, cuándo, fuentes, abstuvo.
    audit.write_audit(
        audit.make_entry(
            usuario=principal.usuario,
            rol=principal.rol,
            tenant=principal.tenant,
            consulta=consulta,
            abstuvo=abstuvo,
            sources=answer.sources,
        )
    )

    # La vigencia ya viene anotada en cada chunk por el gate (no re-consultamos).
    # La razón es aproximada/post-hoc (no participa del gate ni del ranking, ver
    # rag.explain_sources) — si falla por lo que sea, no debe tumbar la respuesta.
    try:
        razones = rag.explain_sources(answer.sources, consulta, principal.tenant)
    except Exception:  # noqa: BLE001 - explicación es best-effort, nunca bloqueante
        razones = [None] * len(answer.sources)
    fuentes = [
        Fuente(documento=c.source, pagina=c.page, texto=c.text,
               vigencia=getattr(c, "vigencia", "vigente"), razon=r)
        for c, r in zip(answer.sources, razones)
    ]
    return QueryResponse(respuesta=answer.text, abstuvo=abstuvo, fuentes=fuentes)


_NEXT_DONE = object()  # centinela: el generador sync se agotó (evita cruzar StopIteration)


def _safe_next(sync_gen):
    """next() del generador sync, devolviendo un centinela en vez de StopIteration
    (que no debe cruzar el límite hilo→async; PEP 479)."""
    try:
        return next(sync_gen)
    except StopIteration:
        return _NEXT_DONE


@app.post("/query/stream")
async def query_stream(
    req: QueryRequest,
    request: Request,
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> StreamingResponse:
    """Igual que /query pero PRODUCE la respuesta en streaming (mejora la latencia
    percibida: el texto aparece a medida que se genera).

    Mismo gate, auth (RBAC), rate-limit, aislamiento multi-tenant y auditoría que
    /query. Emite eventos SSE (`text/event-stream`): `{"delta": "..."}` por cada
    fragmento de texto y un `{"done": true, "abstuvo": ..., "fuentes": [...]}`
    final. La AUDITORÍA se escribe al terminar, cuando ya se conocen el texto
    completo y las fuentes (coherencia con la abstención).

    Async a propósito: el generador del core es SÍNCRONO (cliente Ollama sync), así
    que cada fragmento se saca en un hilo (`anyio.to_thread`) y entre fragmentos se
    chequea si el cliente se DESCONECTÓ (cerró la pestaña). Si se fue, se corta y se
    CIERRA el generador (`finally: sync_gen.close()`) → eso cierra el stream de
    Ollama y libera el slot de generación al instante. Sin esto, un stream abandonado
    seguía generando al vacío y terminaba colgando al resto (bug de orphans).
    """
    # Rate-limiting por identidad (igual que /query): corre antes de empezar a
    # streamear, así un 429 sale como error normal y no a mitad del stream.
    if not ratelimit.get_limiter().allow(principal.usuario):
        ERRORS.labels(tipo="rate_limit").inc()
        raise HTTPException(status_code=429, detail="límite de consultas excedido")

    consulta = req.pregunta.strip()

    def _event(payload: dict) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    async def agen():
        t0 = time.perf_counter()
        acc = rag.StreamedAnswer()
        sync_gen = rag.answer_question_stream(
            consulta, tenant=principal.tenant, history=req.historial,
            source=req.fuente, materia=req.materia,
            excluir_derogadas=req.excluir_derogadas, out=acc
        )
        completo = False
        try:
            while True:
                if await request.is_disconnected():
                    log.info("/query/stream: cliente desconectado, cancelando | usuario=%s", principal.usuario)
                    break
                piece = await anyio.to_thread.run_sync(_safe_next, sync_gen)
                if piece is _NEXT_DONE:
                    completo = True
                    break
                yield _event({"delta": piece})
        except rag.OllamaUnavailableError as exc:
            # El status ya es 200 (el stream arrancó): avisamos por un evento de
            # error en vez de un código HTTP.
            ERRORS.labels(tipo="backend").inc()
            log.error("error en /query/stream (backend caído) | usuario=%s: %s", principal.usuario, exc)
            yield _event({"error": str(exc)})
            return
        finally:
            # Cierra el generador sync → cierra el stream de Ollama → libera el slot
            # AL INSTANTE, también cuando el cliente abandona a mitad de respuesta.
            sync_gen.close()

        if not completo:
            return  # desconexión: ni evento done ni auditoría (respuesta incompleta)

        QUERY_LATENCY.observe(time.perf_counter() - t0)
        abstuvo = rag.is_refusal(acc.text)
        QUERIES.labels(resultado="abstencion" if abstuvo else "respuesta").inc()
        # Auditoría (Art. 9 Ley 25.326): quién, qué, cuándo, fuentes, abstuvo.
        audit.write_audit(
            audit.make_entry(
                usuario=principal.usuario,
                rol=principal.rol,
                tenant=principal.tenant,
                consulta=consulta,
                abstuvo=abstuvo,
                sources=acc.sources,
            )
        )
        # Razón aproximada/post-hoc (rag.explain_sources) — best-effort, nunca
        # bloquea el final del stream si falla por lo que sea.
        try:
            razones = rag.explain_sources(acc.sources, consulta, principal.tenant)
        except Exception:  # noqa: BLE001
            razones = [None] * len(acc.sources)
        fuentes = [
            {"documento": c.source, "pagina": c.page, "texto": c.text,
             "vigencia": getattr(c, "vigencia", "vigente"),  # ya anotada por el gate
             "razon": r}
            for c, r in zip(acc.sources, razones)
        ]
        yield _event({"done": True, "abstuvo": abstuvo, "fuentes": fuentes})

    # X-Accel-Buffering: no → desactiva el buffering de proxies (nginx) para que
    # los fragmentos lleguen al navegador en el momento, no acumulados.
    return StreamingResponse(
        agen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- Búsqueda exhaustiva (add-on) -------------------------------------------


class SearchRequest(BaseModel):
    consulta: str = Field(..., min_length=1, max_length=4000, description="Término o frase a buscar.")
    limite: int = Field(50, ge=1, le=200, description="Máximo de resultados.")


class SearchHit(BaseModel):
    documento: str
    pagina: int
    texto: str


class SearchResponse(BaseModel):
    total: int
    por_documento: dict[str, int]  # agregación: menciones por documento
    por_articulo: dict[str, int]   # agregación: menciones por artículo ("doc · art N")
    nota: str = ""                 # aviso si se usó fallback semántico
    resultados: list[SearchHit]


@app.post("/search", response_model=SearchResponse)
def search(
    req: SearchRequest,
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> SearchResponse:
    """Búsqueda EXHAUSTIVA: lista TODAS las menciones del término en el corpus —
    sin LLM ni gate (no genera, no inventa: es listado de ocurrencias). Responde
    "todos los artículos que mencionan X". Auditada como acceso a datos (Art. 9).
    """
    if not ratelimit.get_limiter().allow(principal.usuario):
        ERRORS.labels(tipo="rate_limit").inc()
        raise HTTPException(status_code=429, detail="límite de consultas excedido")
    consulta = req.consulta.strip()
    hits = rag.search_documents(consulta, limit=req.limite, tenant=principal.tenant)
    nota = ""
    if not hits:
        # Sin coincidencias léxicas EXACTAS (p.ej. "privacidad" no figura textual en
        # la norma) → fallback a búsqueda SEMÁNTICA por concepto, así no devuelve vacío.
        hits = rag.retrieve(consulta, top_k=min(req.limite, 10), tenant=principal.tenant)
        nota = (
            "Sin coincidencias exactas de las palabras; mostrando coincidencias por "
            "CONCEPTO (búsqueda semántica)."
            if hits
            else "Sin coincidencias en el corpus."
        )
    audit.write_audit(
        audit.make_entry(
            usuario=principal.usuario,
            rol=principal.rol,
            tenant=principal.tenant,
            consulta=f"[búsqueda] {consulta}",
            abstuvo=False,
            sources=hits,
        )
    )
    QUERIES.labels(resultado="busqueda").inc()
    resultados = [
        SearchHit(documento=h.source, pagina=h.page, texto=h.text[:300]) for h in hits
    ]
    por_documento: dict[str, int] = {}
    por_articulo: dict[str, int] = {}
    for h in hits:
        por_documento[h.source] = por_documento.get(h.source, 0) + 1
        art = rag._article_key(h.text)
        clave = f"{h.source} · {art}" if art else f"{h.source} · (general)"
        por_articulo[clave] = por_articulo.get(clave, 0) + 1
    return SearchResponse(
        total=len(resultados), por_documento=por_documento,
        por_articulo=por_articulo, nota=nota, resultados=resultados,
    )


# --- Resumen citado (add-on) -------------------------------------------------


@app.post("/summarize", response_model=QueryResponse)
def summarize(
    req: QueryRequest,
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> QueryResponse:
    """Resumen citado de lo que la normativa dice sobre el tema. Mismo gate
    anti-alucinación que /query (se abstiene si no hay contexto). Auditado."""
    if not ratelimit.get_limiter().allow(principal.usuario):
        ERRORS.labels(tipo="rate_limit").inc()
        raise HTTPException(status_code=429, detail="límite de consultas excedido")
    tema = req.pregunta.strip()
    try:
        answer = rag.summarize(tema, tenant=principal.tenant, source=req.fuente)
    except rag.OllamaUnavailableError as exc:
        ERRORS.labels(tipo="backend").inc()
        raise HTTPException(status_code=503, detail=str(exc))
    abstuvo = rag.is_refusal(answer.text)
    QUERIES.labels(resultado="resumen").inc()
    audit.write_audit(
        audit.make_entry(
            usuario=principal.usuario, rol=principal.rol, tenant=principal.tenant,
            consulta=f"[resumen] {tema}", abstuvo=abstuvo, sources=answer.sources,
        )
    )
    fuentes = [
        Fuente(documento=c.source, pagina=c.page, texto=c.text) for c in answer.sources
    ]
    return QueryResponse(respuesta=answer.text, abstuvo=abstuvo, fuentes=fuentes)


# --- Comparación de versiones (add-on) ---------------------------------------


class CompareRequest(BaseModel):
    documento_a: str = Field(..., min_length=1)
    documento_b: str = Field(..., min_length=1)


@app.get("/documents")
def documents(
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> dict:
    """Documentos disponibles en el corpus del tenant (para elegir qué comparar)."""
    return {"documentos": rag.list_documents(tenant=principal.tenant)}


_NIVELES = {"nacional", "provincial", "municipal", "otro"}


@app.get("/documents/detailed")
def documents_detailed(
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> dict:
    """Documentos con su jurisdicción [{documento, nivel}] para agrupar en la UI."""
    return {"documentos": rag.list_documents_detailed(tenant=principal.tenant)}


@app.get("/documents/download")
def documents_download(
    source: str,
    fmt: str = "pdf",
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> Response:
    """Descarga el TEXTO COMPLETO de una norma para analizarla fuera del sistema.
    Se reconstruye desde los chunks (el corpus guarda texto, no el archivo original),
    quitando el solapamiento. `fmt=pdf` (default) da un PDF con formato tipo documento
    normativo; `fmt=txt`, texto plano. Acotado al scope del tenant. Auditado."""
    import corpus
    from ragconfig import tenant_scope
    texto = corpus.reconstruct_document(
        source, allowed_tenants=set(tenant_scope(principal.tenant)))
    if not texto:
        raise HTTPException(status_code=404, detail="documento no encontrado o fuera de tu alcance")
    audit.write_audit(audit.make_entry(
        usuario=principal.usuario, rol=principal.rol, tenant=principal.tenant,
        consulta=f"[descarga:{fmt}] {source}", abstuvo=False, sources=[],
    ))
    # Nombre de archivo seguro (ASCII): base del source.
    base = source.rsplit(".", 1)[0]
    safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in base) or "documento"
    if fmt == "txt":
        return Response(
            texto,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe}.txt"'},
        )
    # PDF (default): formato legible tipo documento normativo (encabezado + artículos).
    meta = next((d for d in rag.list_documents_detailed(tenant=principal.tenant)
                 if d.get("documento") == source), {})
    pdf = corpus.render_document_pdf(
        source, texto, titulo=base.replace("_", " "),
        fuente=meta.get("fuente", ""), vigencia=meta.get("vigencia", ""))
    return Response(
        pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe}.pdf"'},
    )


def _assert_owns(source: str, principal: auth.Principal) -> None:
    """Permiso de edición/borrado: el documento debe ser del tenant del que pide.
    La base compartida es READ-ONLY para los organismos (solo la cura el curador,
    cuyo tenant ES la base). 404 si el doc no está en su scope; 403 si es ajeno."""
    owner = rag.document_owner(source, tenant=principal.tenant)
    if owner is None:
        raise HTTPException(status_code=404, detail="documento no encontrado")
    if owner != principal.tenant:
        raise HTTPException(
            status_code=403,
            detail="documento de solo lectura (es de la base compartida u otro organismo)",
        )


def _invalidate_cache_for(principal: auth.Principal) -> None:
    """Invalida el cache afectado por un cambio en un doc del principal. Si tocó la
    BASE (curador, tenant=base), la ven TODOS los organismos → limpieza global; si es
    un doc privado, solo el cache de ese organismo. Evita servir respuestas obsoletas
    (p. ej. sin el aviso de vigencia recién marcado)."""
    cache.clear(tenant=None if principal.tenant == rag.BASE_TENANT else principal.tenant)


class NivelRequest(BaseModel):
    documento: str = Field(..., min_length=1, max_length=300)
    nivel: str = Field(..., min_length=1, max_length=20)


@app.post("/documents/nivel")
def documents_set_nivel(
    req: NivelRequest,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Reasigna la jurisdicción (nivel) de un documento. Solo admin."""
    nivel = req.nivel.strip().lower()
    if nivel not in _NIVELES:
        raise HTTPException(status_code=400, detail=f"nivel inválido (usá: {', '.join(sorted(_NIVELES))})")
    _assert_owns(req.documento, principal)
    n = rag.set_document_nivel(req.documento, nivel, tenant=principal.tenant)
    return {"documento": req.documento, "nivel": nivel, "chunks": n}


_VIGENCIAS = {"vigente", "derogada", "modificada"}


class VigenciaRequest(BaseModel):
    documento: str = Field(..., min_length=1, max_length=300)
    vigencia: str = Field(..., min_length=1, max_length=20)


@app.post("/documents/vigencia")
def documents_set_vigencia(
    req: VigenciaRequest,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Reasigna el estado de vigencia (vigente/derogada/modificada) de un documento."""
    vig = req.vigencia.strip().lower()
    if vig not in _VIGENCIAS:
        raise HTTPException(status_code=400, detail=f"vigencia inválida (usá: {', '.join(sorted(_VIGENCIAS))})")
    _assert_owns(req.documento, principal)
    n = rag.set_document_vigencia(req.documento, vig, tenant=principal.tenant)
    _invalidate_cache_for(principal)  # el aviso/filtro de vigencia cambia la respuesta
    return {"documento": req.documento, "vigencia": vig, "chunks": n}


def _norm_materia(s: str) -> str:
    """Normaliza una materia: minúsculas, sin espacios extra, tope de largo.
    Es texto libre (cada organismo usa su taxonomía) → no se valida contra una lista."""
    return " ".join((s or "").strip().lower().split())[:60] or "general"


class MateriaRequest(BaseModel):
    documento: str = Field(..., min_length=1, max_length=300)
    materia: str = Field(..., min_length=1, max_length=60)


@app.post("/documents/materia")
def documents_set_materia(
    req: MateriaRequest,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Reasigna la materia/área temática de un documento. Solo admin. Texto libre."""
    mat = _norm_materia(req.materia)
    _assert_owns(req.documento, principal)
    n = rag.set_document_materia(req.documento, mat, tenant=principal.tenant)
    _invalidate_cache_for(principal)  # cambia el resultado de consultas scopeadas por materia
    return {"documento": req.documento, "materia": mat, "chunks": n}


def _norm_geo(s: str) -> str:
    """Normaliza provincia/municipio: minúsculas, sin espacios extra, tope de largo.
    Texto libre (cada organismo nombra a su modo). "" = no aplica (no fuerza default)."""
    return " ".join((s or "").strip().lower().split())[:60]


class GeoRequest(BaseModel):
    documento: str = Field(..., min_length=1, max_length=300)
    # Permite "" para limpiar la subcategoría (p. ej. recategorizar a nacional).
    valor: str = Field(..., max_length=60)


@app.post("/documents/provincia")
def documents_set_provincia(
    req: GeoRequest,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Reasigna la provincia de un documento (provincial/municipal). Solo admin."""
    prov = _norm_geo(req.valor)
    _assert_owns(req.documento, principal)
    n = rag.set_document_provincia(req.documento, prov, tenant=principal.tenant)
    return {"documento": req.documento, "provincia": prov, "chunks": n}


@app.post("/documents/municipio")
def documents_set_municipio(
    req: GeoRequest,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Reasigna el municipio de un documento (solo municipal). Solo admin."""
    muni = _norm_geo(req.valor)
    _assert_owns(req.documento, principal)
    n = rag.set_document_municipio(req.documento, muni, tenant=principal.tenant)
    return {"documento": req.documento, "municipio": muni, "chunks": n}


# Vocabulario controlado del ORIGEN oficial de un documento (trazabilidad). "" = no
# declarada (docs viejos). Cualquier valor fuera del set se colapsa a "otro" (no se
# pierde el dato, pero la auditoría agrupa por categorías conocidas).
_FUENTES = {"boletin_oficial", "infoleg", "sitio_organismo", "otro"}


def _norm_fuente(s: str) -> str:
    """Normaliza la fuente oficial al vocabulario controlado. "" se preserva."""
    f = " ".join((s or "").strip().lower().split()).replace(" ", "_")
    if not f:
        return ""
    return f if f in _FUENTES else "otro"


class FuenteRequest(BaseModel):
    documento: str = Field(..., min_length=1, max_length=300)
    # "" limpia el linaje (vuelve a "no declarada"); URL es texto libre verificable.
    fuente: str = Field("", max_length=40)
    fuente_url: str = Field("", max_length=500)


@app.post("/documents/fuente")
def documents_set_fuente(
    req: FuenteRequest,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Reasigna el linaje (fuente oficial + URL) de un documento. Solo admin.

    Auditado: cambiar de qué fuente oficial proviene un documento es un acto
    sensible para un organismo (responde "¿de dónde sacaron esta norma?"), así que
    queda registrado en el log append-only (quién, qué documento, qué fuente)."""
    fuente = _norm_fuente(req.fuente)
    url = (req.fuente_url or "").strip()[:500]
    _assert_owns(req.documento, principal)
    n = rag.set_document_fuente(req.documento, fuente, url, tenant=principal.tenant)
    audit.write_audit(audit.make_entry(
        usuario=principal.usuario, rol=principal.rol, tenant=principal.tenant,
        consulta=f"[fuente→{fuente or 'sin declarar'}] {req.documento}",
        abstuvo=False, sources=[],
    ))
    log.info("fuente reasignada | usuario=%s doc=%s fuente=%s url=%s chunks=%d",
             principal.usuario, req.documento, fuente or "(sin declarar)", url, n)
    return {"documento": req.documento, "fuente": fuente, "fuente_url": url, "chunks": n}


class AnioRequest(BaseModel):
    documento: str = Field(..., min_length=1, max_length=300)
    # Texto libre: "2000", "t.o. 1998", "reforma 2006". "" limpia el dato.
    anio: str = Field("", max_length=40)


@app.post("/documents/anio")
def documents_set_anio(
    req: AnioRequest,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Reasigna el año/versión de un documento (texto libre, para identificar la
    versión de la norma de un vistazo). Solo admin y solo si es propio."""
    anio = " ".join((req.anio or "").strip().split())[:40]
    _assert_owns(req.documento, principal)
    n = rag.set_document_anio(req.documento, anio, tenant=principal.tenant)
    return {"documento": req.documento, "anio": anio, "chunks": n}


# --- Relaciones normativas (deroga/modifica) + cascada de vigencia -----------
# Regla de oro: el sistema PROPONE (extract), el humano DISPONE (apply). Extraer y
# aplicar son solo admin y auditados; listar lo ven también consultor/readonly.


def _rel_dict(r: relaciones.Relacion) -> dict:
    """Serializa una Relacion para la API (incluye estado/confianza/fragmento para
    que el curador decida con contexto)."""
    return {
        "id": r.id,
        "origen_source": r.origen_source,
        "accion": r.accion,
        "destino_ref": r.destino_ref,
        "destino_source": r.destino_source,
        "articulos": r.articulos,
        "fragmento": r.fragmento,
        "confianza": r.confianza,
        "metodo": r.metodo,
        "estado": r.estado,
    }


class RelExtractRequest(BaseModel):
    source: str = Field(..., min_length=1, max_length=300)


@app.post("/documents/relations/extract")
def documents_relations_extract(
    req: RelExtractRequest,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Corre el extractor de relaciones sobre un documento PROPIO y persiste las
    propuestas (estado `propuesta` / `pendiente_sin_resolver`). Solo admin, auditado.

    Reconstruye el texto del documento desde el corpus, extrae fórmulas legales
    (deroga/modifica) y resuelve cada referencia contra las identidades del MISMO
    tenant (estricto). Nada se aplica acá: la cascada exige confirmación humana."""
    _assert_owns(req.source, principal)
    texto = rag.document_fulltext(req.source, tenant=principal.tenant)
    identidades = rag.document_identities(principal.tenant)
    origen_meta = identidades.get(req.source, {})
    rels = list(relaciones.extraer(texto, req.source, principal.tenant))
    # Hueco 1 — red de alta-recall: suma sospechas que el extractor preciso no parseó
    # (metodo='sospecha', para revisión humana), sin re-flaggear lo ya cubierto.
    rels += relaciones.detectar_sospechas(texto, req.source, principal.tenant, rels)
    for rel in rels:
        destino, estado = relaciones.resolver(rel.destino_ref, identidades, origen_meta)
        rel.destino_source = destino
        rel.estado = estado  # "propuesta" si resolvió, "pendiente_sin_resolver" si no
        relaciones.upsert(rel)
    audit.write_audit(audit.make_entry(
        usuario=principal.usuario, rol=principal.rol, tenant=principal.tenant,
        consulta=f"[relaciones:extract] {req.source} ({len(rels)} propuesta/s)",
        abstuvo=False, sources=[],
    ))
    log.info("relaciones extraídas | usuario=%s doc=%s n=%d",
             principal.usuario, req.source, len(rels))
    return {"source": req.source, "relaciones": [_rel_dict(r) for r in rels]}


@app.get("/me")
def me(
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> dict:
    """Identidad del principal autenticado. La UI la usa para adaptar lo que muestra
    por rol (p. ej. ocultarle al consultor los botones de curar relaciones — la
    autorización REAL la hace el backend con require_role; esto es solo cosmético)."""
    return {"usuario": principal.usuario, "rol": principal.rol, "tenant": principal.tenant}


class FeedbackRequest(BaseModel):
    voto: str = Field(..., pattern="^(up|down)$", description="👍 up o 👎 down.")
    pregunta: str = Field(..., min_length=1, max_length=4000)
    respuesta: str = Field("", max_length=20000)
    fuentes: list[str] = Field(default_factory=list, max_length=40)
    comentario: str = Field("", max_length=1000)


@app.post("/feedback")
def feedback_endpoint(
    req: FeedbackRequest,
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> dict:
    """Registra el feedback 👍/👎 del usuario sobre una respuesta. Señal de calidad y
    dataset para mejorar. Append-only por tenant, no re-consulta el LLM."""
    import feedback as _fb
    _fb.registrar(_fb.Feedback(
        tenant=principal.tenant, usuario=principal.usuario, voto=req.voto,
        pregunta=req.pregunta, respuesta=req.respuesta[:20000],
        fuentes=list(req.fuentes), comentario=req.comentario,
    ))
    return {"ok": True}


@app.get("/novedades/feed")
def novedades(
    limite: int = 20,
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> dict:
    """Feed de novedades para estar al día: (1) cambios normativos CONFIRMADOS
    (derogaciones/modificaciones) con su fecha, y (2) las normas del corpus que hoy
    están NO vigentes. Todo acotado al scope del tenant."""
    lim = max(1, min(limite, 100))
    rels = [r for r in relaciones.load()
            if r.tenant == principal.tenant and r.estado == "confirmada"]
    rels.sort(key=lambda r: r.fecha or "", reverse=True)
    cambios = [{
        "accion": r.accion, "origen": r.origen_source,
        "destino": r.destino_ref, "destino_source": r.destino_source,
        "fecha": r.fecha, "curador": r.curador,
    } for r in rels[:lim]]
    no_vigentes = [
        {"documento": d["documento"], "vigencia": d.get("vigencia", ""),
         "materia": d.get("materia", "")}
        for d in rag.list_documents_detailed(tenant=principal.tenant)
        if d.get("vigencia") and d["vigencia"] != "vigente"
    ]
    return {"cambios": cambios, "no_vigentes": no_vigentes, "total_cambios": len(rels)}


@app.get("/documents/relations")
def documents_relations(
    estado: str | None = None,
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> dict:
    """Lista las relaciones del tenant del principal (filtrable por `estado`).
    Estricto por tenant: un organismo no ve las relaciones de otro."""
    rels = [r for r in relaciones.load() if r.tenant == principal.tenant]
    if estado:
        rels = [r for r in rels if r.estado == estado]
    return {"relaciones": [_rel_dict(r) for r in rels]}


class RelApplyRequest(BaseModel):
    # Acepta un id suelto o una lista (confirmar varias propuestas de una).
    rel_id: str | list[str] = Field(..., min_length=1)


@app.post("/documents/relations/apply")
def documents_relations_apply(
    req: RelApplyRequest,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Confirma relación(es) y dispara la cascada de vigencia sobre el destino. Solo
    admin (un no-admin recibe 403 vía el Depends). Invalida el cache del tenant y
    audita. La cascada en sí está acotada al tenant del principal (aislamiento)."""
    ids = [req.rel_id] if isinstance(req.rel_id, str) else list(req.rel_id)
    res = rag.apply_relations_cascade(ids, principal.tenant, actor=principal.usuario)
    _invalidate_cache_for(principal)  # la vigencia recién propagada cambia las respuestas
    audit.write_audit(audit.make_entry(
        usuario=principal.usuario, rol=principal.rol, tenant=principal.tenant,
        consulta=f"[relaciones:apply] {','.join(ids)} (aplicadas={res['aplicadas']}, salteadas={res['salteadas']})",
        abstuvo=False, sources=[],
    ))
    log.info("relaciones aplicadas | usuario=%s ids=%s aplicadas=%d salteadas=%d",
             principal.usuario, ids, res["aplicadas"], res["salteadas"])
    return res


class RelRejectRequest(BaseModel):
    # Acepta un id suelto o una lista (descartar varias propuestas de una), igual que apply.
    rel_id: str | list[str] = Field(..., min_length=1)


@app.post("/documents/relations/reject")
def documents_relations_reject(
    req: RelRejectRequest,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Descarta relación(es) propuesta(s) marcándolas `rechazada` (el curador desestima
    la propuesta del extractor). Solo admin (no-admin → 403 vía el Depends). NO toca la
    vigencia ni el cache: rechazar no aplica cascada. Aislamiento por tenant SAGRADO —
    una relación de otro tenant se saltea (no se toca), igual que apply. Auditado."""
    ids = [req.rel_id] if isinstance(req.rel_id, str) else list(req.rel_id)
    res = rag.reject_relations(ids, principal.tenant, actor=principal.usuario)
    audit.write_audit(audit.make_entry(
        usuario=principal.usuario, rol=principal.rol, tenant=principal.tenant,
        consulta=f"[relaciones:reject] {','.join(ids)} (rechazadas={res['rechazadas']}, salteadas={res['salteadas']})",
        abstuvo=False, sources=[],
    ))
    log.info("relaciones rechazadas | usuario=%s ids=%s rechazadas=%d salteadas=%d",
             principal.usuario, ids, res["rechazadas"], res["salteadas"])
    return {"rel_id": req.rel_id, "estado": "rechazada", **res}


# Tope de tamaño de subida (anti-DoS). Configurable por env (MB).
_MAX_UPLOAD_MB = int(os.environ.get("RAG_MAX_UPLOAD_MB", "25"))
_ALLOWED_EXT = {".pdf", ".docx", ".xlsx", ".html", ".htm", ".txt", ".md", ".csv"}


def _resolve_upload_tenant(visibilidad: str, principal: auth.Principal) -> str:
    """A qué tenant va un upload según la visibilidad elegida.

    - 'base': a la BASE compartida (la ven todos los organismos). SOLO el curador de
      la base —un admin cuyo tenant ES la base— puede publicar ahí; un admin de
      organismo recibe 403 (no puede ensuciar la base de todos).
    - 'privado' (default): al tenant del organismo del que sube. Para el deploy
      actual (todos en la base) resuelve a la base igual → comportamiento idéntico.
    """
    vis = (visibilidad or "privado").strip().lower()
    if vis == "base":
        if principal.tenant != rag.BASE_TENANT:
            raise HTTPException(
                status_code=403,
                detail="solo el curador de la base puede publicar a la base compartida",
            )
        return rag.BASE_TENANT
    return principal.tenant


@app.post("/documents/upload")
def documents_upload(
    file: UploadFile = File(...),
    nivel: str = Form("otro"),
    vigencia: str = Form("vigente"),
    materia: str = Form("general"),
    provincia: str = Form(""),
    municipio: str = Form(""),
    fuente: str = Form(""),
    fuente_url: str = Form(""),
    anio: str = Form(""),
    tipo_norma: str = Form(""),
    numero: str = Form(""),
    visibilidad: str = Form("privado"),
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Sube e INDEXA un documento (PDF/Word/Excel/HTML/TXT) desde la UI. Solo admin.

    Reusa el pipeline de ingesta (extraer → chunk → embed → store + corpus). El
    archivo NO se persiste: se procesa en un temporal y se descarta; lo que queda es
    el corpus (chunks) + los embeddings. Invalida el cache.
    """
    name = os.path.basename(file.filename or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="nombre de archivo inválido")
    ext = os.path.splitext(name)[1].lower()
    if ext not in _ALLOWED_EXT:
        raise HTTPException(status_code=415, detail=f"formato no soportado: {ext or '(sin extensión)'}")

    tmpdir = tempfile.mkdtemp(prefix="rag-upload-")
    path = os.path.join(tmpdir, name)
    try:
        size = 0
        limit = _MAX_UPLOAD_MB * 1024 * 1024
        with open(path, "wb") as out:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise HTTPException(status_code=413, detail=f"archivo supera {_MAX_UPLOAD_MB} MB")
                out.write(chunk)
        niv = nivel.strip().lower()
        if niv not in _NIVELES:
            niv = "otro"
        vig = vigencia.strip().lower()
        if vig not in _VIGENCIAS:
            vig = "vigente"
        mat = _norm_materia(materia)
        prov = _norm_geo(provincia)
        muni = _norm_geo(municipio)
        fue = _norm_fuente(fuente)
        fue_url = (fuente_url or "").strip()[:500]
        anio_v = " ".join((anio or "").strip().split())[:40]
        tipo_v = " ".join((tipo_norma or "").strip().lower().split())[:30]
        num_v = " ".join((numero or "").strip().split())[:30]
        destino = _resolve_upload_tenant(visibilidad, principal)  # 403 si org→base
        es_base = destino == rag.BASE_TENANT
        try:
            n = ingest.ingest_file(rag.get_store(), path, force=True, nivel=niv, vigencia=vig, materia=mat, provincia=prov, municipio=muni, tenant=destino, fuente=fue, fuente_url=fue_url, anio=anio_v, tipo_norma=tipo_v, numero=num_v)
        except rag.OllamaUnavailableError as exc:
            ERRORS.labels(tipo="backend").inc()
            raise HTTPException(status_code=503, detail=str(exc))
        cache.clear()  # nuevos documentos → respuestas cacheadas quedan obsoletas
        audit.write_audit(audit.make_entry(
            usuario=principal.usuario, rol=principal.rol, tenant=principal.tenant,
            consulta=f"[upload→{destino}] {name}", abstuvo=False, sources=[],
        ))
        log.info("upload indexado | usuario=%s doc=%s destino=%s nivel=%s vig=%s mat=%s prov=%s muni=%s fuente=%s chunks=%d", principal.usuario, name, destino, niv, vig, mat, prov, muni, fue or "(sin declarar)", n)
        return {"documento": name, "chunks": n, "nivel": niv, "vigencia": vig, "materia": mat, "provincia": prov, "municipio": muni, "fuente": fue, "fuente_url": fue_url, "anio": anio_v, "tipo_norma": tipo_v, "numero": num_v, "visibilidad": ("base" if es_base else "privado")}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


class DeleteDocRequest(BaseModel):
    documento: str = Field(..., min_length=1, max_length=300)


@app.post("/documents/delete")
def documents_delete(
    req: DeleteDocRequest,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Borra un documento del índice y del corpus. Solo admin y solo si es propio
    (la base es read-only para los organismos)."""
    _assert_owns(req.documento, principal)
    rag.delete_document(req.documento, tenant=principal.tenant)
    audit.write_audit(audit.make_entry(
        usuario=principal.usuario, rol=principal.rol, tenant=principal.tenant,
        consulta=f"[delete] {req.documento}", abstuvo=False, sources=[],
    ))
    log.info("documento borrado | usuario=%s doc=%s", principal.usuario, req.documento)
    return {"borrado": req.documento}


@app.post("/compare")
def compare(
    req: CompareRequest,
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> dict:
    """Diff DETERMINÍSTICO artículo por artículo entre dos documentos (sin LLM →
    sin alucinación). Para "¿qué cambió entre la versión X y la Y?". Auditado."""
    res = rag.compare_documents(
        req.documento_a, req.documento_b, tenant=principal.tenant
    )
    audit.write_audit(
        audit.make_entry(
            usuario=principal.usuario, rol=principal.rol, tenant=principal.tenant,
            consulta=f"[comparación] {req.documento_a} vs {req.documento_b}",
            abstuvo=False, sources=[],
        )
    )
    return res


@app.get("/metrics")
def metrics(authorization: str | None = Header(None)) -> Response:
    """Métricas Prometheus (scrapeable por Grafana/Prometheus on-prem).

    Fail-closed: si NO hay `RAG_METRICS_TOKEN`, el endpoint queda CERRADO (403)
    salvo opt-in explícito `RAG_METRICS_PUBLIC=1` (dev / detrás de firewall interno).
    Con token, exige `Authorization: Bearer <token>`. Evita exponer topología y
    volúmenes de consulta sin querer (antes quedaba abierto por default).
    """
    token = os.environ.get("RAG_METRICS_TOKEN", "").strip()
    if not token:
        if os.environ.get("RAG_METRICS_PUBLIC", "").strip() != "1":
            raise HTTPException(
                status_code=403,
                detail="metrics cerrado: configurá RAG_METRICS_TOKEN (o RAG_METRICS_PUBLIC=1 si está tras firewall)",
            )
    elif authorization != f"Bearer {token}":
        raise HTTPException(status_code=401, detail="metrics protegido")
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/audit/tail")
def audit_tail(
    n: int = 20,
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Últimas `n` entradas del audit log. Solo rol admin (demuestra el RBAC)."""
    return {"entries": audit.tail_audit(n)}


@app.get("/audit/verify")
def audit_verify(
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Verifica la INTEGRIDAD del audit log (cadena de hashes). Solo admin.

    Demuestra tamper-evidence (Art. 9): si alguien alteró o borró una entrada
    pasada, la cadena se rompe y `ok` es false con la línea afectada en `rota_en`.
    """
    return audit.verify_chain()


@app.get("/confiabilidad")
def confiabilidad(
    org: str = "",
    formato: str = "md",
    principal: auth.Principal = Depends(auth.require_role("admin", "consultor")),
):
    """Prueba de Control de Calidad EN VIVO (reporte de confiabilidad). Admin y consultor
    (el consultor lo usa para mostrarle la calidad al organismo en una demo).

    Compone —barato, sin LLM— la postura de defensa activa (gate, guarda numérica,
    reranker, verificador, cita obligatoria), los últimos resultados de QA, la integridad
    de la cadena de auditoría y la cobertura del corpus. `formato=md` (default) descarga el
    Markdown para compartir con el organismo; `formato=json` devuelve los datos crudos."""
    import datetime as _dt

    import reporte_confiabilidad as rc

    datos = rc.recolectar()
    if formato == "json":
        return datos
    fecha = rc.now_ar_str()  # hora de Argentina (el server corre en UTC)
    if formato == "pdf":
        pdf = rc.render_pdf(datos, org=org, fecha=fecha)
        return Response(
            content=pdf, media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="reporte_confiabilidad.pdf"'},
        )
    md = rc.render_markdown(datos, org=org, fecha=fecha)
    return Response(
        content=md, media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="reporte_confiabilidad.md"'},
    )


@app.get("/stats")
def stats(
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Métricas de uso agregadas desde el audit log (para el dashboard). Solo admin."""
    return audit.stats()


@app.get("/cache")
def cache_stats(
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Estado del cache de respuestas (hits/misses/entradas). Solo admin."""
    return cache.stats()


@app.post("/cache/clear")
def cache_clear(
    principal: auth.Principal = Depends(auth.require_role("admin")),
) -> dict:
    """Vacía el cache de respuestas (usar tras re-ingestar documentos). Solo admin."""
    return {"borradas": cache.clear()}


class ExportRequest(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=4000)
    respuesta: str = Field(..., min_length=1, max_length=40000)
    fuentes: list[Fuente] = Field(default_factory=list)


@app.post("/export")
def export_docx(
    req: ExportRequest,
    principal: auth.Principal = Depends(
        auth.require_role("admin", "consultor", "readonly")
    ),
) -> Response:
    """Exporta la consulta + respuesta + fuentes citadas a un .docx (para el expediente).

    El cliente envía la respuesta ya generada (no se re-consulta el LLM): el server
    sólo la formatea. Word es editable y universal; sin dependencia nueva (python-docx
    ya está). Queda registrado en auditoría.
    """
    import docx

    doc = docx.Document()
    doc.add_heading("Consulta de normativa", level=1)
    # Hora de Argentina (UTC-3): el server corre en UTC, .astimezone() mostraba +3h.
    fecha = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-3))).strftime("%d/%m/%Y %H:%M") + " (ART)"
    doc.add_paragraph(f"Fecha: {fecha}    ·    Usuario: {principal.usuario}")

    doc.add_heading("Consulta", level=2)
    doc.add_paragraph(req.pregunta)

    doc.add_heading("Respuesta", level=2)
    for linea in req.respuesta.split("\n"):
        doc.add_paragraph(linea)

    if req.fuentes:
        doc.add_heading("Fuentes citadas", level=2)
        for i, f in enumerate(req.fuentes, start=1):
            p = doc.add_paragraph()
            extra = "" if (f.vigencia or "vigente") == "vigente" else f"  [{f.vigencia.upper()}]"
            p.add_run(f"[{i}] {f.documento} — pág. {f.pagina}{extra}").bold = True
            doc.add_paragraph((f.texto or "")[:1200])

    doc.add_paragraph(
        "\nGenerado por el asistente de normativa on-premise. La respuesta se basa "
        "únicamente en los documentos citados; si el dato no figura, el sistema se abstiene."
    )

    bio = BytesIO()
    doc.save(bio)
    audit.write_audit(audit.make_entry(
        usuario=principal.usuario, rol=principal.rol, tenant=principal.tenant,
        consulta=f"[export] {req.pregunta}", abstuvo=False, sources=[],
    ))
    return Response(
        content=bio.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="consulta-normativa.docx"'},
    )
