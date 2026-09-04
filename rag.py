"""Núcleo RAG — fachada de orquestación (pipeline + add-ons).

El núcleo está dividido en capas con dependencia ONE-WAY (sin imports circulares):

  ragconfig  → constantes, is_refusal, errores (hoja)
  chunking   → chunk_text / chunk_document (ingesta)
  retrieval  → store, embeddings, retrieve, búsqueda léxica, fusión híbrida
  generation → prompts del sistema + llamadas al LLM
  rag (este) → pipeline (gate → genera o se abstiene), add-ons (comparar/listar/
               resumir) y FACHADA: re-exporta todo lo anterior para no romper a
               quien importa `rag.X` (api / eval / ingest / webui / tests).

Antes esto era un único módulo de ~1000 líneas; el split aclara responsabilidades
sin cambiar el contrato externo (mismo `import rag; rag.answer_question(...)`).
"""
from __future__ import annotations

import logging
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field

import cache
import generation
import groundingguard
import logging_setup
import relaciones
import retrieval
import verifier

# --- Fachada: re-export de las capas (compat `rag.X` externo) ---------------
from ragconfig import *  # noqa: F401,F403
from chunking import *  # noqa: F401,F403
from retrieval import *  # noqa: F401,F403
from generation import *  # noqa: F401,F403

# Nombres usados por el pipeline de este módulo + privados que algún test
# referencia como `rag._X` (no entran por `import *`). Los COLABORADORES que se
# mockean (get_store, retrieve, generate_answer, ...) se invocan cualificados por
# módulo (retrieval.X / generation.X) para que el monkeypatch del módulo dueño
# alcance tanto a este pipeline como a las llamadas internas de cada capa.
from ragconfig import REFUSAL_PHRASE, TENANT, MAX_DISTANCE, TOP_K, is_refusal, log  # noqa: F401
from chunking import _sentence_windows  # noqa: F401  (usado en tests)
from retrieval import RetrievedChunk, _BM25_CACHE, _tokenize  # noqa: F401  (tests)


@dataclass
class Answer:
    """Respuesta completa: texto generado + fuentes utilizadas."""

    text: str
    sources: list[RetrievedChunk]


# Mensaje cuando el índice está vacío o no hubo recuperación (distinto de la
# abstención por relevancia: acá ni siquiera hay documentos que consultar).
def _round4(dist: float | None) -> float | None:
    """Redondea la distancia para el log/auditoría, tolerando None: el gate
    ENTITY-AWARE abstiene ANTES de recuperar (no hay distancia vectorial)."""
    return round(dist, 4) if dist is not None else None


NO_CONTEXT_MSG = (
    "No hay documentos indexados todavía (o no se encontró contexto relevante). "
    "Dejá tus PDFs en la carpeta 'docs/' y ejecutá 'python ingest.py'."
)


# --- Add-ons: comparación de versiones y listado (sin LLM, determinísticos) --
# La clave de artículo normaliza ordinales (1º==1) y continuaciones.

_ARTICLE_KEY_RE = re.compile(
    r"^\[?\s*art(?:[íi]culo)?\.?\s*(\d+)\s*[º°ª]?\s*(bis|ter|qu[áa]ter)?",
    re.IGNORECASE,
)


def _article_key(text: str) -> str | None:
    """Clave canónica de artículo desde el texto de un chunk (None si no es artículo)."""
    m = _ARTICLE_KEY_RE.match(text.strip())
    if not m:
        return None
    key = m.group(1)
    if m.group(2):
        key += " " + m.group(2).lower()
    return "art " + key


def list_documents(tenant: str | None = None) -> list[str]:
    """Documentos (sources) presentes en el corpus para el tenant dado.

    Excluye archivos de proyecto que no son normativa (README*), para que no
    ensucien la lista ni los selectores de la UI (comparación, etc.).
    """
    import corpus  # import perezoso: evita dependencia de capa en el top-level

    scope = set(tenant_scope(tenant))  # organismo + base compartida
    return sorted({
        c.source for c in corpus.load()
        if c.tenant in scope and not c.source.lower().startswith("readme")
    })


def list_documents_detailed(tenant: str | None = None) -> list[dict]:
    """Documentos del SCOPE (organismo + base) con metadata: [{documento, nivel,
    vigencia, materia, provincia, municipio, visibilidad, propio}]. `visibilidad` es
    'base'|'privado'; `propio` indica si el que pide es el dueño (la UI deshabilita la
    edición de lo ajeno: la base es read-only para los organismos). Ordenado por
    nivel/provincia/municipio/nombre. Excluye README*."""
    import corpus

    t = tenant or TENANT
    scope = set(tenant_scope(t))
    seen: dict[str, tuple] = {}
    for c in corpus.load():
        if c.tenant in scope and not c.source.lower().startswith("readme"):
            seen.setdefault(c.source, (
                getattr(c, "nivel", "otro"),
                getattr(c, "vigencia", "vigente"),
                getattr(c, "materia", "general"),
                getattr(c, "provincia", ""),
                getattr(c, "municipio", ""),
                c.tenant,
                getattr(c, "fuente", ""),
                getattr(c, "fuente_url", ""),
                getattr(c, "anio", ""),
            ))
    docs = [
        {"documento": s, "nivel": m[0], "vigencia": m[1], "materia": m[2],
         "provincia": m[3], "municipio": m[4],
         "visibilidad": ("base" if m[5] == BASE_TENANT else "privado"),
         "propio": (m[5] == t),
         "fuente": m[6], "fuente_url": m[7], "anio": m[8]}
        for s, m in seen.items()
    ]
    # Orden: primero lo propio, luego la base; dentro, por nivel/geo/nombre.
    return sorted(docs, key=lambda d: (
        not d["propio"], d["nivel"], d["provincia"], d["municipio"], d["documento"].lower()))


def set_document_nivel(source: str, nivel: str, tenant: str | None = None) -> int:
    """Reasigna la jurisdicción (nivel) de un documento. Devuelve chunks tocados.
    `tenant` acota al dueño (un organismo no muta un doc de otro tenant)."""
    import corpus

    return corpus.set_nivel(source, nivel, tenant=tenant)


def set_document_vigencia(source: str, vigencia: str, tenant: str | None = None) -> int:
    """Reasigna el estado de vigencia de un documento. Devuelve chunks tocados."""
    import corpus

    return corpus.set_vigencia(source, vigencia, tenant=tenant)


def document_fulltext(source: str, tenant: str | None = None) -> str:
    """Reconstruye el TEXTO completo de un documento juntando sus chunks (ordenados
    por página) del MISMO tenant. Es la entrada del extractor de relaciones: el
    extractor trabaja sobre el texto, no sobre el vector store. Estricto por tenant
    (un organismo no extrae relaciones del documento homónimo de otro)."""
    import corpus

    t = tenant or TENANT
    chunks = sorted(
        (c for c in corpus.load() if c.source == source and c.tenant == t),
        key=lambda c: c.page,
    )
    return "\n".join(c.text for c in chunks)


def document_identities(tenant: str | None = None) -> dict:
    """Mapa source → {tipo_norma, numero, nivel, provincia, anio} ESTRICTO por tenant.

    Base para que `relaciones.resolver` ate "Ley 1234" al `source` real. A diferencia
    de `corpus.identidad()` (todos los tenants, con colisión por nombre de archivo),
    acota al tenant del que pide: resolución estricta por tenant (decisión Phase 0; la
    base se trata como un tenant más). Toma la identidad del primer chunk de cada doc."""
    import corpus

    t = tenant or TENANT
    out: dict[str, dict] = {}
    for c in corpus.load():
        if c.tenant == t:
            out.setdefault(c.source, {
                "tipo_norma": getattr(c, "tipo_norma", ""),
                "numero": getattr(c, "numero", ""),
                "nivel": getattr(c, "nivel", "otro"),
                "provincia": getattr(c, "provincia", ""),
                "anio": getattr(c, "anio", ""),
            })
    return out


def apply_relations_cascade(rel_ids: list[str], tenant: str, actor: str = "") -> dict:
    """Cascada de vigencia bajo CONFIRMACIÓN humana (regla de oro: el sistema propone,
    el humano dispone). Para cada relación del `tenant`:

      · si tiene destino resuelto → la marca `confirmada` y propaga la vigencia al
        destino (deroga→derogada, modifica→modificada, doc ENTERO — decisión Phase 0;
        los `articulos` quedan en la Relacion para granularidad futura);
      · si NO tiene destino (pendiente_sin_resolver) → la saltea (no hay a qué aplicar).

    NO invalida el cache acá (lo hace el endpoint, igual que el resto del código).
    Registra CADA aplicación en el audit log (hash-chain): quién/qué/cuándo, valor
    probatorio. Devuelve {aplicadas, salteadas, detalle:[…]}."""
    import audit
    import corpus
    import relaciones

    by_id = {r.id: r for r in relaciones.load()}
    aplicadas = 0
    salteadas = 0
    detalle: list[dict] = []
    for rid in rel_ids:
        rel = by_id.get(rid)
        # Aislamiento por tenant SAGRADO: una relación de otro tenant no se toca.
        if rel is None or rel.tenant != tenant:
            salteadas += 1
            detalle.append({"id": rid, "resultado": "no_encontrada"})
            continue
        if not rel.destino_source:
            salteadas += 1
            detalle.append({"id": rid, "resultado": "pendiente_sin_resolver"})
            continue
        # reglamentar NO deroga ni modifica: NO cambia la vigencia del destino. La
        # relación se confirma (queda en el grafo para responder "¿qué reglamenta a X?")
        # pero NO se propaga vigencia — si no, marcaríamos una ley vigente como modificada.
        _VIG = {"deroga": "derogada", "modifica": "modificada"}
        nueva_vig = _VIG.get(rel.accion)
        if nueva_vig is None:
            relaciones.set_estado(rid, "confirmada")
            salteadas += 1
            detalle.append({"id": rid, "accion": rel.accion,
                            "destino": rel.destino_source, "resultado": "sin_cambio_vigencia"})
            continue
        relaciones.set_estado(rid, "confirmada")
        n = corpus.set_vigencia(rel.destino_source, nueva_vig, tenant=tenant)
        aplicadas += 1
        detalle.append({
            "id": rid, "accion": rel.accion, "destino": rel.destino_source,
            "vigencia": nueva_vig, "chunks": n, "resultado": "aplicada",
        })
        audit.write_audit(audit.make_entry(
            usuario=actor or "sistema", rol="admin", tenant=tenant,
            consulta=f"[cascada:{rel.accion}→{nueva_vig}] {rel.origen_source} ⇒ {rel.destino_source}",
            abstuvo=False, sources=[],
        ))
    return {"aplicadas": aplicadas, "salteadas": salteadas, "detalle": detalle}


def reject_relations(rel_ids: list[str], tenant: str, actor: str = "") -> dict:
    """Descarta propuesta(s) marcándolas `rechazada` SIN tocar vigencia (lo inverso de
    aplicar la cascada: el curador desestima una relación detectada). Mismo aislamiento
    por tenant SAGRADO que `apply_relations_cascade` — una relación de otro tenant NO se
    toca (se saltea). No invalida cache: rechazar no aplicó nada, no cambia respuestas.
    El audit del acto lo hace el endpoint (igual que apply). Devuelve {rechazadas,
    salteadas, detalle:[…]}."""
    import relaciones

    by_id = {r.id: r for r in relaciones.load()}
    rechazadas = 0
    salteadas = 0
    detalle: list[dict] = []
    for rid in rel_ids:
        rel = by_id.get(rid)
        # Aislamiento por tenant SAGRADO: una relación de otro tenant no se toca.
        if rel is None or rel.tenant != tenant:
            salteadas += 1
            detalle.append({"id": rid, "resultado": "no_encontrada"})
            continue
        relaciones.set_estado(rid, "rechazada")
        rechazadas += 1
        detalle.append({"id": rid, "resultado": "rechazada"})
    return {"rechazadas": rechazadas, "salteadas": salteadas, "detalle": detalle}


def document_vigencias(tenant: str | None = None) -> dict:
    """Mapa source → vigencia del scope (organismo + base) para anotar las fuentes
    citadas: una respuesta puede citar un doc de la base, su vigencia también cuenta."""
    import corpus

    scope = set(tenant_scope(tenant))
    out: dict[str, str] = {}
    for c in corpus.load():
        if c.tenant in scope:
            out.setdefault(c.source, getattr(c, "vigencia", "vigente"))
    return out


def set_document_materia(source: str, materia: str, tenant: str | None = None) -> int:
    """Reasigna la materia/área temática de un documento. Devuelve chunks tocados."""
    import corpus

    return corpus.set_materia(source, materia, tenant=tenant)


def document_materias(tenant: str | None = None) -> dict:
    """Mapa source → materia del scope (organismo + base): el scope por materia debe
    alcanzar también los documentos de la base compartida de esa misma materia."""
    import corpus

    scope = set(tenant_scope(tenant))
    out: dict[str, str] = {}
    for c in corpus.load():
        if c.tenant in scope:
            out.setdefault(c.source, getattr(c, "materia", "general"))
    return out


def set_document_fuente(source: str, fuente: str, fuente_url: str = "",
                        tenant: str | None = None) -> int:
    """Reasigna el linaje (fuente oficial + URL) de un documento. Devuelve chunks
    tocados. `tenant` acota al dueño (un organismo no muta un doc de otro tenant)."""
    import corpus

    return corpus.set_fuente(source, fuente, fuente_url, tenant=tenant)


def set_document_anio(source: str, anio: str, tenant: str | None = None) -> int:
    """Reasigna el año/versión de un documento. Devuelve chunks tocados."""
    import corpus

    return corpus.set_anio(source, anio, tenant=tenant)


def set_document_provincia(source: str, provincia: str, tenant: str | None = None) -> int:
    """Reasigna la provincia de un documento. Devuelve chunks tocados."""
    import corpus

    return corpus.set_provincia(source, provincia, tenant=tenant)


def set_document_municipio(source: str, municipio: str, tenant: str | None = None) -> int:
    """Reasigna el municipio de un documento. Devuelve chunks tocados."""
    import corpus

    return corpus.set_municipio(source, municipio, tenant=tenant)


def delete_document(source: str, tenant: str | None = None) -> None:
    """Borra un documento del índice y del corpus (gestión desde la UI admin).

    Quita los chunks de `source` del vector store (delete_source) y del corpus
    store, e invalida el cache (las respuestas viejas podían citarlo).
    """
    import corpus

    t = tenant or TENANT
    store = retrieval.get_store()
    if hasattr(store, "delete_source"):
        store.delete_source(source, t)
    corpus.remove_source(source, tenant=t)  # quita del corpus SOLO los de ese tenant
    cache.clear()


def document_owner(source: str, tenant: str | None = None) -> str | None:
    """Tenant dueño de `source` si está dentro del scope (base + organismo) del que
    consulta; None si no existe en su scope. Base para el chequeo de permiso de
    edición: editar/borrar exige ser dueño (owner == tenant del que pide)."""
    import corpus

    scope = set(tenant_scope(tenant))
    for c in corpus.load():
        if c.source == source and c.tenant in scope:
            return c.tenant
    return None


def compare_documents(
    doc_a: str, doc_b: str, tenant: str | None = None
) -> dict:
    """Diff artículo por artículo entre dos documentos del corpus (determinístico).

    Devuelve artículos agregados (en B, no en A), eliminados (en A, no en B) y
    modificados (en ambos pero con texto distinto), más el conteo sin cambios.
    Sin LLM: es comparación de texto, no interpretación → cero riesgo de inventar.
    """
    import corpus

    scope = set(tenant_scope(tenant))  # permite comparar también docs de la base
    allc = corpus.load()

    def articles(src: str) -> dict[str, str]:
        chunks = sorted(
            (c for c in allc if c.source == src and c.tenant in scope),
            key=lambda c: c.page,
        )
        arts: dict[str, list[str]] = {}
        for c in chunks:
            key = _article_key(c.text)
            if key is None:
                continue
            body = re.sub(r"^\[[^\]]*\(cont\.\)\]\s*", "", c.text.strip())
            arts.setdefault(key, []).append(body)
        return {k: " ".join(v) for k, v in arts.items()}

    A, B = articles(doc_a), articles(doc_b)

    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip().lower()

    comunes = set(A) & set(B)
    modificados = [
        {"articulo": k, "antes": A[k][:600], "despues": B[k][:600]}
        for k in sorted(comunes, key=lambda x: (len(x), x))
        if _norm(A[k]) != _norm(B[k])
    ]
    return {
        "documento_a": doc_a,
        "documento_b": doc_b,
        "agregados": sorted(set(B) - set(A), key=lambda x: (len(x), x)),
        "eliminados": sorted(set(A) - set(B), key=lambda x: (len(x), x)),
        "modificados": modificados,
        "sin_cambios": len(comunes) - len(modificados),
    }


# --- Pipeline: gate anti-alucinación + generación ---------------------------


@dataclass
class _Gate:
    """Resultado de recuperar contexto + aplicar el gate determinístico (pre-LLM).

    `chunks` es None cuando NO hay que llamar al LLM (sin contexto o abstención);
    en ese caso `text` trae el mensaje a devolver y `reason` indica cuál fue.
    """

    chunks: list[RetrievedChunk] | None
    best_distance: float | None
    reason: str  # "ok" | "sin_contexto" | "abstencion"
    text: str | None


# Detección de una norma NOMBRADA en la consulta (retrieval entity-aware). Reusa los
# patrones de `relaciones` (tipo + número), que ya toleran el formato del Boletín.
_QUERY_NORM_RE = re.compile(
    rf"{relaciones._TIPO}\s*(?:n[°º.]?\s*)?({relaciones._NUMERO})",
    re.IGNORECASE,
)


def _source_by_filename(tipo: str, numero: str, identidades: dict) -> str:
    """Fallback cuando la metadata curada (tipo_norma/numero) está vacía: matchea la
    norma contra el NOMBRE de archivo del documento. Convención del corpus:
    'decreto_780_2024_...', 'ley_25326_...'. Exige que el número base y el tipo
    aparezcan como tokens del filename (evita que '206' matchee dentro de '2064')."""
    key = relaciones._num_key(numero)
    tipo3 = relaciones._norm_tipo(tipo)[:3]  # dec | ley | res | ord (prefijo del filename)
    if not key:
        return ""
    for source in identidades:
        tokens = re.split(r"[^a-z0-9]+", source.lower())
        if key in tokens and (not tipo3 or any(t.startswith(tipo3) for t in tokens)):
            return source
    return ""


def _named_norms(query: str, tenant: str) -> list[tuple[str, str]]:
    """[(source, numero_crudo)] por cada norma NOMBRADA en la consulta y resuelta a un
    documento del corpus. Resuelve contra la metadata curada (`relaciones.resolver`,
    tolerante a '206/17'↔'206/2017'); si falta, cae a nombre de archivo."""
    identidades = document_identities(tenant)
    if not identidades:
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in _QUERY_NORM_RE.finditer(query or ""):
        tipo, numero = m.group(1), m.group(2)
        source, _estado = relaciones.resolver(f"{tipo} {numero}", identidades, {})
        if not source:
            source = _source_by_filename(tipo, numero, identidades)
        if source and source not in seen:
            seen.add(source)
            out.append((source, numero))
    return out


def _named_norm_sources(query: str, tenant: str) -> list[str]:
    """Solo los `source` de las normas nombradas (ver `_named_norms`)."""
    return [s for s, _n in _named_norms(query, tenant)]


# Autoridades cuyos documentos siguen una convención de nombre de archivo (aaip_*,
# res_inaes_*, ssn_*, uif_*, bcra_*). Cuando la consulta nombra la autoridad, sus
# términos genéricos ("sanciones", "multa") empatan con OTROS regímenes y el doc
# correcto queda debajo (BUG-3). Anclamos por autoridad para traer SU documento.
_AUTHORITIES = [
    (re.compile(r"\baaip\b|agencia de acceso a la informaci[oó]n", re.IGNORECASE), "aaip"),
    (re.compile(r"\bdnpdp\b|direcci[oó]n nacional de protecci[oó]n de datos", re.IGNORECASE), "dnpdp"),
    (re.compile(r"\binaes\b|instituto nacional de asociativismo", re.IGNORECASE), "inaes"),
    (re.compile(r"\bssn\b|superintendencia de seguros", re.IGNORECASE), "ssn"),
    (re.compile(r"\buif\b|unidad de informaci[oó]n financiera", re.IGNORECASE), "uif"),
    (re.compile(r"\bbcra\b|banco central", re.IGNORECASE), "bcra"),
]


def _authority_sources(query: str, tenant: str) -> list[str]:
    """Documentos de una AUTORIDAD nombrada en la consulta (por convención de nombre
    de archivo). Ancla la consulta al régimen correcto cuando el término es genérico."""
    markers = [mk for rx, mk in _AUTHORITIES if rx.search(query or "")]
    if not markers:
        return []
    return [s for s in list_documents(tenant) if any(mk in s.lower() for mk in markers)]


def _jurisdiction_sources(query: str, tenant: str) -> list[str]:
    """Constitución de la JURISDICCIÓN nombrada (nacional o provincial). Con 8+
    constituciones casi idénticas en el espacio vectorial, una consulta como 'mandato del
    gobernador de Misiones' recupera Mendoza/Tucumán (medido) → el 1.5B responde de la
    provincia equivocada. Si la consulta menciona 'constitución' y una jurisdicción CUBIERTA,
    anclamos SU documento — mismo patrón que `_authority_sources`. Determinístico, gate-safe
    (solo AGREGA chunks del doc correcto; la abstención por entidad no cubierta no cambia)."""
    q = query or ""
    if not _CONST_RE.search(q):
        return []
    qf = _fold(q)  # 'Córdoba'/'Tucumán' → sin acentos, para matchear los tokens del filename
    named = {tok for tok in _covered_jurisdictions(tenant)
             if re.search(rf"\b{re.escape(tok)}\b", qf)}
    if not named:
        return []
    out: list[str] = []
    for s in list_documents(tenant):
        low = _fold(s)
        if not low.startswith("constitucion"):
            continue
        fname_tokens = re.sub(r"[^a-z]+", " ", low)
        if any(re.search(rf"\b{re.escape(t)}\b", fname_tokens) for t in named):
            out.append(s)
    return out


# --- Explicabilidad post-hoc (P1 feedback usuarios ago-2026) -----------------
#
# El colega abogado litigante pidió poder auditar "por qué me devolviste esto y
# no otra cosa" — sin eso, alguien sin conocimiento de Derecho no puede confiar
# en una respuesta. Opción elegida (de 3 evaluadas, ver PLAN_ACCION_FEEDBACK.md):
# aproximada POST-HOC. Reutiliza las mismas funciones puras de anclaje que YA
# corren en el pipeline (_named_norm_sources/_authority_sources/
# _jurisdiction_sources), pero llamándolas de nuevo acá SOLO PARA MOSTRAR, nunca
# para decidir ranking ni gate. CERO cambios a retrieval.py/_retrieve_and_gate:
# el archivo más frágil del repo (historial de regresiones medidas) queda intacto.
# Es menos precisa que instrumentar los 6 puntos de origen reales (no distingue
# reranker de BM25 de boost reverso entre sí), pero no puede introducir una
# regresión silenciosa en la lógica anti-alucinación.


def explain_sources(chunks: list[RetrievedChunk], query: str, tenant: str) -> list[str]:
    """Explicación legible (sin jerga técnica) de por qué cada chunk citado entró
    en la respuesta. Devuelve una lista alineada 1 a 1 con `chunks` (mismo orden).

    Las 3 llamadas de anclaje (_named_norm_sources/_authority_sources/
    _jurisdiction_sources) se hacen UNA sola vez por consulta, no por chunk —
    son las mismas que ya corrió el gate, repetidas acá solo para leer su
    resultado, no para recalcular nada del ranking."""
    named = set(_named_norm_sources(query, tenant))
    authorities = set(_authority_sources(query, tenant))
    jurisdictions = set(_jurisdiction_sources(query, tenant))
    return [_explain_one(c, named, authorities, jurisdictions) for c in chunks]


def _explain_one(
    chunk: RetrievedChunk, named: set[str], authorities: set[str], jurisdictions: set[str],
) -> str:
    reasons: list[str] = []
    if chunk.source in named:
        reasons.append("Es la norma exacta que nombraste en tu pregunta.")
    if chunk.source in authorities:
        reasons.append(
            "Se priorizó porque tu pregunta nombra a la autoridad de este documento "
            "(por ejemplo AAIP, INAES, SSN, UIF o BCRA)."
        )
    if chunk.source in jurisdictions:
        reasons.append(
            "Se priorizó por ser la Constitución de la jurisdicción que nombraste."
        )

    dist = chunk.distance
    if dist is None or (isinstance(dist, float) and math.isnan(dist)):
        # NaN es la convención del pipeline para "no vino de similitud vectorial
        # directa" (lexical_in_source, reranker, hybrid_rerank léxico, boost
        # reverso): todos comparten el mismo significado de cara al usuario.
        reasons.append(
            "Coincide con las palabras exactas de tu pregunta (coincidencia "
            "textual, no una interpretación de significado)."
        )
    elif dist <= MAX_DISTANCE * 0.5:
        reasons.append("Coincide mucho en significado con tu pregunta (similitud alta).")
    elif dist <= MAX_DISTANCE:
        reasons.append("Coincide en significado con tu pregunta (similitud media).")
    else:
        reasons.append(
            "Se sumó como contexto adicional, aunque por sí sola su similitud "
            "con la pregunta es baja."
        )

    vigencia = getattr(chunk, "vigencia", "vigente")
    if vigencia == "derogada":
        reasons.append("Esta norma está DEROGADA.")
    elif vigencia == "modificada":
        reasons.append("Esta norma fue MODIFICADA — verificá el estado actualizado.")
    else:
        reasons.append("Norma vigente.")

    return " ".join(reasons)


# --- Gate ENTITY-AWARE de cobertura (anti-alucinación con corpus AMPLIO) ------
#
# El gate por distancia vectorial NO alcanza con un corpus multi-vertical: una
# consulta sobre una norma que NO tenemos ("Ley 19.550", "Constitución de Córdoba")
# encuentra chunks SEMÁNTICAMENTE cercanos de OTRO vertical (cooperativas, otra
# constitución) dentro del umbral → el gate pasa y el 1.5B FABRICA mezclando fuentes
# (medido: 5/12 trampas domain-adjacent alucinaban). La distancia no las distingue
# de un in_scope legítimo (se solapan). La señal que SÍ distingue: la consulta NOMBRA
# una entidad ESPECÍFICA (número de ley, código, jurisdicción) que no está en el
# corpus. Si es así, abstenemos ANTES de generar (determinístico, sin LLM).

# Número de ley argentina (NN.NNN). Excluye montos de 6 dígitos ("100.000") y
# resoluciones/decretos con barra ("126/2024"), que no son leyes.
_LEYNUM_RE = re.compile(r"\b(\d{2}\.\d{3})\b")
# Códigos (ninguno está en el corpus legal actual; se chequea contra los docs igual).
_CODIGO_RE = re.compile(
    r"\bc[oó]digo\s+(penal|civil|procesal|aduanero|de\s+comercio|de\s+miner[ií]a|"
    r"electoral|contravencional|fiscal|tributario|de\s+fondo)\b",
    re.IGNORECASE,
)
_CONST_RE = re.compile(r"constituci[oó]n", re.IGNORECASE)
# Marca de OTRA jurisdicción (provincia/ciudad) tras "constitución".
_OTRA_JURIS_RE = re.compile(
    r"\b(provincia\s+de(?:l)?\s+|ciudad\s+aut[oó]noma|ciudad\s+de\s+)", re.IGNORECASE
)


def _fold(s: str) -> str:
    """minúsculas sin acentos: 'Córdoba' → 'cordoba'. Los nombres de archivo vienen sin
    tilde ('constitucion_cordoba.pdf') pero la consulta las trae ('Córdoba'/'Tucumán') →
    sin normalizar, el match \\btoken\\b falla y una provincia CUBIERTA se trata como no
    cubierta (falsa abstención)."""
    nfkd = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def _covered_jurisdictions(tenant: str) -> set[str]:
    """Tokens (SIN acentos) de las jurisdicciones cubiertas por el corpus (de los nombres de
    archivo de las constituciones indexadas). Adaptativo: si mañana suman otra provincia,
    queda cubierta sin tocar código."""
    out: set[str] = set()
    skip = {"constitucion", "pdf", "htm", "html", "txt", "md", "de", "la", "del"}
    for src in list_documents(tenant):
        low = _fold(src)
        # SOLO constituciones POLÍTICAS (convención 'constitucion_<juris>_...'). Excluye
        # p. ej. 'res_inaes_..._constitucion.txt' (constitución de una COOPERATIVA).
        if low.startswith("constitucion"):
            out.update(t for t in re.split(r"[^a-z]+", low) if t and t not in skip)
    return out


def _uncovered_entity(query: str, tenant: str) -> str:
    """Motivo (str no vacío) si la consulta NOMBRA una norma/código/jurisdicción
    ESPECÍFICA que NO está en el corpus → hay que abstenerse (la respuesta no está acá
    y generar sería fabricar). Vacío si no nombra nada específico o si lo nombrado SÍ
    está cubierto."""
    q = query or ""
    # A) Ley numerada (NN.NNN) que no resuelve a NINGÚN documento del corpus.
    nums = _LEYNUM_RE.findall(q)
    if nums:
        identidades = document_identities(tenant)
        for n in nums:
            src, _estado = relaciones.resolver(f"ley {n}", identidades, {})
            if not src:
                src = _source_by_filename("ley", n, identidades)
            if src:
                break  # al menos una ley nombrada SÍ está → no abstenemos por esto
        else:
            return f"ley {nums[0]} no está en el corpus"
    # B) Código (penal/civil/...) — ninguno está indexado si no matchea un filename.
    cm = _CODIGO_RE.search(q)
    if cm:
        code = cm.group(0).lower()
        tag = cm.group(1).split()[-1].lower()  # 'penal', 'civil', 'comercio', ...
        if not any(tag in s.lower() for s in list_documents(tenant)):
            return f"{code} no está en el corpus"
    # C) Constitución de una jurisdicción NO cubierta.
    m = _CONST_RE.search(q)
    if m:
        window = _fold(q[m.end(): m.end() + 60])
        covered = _covered_jurisdictions(tenant)  # tokens ya sin acentos
        # Match por PALABRA completa (no substring): 'aires' no debe contar como 'res'.
        if not any(re.search(rf"\b{re.escape(tok)}\b", window) for tok in covered):
            if _OTRA_JURIS_RE.search(window):
                return "constitución de una jurisdicción no cubierta por el corpus"
    return ""


def _reverse_relation_chunks(query: str, tenant: str, per_doc: int = 2) -> list[RetrievedChunk]:
    """Cláusulas de las normas que AFECTARON a la norma nombrada (dirección REVERSA).

    El entity-boost forward resuelve '¿qué modifica X?' (booteando X). Pero '¿qué
    modificó/reglamenta A X?' no se contesta con el texto de X —X no dice quién la
    tocó—. Dos capas:
      1. GRAFO de relaciones (preciso): relaciones donde `destino_source` es la norma
         nombrada → traigo las cláusulas de la norma ORIGEN.
      2. FALLBACK léxico (recall): si el grafo no tiene nada (p. ej. 'reglamenta', que
         el extractor no captura), busco en OTROS documentos las cláusulas que
         mencionan el NÚMERO de la norma nombrada + un verbo modificatorio."""
    named = _named_norms(query, tenant)
    if not named:
        return []
    scope = set(tenant_scope(tenant))
    named_srcs = {s for s, _n in named}
    named_keys = {relaciones._num_key(n) for _s, n in named if relaciones._num_key(n)}

    # 1) GRAFO: origen de las relaciones cuyo DESTINO es la norma nombrada. Matcheo por
    #    source resuelto O por el número del destino_ref (robusto si el destino no está
    #    resuelto o si la norma tiene doc duplicado .htm/.html).
    origins: list[str] = []
    try:
        for r in relaciones.load():
            if getattr(r, "tenant", "") not in scope or r.estado == "rechazada":
                continue
            if r.origen_source in named_srcs:
                continue  # auto-referencia (la norma se cita a sí misma): no aporta
            dest_key = relaciones._num_key(relaciones._parse_ref(r.destino_ref)[1])
            if ((r.destino_source and r.destino_source in named_srcs)
                    or (dest_key and dest_key in named_keys)):
                if r.origen_source not in origins:
                    origins.append(r.origen_source)
    except Exception:  # noqa: BLE001 - sin grafo seguimos con el fallback léxico
        pass
    boost: list[RetrievedChunk] = []
    for src in origins:
        boost.extend(_modificatory_chunks(src, tenant, per_doc))

    # 2) FALLBACK léxico si el grafo no aportó (relaciones no capturadas, p. ej.
    #    'reglamenta'). Sólo números de ≥4 dígitos para no matchear de más (decretos
    #    cortos suelen resolverse por grafo/forward).
    if not boost:
        import corpus
        keys = [relaciones._num_key(n) for _s, n in named]
        keys = [k for k in keys if len(k) >= 4]
        if keys:
            scored: list[tuple[int, RetrievedChunk]] = []
            for c in corpus.load():
                if c.tenant not in scope or c.source in named_srcs:
                    continue
                stripped = c.text.replace(".", "").replace(" ", "")
                if not any(k in stripped for k in keys):
                    continue
                n = _modif_score(c.text)  # rankear: la cláusula operativa gana a la definición
                if n > 0:
                    scored.append((n, RetrievedChunk(
                        text=c.text, source=c.source,
                        page=int(getattr(c, "page", 0) or 0), distance=float("nan"),
                    )))
            scored.sort(key=lambda x: -x[0])
            boost = [rc for _n, rc in scored]
    return boost[: max(per_doc * 2, 4)]


# Verbos OPERATIVOS de una cláusula modificatoria (el corazón de "qué modifica X").
# OJO: "reglamentar" a secas es ruidoso — el texto lista "e) Sin reglamentar. f) Sin
# reglamentar..." (una tabla vacía, NO una modificación). Sólo contamos formas
# operativas reales; "sin reglamentar" se PENALIZA aparte.
# Sólo verbos OPERATIVOS (formas -se/-nse del articulado) — no el sustantivo
# "reglamentación"/"reglamentar" del preámbulo, que infla el score de los considerandos
# y le gana a la cláusula real. Así el ranking de chunks prioriza el articulado que
# EFECTIVAMENTE cambia/reglamenta (Reglaméntase, Modifícase, Incorpórase, Derógase...).
_MODIF_MARKERS = re.compile(
    r"(?:modif[ií]ca|sustit[uú]ye|incorpór[ao]|incorpora|derog[ao]|der[oó]ga|"
    r"reglam[eé]nta|reempl[aá]za)(?:n)?se\b"
    r"|apru[eé]base\s+la\s+reglamentaci[oó]n"
    r"|deja\s+sin\s+efecto",
    re.IGNORECASE,
)
# "sin reglamentar" es una TABLA vacía, no una cláusula → se resta del score.
_MODIF_NOISE = re.compile(r"sin\s+reglamentar", re.IGNORECASE)


def _modif_score(text: str) -> int:
    """Densidad de verbos modificatorios operativos, descontando el ruido de
    'sin reglamentar'. >0 ⇒ el chunk contiene cláusulas de cambio reales."""
    return len(_MODIF_MARKERS.findall(text)) - len(_MODIF_NOISE.findall(text))
# La consulta PIDE una relación (no una definición): ahí conviene traer las cláusulas
# modificatorias del doc, no los chunks query-nearest (que en estos frasings son débiles).
_REL_QUERY = re.compile(
    r"modif\w*|derog\w*|reglament\w*|sustit\w*|incorpor\w*|qu[eé]\s+normas|deja\s+sin\s+efecto",
    re.IGNORECASE,
)


def _modificatory_chunks(source: str, tenant: str, limit: int = 2) -> list[RetrievedChunk]:
    """Chunks del documento `source` MÁS densos en cláusulas modificatorias
    ('incorpórase el art. X al Anexo del Decreto 206...'). Se rankean por cantidad de
    verbos modificatorios: así una pregunta relacional recibe la LISTA de cambios, no un
    chunk cualquiera del decreto (que dejaba abstenerse hasta al 7B)."""
    import corpus

    scope = set(tenant_scope(tenant))
    scored: list[tuple[int, RetrievedChunk]] = []
    for c in corpus.load():
        if c.source == source and c.tenant in scope:
            n = _modif_score(c.text)  # verbos operativos menos ruido ("sin reglamentar")
            if n > 0:
                scored.append((n, RetrievedChunk(
                    text=c.text, source=c.source,
                    page=int(getattr(c, "page", 0) or 0), distance=float("nan"),
                )))
    scored.sort(key=lambda x: -x[0])
    return [rc for _n, rc in scored[:limit]]


# Cap al aporte del entity-boost al contexto. El boost es ADITIVO (extiende el
# presupuesto top_k, no lo pisa); este tope evita que una consulta que nombra varias
# normas/autoridad infle el contexto sin control.
_MAX_BOOST = 3


def _entity_boost_chunks(query: str, tenant: str, per_doc: int = 2) -> list[RetrievedChunk]:
    """Chunks de los documentos NOMBRADOS en la consulta, garantizados en el contexto.
    Una pregunta relacional ('¿qué modifica el Decreto 780?') no recupera el propio
    decreto porque éste cita el número de la norma MODIFICADA, no el suyo (BUG-2). Para
    esas consultas priorizamos las CLÁUSULAS MODIFICATORIAS del doc; siempre sumamos los
    chunks query-nearest como contexto general. Dedup por texto."""
    sources = _named_norm_sources(query, tenant)
    authorities = _authority_sources(query, tenant)
    # Jurisdicción nombrada (constitución nacional/provincial): ancla el doc correcto
    # cuando hay muchas constituciones casi idénticas. Se trata como una autoridad más.
    authorities = authorities + [s for s in _jurisdiction_sources(query, tenant)
                                 if s not in authorities]
    if not sources and not authorities:
        return []
    relational = bool(_REL_QUERY.search(query or ""))
    boost: list[RetrievedChunk] = []
    # REVERSA primero (más específica): normas que AFECTARON a la nombrada. Cierra
    # '¿qué modificó/reglamenta a la Ley X?', que el forward no puede contestar.
    if relational and sources:
        boost.extend(_reverse_relation_chunks(query, tenant, per_doc))
    for src in sources:
        # LÉXICO-EN-DOC primero: las consultas DEFINITORIAS/enumerativas ('qué se
        # entiende por datos sensibles', 'art. 5 casos sin consentimiento') fallaban
        # porque el vector-nearest DENTRO del doc sesga hacia la repetición del término
        # (régimen sancionatorio) y deja fuera la DEFINICIÓN (Art. 2). El léxico la sube.
        lex = retrieval.lexical_in_source(query, src, tenant=tenant)
        near = retrieval.retrieve(query, top_k=per_doc, tenant=tenant, source=src)
        if relational:
            boost.extend(_modificatory_chunks(src, tenant, per_doc) + lex + near)
        else:
            boost.extend(lex + near)
    # AUTORIDAD nombrada (AAIP, INAES, SSN...): traigo los chunks query-nearest de SUS
    # documentos (BUG-3). Un término genérico como "sanciones" empata con otros
    # regímenes; anclar por autoridad garantiza que entre el régimen correcto.
    for src in authorities:
        if src not in sources:
            boost.extend(
                retrieval.lexical_in_source(query, src, tenant=tenant)
                + retrieval.retrieve(query, top_k=per_doc, tenant=tenant, source=src)
            )
    seen: set[str] = set()
    out: list[RetrievedChunk] = []
    for c in boost:
        if c.text not in seen:
            seen.add(c.text)
            out.append(c)
    return out


def _retrieve_and_gate(
    question: str,
    top_k: int,
    max_distance: float,
    tenant: str,
    history: list[str] | None,
    source: str | None = None,
    materia: str | None = None,
    excluir_derogadas: bool = False,
) -> _Gate:
    """Recuperación + gate anti-alucinación. ÚNICA fuente de verdad del gate,
    compartida por answer_question (bloqueante) y answer_question_stream.

    Gate (Fix 3): si el MEJOR chunk vectorial tiene distancia coseno peor (mayor)
    que `max_distance`, se ABSTIENE sin llamar al LLM. El gate mira SOLO la
    distancia vectorial; BM25 no participa para no debilitar la abstención.

    `source` (opcional) ACOTA la consulta a un único documento (p. ej. la
    constitución de UNA provincia): clave con corpus multi-jurisdicción.

    `materia` (opcional) ACOTA a un área temática (p. ej. "ambiental"): como el
    vector store no conoce la materia, recuperamos un pool amplio y lo filtramos a
    los documentos de esa materia (resuelto desde el corpus).
    """
    # Gate ENTITY-AWARE (corre ANTES de recuperar): si la consulta nombra una norma,
    # código o jurisdicción ESPECÍFICA que no está en el corpus, abstenemos sin generar.
    # El gate por distancia no la distingue de un in_scope legítimo (se solapan) y el
    # 1.5B fabricaría mezclando verticales. Sólo dispara con una entidad nombrada y no
    # cubierta → no afecta a las consultas legítimas (0 falsos positivos medidos).
    reason = _uncovered_entity(question, tenant)
    if reason:
        log.info("abstencion entity-gate | tenant=%s | motivo=%s", tenant, reason)
        return _Gate(None, None, "abstencion", REFUSAL_PHRASE)

    # Modo conversacional: si hay historial, la RECUPERACIÓN usa los últimos turnos
    # + la pregunta (resuelve repreguntas como "¿y en ese caso?"). La GENERACIÓN
    # sigue usando la pregunta actual. La abstención no se relaja.
    retrieval_query = question
    if history:
        retrieval_query = (" ".join(history[-2:]) + " " + question).strip()

    # Vigencia por documento (del corpus): anota cada chunk con el estado de su norma
    # (alimenta el aviso al LLM, regla 4 bis) y, si excluir_derogadas, descarta las
    # derogadas ANTES del gate (así "solo vigente" abstiene si lo único relevante está
    # derogado, en vez de responder con baja relevancia).
    vmap = document_vigencias(tenant)

    def _vig(chs: list[RetrievedChunk]) -> list[RetrievedChunk]:
        for c in chs:
            c.vigencia = vmap.get(c.source, "vigente")
        return [c for c in chs if c.vigencia != "derogada"] if excluir_derogadas else chs

    if materia and not source:
        # Scope por MATERIA: el store filtra por DOCUMENTO (source), no por materia.
        # Un pool global filtrado a posteriori falla cuando la materia tiene pocos
        # documentos (los corpus grandes —constituciones— copan el pool y desplazan
        # a los chunks de la materia). Solución precisa: recuperar DENTRO de cada
        # documento de la materia (filtro server-side ya testeado) y mergear por
        # distancia. Las materias son curadas (pocos docs); cap defensivo por las dudas.
        allowed = sorted(s for s, m in document_materias(tenant).items() if m == materia)
        per = max(top_k, 8)
        pool: list[RetrievedChunk] = []
        for src in allowed[:30]:
            pool.extend(retrieval.retrieve(retrieval_query, top_k=per, tenant=tenant, source=src))
        vector_chunks = sorted(pool, key=lambda c: c.distance)
    else:
        # Candidatos vectoriales (pedimos algunos extra para alimentar la fusión).
        vector_chunks = retrieval.retrieve(retrieval_query, top_k=max(top_k, 8), tenant=tenant, source=source)
    if not vector_chunks:
        return _Gate(None, None, "sin_contexto", NO_CONTEXT_MSG)

    vector_chunks = _vig(vector_chunks)
    if not vector_chunks:
        # Había contexto relevante pero TODO derogado y se pidió excluir derogadas:
        # abstención determinística (no hay normativa vigente que responda).
        return _Gate(None, None, "abstencion", REFUSAL_PHRASE)

    best_distance = min(c.distance for c in vector_chunks)
    if best_distance > max_distance:
        return _Gate(None, best_distance, "abstencion", REFUSAL_PHRASE)

    if source or materia:
        # Consulta ACOTADA (a un documento o a una materia): el contexto vectorial ya
        # está filtrado a ese scope (y a vigencia); usamos eso directo (sin fusión
        # híbrida, que mira TODO el corpus del tenant y rompería el scope).
        chunks = vector_chunks[:top_k]
    else:
        # Contexto híbrido (vectorial + léxico). Si el backend soporta híbrido NATIVO
        # (pgvector: vector + full-text en un motor), lo usamos → elimina el BM25 en
        # RAM que no escala. Si no (Chroma), caemos al BM25-en-RAM clásico.
        store = retrieval.get_store()
        if hasattr(store, "hybrid_query"):
            chunks = retrieval._native_hybrid(store, retrieval_query, top_k, tenant)
        else:
            chunks = retrieval.hybrid_rerank(retrieval_query, vector_chunks, top_k=top_k, tenant=tenant)
        # El híbrido re-consulta el corpus → re-anotar vigencia y filtrar derogadas.
        chunks = _vig(chunks)
        # ENTITY-AWARE: si la consulta NOMBRA una norma del corpus y su documento no
        # quedó en el contexto, lo forzamos. Corre DESPUÉS del gate (no lo debilita:
        # el gate ya validó relevancia sobre el vector). Resuelve las preguntas
        # relacionales que abstenían pese a estar el documento indexado (BUG-2).
        boost = _vig(_entity_boost_chunks(retrieval_query, tenant))
        if boost:
            # Dedup por TEXTO (no por source): si el rerank ya trajo OTRO chunk del
            # mismo documento (uno inútil), igual queremos inyectar la cláusula
            # modificatoria concreta. Dedup por source la bloquearía y el LLM se
            # abstendría por falta del dato aunque el doc esté "presente".
            have = {c.text for c in chunks}
            fresh = [b for b in boost if b.text not in have]
            if fresh:
                # ADITIVO, no destructivo: el boost SUMA su contexto (definición,
                # enumeración, cláusula modificatoria) SIN expulsar los chunks que el
                # híbrido ya trajo. Con top_k chico, prepender y truncar a top_k
                # desplazaba el chunk que RESPONDÍA (regresión medida: "objeto de la
                # ley" perdía el Art. 1 con la intimidad). Extendemos el presupuesto
                # por el aporte del boost, con un cap defensivo.
                fresh = fresh[:_MAX_BOOST]
                chunks = fresh + chunks[:top_k]
        if not chunks:
            return _Gate(None, best_distance, "abstencion", REFUSAL_PHRASE)
    return _Gate(chunks, best_distance, "ok", None)


def _vigencia_warning(chunks: list[RetrievedChunk]) -> str:
    """Aviso DETERMINÍSTICO (no depende del LLM) que se antepone a la respuesta cuando
    las fuentes citadas incluyen normativa no vigente. Para algo legalmente sensible no
    confiamos en que un modelo chico (1.5B) cumpla la instrucción: lo resolvemos acá."""
    estados = {getattr(c, "vigencia", "vigente") for c in (chunks or [])}
    derog, modif = "derogada" in estados, "modificada" in estados
    if not derog and not modif:
        return ""
    if derog and modif:
        que = "DEROGADA y MODIFICADA"
    elif derog:
        que = "DEROGADA"
    else:
        que = "MODIFICADA"
    return (f"⚠️ Atención: esta respuesta cita normativa {que} (no necesariamente "
            f"vigente). Verificá el estado de la norma antes de aplicarla.\n\n")


def _scope_key(question: str, source: str | None, materia: str | None,
               excluir_derogadas: bool = False) -> str:
    """Clave de cache que separa por scope (documento y/o materia y/o filtro de
    derogadas) para no mezclar la respuesta acotada con la global."""
    prefijo = "V\x02" if excluir_derogadas else ""  # "solo vigente" cachea aparte
    if not source and not materia and not excluir_derogadas:
        return question
    return prefijo + (source or "") + "\x01" + (materia or "") + "\x00" + question


def answer_question(
    question: str,
    top_k: int = TOP_K,
    max_distance: float = MAX_DISTANCE,
    tenant: str | None = None,
    history: list[str] | None = None,
    source: str | None = None,
    materia: str | None = None,
    excluir_derogadas: bool = False,
) -> Answer:
    """Capa de cache sobre el pipeline. Las consultas repetidas (mismo tenant, misma
    pregunta) se sirven INSTANTÁNEAS desde memoria, sin tocar el LLM. El modo
    conversacional (con historial) NO se cachea: la respuesta depende del hilo."""
    tenant = tenant or TENANT
    if history:
        return _answer_question_uncached(question, top_k, max_distance, tenant, history, source, materia, excluir_derogadas)
    ckey = _scope_key(question, source, materia, excluir_derogadas)  # el scope cachea aparte
    hit = cache.get(tenant, ckey)
    if hit is not None:
        return hit
    ans = _answer_question_uncached(question, top_k, max_distance, tenant, None, source, materia, excluir_derogadas)
    # NO cachear abstenciones: una abstención transitoria (flaky del LLM) o de un estado
    # viejo se "pegaría" por todo el TTL y el showcase serviría esa basura al re-clickear.
    if not is_refusal(ans.text):
        cache.put(tenant, ckey, ans)
    return ans


def _answer_question_uncached(
    question: str,
    top_k: int = TOP_K,
    max_distance: float = MAX_DISTANCE,
    tenant: str | None = None,
    history: list[str] | None = None,
    source: str | None = None,
    materia: str | None = None,
    excluir_derogadas: bool = False,
) -> Answer:
    """Pipeline completo: recuperar contexto y generar respuesta citada.

    Gate anti-alucinación (Fix 3): si el MEJOR chunk recuperado tiene una
    distancia coseno peor (mayor) que `max_distance`, el sistema se ABSTIENE
    sin llamar al LLM. Las preguntas fuera de los documentos (trampas) recuperan
    chunks de baja relevancia, así que este corte las rechaza directamente.

    `tenant` (default RAG_TENANT) aísla la recuperación: sólo ve documentos de
    ese organismo/área.
    """
    tenant = tenant or TENANT
    t0 = time.perf_counter()
    q = logging_setup.redact_query(question)  # seguro por defecto (sin PII)

    def ms() -> int:
        return int((time.perf_counter() - t0) * 1000)

    gate = _retrieve_and_gate(question, top_k, max_distance, tenant, history, source, materia, excluir_derogadas)
    if gate.reason == "sin_contexto":
        logging_setup.event(log, "sin_contexto", level=logging.WARNING, tenant=tenant, q=q)
        return Answer(text=gate.text, sources=[])
    if gate.reason == "abstencion":
        # Relevancia insuficiente: abstención determinística, sin LLM.
        logging_setup.event(
            log, "abstencion", tenant=tenant, q=q,
            dist=_round4(gate.best_distance), umbral=max_distance, latency_ms=ms(),
        )
        return Answer(text=gate.text, sources=[])

    text = generation.generate_answer(question, gate.chunks)
    if is_refusal(text):
        # El gate dejó pasar contexto pero el LLM SE ABSTUVO (el dato puntual no
        # estaba). Una abstención NO debe traer citas → fuentes vacías (coherencia).
        logging_setup.event(
            log, "abstencion_llm", tenant=tenant, q=q,
            dist=_round4(gate.best_distance), latency_ms=ms(),
        )
        return Answer(text=text, sources=[])
    if groundingguard.guard_enabled():
        verdict = groundingguard.check_answer(text, gate.chunks, question)
        if not verdict.grounded:
            # La respuesta AFIRMA un número/entidad que NO está en el contexto
            # recuperado → sospecha de fabricación (contexto parcial). Abstenerse
            # en vez de arriesgar un dato inventado. OPT-IN (RAG_GUARD).
            logging_setup.event(
                log, "abstencion_guard", level=logging.WARNING, tenant=tenant, q=q,
                dist=_round4(gate.best_distance), latency_ms=ms(),
                nums=verdict.ungrounded_numbers, ents=verdict.ungrounded_entities,
            )
            return Answer(text=REFUSAL_PHRASE, sources=[])

    if verifier.verifier_enabled() and not verifier.verify_grounded(text, gate.chunks, question):
        # Verificador semántico (modo estricto, opt-in RAG_VERIFY): el LLM juzga que la
        # respuesta afirma algo NO respaldado por el contexto → abstener. Caza fabricación
        # semántica y número-coincidente que la guarda numérica no ve. Suma latencia (2x).
        logging_setup.event(
            log, "abstencion_verify", level=logging.WARNING, tenant=tenant, q=q,
            dist=_round4(gate.best_distance), latency_ms=ms(),
        )
        return Answer(text=REFUSAL_PHRASE, sources=[])

    logging_setup.event(
        log, "respuesta", tenant=tenant, q=q,
        dist=_round4(gate.best_distance), latency_ms=ms(), n_fuentes=len(gate.chunks),
        fuentes=[f"{c.source} p{c.page}" for c in gate.chunks],
    )
    return Answer(text=_vigencia_warning(gate.chunks) + text, sources=gate.chunks)


@dataclass
class StreamedAnswer:
    """Acumulador que llena answer_question_stream mientras streamea.

    `text` es el texto final y `sources` las fuentes ya resueltas por el gate
    (vacías si hubo abstención). Quedan disponibles recién cuando el generador se
    agota (la UI ya terminó de renderizar el texto)."""

    text: str = ""
    sources: list[RetrievedChunk] = field(default_factory=list)


def answer_question_stream(
    question: str,
    top_k: int = TOP_K,
    max_distance: float = MAX_DISTANCE,
    tenant: str | None = None,
    history: list[str] | None = None,
    source: str | None = None,
    materia: str | None = None,
    excluir_derogadas: bool = False,
    out: StreamedAnswer | None = None,
):
    """Versión streaming de answer_question: PRODUCE el texto en fragmentos.

    Respeta el MISMO gate (vía `_retrieve_and_gate`): la abstención determinística
    (sin contexto / distancia) se emite al instante sin llamar al LLM, y la
    abstención del LLM se detecta sobre el texto ACUMULADO (si se abstuvo, no se
    citan fuentes — misma coherencia que el camino bloqueante).

    Si se pasa `out` (StreamedAnswer), al agotarse el generador deja ahí el texto
    final y las fuentes resueltas (para mostrar las fuentes recién al terminar).
    """
    tenant = tenant or TENANT
    ckey = _scope_key(question, source, materia, excluir_derogadas)  # el scope cachea aparte
    # Cache hit (modo NO conversacional): respuesta instantánea, sin tocar el LLM.
    if not history:
        hit = cache.get(tenant, ckey)
        if hit is not None:
            if out is not None:
                out.text, out.sources = hit.text, hit.sources
            yield hit.text
            return
    t0 = time.perf_counter()
    q = logging_setup.redact_query(question)  # seguro por defecto (sin PII)

    def ms() -> int:
        return int((time.perf_counter() - t0) * 1000)

    gate = _retrieve_and_gate(question, top_k, max_distance, tenant, history, source, materia, excluir_derogadas)
    if gate.reason == "sin_contexto":
        logging_setup.event(log, "sin_contexto", level=logging.WARNING, tenant=tenant, q=q)
        if out is not None:
            out.text, out.sources = gate.text, []
        yield gate.text          # NO cachear abstenciones (ver answer_question)
        return
    if gate.reason == "abstencion":
        logging_setup.event(
            log, "abstencion", tenant=tenant, q=q,
            dist=_round4(gate.best_distance), umbral=max_distance, latency_ms=ms(),
        )
        if out is not None:
            out.text, out.sources = gate.text, []
        yield gate.text          # NO cachear abstenciones
        return

    parts: list[str] = []
    for piece in generation.generate_answer_stream(question, gate.chunks):
        parts.append(piece)
        yield piece
    text = "".join(parts).strip()

    if is_refusal(text):
        logging_setup.event(
            log, "abstencion_llm", tenant=tenant, q=q,
            dist=_round4(gate.best_distance), latency_ms=ms(),
        )
        if out is not None:
            out.text, out.sources = text, []
        return                   # NO cachear abstenciones
    logging_setup.event(
        log, "respuesta", tenant=tenant, q=q,
        dist=_round4(gate.best_distance), latency_ms=ms(), n_fuentes=len(gate.chunks),
        fuentes=[f"{c.source} p{c.page}" for c in gate.chunks],
    )
    if out is not None:
        # Aviso determinístico en el texto final (cache/API/export). El live stream ya
        # muestra el banner de vigencia de la UI; acá garantizamos el texto persistido.
        out.text, out.sources = _vigencia_warning(gate.chunks) + text, gate.chunks
    if not history:
        cache.put(tenant, ckey, Answer(text=text, sources=gate.chunks))


def summarize(
    topic: str,
    top_k: int = TOP_K,
    max_distance: float = MAX_DISTANCE,
    tenant: str | None = None,
    source: str | None = None,
) -> Answer:
    """Resumen citado de lo que la normativa dice sobre `topic` (add-on).

    Mismo gate anti-alucinación que answer_question (abstención si no hay contexto
    relevante) y misma disciplina de citación, con SUMMARY_SYSTEM para sintetizar.

    `source` (opcional) ACOTA el resumen a un único documento — clave cuando un doc
    GIGANTE de otro vertical (p. ej. el RGAA de seguros, 3669 chunks) copa el pool y
    tapa la norma específica del tema (medido: 'prevención de lavado de activos' traía
    el reglamento de seguros y el modelo abstenía). Con source sale del doc correcto.
    """
    tenant = tenant or TENANT
    # Cache con namespace propio ("resumen\x00…") para no colisionar con una consulta
    # normal del mismo texto; el source (si hay) cachea aparte. El resumen del mismo
    # tema se sirve instantáneo (clave del prewarm de los showcases de resumen).
    ckey = "resumen\x00" + (source + "\x00" if source else "") + topic
    hit = cache.get(tenant, ckey)
    if hit is not None:
        return hit
    vector_chunks = retrieval.retrieve(topic, top_k=max(top_k, 8), tenant=tenant, source=source)
    if not vector_chunks or min(c.distance for c in vector_chunks) > max_distance:
        return Answer(text=REFUSAL_PHRASE, sources=[])   # abstención: NO se cachea
    if source:
        # Scopeado: los chunks vectoriales YA vienen del doc correcto; no globalizamos
        # con el híbrido (que ignora el source y re-traería el pool global gigante).
        chunks = vector_chunks[:top_k]
    else:
        store = retrieval.get_store()
        if hasattr(store, "hybrid_query"):
            chunks = retrieval._native_hybrid(store, topic, top_k, tenant)
        else:
            chunks = retrieval.hybrid_rerank(topic, vector_chunks, top_k=top_k, tenant=tenant)
    text = generation.generate_answer(topic, chunks, system=SUMMARY_SYSTEM)
    # Coherencia: si el modelo se abstuvo, no citamos fuentes.
    ans = Answer(text=text, sources=[] if is_refusal(text) else chunks)
    if not is_refusal(text):     # NO cachear abstenciones (ver answer_question)
        cache.put(tenant, ckey, ans)
    return ans
