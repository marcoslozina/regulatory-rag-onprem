"""Capa de RECUPERACIÓN: cliente/colección, embeddings, retrieve, búsqueda léxica
y fusión híbrida (BM25/RRF o híbrido nativo del backend).

Importa solo `ragconfig` (one-way) + los adaptadores (backends, vectorstore,
chromadb). No depende de generación ni del pipeline → sin imports circulares.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import chromadb

import backends
import vectorstore
from ragconfig import (
    CHROMA_DIR,
    CHROMA_HOST,
    CHROMA_PORT,
    COLLECTION_NAME,
    EMBED_MODEL,
    EMBED_QUERY_PREFIX,
    TENANT,
    TOP_K,
    OllamaUnavailableError,
    log,
    tenant_scope,
)

# --- Cliente ChromaDB (singleton perezoso) ----------------------------------

_client: chromadb.ClientAPI | None = None


def get_client() -> chromadb.ClientAPI:
    """Devuelve el cliente ChromaDB (singleton).

    Modo SERVIDOR si RAG_CHROMA_HOST está seteado (HttpClient contra un
    `chroma run`, con concurrencia); EMBEBIDO con PersistentClient en caso
    contrario (fallback de 1 proceso). En ambos modos: misma colección, mismos
    datos, misma distancia coseno → el gate de calidad no cambia.
    """
    global _client
    if _client is None:
        settings = chromadb.config.Settings(anonymized_telemetry=False)
        if CHROMA_HOST:
            _client = chromadb.HttpClient(
                host=CHROMA_HOST, port=CHROMA_PORT, settings=settings
            )
        else:
            _client = chromadb.PersistentClient(path=CHROMA_DIR, settings=settings)
    return _client


def get_collection() -> chromadb.Collection:
    """Devuelve (creando si hace falta) la colección de la normativa."""
    client = get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def active_vector_store() -> str:
    """Resuelve qué backend de vector store usar (DEFAULT INTELIGENTE).

    - Si `RAG_VECTOR_STORE` está seteado, manda eso (explícito).
    - Si no, y hay un Postgres configurado (`RAG_PG_DSN`) → **pgvector**
      (producción: más robusto, híbrido nativo, sin BM25-en-RAM).
    - Si no hay Postgres → **chroma** (demo/local, cero infra).

    Así producción usa pgvector por defecto y la demo sigue corriendo sin levantar
    una base. La recuperación usa SOLO la interfaz VectorStore, así swappear el
    motor no toca a `retrieve`/`hybrid_rerank`.
    """
    import os

    backend = os.environ.get("RAG_VECTOR_STORE", "").strip().lower()
    if backend:
        return backend
    return "pgvector" if os.environ.get("RAG_PG_DSN", "").strip() else "chroma"


def get_store() -> vectorstore.VectorStore:
    """Devuelve el VectorStore activo (ver `active_vector_store`)."""
    backend = active_vector_store()
    if backend == "chroma":
        return vectorstore.ChromaVectorStore(get_collection())
    if backend == "pgvector":
        import pgvector_store  # import perezoso: solo si se usa este backend

        return pgvector_store.PgVectorStore(dim=_embedding_dim())
    raise ValueError(f"RAG_VECTOR_STORE desconocido: '{backend}'")


def _embedding_dim() -> int:
    """Dimensión del modelo de embeddings (para crear la tabla pgvector)."""
    import os

    return int(os.environ.get("RAG_EMBED_DIM", "768"))  # nomic-embed-text = 768


# --- Embeddings (vía Ollama, local) -----------------------------------------


def embed_text(text: str, prefix: str = "") -> list[float]:
    """Embebe un único texto y devuelve su vector."""
    return embed_texts([text], prefix=prefix)[0]


def embed_texts(texts: list[str], prefix: str = "") -> list[list[float]]:
    """Embebe una lista de textos con nomic-embed-text vía Ollama.

    `prefix` es el prefijo de instrucción de tarea de nomic-embed-text
    (p.ej. 'search_document: ' o 'search_query: '). Se antepone a cada texto.

    Usa el endpoint BATCH (`/api/embed`, un solo round-trip para toda la lista):
    embeber N chunks de a uno serializa N llamadas de red y no escala (727 chunks
    = 727 round-trips). Si el servidor es viejo y no expone `/api/embed`, cae
    automáticamente al endpoint serial (`/api/embeddings`), preservando compat.

    Nota: `/api/embed` devuelve vectores NORMALIZADOS (norma 1) y `/api/embeddings`
    los devuelve sin normalizar; ambos apuntan en la MISMA dirección. Como la
    colección usa distancia coseno (invariante a la magnitud), las distancias y
    el gate de abstención (MAX_DISTANCE) no cambian. No requiere re-calibración.

    Lanza OllamaUnavailableError si el servidor no responde o falta el modelo.
    """
    if not texts:
        return []

    inputs = [f"{prefix}{text}" for text in texts]

    # Backend seleccionable (Fase 1.3): ollama por defecto, o un server con
    # batching (TEI) vía RAG_EMBED_BACKEND=openai. La lógica batch+fallback de
    # Ollama vive en backends._ollama_embed.
    try:
        return backends.embed(inputs, EMBED_MODEL)
    except backends.BackendError as exc:  # traducimos a un error de dominio
        log.error("fallo del backend de embeddings (modelo %s): %s", EMBED_MODEL, exc, exc_info=True)
        raise OllamaUnavailableError(
            "No se pudo obtener embeddings del backend de inferencia "
            f"(modelo '{EMBED_MODEL}'). Verificá que el backend esté disponible "
            "(ejecutá ./setup.sh)."
        ) from exc


@dataclass
class RetrievedChunk:
    """Un fragmento recuperado con su metadata de origen."""

    text: str
    source: str
    page: int
    distance: float
    # Estado de la norma de origen (vigente | derogada | modificada). Lo anota rag
    # desde el corpus tras recuperar: alimenta el aviso al LLM y el filtro de derogadas.
    vigencia: str = "vigente"


def retrieve(
    question: str, top_k: int = TOP_K, tenant: str | None = None, source: str | None = None
) -> list[RetrievedChunk]:
    """Recupera los top_k chunks más relevantes para la pregunta (vía VectorStore).

    Filtra por `tenant` (default RAG_TENANT): sólo recupera chunks de ese
    organismo/área. Es la mitad vectorial del aislamiento multi-tenant; la léxica
    (BM25) se filtra en `hybrid_rerank`. `source` (opcional) acota la consulta a un
    único documento — clave con corpus multi-jurisdicción (p. ej. solo la
    constitución de una provincia).
    """
    store = get_store()
    if store.count() == 0:
        return []

    query_vector = embed_text(question, prefix=EMBED_QUERY_PREFIX)
    where = {"tenant": tenant_scope(tenant)}  # organismo + base compartida
    if source:
        where["source"] = source
    hits = store.query(query_vector, top_k, where=where)
    return [
        RetrievedChunk(
            text=h.document,
            source=str(h.metadata.get("source", "desconocido")),
            page=int(h.metadata.get("page", 0)),
            distance=h.distance,
        )
        for h in hits
    ]


def search_documents(
    query: str, limit: int = 50, tenant: str | None = None
) -> list[RetrievedChunk]:
    """Búsqueda EXHAUSTIVA léxica: TODAS las menciones de `query` (no top-K, sin LLM
    ni gate). Responde "listame todos los artículos que mencionan X". En `distance`
    va el SCORE léxico (mayor = más relevante), no la distancia vectorial. Filtra por
    tenant. Sin generación → sin riesgo de alucinación: es listado de ocurrencias.
    """
    store = get_store()
    if store.count() == 0:
        return []
    hits = store.lexical_search(query, top_k=limit, where={"tenant": tenant_scope(tenant)})
    return [
        RetrievedChunk(
            text=h.document,
            source=str(h.metadata.get("source", "desconocido")),
            page=int(h.metadata.get("page", 0)),
            distance=h.distance,
        )
        for h in hits
    ]


# Stopwords ES + tokens de REFERENCIA NORMATIVA. La query léxica cae en dos trampas:
# (1) los conectores ("según", "qué", "en") no discriminan; (2) la referencia a la
# propia norma ("Ley 25.326", "Artículo 5") es RUIDO —ya resolvimos la norma a un
# `source`, así que esos tokens sólo empatan con la portada/índice del doc—. Sacarlos
# deja los términos de CONTENIDO ("datos sensibles", "consentimiento"), que es donde
# vive la definición/enumeración buscada. Backend-agnóstico (chroma y pgvector).
_LEX_STOP = set(
    "a al algo ante bajo cabe con contra de del desde durante en entre hacia hasta "
    "mediante para por según segun sin so sobre tras y o u e ni que qué cual cuál "
    "cuales cuáles quien quién como cómo cuando cuándo donde dónde el la lo los las "
    "un una unos unas su sus se le les me te nos os es son ser está están este esta "
    "esto estos estas ese esa eso esos esas no si sí más mas muy ya cada caso casos "
    "entiende entienden establece dice ".split()
    + "ley leyes decreto decretos resolución resolucion resoluciones disposición "
    "disposicion artículo articulo art arts inciso incisos inc nº n°".split()
)


def _salient_terms(query: str) -> str:
    """Query reducida a términos de CONTENIDO: sin stopwords, sin referencia normativa,
    sin números sueltos. Vacía si no queda nada útil (→ el caller cae a vector-nearest)."""
    toks = re.findall(r"[a-záéíóúñ]+|\d+", (query or "").lower(), flags=re.UNICODE)
    return " ".join(t for t in toks if t not in _LEX_STOP and not t.isdigit() and len(t) > 2)


# Un término seguido —dentro de una ventana corta y sin punto de por medio— de dos
# puntos marca una DEFINICIÓN ("Datos sensibles: ...") o una ENUMERACIÓN ("...no será
# necesario el consentimiento cuando: a) b) c)"). Es el patrón que distingue el chunk
# que RESPONDE del que sólo MENCIONA el término (art. sancionatorio: "datos sensibles.").
_DEF_WINDOW = 30


def _definitional_score(text: str, terms: list[str]) -> int:
    """Cuántos términos salientes aparecen en un contexto DEFINITORIO/enumerativo
    (término … ':' dentro de una ventana corta, sin punto de por medio)."""
    low = (text or "").lower()
    return sum(
        1 for t in terms
        if re.search(re.escape(t) + r"[^.:]{0," + str(_DEF_WINDOW) + r"}:", low)
    )


def reranker_enabled() -> bool:
    """¿Está habilitado el re-ranker cross-encoder? OPT-IN por env: si no se setea,
    el comportamiento es idéntico al actual (cero cambio para la demo desplegada)."""
    import os

    return os.environ.get("RAG_RERANKER", "").strip().lower() in ("1", "true", "yes", "on")


def _rerank_pool_size() -> int:
    """Tamaño del POOL léxico que se manda al cross-encoder. Amplio a propósito: el
    chunk que responde rankea BAJO por léxico (validado: rank 5-36 dentro del doc),
    así que hay que darle recall al reranker. Tope según el batch del servicio TEI."""
    import os

    return int(os.environ.get("RAG_RERANK_POOL", "40"))


def _reranked_in_source(
    store, query: str, source: str, top_k: int, tenant: str | None
) -> list[RetrievedChunk] | None:
    """Pool léxico AMPLIO del doc nombrado, re-ordenado por el cross-encoder.

    Es el fix de "el chunk correcto EXISTE pero rankea bajo": ni el vector (nomic no
    lo trae ni en el top-50) ni la frecuencia léxica lo suben; el cross-encoder, que
    lee query+chunk juntos, sí. Devuelve None si el servicio de rerank NO está
    disponible → el caller DEGRADA a la heurística léxica (la respuesta no se rompe)."""
    pool = store.lexical_search(
        query,  # query natural completa (el cross-encoder la aprovecha; NO salient)
        top_k=_rerank_pool_size(),
        where={"tenant": tenant_scope(tenant), "source": source},
    )
    if not pool:
        return []
    try:
        scores = backends.rerank(query, [h.document for h in pool])
    except backends.BackendError as exc:
        log.warning("re-ranker no disponible, degrado a heurística léxica: %s", exc)
        return None
    order = sorted(range(len(pool)), key=lambda i: scores[i], reverse=True)
    chosen = order[:top_k]
    # NO perder la DEFINICIÓN que la heurística de dos-puntos sí cazaba: el cross-encoder
    # chico a veces la rankea fuera del top_k (MEDIDO: "datos sensibles" caía a rank 6 y
    # regresionaba un caso que YA andaba). Si hay un chunk claramente definitorio y quedó
    # afuera, lo anteponemos sin desalojar al reranker (conservamos top_k-1 de sus picks).
    # Así el reranker aporta los casos nuevos SIN pisar lo que la heurística resolvía.
    terms = _salient_terms(query).split()
    if terms:
        def_scores = [_definitional_score(pool[i].document, terms) for i in range(len(pool))]
        if any(def_scores):
            best_def = max(range(len(pool)), key=lambda i: (def_scores[i], -i))
            if best_def not in chosen:
                chosen = [best_def] + chosen[: top_k - 1]
    return [
        RetrievedChunk(
            text=pool[i].document,
            source=str(pool[i].metadata.get("source", "desconocido")),
            page=int(pool[i].metadata.get("page", 0) or 0),
            distance=float("nan"),  # score de rerank, no distancia vectorial
        )
        for i in chosen
    ]


def lexical_in_source(
    query: str, source: str, top_k: int = 3, tenant: str | None = None
) -> list[RetrievedChunk]:
    """Matches LÉXICOS acotados a UN documento (entity-boost definicional).

    La búsqueda vectorial dentro de un doc nombrado sesga hacia los chunks que
    REPITEN el término (p. ej. "datos sensibles" en el régimen sancionatorio) y
    deja fuera el que lo DEFINE (Art. 2). El léxico sobre los términos SALIENTES
    acerca el chunk correcto, pero el término DEFINIDO aparece UNA sola vez y el
    scoring por frecuencia (ts_rank de pgvector / conteo de Chroma) igual lo
    entierra bajo los que lo repiten. Por eso: traemos un POOL amplio y lo
    RE-RANKEAMOS priorizando los chunks definitorios/enumerativos (`_definitional_score`),
    con desempate por el rank léxico original. Si ninguno lo es, queda el orden léxico
    (sin efecto colateral en consultas no definitorias). Scoping por `source` en el
    backend (no post-filtro) → sin contaminación con otros regímenes.

    Si el re-ranker está habilitado (RAG_RERANKER), reemplaza la heurística de dos
    puntos por el cross-encoder sobre un pool más amplio (validado 4/4 en los casos
    que la heurística no cubría). Degrada a la heurística si el servicio no responde.
    """
    store = get_store()
    if store.count() == 0:
        return []
    if reranker_enabled():
        reranked = _reranked_in_source(store, query, source, top_k, tenant)
        if reranked is not None:
            return reranked
        # servicio caído → seguimos con la heurística def-score (degradación limpia)
    salient = _salient_terms(query)
    if not salient:
        return []
    terms = salient.split()
    pool = store.lexical_search(
        salient,
        top_k=max(top_k * 4, 12),
        where={"tenant": tenant_scope(tenant), "source": source},
    )
    ranked = sorted(
        enumerate(pool),
        key=lambda ih: (-_definitional_score(ih[1].document, terms), ih[0]),
    )
    return [
        RetrievedChunk(
            text=h.document,
            source=str(h.metadata.get("source", "desconocido")),
            page=int(h.metadata.get("page", 0) or 0),
            distance=float("nan"),  # score léxico, no distancia vectorial
        )
        for _, h in ranked[:top_k]
    ]


# --- Recuperación léxica (BM25) + fusión híbrida ----------------------------
#
# La búsqueda vectorial sola "diluye" términos legales puntuales que aparecen
# una sola vez dentro de un artículo largo (p. ej. la definición de "datos
# sensibles" del Art. 2: origen racial, opiniones políticas...). BM25 (léxico)
# rankea alto justamente esos términos EXACTOS. Fusionamos ambos rankings con
# Reciprocal Rank Fusion (RRF), que combina por posición sin necesidad de
# normalizar escalas heterogéneas (distancia coseno vs. score BM25).
#
# IMPORTANTE — el gate de abstención NO se toca: sigue mirando la distancia
# VECTORIAL (ver answer_question). BM25 sólo aporta/reordena contexto DESPUÉS
# de que el gate dejó pasar la consulta. Así las trampas mantienen 100% de
# abstención: una pregunta fuera de corpus jamás llega a la fusión.

_BM25_CACHE: dict = {}


def _tokenize(text: str) -> list[str]:
    """Tokenización simple para BM25: minúsculas y palabras (con acentos)."""
    return re.findall(r"\w+", (text or "").lower(), flags=re.UNICODE)


def _get_bm25(store):
    """Construye (y cachea) un índice BM25 sobre TODO el corpus indexado.

    El cache se invalida por CONTENIDO (firma de los ids), no solo por la
    cantidad de chunks: una re-ingesta que cambia documentos pero conserva el
    mismo total dejaría un BM25 obsoleto si nos fiáramos de count(). Traer solo
    los ids es barato; los documentos se traen únicamente al reconstruir.

    Nota de escala (Fase 2.1): este BM25 se reconstruye en RAM desde TODO el
    corpus → no escala más allá de decenas de miles de chunks. Cuando moleste, el
    híbrido pasa a ser nativo del backend (pgvector tsvector / Qdrant) y este
    camino se reemplaza por `store.hybrid_query`.
    """
    from rank_bm25 import BM25Okapi

    ids = store.ids()
    sig = (len(ids), hash(tuple(ids)))
    if _BM25_CACHE.get("bm25") is not None and _BM25_CACHE.get("sig") == sig:
        return _BM25_CACHE["bm25"], _BM25_CACHE["docs"], _BM25_CACHE["metas"]

    _ids, docs, metas = store.all_records()
    bm25 = BM25Okapi([_tokenize(d) for d in docs]) if docs else None
    _BM25_CACHE.update({"bm25": bm25, "docs": docs, "metas": metas, "sig": sig})
    return bm25, docs, metas


def hybrid_rerank(
    question: str,
    vector_chunks: list[RetrievedChunk],
    top_k: int = TOP_K,
    rrf_k: int = 60,
    tenant: str | None = None,
) -> list[RetrievedChunk]:
    """Fusiona el ranking vectorial con BM25 vía RRF y devuelve top_k chunks.

    El gate de abstención YA corrió sobre `vector_chunks`; acá sólo mejoramos
    el contexto que ve el LLM, incorporando los chunks léxicamente relevantes
    (términos exactos) que la búsqueda vectorial dejó fuera del top_k.

    AISLAMIENTO multi-tenant: el BM25 se arma sobre todo el corpus, así que acá
    DESCARTAMOS los matches léxicos cuyo `tenant` no esté en el scope de la consulta
    (organismo + base) —si no, un término exacto filtraría un documento privado de
    otro organismo.
    """
    allowed = set(tenant_scope(tenant))  # organismo + base compartida
    bm25, docs, metas = _get_bm25(get_store())

    scores: dict[str, float] = {}
    chunk_by_text: dict[str, RetrievedChunk] = {}

    # Aporte vectorial: ya viene ordenado por distancia (mejor primero).
    for rank, ch in enumerate(vector_chunks):
        scores[ch.text] = scores.get(ch.text, 0.0) + 1.0 / (rrf_k + rank)
        chunk_by_text[ch.text] = ch

    # Aporte léxico (BM25) sobre todo el corpus, filtrando por tenant.
    if bm25 is not None and docs:
        bm_scores = bm25.get_scores(_tokenize(question))
        top_lex = sorted(
            range(len(docs)), key=lambda i: bm_scores[i], reverse=True
        )[: max(top_k * 3, 12)]
        for rank, i in enumerate(top_lex):
            meta = metas[i] or {}
            if meta.get("tenant", "default") not in allowed:
                continue  # aislamiento: solo organismo + base, nunca otro tenant
            text = docs[i]
            scores[text] = scores.get(text, 0.0) + 1.0 / (rrf_k + rank)
            if text not in chunk_by_text:
                chunk_by_text[text] = RetrievedChunk(
                    text=text,
                    source=str(meta.get("source", "desconocido")),
                    page=int(meta.get("page", 0)),
                    # Distancia vectorial no disponible para un match sólo
                    # léxico; es informativa (el gate ya pasó por vector).
                    distance=float("nan"),
                )

    ranked = sorted(scores, key=lambda t: scores[t], reverse=True)
    return [chunk_by_text[t] for t in ranked[:top_k]]


def _native_hybrid(store, question: str, top_k: int, tenant: str) -> list[RetrievedChunk]:
    """Contexto vía el híbrido NATIVO del backend (pgvector: vector + full-text).

    Reemplaza el BM25-en-RAM: la fusión vectorial+léxica ocurre dentro del motor,
    filtrada por el scope (organismo + base). Sólo se usa si el store expone `hybrid_query`.
    """
    query_vector = embed_text(question, prefix=EMBED_QUERY_PREFIX)
    hits = store.hybrid_query(query_vector, question, top_k, where={"tenant": tenant_scope(tenant)})
    return [
        RetrievedChunk(
            text=h.document,
            source=str(h.metadata.get("source", "desconocido")),
            page=int(h.metadata.get("page", 0) or 0),
            distance=h.distance,
        )
        for h in hits
    ]


__all__ = [
    "get_client", "get_collection", "active_vector_store", "get_store",
    "embed_text", "embed_texts", "RetrievedChunk", "retrieve", "search_documents",
    "lexical_in_source", "hybrid_rerank", "reranker_enabled",
]
