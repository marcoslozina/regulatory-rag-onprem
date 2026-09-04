"""Abstracción de vector store (Fase 2.1).

Desacopla la recuperación del backend concreto detrás de la interfaz
`VectorStore`. Hoy: `ChromaVectorStore` (embebido o servidor HTTP). La costura
permite sumar un adapter pgvector/Qdrant con HÍBRIDO NATIVO (vectorial + léxico
en un solo motor) cuando el corpus pase de decenas de miles de chunks y el
BM25-en-RAM deje de escalar. Seleccionable por `RAG_VECTOR_STORE` (default
'chroma').

Este módulo NO importa rag.py (evita ciclo): rag construye el store y le pasa la
colección. El parámetro `where` de `query()` deja lista la Fase 2.2 (filtrado por
tenant/rol) sin tener que reabrir la interfaz.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class QueryHit:
    """Un resultado de búsqueda vectorial, agnóstico del backend."""

    document: str
    metadata: dict
    distance: float


def _load_synonym_groups(path: Path | None = None) -> list[frozenset[str]]:
    """Carga `sinonimos.yaml` ({sigla: [nombre completo, ...]}) como grupos de
    términos equivalentes (sigla ↔ nombre completo, ambos verificados contra el
    corpus real). Archivo ausente/vacío → sin sinónimos, comportamiento previo
    intacto."""
    p = path or Path(__file__).with_name("sinonimos.yaml")
    if not p.exists():
        return []
    import yaml

    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    groups = []
    for canonical, aliases in data.items():
        group = {str(canonical).strip().lower()}
        for a in aliases or []:
            group.add(str(a).strip().lower())
        groups.append(frozenset(group))
    return groups


_SYNONYM_GROUPS: list[frozenset[str]] = _load_synonym_groups()

# Sólo los miembros de UNA palabra activan el lookup directo por término tokenizado
# (siglas: "aaip", "bcra", ...). Los alias multi-palabra (nombres completos) se
# detectan aparte, por frase completa (ver parse_search_query).
_SYNONYM_INDEX: dict[str, frozenset[str]] = {
    member: group
    for group in _SYNONYM_GROUPS
    for member in group
    if " " not in member
}


@dataclass
class SearchTerm:
    """Un término de `lexical_search` con sus modificadores (sintaxis tipo SAIJ):
    `+término` obligatorio, `-término` excluido, `término*` prefijo. Sin
    modificador: opcional (semántica OR entre sí, como el comportamiento previo)."""

    text: str
    required: bool = False
    excluded: bool = False
    prefix: bool = False

    @property
    def variants(self) -> frozenset[str]:
        """Grupo de sinónimos verificados (sinonimos.yaml) para este término, o
        sólo `{text}` si no hay sinónimo configurado. El operador +/-/* del
        término se preserva tal cual; sólo el TEXTO se expande a un OR interno
        (ej.: `+aaip` sigue siendo obligatorio, pero lo satisface "aaip" O el
        nombre completo de la Agencia de Acceso a la Información Pública)."""
        return _SYNONYM_INDEX.get(self.text, frozenset({self.text}))


_TERM_RE = re.compile(r"([+-]?)(\w+)(\*?)", re.UNICODE)


def parse_search_query(query_text: str) -> list[SearchTerm]:
    """Parsea operadores booleanos básicos de una query de búsqueda exhaustiva.
    Ignora tokens de <=2 caracteres, igual que el tokenizador previo (sin
    operadores). El signo +/- sólo cuenta pegado al término (sin espacio).

    Además detecta sinónimos en las DOS direcciones (sinonimos.yaml):
    - sigla → nombre completo: vía `SearchTerm.variants` (lazy, ver arriba),
      aplica a cualquier término tokenizado que sea exactamente una sigla.
    - nombre completo → sigla: si la query completa contiene literalmente la
      frase de un nombre completo, se suma la sigla como término OPCIONAL
      extra (boost de descubrimiento, no hereda +/-/* de la frase original).
    """
    text = query_text or ""
    terms: list[SearchTerm] = []
    seen: set[str] = set()
    for sign, word, star in _TERM_RE.findall(text):
        if len(word) <= 2:
            continue
        w = word.lower()
        terms.append(
            SearchTerm(
                text=w,
                required=(sign == "+"),
                excluded=(sign == "-"),
                prefix=bool(star),
            )
        )
        seen.add(w)

    low = text.lower()
    for group in _SYNONYM_GROUPS:
        phrase_aliases = [m for m in group if " " in m]
        if not phrase_aliases or not any(alias in low for alias in phrase_aliases):
            continue
        for variant in group:
            if " " not in variant and variant not in seen:
                terms.append(SearchTerm(text=variant))
                seen.add(variant)
    return terms


class VectorStore(Protocol):
    """Contrato que debe cumplir cualquier backend de vector store."""

    def count(self) -> int: ...
    def ids(self) -> list[str]: ...
    def query(
        self, embedding: list[float], top_k: int, where: dict | None = None
    ) -> list[QueryHit]: ...
    def all_records(self) -> tuple[list[str], list[str], list[dict]]: ...
    def upsert(self, ids, documents, embeddings, metadatas) -> None: ...
    def clear(self) -> None: ...  # vacía TODO el índice (para --reset, agnóstico del backend)
    def delete_source(self, source: str, tenant: str = "default") -> None: ...  # borra un documento
    def lexical_search(
        self, query_text: str, top_k: int = 200, where: dict | None = None
    ) -> list[QueryHit]: ...  # búsqueda EXHAUSTIVA léxica (todas las menciones); distance = score


def _chroma_where(where):
    """Convierte un filtro plano {k:v} al formato de Chroma. Con 2+ claves usa
    $and (Chroma no acepta varias claves top-level). Ignora valores None.

    Un valor lista/tupla/set se traduce a `$in` (p. ej. tenant base + privado del
    organismo: {"tenant": ["default", "acme"]} → {"tenant": {"$in": [...]}})."""
    def _wrap(v):
        return {"$in": list(v)} if isinstance(v, (list, tuple, set)) else v
    items = [(k, _wrap(v)) for k, v in (where or {}).items() if v is not None]
    if not items:
        return None
    if len(items) == 1:
        return {items[0][0]: items[0][1]}
    return {"$and": [{k: v} for k, v in items]}


class ChromaVectorStore:
    """Adapter sobre una colección de ChromaDB (embebida o HTTP)."""

    def __init__(self, collection):
        self._c = collection

    def count(self) -> int:
        return self._c.count()

    def ids(self) -> list[str]:
        # Sólo ids: barato, para la firma de invalidación del cache BM25.
        return self._c.get(include=[]).get("ids") or []

    def query(self, embedding, top_k, where=None):
        res = self._c.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=_chroma_where(where),
            include=["documents", "metadatas", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        return [
            QueryHit(document=d, metadata=(m or {}), distance=float(dist))
            for d, m, dist in zip(docs, metas, dists)
        ]

    def all_records(self):
        data = self._c.get(include=["documents", "metadatas"])
        return (
            data.get("ids") or [],
            data.get("documents") or [],
            data.get("metadatas") or [],
        )

    def upsert(self, ids, documents, embeddings, metadatas) -> None:
        self._c.upsert(
            ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas
        )

    def clear(self) -> None:
        # Borra todos los documentos (mantiene la colección). Idempotente.
        existing = self.ids()
        if existing:
            self._c.delete(ids=existing)

    def delete_source(self, source: str, tenant: str = "default") -> None:
        # Borra todos los chunks de un documento (source) del tenant dado.
        self._c.delete(where={"$and": [{"source": source}, {"tenant": tenant}]})

    def lexical_search(self, query_text, top_k=200, where=None):
        # Fallback léxico para Chroma (sin FTS nativo): escaneo por término sobre
        # todos los registros. Para el corpus de un organismo es suficiente; a gran
        # escala, el backend pgvector usa tsvector nativo.
        #
        # `.count()` es substring, no palabra exacta → ya se comporta como prefijo
        # ("banc" ya matchea "banco"/"bancos"): el modificador `*` no necesita lógica
        # aparte acá, `parse_search_query` ya lo deja sin la '*' en `.text`.
        #
        # Cada término puede expandirse a un GRUPO de variantes (sigla ↔ nombre
        # completo, ver `SearchTerm.variants` / sinonimos.yaml) — el conteo suma/
        # exige OR internamente entre las variantes del mismo término.
        ids, docs, metas = self.all_records()
        parsed = parse_search_query(query_text)
        required = [t for t in parsed if t.required]
        excluded = [t for t in parsed if t.excluded]
        optional = [t for t in parsed if not t.required and not t.excluded]
        if not required and not optional:
            return []  # sólo exclusiones: no hay nada positivo que matchear
        tenant = (where or {}).get("tenant")
        # tenant puede ser str (uno) o lista/set (base + privado del organismo).
        allowed = (set(tenant) if isinstance(tenant, (list, tuple, set))
                   else ({tenant} if tenant is not None else None))
        # `source` (opcional): acota el léxico a UN documento (entity-boost definicional).
        source = (where or {}).get("source")
        hits = []
        for doc, meta in zip(docs, metas):
            if allowed is not None and (meta or {}).get("tenant", "default") not in allowed:
                continue
            if source is not None and (meta or {}).get("source") != source:
                continue
            low = doc.lower()

            def _hits(term):
                return sum(low.count(v) for v in term.variants)

            if excluded and any(_hits(t) for t in excluded):
                continue
            if required and not all(_hits(t) for t in required):
                continue
            score = sum(_hits(t) for t in required + optional)
            if score:
                hits.append(QueryHit(document=doc, metadata=(meta or {}), distance=float(score)))
        hits.sort(key=lambda h: h.distance, reverse=True)
        return hits[:top_k]
