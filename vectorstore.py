"""Abstracción de vector store (Fase 2.1).

Desacopla la recuperación del backend concreto detrás de la interfaz
`VectorStore`. Hoy: `pgvector_store.PgVectorStore` (Postgres, híbrido nativo).
La costura permite sumar otro adapter (p. ej. Qdrant). Seleccionable por
`RAG_VECTOR_STORE` (default 'pgvector').

Este módulo NO importa rag.py (evita ciclo). El parámetro `where` de `query()` deja lista la Fase 2.2 (filtrado por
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
