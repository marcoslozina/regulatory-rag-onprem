"""Chunking de documentos (capa de ingesta). Texto puro: sin store ni LLM.

Importa solo `ragconfig` (one-way) → sin imports circulares.
"""
from __future__ import annotations

import re

from ragconfig import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Divide texto en fragmentos con solapamiento, por ventana de caracteres.

    Estrategia simple y robusta: ventana deslizante sobre caracteres, ignorando
    fragmentos vacíos. El solapamiento preserva contexto entre chunks.
    """
    text = (text or "").strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser positivo")
    if overlap >= chunk_size:
        raise ValueError("overlap debe ser menor que chunk_size")

    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(text), step):
        fragment = text[start : start + chunk_size].strip()
        if fragment:
            chunks.append(fragment)
        if start + chunk_size >= len(text):
            break
    return chunks


# --- Chunking estructural (normativa argentina) -----------------------------
#
# La ventana ciega de caracteres (chunk_text) corta artículos a la mitad y
# mezcla el final de un artículo con el principio del siguiente. Para textos
# normativos —donde cada ARTÍCULO es la unidad de sentido— eso degrada la
# recuperación: el fragmento que define "cómo se compone el Congreso" puede
# quedar partido y nunca recuperarse entero.
#
# chunk_document corta PRIMERO por artículo (límite duro) y, si un artículo es
# más largo que chunk_size, lo sub-divide respetando límites de ORACIÓN (nunca
# a mitad de frase). Devuelve (texto_chunk, offset) para que la ingesta pueda
# atribuir la página de origen de cada chunk.

# Encabezados de artículo: "ARTICULO 9º", "Artículo 14 bis", "Art. 23.-",
# "ARTÍCULO 1.-". Anclado a inicio de línea (así sale del extractor de PDF).
# OJO: el ordinal "º/°/ª" es categoría Unicode "Lo" (cuenta como \w), así que sin
# contemplarlo el \b posterior FALLA y "Artículo 1º"–"9º" no se detectaban (los
# artículos más importantes). Por eso el `[º°ª]?` explícito tras el número.
_ARTICLE_HEADER_RE = re.compile(
    r"(?mi)^[ \t]*(?:art[íi]culo|art\.)\s*\.?\s*\d+[º°ª]?\s*(?:bis|ter|qu[áa]ter)?\b"
)

# Fin de oración: punto, punto y coma o dos puntos seguidos de espacio.
_SENTENCE_END_RE = re.compile(r"[.;:]\s+")


def _sentence_windows(
    text: str, chunk_size: int, overlap: int
) -> list[tuple[int, int]]:
    """Ventanas (start, end) que cortan en límites de oración, no de carácter.

    Empaqueta oraciones hasta llenar chunk_size sin pasarse; arrastra un
    solapamiento (retrocediendo a un inicio de oración) para preservar contexto.
    Si una sola oración excede chunk_size, corta duro como último recurso.
    """
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(text)]
    ends.append(len(text))

    windows: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        target = start + chunk_size
        end = None
        for e in ends:
            if start < e <= target:
                end = e
            elif e > target:
                break
        if end is None:  # ninguna oración entera entra: corte duro
            end = min(target, len(text))
        windows.append((start, end))
        if end >= len(text):
            break
        # Solapamiento: retroceder ~overlap y snap a un fin de oración previo.
        # Sólo solapamos si EXISTE un fin de oración real en la zona de
        # retroceso; si no, saltamos a `end` para garantizar progreso (evita
        # el crawl de a 1 carácter en bloques sin puntuación, p.ej. encabezados).
        back = end - overlap
        snap = None
        for e in ends:
            if start < e <= back:
                snap = e
            else:
                if e > back:
                    break
        start = snap if snap is not None else end
    return windows


def chunk_document(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[tuple[str, int]]:
    """Chunking estructural para normativa. Devuelve [(texto, offset)].

    `offset` es la posición (en caracteres) donde empieza el chunk dentro de
    `text`; la ingesta lo usa para atribuir la página de origen.

    Si el texto no tiene estructura de artículos reconocible (menos de 3
    encabezados), cae a la ventana de caracteres clásica (sin perder offset).
    """
    text = text or ""
    if not text.strip():
        return []

    headers = list(_ARTICLE_HEADER_RE.finditer(text))
    if len(headers) < 3:
        # No parece normativa estructurada: ventana ciega, pero con offset.
        out: list[tuple[str, int]] = []
        step = max(1, chunk_size - overlap)
        for start in range(0, len(text), step):
            frag = text[start : start + chunk_size]
            if frag.strip():
                lead = len(frag) - len(frag.lstrip())
                out.append((frag.strip(), start + lead))
            if start + chunk_size >= len(text):
                break
        return out

    # Segmentos = [preámbulo?] + un segmento por artículo (hasta el siguiente).
    starts = [h.start() for h in headers]
    segments: list[tuple[int, int]] = []
    if starts[0] > 0:
        segments.append((0, starts[0]))
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(text)
        segments.append((s, e))

    chunks: list[tuple[str, int]] = []
    for seg_start, seg_end in segments:
        seg = text[seg_start:seg_end]
        if not seg.strip():
            continue
        if len(seg) <= chunk_size:
            lead = len(seg) - len(seg.lstrip())
            chunks.append((seg.strip(), seg_start + lead))
        else:
            # Artículo más largo que chunk_size → sub-dividir por oraciones, pero
            # CADA continuación conserva el encabezado ("Artículo N (cont.)"): así
            # un fragmento recuperado nunca pierde a qué artículo pertenece (mejora
            # recuperación y cita). La primera pieza ya trae el encabezado.
            hdr = _ARTICLE_HEADER_RE.match(seg)
            header = hdr.group(0).strip() if hdr else ""
            for idx, (rel_s, rel_e) in enumerate(_sentence_windows(seg, chunk_size, overlap)):
                piece = seg[rel_s:rel_e]
                if not piece.strip():
                    continue
                lead = len(piece) - len(piece.lstrip())
                body = piece.strip()
                if idx > 0 and header and not _ARTICLE_HEADER_RE.match(body):
                    body = f"[{header} (cont.)] {body}"
                chunks.append((body, seg_start + rel_s + lead))
    return chunks


__all__ = ["chunk_text", "chunk_document"]
