"""Corpus store model-agnóstico (Fase 2.3) — la capa REUTILIZABLE de la ingesta.

Separa el trabajo CARO e independiente del modelo (parseo de PDFs → chunks +
metadata) de los embeddings (atados al modelo). Persistir los chunks acá permite:

  - **Reindex**: re-embeber con OTRO modelo sin re-parsear los PDFs (lo más caro).
  - **Export/import**: llevarse el corpus a otra instancia o vector store, portable
    y sin lock-in (clave para un organismo con mucha info).
  - **Idempotencia por hash de contenido**: re-ingestar no duplica; un documento
    que cambió sólo regenera lo que cambió.

Formato: JSON-lines (una línea por chunk), portable y diffeable. Ruta por
`RAG_CORPUS_STORE` (default ./corpus.jsonl). NO contiene embeddings: es la capa
agnóstica al modelo a propósito.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass


@dataclass
class Chunk:
    """Un fragmento del corpus, independiente de cualquier modelo de embedding."""

    id: str
    source: str
    page: int
    text: str
    content_hash: str
    tenant: str = "default"
    # Jurisdicción/categoría del documento: nacional | provincial | municipal | otro.
    # Default "otro" para retrocompatibilidad (chunks viejos sin el campo lo toman).
    nivel: str = "otro"
    # Estado de vigencia: vigente | derogada | modificada. Default "vigente"
    # (retrocompatible). Permite avisar cuando una respuesta cita normativa no vigente.
    vigencia: str = "vigente"
    # Materia / área temática (libre, p. ej. "ambiental", "laboral", "tributario",
    # "datos personales"). Default "general". Para filtrar/scopear por tema.
    materia: str = "general"
    # Subcategoría geográfica para docs provinciales/municipales. Default "" (no
    # aplica: un doc nacional no tiene provincia). `municipio` solo tiene sentido si
    # nivel=municipal. Permiten agrupar la UI: Municipal ▸ Provincia ▸ Municipio.
    provincia: str = ""
    municipio: str = ""
    # Linaje / trazabilidad de la fuente OFICIAL de la que se cargó el documento.
    # `fuente`: origen controlado (boletin_oficial | infoleg | sitio_organismo | otro).
    # `fuente_url`: link verificable a la fuente. Default "" (docs viejos sin declarar).
    # Para auditar que el corpus se construye de fuentes oficiales.
    fuente: str = ""
    fuente_url: str = ""
    # Año/versión de la norma (texto libre: "2000", "t.o. 1998", "reforma 2006").
    # Para que un abogado identifique rápido la versión. Default "" (no declarado).
    anio: str = ""
    # Identidad normativa: tipo (ley | decreto | resolución | ordenanza) y número.
    # Para resolver referencias del texto ("Ley 1234" → source) en la cascada de
    # vigencia. Default "" retrocompatible (chunks viejos sin declarar lo toman).
    tipo_norma: str = ""
    numero: str = ""


def content_hash(text: str) -> str:
    """Hash del contenido (sha256). Detecta si el texto de un chunk cambió."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_chunk(
    chunk_id: str, source: str, page: int, text: str,
    tenant: str = "default", nivel: str = "otro", vigencia: str = "vigente",
    materia: str = "general", provincia: str = "", municipio: str = "",
    fuente: str = "", fuente_url: str = "", anio: str = "",
    tipo_norma: str = "", numero: str = "",
) -> Chunk:
    return Chunk(
        id=chunk_id,
        source=source,
        page=page,
        text=text,
        content_hash=content_hash(text),
        tenant=tenant,
        nivel=nivel,
        vigencia=vigencia,
        materia=materia,
        provincia=provincia,
        municipio=municipio,
        fuente=fuente,
        fuente_url=fuente_url,
        anio=anio,
        tipo_norma=tipo_norma,
        numero=numero,
    )


def store_path() -> str:
    return os.environ.get("RAG_CORPUS_STORE", "corpus.jsonl")


def load(path: str | None = None) -> list[Chunk]:
    """Lee todos los chunks del corpus store (lista vacía si no existe)."""
    path = path or store_path()
    if not os.path.exists(path):
        return []
    out: list[Chunk] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(Chunk(**json.loads(line)))
    return out


def reconstruct_document(source: str, path: str | None = None,
                         allowed_tenants: set | None = None) -> str:
    """Reconstruye el TEXTO COMPLETO de un documento a partir de sus chunks (en orden de
    ingesta), quitando el solapamiento entre chunks consecutivos. Para la descarga: el
    corpus guarda texto chunkeado (con overlap), no el archivo original. `allowed_tenants`
    (si se pasa) limita a chunks de esos tenants — aislamiento en la descarga. Devuelve ""
    si el documento no está en el corpus o no es visible."""
    chunks = [c for c in load(path) if c.source == source
              and (allowed_tenants is None or c.tenant in allowed_tenants)]
    if not chunks:
        return ""
    try:
        from ragconfig import CHUNK_OVERLAP
        margen = int(CHUNK_OVERLAP) + 200
    except Exception:  # noqa: BLE001 - si no está la config, un margen razonable
        margen = 500
    out = chunks[0].text
    for c in chunks[1:]:
        nxt = c.text
        # Mayor sufijo de lo acumulado que sea prefijo del próximo chunk = el solapamiento.
        max_ov = min(len(out), len(nxt), margen)
        ov = 0
        for k in range(max_ov, 0, -1):
            if out[-k:] == nxt[:k]:
                ov = k
                break
        # Sin overlap detectable (chunks no contiguos): separá con salto de línea.
        out += (nxt[ov:] if ov else ("\n" + nxt))
    return out


def _pdf_safe(s) -> str:
    """Sanea para las core fonts de fpdf2 (latin-1): normaliza comillas/guiones/símbolos
    y descarta lo que no entra (los acentos del español SÍ entran en latin-1)."""
    repl = {"→": "->", "•": "-", "—": "-", "–": "-", "…": "...", "“": '"', "”": '"',
            "‘": "'", "’": "'", " ": " ", "\t": "  "}
    s = str(s)
    for k, v in repl.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "ignore").decode("latin-1")


def render_document_pdf(source: str, texto: str, *, titulo: str = "",
                        fuente: str = "", vigencia: str = "") -> bytes:
    """PDF legible y prolijo del texto de una norma (reconstruido del corpus). NO es el
    original: el corpus guarda texto extraído, no el archivo fuente. Emula un documento
    normativo — encabezado, artículos en negrita, cuerpo justificado. fpdf2 puro (air-gap).
    """
    import re as _re
    from fpdf import FPDF

    _NAVY = (23, 37, 84)
    _GRAY = (95, 95, 95)
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=18)
    pdf.set_margins(20, 18, 20)
    pdf.add_page()

    # Banda de encabezado con el nombre de la norma.
    pdf.set_fill_color(*_NAVY)
    pdf.rect(0, 0, pdf.w, 24, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(20, 6)
    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(pdf.w - 40, 6.5, _pdf_safe(titulo or source),
                   new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.set_y(28)

    # Metadatos + aviso de que es texto reconstruido (transparencia).
    meta = []
    if fuente:
        meta.append("Fuente oficial: " + fuente)
    if vigencia and vigencia != "vigente":
        meta.append("Vigencia: " + vigencia)
    meta.append("Texto reconstruido del corpus del organismo; el formato puede diferir del original.")
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(*_GRAY)
    pdf.multi_cell(0, 4.4, _pdf_safe(" · ".join(meta)), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    # Cuerpo: artículos con el prefijo en negrita, títulos/capítulos en negrita completa.
    _ART = _re.compile(r"^(ART[IÍ]CULO\s+[\dIVXLC]+\s*(?:bis|ter|qu[aá]ter)?\.?\-?)", _re.IGNORECASE)
    _HEAD = _re.compile(r"^(CAP[IÍ]TULO|T[IÍ]TULO|SECCI[OÓ]N|ANEXO|LEY\s+N|DECRETO|RESOLUCI[OÓ]N)\b", _re.IGNORECASE)
    for raw in texto.split("\n"):
        line = raw.strip()
        if not line:
            pdf.ln(2)
            continue
        m = _ART.match(line)
        if m:
            pdf.ln(1.5)
            prefix, rest = m.group(1), line[m.end(1):]
            pdf.set_font("Helvetica", "B", 10)
            pdf.write(5.1, _pdf_safe(prefix))
            pdf.set_font("Helvetica", "", 10)
            pdf.write(5.1, _pdf_safe(rest))
            pdf.ln(5.1)
        elif _HEAD.match(line) and len(line) < 90:
            pdf.ln(1.5)
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.multi_cell(0, 5.1, _pdf_safe(line), new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 5.1, _pdf_safe(line), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def _write_all(chunks: list[Chunk], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def upsert_source(source: str, chunks: list[Chunk], path: str | None = None) -> None:
    """Reemplaza TODOS los chunks de `source` por los nuevos (idempotente por doc).

    Así re-ingestar un documento que cambió no deja chunks viejos colgados aunque
    cambien las posiciones/ids; los de otros documentos no se tocan.
    """
    path = path or store_path()
    kept = [c for c in load(path) if c.source != source]
    kept.extend(chunks)
    _write_all(kept, path)


def remove_source(source: str, tenant: str | None = None, path: str | None = None) -> int:
    """Quita del corpus los chunks de `source` (acotado a `tenant` si se pasa).
    Devuelve cuántos quitó. Aislamiento de borrado: un organismo no borra del corpus
    el documento homónimo de otro tenant. `tenant=None` = todos (retrocompat)."""
    path = path or store_path()
    all_chunks = load(path)
    kept = [c for c in all_chunks
            if not (c.source == source and (tenant is None or c.tenant == tenant))]
    removed = len(all_chunks) - len(kept)
    if removed:
        _write_all(kept, path)
    return removed


def _update_matching(source: str, path: str | None, tenant: str | None, apply_fn) -> int:
    """Aplica `apply_fn(chunk)` a cada chunk de `source` (y `tenant`, si se pasa).
    Escribe solo si tocó algo. `tenant=None` = todos (retrocompat / CLI). Pasar el
    tenant ACOTA la mutación al dueño: un organismo no puede modificar un documento
    de otro tenant aunque comparta el nombre de archivo (aislamiento de escritura)."""
    path = path or store_path()
    chunks = load(path)
    n = 0
    for c in chunks:
        if c.source == source and (tenant is None or c.tenant == tenant):
            apply_fn(c)
            n += 1
    if n:
        _write_all(chunks, path)
    return n


def set_nivel(source: str, nivel: str, path: str | None = None, tenant: str | None = None) -> int:
    """Reasigna la jurisdicción (`nivel`) de los chunks de un documento. Devuelve
    cuántos actualizó.

    Mantiene el INVARIANTE geográfico: la subcategoría provincia/municipio solo
    aplica a provincial/municipal. Al recategorizar a nacional/otro se limpian
    ambas; al pasar a provincial se limpia municipio (provincia sí sigue valiendo).
    Así no quedan datos huérfanos invisibles en el corpus."""
    def _apply(c):
        c.nivel = nivel
        if nivel not in ("provincial", "municipal"):
            c.provincia = ""
            c.municipio = ""
        elif nivel == "provincial":
            c.municipio = ""
    return _update_matching(source, path, tenant, _apply)


def niveles(path: str | None = None) -> dict[str, str]:
    """Mapa source → nivel (toma el nivel del primer chunk de cada documento)."""
    out: dict[str, str] = {}
    for c in load(path):
        out.setdefault(c.source, c.nivel)
    return out


def set_vigencia(source: str, vigencia: str, path: str | None = None, tenant: str | None = None) -> int:
    """Reasigna el estado de vigencia de los chunks de un documento (acotado a tenant)."""
    return _update_matching(source, path, tenant, lambda c: setattr(c, "vigencia", vigencia))


def vigencias(path: str | None = None) -> dict[str, str]:
    """Mapa source → vigencia (del primer chunk de cada documento)."""
    out: dict[str, str] = {}
    for c in load(path):
        out.setdefault(c.source, getattr(c, "vigencia", "vigente"))
    return out


def set_materia(source: str, materia: str, path: str | None = None, tenant: str | None = None) -> int:
    """Reasigna la materia/área temática de los chunks de un documento (acotado a tenant)."""
    return _update_matching(source, path, tenant, lambda c: setattr(c, "materia", materia))


def set_anio(source: str, anio: str, path: str | None = None, tenant: str | None = None) -> int:
    """Reasigna el año/versión de los chunks de un documento (acotado a tenant)."""
    return _update_matching(source, path, tenant, lambda c: setattr(c, "anio", anio))


def set_tipo_norma(source: str, tipo_norma: str, path: str | None = None, tenant: str | None = None) -> int:
    """Reasigna el tipo de norma (ley | decreto | resolución | ordenanza) del documento (acotado a tenant)."""
    return _update_matching(source, path, tenant, lambda c: setattr(c, "tipo_norma", tipo_norma))


def set_numero(source: str, numero: str, path: str | None = None, tenant: str | None = None) -> int:
    """Reasigna el número normativo de los chunks de un documento (acotado a tenant)."""
    return _update_matching(source, path, tenant, lambda c: setattr(c, "numero", numero))


def materias(path: str | None = None) -> dict[str, str]:
    """Mapa source → materia (del primer chunk de cada documento)."""
    out: dict[str, str] = {}
    for c in load(path):
        out.setdefault(c.source, getattr(c, "materia", "general"))
    return out


def set_provincia(source: str, provincia: str, path: str | None = None, tenant: str | None = None) -> int:
    """Reasigna la provincia de los chunks de un documento (prov/municipal, acotado a tenant)."""
    return _update_matching(source, path, tenant, lambda c: setattr(c, "provincia", provincia))


def provincias(path: str | None = None) -> dict[str, str]:
    """Mapa source → provincia (del primer chunk; "" si no aplica)."""
    out: dict[str, str] = {}
    for c in load(path):
        out.setdefault(c.source, getattr(c, "provincia", ""))
    return out


def set_municipio(source: str, municipio: str, path: str | None = None, tenant: str | None = None) -> int:
    """Reasigna el municipio de los chunks de un documento (solo municipal, acotado a tenant)."""
    return _update_matching(source, path, tenant, lambda c: setattr(c, "municipio", municipio))


def municipios(path: str | None = None) -> dict[str, str]:
    """Mapa source → municipio (del primer chunk; "" si no aplica)."""
    out: dict[str, str] = {}
    for c in load(path):
        out.setdefault(c.source, getattr(c, "municipio", ""))
    return out


def set_fuente(source: str, fuente: str, fuente_url: str = "",
               path: str | None = None, tenant: str | None = None) -> int:
    """Reasigna el linaje (fuente oficial + URL) de los chunks de un documento."""
    def _apply(c):
        c.fuente = fuente
        c.fuente_url = fuente_url
    return _update_matching(source, path, tenant, _apply)


def fuentes(path: str | None = None) -> dict[str, dict]:
    """Mapa source → {fuente, url} (del primer chunk de cada documento)."""
    out: dict[str, dict] = {}
    for c in load(path):
        out.setdefault(c.source, {
            "fuente": getattr(c, "fuente", ""),
            "url": getattr(c, "fuente_url", ""),
        })
    return out


def identidad(path: str | None = None) -> dict[str, dict]:
    """Mapa source → {tipo_norma, numero, nivel, provincia, anio} (del primer chunk).
    Base para resolver referencias `(tipo, numero, jurisdicción)` → source en la
    cascada de vigencia. `getattr` con default para chunks viejos sin identidad."""
    out: dict[str, dict] = {}
    for c in load(path):
        out.setdefault(c.source, {
            "tipo_norma": getattr(c, "tipo_norma", ""),
            "numero": getattr(c, "numero", ""),
            "nivel": getattr(c, "nivel", "otro"),
            "provincia": getattr(c, "provincia", ""),
            "anio": getattr(c, "anio", ""),
        })
    return out


def clear(path: str | None = None) -> None:
    """Borra el corpus store (para --reset)."""
    path = path or store_path()
    if os.path.exists(path):
        os.remove(path)


def count(path: str | None = None) -> int:
    return len(load(path))


def export_to(dest: str, path: str | None = None) -> int:
    """Copia el corpus store a `dest` (artefacto portable). Devuelve nº de chunks."""
    chunks = load(path)
    _write_all(chunks, dest)
    return len(chunks)


def import_from(src: str, path: str | None = None) -> int:
    """Carga chunks desde `src` al corpus store (merge idempotente por id)."""
    path = path or store_path()
    incoming = load(src)
    by_id = {c.id: c for c in load(path)}
    for c in incoming:
        by_id[c.id] = c
    _write_all(list(by_id.values()), path)
    return len(incoming)
