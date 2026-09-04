"""Pipeline de ingesta document-agnostic, 100% local.

Lee todos los PDFs en la carpeta 'docs/', extrae el texto página por página
con PyMuPDF, los divide en chunks con solapamiento, los embebe con
nomic-embed-text (vía Ollama) y los persiste en ChromaDB embebido.

Uso:
    python ingest.py            # indexa docs/ (incremental por archivo)
    python ingest.py --reset    # borra el índice y reconstruye desde cero
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import re
import sys
from collections import Counter

# Telemetría desactivada de forma defensiva, antes de importar cualquier
# librería que pueda inicializar clientes con telemetría (ChromaDB → Posthog,
# HuggingFace/Transformers). Cinturón y tiradores: el firewall ya bloquea
# el egress, pero igual lo apagamos en la app.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "FALSE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import fitz  # PyMuPDF

import corpus
import rag

# Tamaño de lote para embeber+upsert. Con "mucha info" (decenas de miles de
# chunks) no se puede mandar todo en un request: se procesa de a lotes.
EMBED_BATCH = int(os.environ.get("RAG_EMBED_BATCH", "256"))


def _embed_and_upsert(store, ids, documents, metadatas) -> None:
    """Embebe y upserta en lotes (idempotente por id). Capa 2 (model-específica)."""
    for i in range(0, len(documents), EMBED_BATCH):
        sl = slice(i, i + EMBED_BATCH)
        embeddings = rag.embed_texts(documents[sl], prefix=rag.EMBED_DOCUMENT_PREFIX)
        store.upsert(
            ids=ids[sl],
            documents=documents[sl],
            embeddings=embeddings,
            metadatas=metadatas[sl],
        )


def extract_pages(pdf_path: str) -> list[tuple[int, str]]:
    """Extrae el texto de cada página. Devuelve [(num_pagina_1indexed, texto)]."""
    pages: list[tuple[int, str]] = []
    with fitz.open(pdf_path) as doc:
        for index, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if text and text.strip():
                pages.append((index, text))
    return pages


def _ocr_enabled() -> bool:
    return os.environ.get("RAG_OCR", "").strip().lower() in ("1", "true", "yes")


def _ocr_pages(pdf_path: str, skip_pages: frozenset[int] = frozenset()) -> list[tuple[int, str]]:
    """OCR de páginas escaneadas (RAG_OCR=true). Requiere tesseract + pytesseract.

    Renderiza cada página a imagen con PyMuPDF y la pasa por Tesseract. `skip_pages`
    son índices que YA tienen texto extraíble → no se les hace OCR (soporta PDFs
    mixtos: solo OCR-ea las páginas escaneadas). Si faltan las dependencias, avisa y
    devuelve [] (degradación segura, no rompe).
    """
    try:
        import io

        import pytesseract
        from PIL import Image
    except ImportError:
        print("  ⚠ OCR pedido pero falta pytesseract/Pillow (pip install) y el binario tesseract.")
        return []
    lang = os.environ.get("RAG_OCR_LANG", "spa")
    pages: list[tuple[int, str]] = []
    with fitz.open(pdf_path) as doc:
        for index, page in enumerate(doc, start=1):
            if index in skip_pages:
                continue
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(img, lang=lang)
            if text and text.strip():
                pages.append((index, text))
    return pages


# --- Extractores multi-formato (add-on) --------------------------------------
# Además de PDF, el organismo puede cargar Word/Excel/HTML/TXT. Cada extractor
# devuelve [(page, text)] igual que extract_pages (los formatos sin páginas reales
# usan 1; Excel usa una "página" por hoja). Degradación segura si falta la lib.


def _extract_docx(path: str) -> list[tuple[int, str]]:
    try:
        import docx
    except ImportError:
        print("  ⚠ falta python-docx para leer .docx (pip install python-docx)")
        return []
    d = docx.Document(path)
    parts = [p.text for p in d.paragraphs if p.text and p.text.strip()]
    for table in d.tables:  # las tablas también son contenido
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = "\n".join(parts)
    return [(1, text)] if text.strip() else []


def _extract_xlsx(path: str) -> list[tuple[int, str]]:
    try:
        import openpyxl
    except ImportError:
        print("  ⚠ falta openpyxl para leer .xlsx (pip install openpyxl)")
        return []
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    pages: list[tuple[int, str]] = []
    for i, ws in enumerate(wb.worksheets, start=1):  # una "página" por hoja
        rows = []
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            pages.append((i, f"[Hoja: {ws.title}]\n" + "\n".join(rows)))
    wb.close()
    return pages


def _read_text_smart(path: str) -> str:
    """Lee un archivo de texto detectando el encoding, para no romper los acentos.

    Forzar UTF-8 sobre un archivo Latin-1 produce '�' (caracter de reemplazo): es lo
    que pasa con el HTML de sitios .gob.ar legacy como InfoLeg, que sirven ISO-8859-1.
    Estrategia: UTF-8 estricto primero (se autovalida —un texto Latin-1 con acentos
    casi nunca es UTF-8 válido—); si falla, el charset declarado en el HTML; si no,
    Windows-1252 (superset de Latin-1, nunca falla)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    m = re.search(rb'charset=["\']?\s*([a-z0-9\-_]+)', raw[:2048].lower())
    if m:
        try:
            return raw.decode(m.group(1).decode("ascii", "ignore").strip())
        except (LookupError, UnicodeDecodeError):
            pass
    return raw.decode("cp1252", errors="replace")


def _extract_html(path: str) -> list[tuple[int, str]]:
    from html.parser import HTMLParser  # stdlib, sin dependencia

    class _Strip(HTMLParser):
        def __init__(self):
            super().__init__()
            self.out: list[str] = []
            self._skip = False

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style"):
                self._skip = True

        def handle_endtag(self, tag):
            if tag in ("script", "style"):
                self._skip = False

        def handle_data(self, data):
            if not self._skip and data.strip():
                self.out.append(data.strip())

    parser = _Strip()
    parser.feed(_read_text_smart(path))
    text = "\n".join(parser.out)
    return [(1, text)] if text.strip() else []


def _extract_txt(path: str) -> list[tuple[int, str]]:
    text = _read_text_smart(path)
    return [(1, text)] if text.strip() else []


# Extensiones soportadas (además de PDF, que tiene su propio camino con OCR).
_EXTRACTORS = {
    "docx": _extract_docx,
    "xlsx": _extract_xlsx,
    "xlsm": _extract_xlsx,
    "html": _extract_html,
    "htm": _extract_html,
    "txt": _extract_txt,
    "md": _extract_txt,
    "csv": _extract_txt,
}
SUPPORTED_EXTS = ("pdf", *_EXTRACTORS.keys())


def _ext(path: str) -> str:
    return path.rsplit(".", 1)[-1].lower() if "." in path else ""


def extract_any(path: str) -> list[tuple[int, str]]:
    """Extrae [(page, text)] según la extensión. PDF → texto (sin OCR acá)."""
    ext = _ext(path)
    if ext == "pdf":
        return extract_pages(path)
    fn = _EXTRACTORS.get(ext)
    return fn(path) if fn else []


# Parámetros del filtro de boilerplate (Fix 2). Sólo eliminamos líneas que se
# repiten en MUCHAS páginas (encabezados/pies de página tipo "Constitución de la
# Provincia de Misiones"), no contenido. Conservador a propósito.
BOILERPLATE_MIN_PAGES = int(os.environ.get("RAG_BOILERPLATE_MIN_PAGES", "5"))
BOILERPLATE_MIN_FRACTION = float(os.environ.get("RAG_BOILERPLATE_MIN_FRACTION", "0.25"))
BOILERPLATE_MAX_LINE_LEN = int(os.environ.get("RAG_BOILERPLATE_MAX_LINE_LEN", "80"))


def detect_boilerplate(pages: list[tuple[int, str]]) -> set[str]:
    """Detecta líneas de encabezado/pie repetidas a lo largo del documento.

    Una línea es boilerplate si: (a) es corta (probable header/footer, no un
    párrafo de contenido), y (b) aparece en al menos `BOILERPLATE_MIN_PAGES`
    páginas Y en al menos `BOILERPLATE_MIN_FRACTION` del total de páginas.
    Conservador: no toca párrafos largos aunque se repitan.
    """
    n_pages = len(pages)
    if n_pages < BOILERPLATE_MIN_PAGES:
        return set()

    # Contar en cuántas páginas distintas aparece cada línea corta.
    page_counts: Counter[str] = Counter()
    for _, text in pages:
        seen_on_page = {
            ln.strip()
            for ln in text.splitlines()
            if ln.strip() and len(ln.strip()) <= BOILERPLATE_MAX_LINE_LEN
        }
        page_counts.update(seen_on_page)

    threshold = max(BOILERPLATE_MIN_PAGES, int(n_pages * BOILERPLATE_MIN_FRACTION))
    return {line for line, count in page_counts.items() if count >= threshold}


def strip_boilerplate(text: str, boilerplate: set[str]) -> str:
    """Elimina de una página las líneas marcadas como boilerplate."""
    if not boilerplate:
        return text
    kept = [ln for ln in text.splitlines() if ln.strip() not in boilerplate]
    return "\n".join(kept)


def _chunk_id(source: str, page: int, position: int) -> str:
    """ID estable y único por chunk (permite re-indexar sin duplicar)."""
    raw = f"{source}::p{page}::c{position}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return f"{source}-{page}-{position}-{digest}"


def ingest_file(store, path: str, force: bool = False, nivel: str = "otro", vigencia: str = "vigente", materia: str = "general", provincia: str = "", municipio: str = "", tenant: str | None = None, fuente: str = "", fuente_url: str = "", anio: str = "", tipo_norma: str = "", numero: str = "") -> int:
    """Indexa un único documento (PDF/Word/Excel/HTML/TXT). Chunks agregados.

    Persiste en DOS capas: (1) los chunks model-agnósticos en el corpus store
    (reutilizable/exportable), y (2) sus embeddings en el vector store. Si más
    tarde cambia el modelo, `reindex()` re-embebe desde la capa 1 sin re-parsear.

    `nivel` clasifica el documento por jurisdicción (nacional/provincial/municipal)
    para agrupar en la UI y comparar dentro de la misma categoría.

    `tenant` decide a qué espacio va el documento: la BASE compartida (default) o el
    privado de un organismo. Default `rag.TENANT` (retrocompatible).

    `tipo_norma`/`numero` son la IDENTIDAD normativa del documento (ley|decreto|…, y
    su número), usada después para resolver referencias del texto ("Ley 1234" →
    source) en la cascada de vigencia. Default "" (retrocompatible). NO se corre el
    extractor de relaciones acá a propósito: la ingesta queda enfocada en INGESTAR; la
    extracción es un acto curatorial explícito que dispara el endpoint
    `/documents/relations/extract` (admin + auditado). Así el curador controla cuándo
    se proponen relaciones y la ingesta no depende de que el LLM esté disponible.
    """
    tenant = tenant or rag.TENANT
    source = os.path.basename(path)
    if _ext(path) == "pdf":
        pages = extract_pages(path)
        if _ocr_enabled():
            # OCR de las páginas SIN texto (soporta PDF totalmente escaneado y mixto).
            ocr = _ocr_pages(path, skip_pages=frozenset(i for i, _ in pages))
            if ocr:
                pages = sorted(pages + ocr)  # intercala por número de página
                print(f"  · OCR: {len(ocr)} página(s) escaneada(s) leída(s)")
    else:
        pages = extract_any(path)  # Word/Excel/HTML/TXT
    if not pages:
        print(f"  ⚠ {source}: sin texto extraíble (¿PDF escaneado? probá RAG_OCR=true; ¿formato soportado?)")
        return 0

    # Fix 2: detectar y quitar encabezados/pies repetidos antes de chunkear.
    boilerplate = detect_boilerplate(pages)

    # Chunking estructural (por artículo): se hace sobre el texto COMPLETO del
    # documento, no página por página, para que un artículo que cruza de página
    # quede en un solo chunk. Para seguir citando la página correcta,
    # construimos el texto concatenado junto con un mapa offset->página.
    text_parts: list[str] = []
    offset_to_page: list[tuple[int, int]] = []  # (char_start, page_num), ordenado
    cursor = 0
    for page_num, page_text in pages:
        clean_text = strip_boilerplate(page_text, boilerplate).strip()
        if not clean_text:
            continue
        offset_to_page.append((cursor, page_num))
        text_parts.append(clean_text)
        cursor += len(clean_text) + 1  # +1 por el separador "\n" del join

    full_text = "\n".join(text_parts)

    def page_for_offset(offset: int) -> int:
        """Página de origen del chunk que empieza en `offset` (búsqueda lineal)."""
        page = offset_to_page[0][1] if offset_to_page else 0
        for start, pg in offset_to_page:
            if start <= offset:
                page = pg
            else:
                break
        return page

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for position, (chunk, offset) in enumerate(rag.chunk_document(full_text)):
        page_num = page_for_offset(offset)
        ids.append(_chunk_id(source, page_num, position))
        documents.append(chunk)
        metadatas.append({"source": source, "page": page_num, "tenant": tenant})

    if not documents:
        return 0

    nuevos = [
        corpus.make_chunk(cid, source, meta["page"], doc, tenant=tenant, nivel=nivel, vigencia=vigencia, materia=materia, provincia=provincia, municipio=municipio, fuente=fuente, fuente_url=fuente_url, anio=anio, tipo_norma=tipo_norma, numero=numero)
        for cid, doc, meta in zip(ids, documents, metadatas)
    ]

    # Detección de cambios (versionado): si los chunks de este documento son
    # IDÉNTICOS a los ya indexados (mismos ids + content_hash), no re-embebemos
    # —lo más caro—. Así re-ingestar un corpus grande sólo toca lo que cambió.
    if not force and _sin_cambios(source, nuevos):
        print(f"  ⊙ {source}: sin cambios, se omite (no se re-embebe).")
        return 0

    # Capa 1 (model-agnóstica, reutilizable): persistir los chunks en el corpus
    # store ANTES de embeber. Reemplaza los de este documento (idempotente).
    corpus.upsert_source(source, nuevos)

    # Capa 2 (model-específica): embeddings → vector store, en lotes.
    _embed_and_upsert(store, ids, documents, metadatas)
    bp_note = f", {len(boilerplate)} línea(s) de boilerplate eliminadas" if boilerplate else ""
    print(f"  ✓ {source}: {len(pages)} páginas → {len(documents)} chunks{bp_note}")
    return len(documents)


# Compat: el nombre viejo sigue disponible (historia/tests).
ingest_pdf = ingest_file


def _sin_cambios(source: str, nuevos: list) -> bool:
    """¿Los chunks nuevos de `source` son idénticos a los ya persistidos?"""
    viejos = [c for c in corpus.load() if c.source == source]
    if len(viejos) != len(nuevos):
        return False
    prev = {(c.id, c.content_hash) for c in viejos}
    return all((c.id, c.content_hash) in prev for c in nuevos)


def verify_coverage(store, pdf_paths: list[str]) -> list[str]:
    """Devuelve los PDFs (basename) que quedaron SIN chunks en el índice.

    Defensa contra el índice silenciosamente incompleto (p.ej. una ingesta
    cortada por OOM/kill antes de procesar todos los PDFs): un documento sin
    chunks hace que el sistema se ABSTENGA de info que SÍ existe, sin que nadie
    se entere. Un PDF sin texto extraíble (escaneado) se considera cubierto
    legítimamente —no es un fallo de ingesta— y no se reporta.
    """
    _ids, _docs, metas = store.all_records()
    indexed = {(m or {}).get("source") for m in metas}
    missing: list[str] = []
    for path in pdf_paths:
        source = os.path.basename(path)
        if source in indexed:
            continue
        if extract_any(path):  # tiene texto pero no quedó indexado → fallo
            missing.append(source)
    return missing


def reindex(store) -> int:
    """Re-embebe TODO el corpus store al vector store, SIN re-parsear PDFs.

    Es el camino reutilizable: tras cambiar el modelo de embeddings
    (`RAG_EMBED_MODEL`), regenera los vectores desde la capa 1 ya parseada.
    ⚠️CAL: cambiar el modelo desplaza las distancias → re-calibrar MAX_DISTANCE y
    re-correr el eval.
    """
    chunks = corpus.load()
    if not chunks:
        print(
            "Corpus store vacío: no hay chunks para reindexar. "
            "Corré 'ingest.py' primero.",
            file=sys.stderr,
        )
        return 0
    ids = [c.id for c in chunks]
    documents = [c.text for c in chunks]
    metadatas = [{"source": c.source, "page": c.page, "tenant": c.tenant} for c in chunks]
    print(f"Reindexando {len(chunks)} chunks desde el corpus store...")
    print(f"Modelo de embeddings: {rag.EMBED_MODEL}\n")
    _embed_and_upsert(store, ids, documents, metadatas)
    return len(chunks)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingesta local de PDFs (RAG on-premise). Capa 1 = corpus store "
        "reutilizable/exportable; capa 2 = embeddings en el vector store."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Borra la colección Y el corpus store, y reconstruye desde cero.",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Re-embebe desde el corpus store SIN re-parsear PDFs (al cambiar de modelo).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embebe aunque el documento no haya cambiado (ignora la detección de cambios).",
    )
    parser.add_argument(
        "--export",
        metavar="ARCHIVO",
        help="Exporta el corpus store (chunks portables) a ARCHIVO y termina.",
    )
    parser.add_argument(
        "--import",
        dest="import_path",
        metavar="ARCHIVO",
        help="Importa chunks desde ARCHIVO al corpus store y termina (luego --reindex).",
    )
    parser.add_argument(
        "--docs-dir",
        default=rag.DOCS_DIR,
        help=f"Carpeta con los PDFs (default: {rag.DOCS_DIR}).",
    )
    parser.add_argument(
        "--tenant",
        default=None,
        help="Tenant destino: la BASE compartida (default) o el privado de un "
             "organismo. Default rag.TENANT. Útil para cargar la base general.",
    )
    args = parser.parse_args()

    # Modos portables (no tocan PDFs ni el vector store): export / import.
    if args.export:
        n = corpus.export_to(args.export)
        print(f"✓ Exportados {n} chunks del corpus a '{args.export}' (portable).")
        return 0
    if args.import_path:
        n = corpus.import_from(args.import_path)
        print(f"✓ Importados {n} chunks al corpus store. Corré 'ingest.py --reindex'.")
        return 0

    if args.reset:
        # Vaciar el índice de forma AGNÓSTICA del backend (chroma o pgvector). Antes
        # usaba delete_collection() —solo Chroma—, que con pgvector dejaba huérfanos.
        try:
            rag.get_store().clear()
            print("Índice vectorial anterior vaciado (--reset).")
        except Exception as exc:  # noqa: BLE001 - no existía / backend nuevo, seguimos
            print(f"  ⚠ no se pudo vaciar el índice (¿vacío?): {exc}")
        corpus.clear()
        print("Corpus store anterior eliminado (--reset).")

    store = rag.get_store()

    # Modo reindex: re-embeber desde la capa 1 (corpus store), sin PDFs.
    if args.reindex:
        try:
            n = reindex(store)
        except rag.OllamaUnavailableError as exc:
            print(f"\n✗ Error: {exc}", file=sys.stderr)
            return 2
        print(f"\nListo. {n} chunks reindexados. Total en la colección: {store.count()}.")
        return 0

    # Descubrir TODOS los formatos soportados (PDF/Word/Excel/HTML/TXT), case-insensitive.
    doc_paths = set()
    for ext in SUPPORTED_EXTS:
        doc_paths.update(glob.glob(os.path.join(args.docs_dir, f"*.{ext}")))
        doc_paths.update(glob.glob(os.path.join(args.docs_dir, f"*.{ext.upper()}")))
    doc_paths = sorted(doc_paths)
    if not doc_paths:
        print(f"No se encontraron documentos ({', '.join(SUPPORTED_EXTS)}) en '{args.docs_dir}'.")
        print("Dejá tus documentos ahí y volvé a correr 'python ingest.py'.")
        return 1

    print(f"Indexando {len(doc_paths)} documento(s) desde '{args.docs_dir}'...")
    print(f"Modelo de embeddings: {rag.EMBED_MODEL} (local, vía Ollama)\n")

    total_chunks = 0
    try:
        for doc_path in doc_paths:
            total_chunks += ingest_file(store, doc_path, force=args.force, tenant=args.tenant)
    except rag.OllamaUnavailableError as exc:
        print(f"\n✗ Error: {exc}", file=sys.stderr)
        return 2

    print(f"\nListo. {total_chunks} chunks indexados en total.")
    print(f"Total en la colección: {store.count()} chunks.")
    print(f"Corpus store (capa reutilizable): {corpus.count()} chunks en {corpus.store_path()}")
    print(f"Índice persistido en: {rag.CHROMA_DIR}")

    # Verificación de cobertura: ningún documento con texto puede quedar sin chunks.
    missing = verify_coverage(store, doc_paths)
    if missing:
        print(
            "\n✗ VERIFICACIÓN FALLIDA: estos documento(s) tienen texto pero NO "
            "quedaron indexados:",
            file=sys.stderr,
        )
        for source in missing:
            print(f"   - {source}", file=sys.stderr)
        print(
            "  El índice está INCOMPLETO (el sistema se abstendría de info que "
            "SÍ existe). Volvé a ejecutar 'python ingest.py' —es idempotente— "
            "o verificá que Ollama esté corriendo.",
            file=sys.stderr,
        )
        return 3

    print(f"✓ Verificación de cobertura OK: los {len(doc_paths)} documento(s) están indexados.")

    # Alertas de cambio normativo (centinela del corpus): si alguno de los documentos
    # recién ingestados deroga/modifica una norma YA presente en el corpus del mismo
    # tenant, avisa por el canal on-prem (webhook/SMTP). NO aplica vigencia (regla de
    # oro: el sistema propone, el humano confirma en /documents/relations). Opt-in vía
    # RAG_ALERTAS=1 → neutro si no se setea. Nunca rompe la ingesta: best-effort.
    if os.environ.get("RAG_ALERTAS", "").strip().lower() in ("1", "true", "yes"):
        try:
            import alertas
            tenant = args.tenant or rag.TENANT
            sources = [os.path.basename(p) for p in doc_paths]
            n_av = alertas.procesar_ingesta(sources, tenant=tenant)
            if n_av:
                print(f"⚠️  {n_av} alerta(s) de cambio normativo emitida(s) "
                      f"(revisá el canal de avisos y confirmá en /documents/relations).")
        except Exception as exc:  # noqa: BLE001 - las alertas no deben tumbar la ingesta
            print(f"  ⚠ alertas de cambio normativo no disponibles: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
