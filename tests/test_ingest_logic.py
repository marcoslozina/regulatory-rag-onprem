"""Tests de lógica pura de ingesta que la cobertura marcó sin cubrir.

Boilerplate (Fix 2), detección de cambios (_sin_cambios, el fix de versionado) y
el fallback de chunk_document para texto sin estructura de artículos.
"""
import corpus
import ingest
import rag


# --- Boilerplate (encabezados/pies repetidos) --------------------------------


def test_detect_boilerplate_marca_linea_repetida():
    pages = [(i, f"ENCABEZADO REPETIDO\nContenido único de la página {i}.") for i in range(1, 7)]
    bp = ingest.detect_boilerplate(pages)
    assert "ENCABEZADO REPETIDO" in bp
    assert all("Contenido único" not in line for line in bp)  # el contenido NO es boilerplate


def test_detect_boilerplate_pocas_paginas_no_marca_nada():
    pages = [(1, "HEADER\nalgo"), (2, "HEADER\notra cosa")]  # < BOILERPLATE_MIN_PAGES
    assert ingest.detect_boilerplate(pages) == set()


def test_strip_boilerplate_quita_solo_las_lineas_marcadas():
    out = ingest.strip_boilerplate("HEADER\nContenido importante.", {"HEADER"})
    assert "HEADER" not in out and "Contenido importante." in out


# --- Detección de cambios / versionado (_sin_cambios) ------------------------


def test_sin_cambios_true_si_es_identico(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_CORPUS_STORE", str(tmp_path / "c.jsonl"))
    chunks = [corpus.make_chunk("a-1", "a.pdf", 1, "texto uno"),
              corpus.make_chunk("a-2", "a.pdf", 1, "texto dos")]
    corpus.upsert_source("a.pdf", chunks)
    assert ingest._sin_cambios("a.pdf", chunks) is True


def test_sin_cambios_false_si_cambio_el_contenido(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_CORPUS_STORE", str(tmp_path / "c.jsonl"))
    corpus.upsert_source("a.pdf", [corpus.make_chunk("a-1", "a.pdf", 1, "texto viejo")])
    nuevos = [corpus.make_chunk("a-1", "a.pdf", 1, "texto NUEVO distinto")]
    assert ingest._sin_cambios("a.pdf", nuevos) is False


def test_sin_cambios_false_si_cambio_la_cantidad(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_CORPUS_STORE", str(tmp_path / "c.jsonl"))
    corpus.upsert_source("a.pdf", [corpus.make_chunk("a-1", "a.pdf", 1, "uno")])
    nuevos = [corpus.make_chunk("a-1", "a.pdf", 1, "uno"),
              corpus.make_chunk("a-2", "a.pdf", 1, "dos")]
    assert ingest._sin_cambios("a.pdf", nuevos) is False


# --- Fallback de chunk_document (texto sin estructura de artículos) -----------


def test_chunk_document_fallback_sin_articulos():
    texto = "Un texto corrido sin artículos. " * 100  # >chunk_size, sin "Artículo N"
    chunks = rag.chunk_document(texto, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    # Devuelve (texto, offset); los offsets son crecientes y dentro del texto.
    offsets = [off for _, off in chunks]
    assert offsets == sorted(offsets)
    assert all(0 <= off < len(texto) for off in offsets)
