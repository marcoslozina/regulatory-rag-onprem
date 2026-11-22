"""Tests de chunking estructural (rag.chunk_document y helpers).

Funciones puras, sin Ollama ni ChromaDB. Cubren la lógica que más riesgo tiene:
corte por artículo, sub-división por oración, offsets correctos y el fallback
para texto sin estructura normativa.
"""
import rag


def _articulo(n: int, cuerpo: str) -> str:
    return f"ARTICULO {n} — {cuerpo}"


def test_corta_por_articulo():
    """Con >=3 encabezados, cada artículo corto queda en su propio chunk."""
    text = "\n".join(
        [
            _articulo(1, "El objeto de la ley es la protección de datos."),
            _articulo(2, "Se entiende por datos sensibles el origen racial."),
            _articulo(3, "Ninguna persona puede ser obligada a darlos."),
        ]
    )
    chunks = rag.chunk_document(text, chunk_size=800, overlap=100)
    assert len(chunks) == 3
    assert all("ARTICULO" in c for c, _ in chunks)
    # El chunk del Art. 2 debe contener su contenido íntegro.
    art2 = [c for c, _ in chunks if c.startswith("ARTICULO 2")]
    assert art2 and "origen racial" in art2[0]


def test_offsets_apuntan_al_texto_real():
    """text[offset:offset+len(chunk)] debe reconstruir el chunk (stripped)."""
    text = "\n".join(
        [
            _articulo(1, "Primera disposición de prueba."),
            _articulo(2, "Segunda disposición de prueba."),
            _articulo(3, "Tercera disposición de prueba."),
        ]
    )
    for chunk, offset in rag.chunk_document(text):
        assert text[offset : offset + len(chunk)] == chunk


def test_articulo_largo_se_subdivide_por_oracion():
    """Un artículo más largo que chunk_size se parte en varios chunks."""
    oraciones = " ".join(f"Esta es la oración número {i} del artículo." for i in range(60))
    text = "\n".join(
        [
            _articulo(1, oraciones),
            _articulo(2, "Corto."),
            _articulo(3, "También corto."),
        ]
    )
    chunks = rag.chunk_document(text, chunk_size=200, overlap=40)
    art1_chunks = [c for c, _ in chunks if "oración número" in c]
    assert len(art1_chunks) >= 2  # el artículo largo se subdividió
    # Ningún chunk excede groseramente el tamaño objetivo.
    assert all(len(c) <= 200 + 120 for c, _ in chunks)


def test_fallback_sin_estructura_normativa():
    """Con <3 encabezados de artículo, cae a la ventana de caracteres."""
    text = "Un texto cualquiera sin artículos. " * 100
    chunks = rag.chunk_document(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    for chunk, offset in chunks:
        assert text[offset : offset + len(chunk)] == chunk


def test_texto_vacio():
    assert rag.chunk_document("") == []
    assert rag.chunk_document("   \n  ") == []


def test_sentence_windows_no_crawl_infinito():
    """Bloques sin puntuación no deben generar un crawl de a 1 carácter."""
    text = "PALABRA " * 200  # sin signos de fin de oración
    windows = rag._sentence_windows(text, chunk_size=100, overlap=20)
    # Cada ventana avanza; no hay miles de ventanas de a 1 char.
    assert len(windows) < 20
    assert windows[-1][1] == len(text)


def test_tokenize_minusculas_y_acentos():
    toks = rag._tokenize("Opiniones Políticas, y SALUD.")
    assert toks == ["opiniones", "políticas", "y", "salud"]
