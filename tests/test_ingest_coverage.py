"""Tests de la verificación de cobertura post-ingesta (ingest.verify_coverage).

Defensa contra el índice silenciosamente incompleto. Usamos un VectorStore
falso y monkeypatch de extract_pages para no depender de PDFs ni de Ollama.
"""
import ingest


class _FakeStore:
    """Imita lo justo de un VectorStore: all_records() -> (ids, docs, metas)."""

    def __init__(self, sources):
        self._metas = [{"source": s} for s in sources]

    def all_records(self):
        ids = [f"id{i}" for i in range(len(self._metas))]
        docs = ["doc" for _ in self._metas]
        return ids, docs, self._metas


def test_detecta_pdf_faltante(monkeypatch):
    # Sólo 'a.pdf' quedó indexado; 'b.pdf' tiene texto pero falta.
    store = _FakeStore(["a.pdf"])
    monkeypatch.setattr(ingest, "extract_pages", lambda p: [(1, "texto")])
    missing = ingest.verify_coverage(store, ["/docs/a.pdf", "/docs/b.pdf"])
    assert missing == ["b.pdf"]


def test_todo_indexado_sin_faltantes(monkeypatch):
    store = _FakeStore(["a.pdf", "b.pdf"])
    monkeypatch.setattr(ingest, "extract_pages", lambda p: [(1, "texto")])
    assert ingest.verify_coverage(store, ["/docs/a.pdf", "/docs/b.pdf"]) == []


def test_pdf_escaneado_no_se_reporta(monkeypatch):
    """Un PDF sin texto extraíble (escaneado) no es un fallo de ingesta."""
    store = _FakeStore(["a.pdf"])
    # 'b.pdf' no está indexado, pero extract_pages devuelve [] → escaneado.
    monkeypatch.setattr(
        ingest, "extract_pages", lambda p: [] if "b.pdf" in p else [(1, "texto")]
    )
    assert ingest.verify_coverage(store, ["/docs/a.pdf", "/docs/b.pdf"]) == []
