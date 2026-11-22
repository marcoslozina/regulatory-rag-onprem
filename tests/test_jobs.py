"""Test de la cola de ingesta (Fase 2.3). Se SALTEA sin RAG_REDIS_URL.

    docker run -d --rm --name ragredis -p 6379:6379 redis:7-alpine
    RAG_REDIS_URL=redis://localhost:6379/0 .venv/bin/python -m pytest tests/test_jobs.py
"""
import os

import pytest

URL = os.environ.get("RAG_REDIS_URL")
pytestmark = pytest.mark.skipif(not URL, reason="RAG_REDIS_URL no seteado (necesita Redis)")


def test_enqueue_y_process_one():
    import ingest
    import jobs

    conn = jobs._redis()
    conn.delete(jobs.QUEUE)

    procesados = []
    # No tocamos PDFs ni Ollama: mockeamos la ingesta real.
    orig = ingest.ingest_pdf
    ingest.ingest_pdf = lambda store, pdf, **k: procesados.append(pdf) or 5
    try:
        jobs.enqueue("docs/nuevo.pdf", conn=conn)
        out = jobs.process_one(store=object(), conn=conn, timeout=2)
    finally:
        ingest.ingest_pdf = orig

    assert out == "docs/nuevo.pdf"
    assert procesados == ["docs/nuevo.pdf"]
