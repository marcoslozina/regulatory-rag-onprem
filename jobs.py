"""Cola de ingesta como servicio (Fase 2.3) — worker + cola en Redis.

Para ingesta CONTINUA (documentos que llegan de a uno, no en lote): un proceso
ENCOLA la ruta del PDF y uno o más WORKERS la procesan en background. Cola simple
sobre una lista de Redis (RPUSH / BLPOP). Necesita `RAG_REDIS_URL`.

    # encolar un documento nuevo:
    python -c "import jobs; jobs.enqueue('docs/nuevo.pdf')"
    # worker (servicio en background):
    python jobs.py worker
"""
from __future__ import annotations

import os
import sys

import logging_setup

log = logging_setup.get_logger("jobs")

QUEUE = "rag:ingest:queue"


def _redis():
    import redis

    url = os.environ.get("RAG_REDIS_URL")
    if not url:
        raise RuntimeError("RAG_REDIS_URL no configurado (la cola necesita Redis)")
    return redis.from_url(url)


def enqueue(pdf_path: str, conn=None) -> None:
    """Encola la ruta de un PDF para ingestar."""
    (conn or _redis()).rpush(QUEUE, pdf_path)


def process_one(store, conn, timeout: int = 5) -> str | None:
    """Procesa UN job de la cola (o None si no hay en `timeout`). Testeable."""
    import ingest

    item = conn.blpop(QUEUE, timeout=timeout)
    if item is None:
        return None
    _, pdf = item
    pdf = pdf.decode() if isinstance(pdf, bytes) else pdf
    try:
        n = ingest.ingest_pdf(store, pdf)
        print(f"  ✓ ingestado {pdf}: {n} chunks")
    except Exception as exc:  # noqa: BLE001 - un job no debe tumbar el worker
        # Al log de errores (rag.errors.log), no solo a stderr → analizable después.
        log.error("error ingestando '%s': %s", pdf, exc, exc_info=True)
        print(f"  ✗ error ingestando {pdf}: {exc}", file=sys.stderr)
    return pdf


def worker() -> None:
    """Loop del worker: procesa la cola indefinidamente."""
    import rag

    conn = _redis()
    store = rag.get_store()
    print(f"worker de ingesta escuchando en '{QUEUE}'...")
    while True:
        process_one(store, conn)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker()
    else:
        print("uso: python jobs.py worker")
