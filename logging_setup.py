"""Configuración de logging — herramienta de debug OFFLINE.

Escribe a un ARCHIVO (para diagnosticar en un organismo air-gapped, sin internet)
y a la consola. Configurable por entorno:

  RAG_LOG_FILE   ruta del log (default ./rag.log; "-" o vacío = solo consola)
  RAG_LOG_LEVEL  DEBUG | INFO (default) | WARNING | ERROR

El archivo ROTA a ~5 MB (5 backups) para no crecer sin límite en un server de
larga vida. `delay=True`: el archivo recién se crea al primer log real (no
contamina en tests/imports). Idempotente: configurar dos veces no duplica handlers.

Privacidad: las consultas se loguean TRUNCADAS (80 chars) y el archivo es local
(sin egress). El registro completo y sancionado de consultas es `audit.log`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler

_CONFIGURED = False


def _level() -> int:
    return getattr(logging, os.environ.get("RAG_LOG_LEVEL", "INFO").upper(), logging.INFO)


class _Fmt(logging.Formatter):
    """Formato dual: texto legible (default) o JSON por línea (para métricas).

    Lee los campos estructurados de `record.fields` (set vía `event()`).
    `RAG_LOG_FORMAT=json` emite una línea JSON por evento → parseable con jq, Loki,
    ELK o un script, para sacar métricas (tasa de abstención, latencia p95, etc.).
    """

    def __init__(self, json_mode: bool):
        super().__init__(datefmt="%Y-%m-%dT%H:%M:%S%z")
        self.json_mode = json_mode

    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, "fields", None) or {}
        ts = self.formatTime(record, self.datefmt)
        if self.json_mode:
            obj = {"ts": ts, "level": record.levelname, "logger": record.name,
                   "event": record.getMessage(), **fields}
            return json.dumps(obj, ensure_ascii=False)
        line = f"{ts} {record.levelname} {record.name}: {record.getMessage()}"
        if fields:
            line += " | " + " | ".join(f"{k}={v}" for k, v in fields.items())
        return line


def event(logger: logging.Logger, name: str, *, level: int = logging.INFO, **fields) -> None:
    """Loguea un EVENTO estructurado con campos estandarizados.

    Mismo nombre de campos en texto y JSON → métricas consistentes. Ej.:
        event(log, "respuesta", tenant="x", dist=0.21, latency_ms=1850, n_fuentes=4)
    """
    logger.log(level, name, extra={"fields": fields})


def _file_handler(path: str) -> logging.Handler:
    """Handler de archivo con política de ROTACIÓN configurable por entorno.

    RAG_LOG_ROTATION = size (default) | daily
      - size : rota a los RAG_LOG_MAX_MB (default 5) MB.
      - daily: rota a medianoche (1 archivo por día) — ideal para análisis forense
               ("mostrame el log del día que falló").
    RAG_LOG_BACKUPS = cuántos archivos viejos conservar (default 5). Subilo para
    guardar más historia y poder analizar fallas pasadas.
    """
    backups = int(os.environ.get("RAG_LOG_BACKUPS", "5"))
    if os.environ.get("RAG_LOG_ROTATION", "size").strip().lower() == "daily":
        return TimedRotatingFileHandler(
            path, when="midnight", interval=1, backupCount=backups, encoding="utf-8", delay=True
        )
    max_mb = float(os.environ.get("RAG_LOG_MAX_MB", "5"))
    return RotatingFileHandler(
        path, maxBytes=int(max_mb * 1_000_000), backupCount=backups, encoding="utf-8", delay=True
    )


def setup() -> None:
    """Configura el logger raíz 'rag' una sola vez (consola + archivo + errores)."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    root = logging.getLogger("rag")
    root.setLevel(_level())
    root.propagate = False  # no duplicar contra el root global
    fmt = _Fmt(json_mode=os.environ.get("RAG_LOG_FORMAT", "text").strip().lower() == "json")

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)

    path = os.environ.get("RAG_LOG_FILE", "rag.log").strip()
    if path and path != "-":
        try:
            fh = _file_handler(path)
            fh.setFormatter(fmt)
            root.addHandler(fh)
            # Log de ERRORES aparte (WARNING+): en una falla, ves SOLO los problemas
            # sin nadar en el INFO. delay=True → no se crea si no hay errores.
            base, ext = os.path.splitext(path)
            err_path = os.environ.get("RAG_LOG_ERRORS_FILE", "") or f"{base}.errors{ext}"
            eh = _file_handler(err_path)
            eh.setLevel(logging.WARNING)
            eh.setFormatter(fmt)
            root.addHandler(eh)
        except OSError:
            root.warning("no se pudo abrir el log file '%s'; sigo solo con consola", path)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Logger hijo de 'rag' (configura el setup si hace falta)."""
    setup()
    return logging.getLogger(f"rag.{name}")


def redact_query(q: str) -> str:
    """Representación de la consulta SEGURA para un log que pueda salir del server.

    Por defecto NO escribe el texto (puede contener PII del ciudadano): devuelve
    longitud + hash corto, suficiente para correlacionar eventos sin filtrar
    contenido. `RAG_LOG_QUERIES=true` escribe el texto truncado — SOLO para debug
    en una máquina local, NUNCA en un log que vayas a sacar del organismo.

    El registro completo y sancionado de consultas sigue siendo `audit.log` (Art.
    9), que NO sale del server.
    """
    q = q or ""
    if os.environ.get("RAG_LOG_QUERIES", "").strip().lower() in ("1", "true", "yes"):
        return repr(q[:80])
    return f"<redactada len={len(q)} hash={hashlib.sha256(q.encode('utf-8')).hexdigest()[:8]}>"
