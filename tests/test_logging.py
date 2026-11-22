"""Tests de la redacción de consultas en logs (privacidad).

El rag.log puede salir del organismo para debug offline → NO debe contener PII de
la consulta por defecto. `RAG_LOG_QUERIES=true` (solo dev local) muestra el texto.
"""
import logging_setup


def test_redact_default_no_filtra_pii(monkeypatch):
    monkeypatch.delenv("RAG_LOG_QUERIES", raising=False)
    out = logging_setup.redact_query("¿puede Juan Perez DNI 12345678 acceder?")
    assert "Juan" not in out and "12345678" not in out
    assert "redactada" in out and "len=" in out and "hash=" in out


def test_redact_mismo_texto_mismo_hash(monkeypatch):
    monkeypatch.delenv("RAG_LOG_QUERIES", raising=False)
    assert logging_setup.redact_query("hola") == logging_setup.redact_query("hola")
    assert logging_setup.redact_query("hola") != logging_setup.redact_query("chau")


def test_redact_opt_in_muestra_texto(monkeypatch):
    monkeypatch.setenv("RAG_LOG_QUERIES", "true")
    assert "forma de gobierno" in logging_setup.redact_query("forma de gobierno")


def test_redact_query_vacia_no_rompe(monkeypatch):
    monkeypatch.delenv("RAG_LOG_QUERIES", raising=False)
    assert "len=0" in logging_setup.redact_query("")


# --- Política de rotación de logs --------------------------------------------


def test_rotacion_default_por_tamano(monkeypatch, tmp_path):
    from logging.handlers import RotatingFileHandler

    monkeypatch.delenv("RAG_LOG_ROTATION", raising=False)
    h = logging_setup._file_handler(str(tmp_path / "x.log"))
    assert isinstance(h, RotatingFileHandler)


def test_rotacion_diaria(monkeypatch, tmp_path):
    from logging.handlers import TimedRotatingFileHandler

    monkeypatch.setenv("RAG_LOG_ROTATION", "daily")
    h = logging_setup._file_handler(str(tmp_path / "x.log"))
    assert isinstance(h, TimedRotatingFileHandler)


def test_rotacion_respeta_tamano_y_retencion(monkeypatch, tmp_path):
    monkeypatch.delenv("RAG_LOG_ROTATION", raising=False)
    monkeypatch.setenv("RAG_LOG_MAX_MB", "10")
    monkeypatch.setenv("RAG_LOG_BACKUPS", "9")
    h = logging_setup._file_handler(str(tmp_path / "x.log"))
    assert h.maxBytes == 10_000_000 and h.backupCount == 9


# --- Logs estandarizados para métricas (formato dual) ------------------------


def _record_con_campos():
    import logging

    rec = logging.LogRecord("rag.core", logging.INFO, "f.py", 1, "respuesta", None, None)
    rec.fields = {"tenant": "muni", "dist": 0.21, "latency_ms": 1850, "n_fuentes": 4}
    return rec


def test_formato_json_emite_campos_estandar():
    import json

    out = logging_setup._Fmt(json_mode=True).format(_record_con_campos())
    obj = json.loads(out)  # debe ser JSON válido (parseable para métricas)
    assert obj["event"] == "respuesta"
    assert obj["tenant"] == "muni" and obj["latency_ms"] == 1850 and obj["n_fuentes"] == 4
    assert "ts" in obj and obj["level"] == "INFO"


def test_formato_texto_incluye_los_campos():
    out = logging_setup._Fmt(json_mode=False).format(_record_con_campos())
    assert "respuesta" in out and "tenant=muni" in out and "latency_ms=1850" in out
