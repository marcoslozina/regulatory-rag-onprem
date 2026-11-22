"""Test del parser de métricas del log (scripts/log_metrics.py)."""
import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location(
    "log_metrics", pathlib.Path(__file__).parent.parent / "scripts" / "log_metrics.py"
)
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)


def test_summarize_cuenta_y_calcula():
    lines = [
        '{"event":"respuesta","latency_ms":1000}',
        '{"event":"respuesta","latency_ms":2000}',
        'INFO consola {"event":"respuesta","latency_ms":3000}',  # tolera prefijo de texto
        '{"event":"abstencion","latency_ms":50}',
        '{"event":"abstencion_llm"}',
        '{"event":"auth_token_invalido"}',
        '{"event":"acceso_denegado"}',
        "linea no-json que se ignora",
        "",
    ]
    s = lm.summarize(lines)
    assert s["consultas"] == 5          # 3 respuesta + 1 abstencion + 1 abstencion_llm
    assert s["abstenciones"] == 2
    assert s["tasa_abstencion_pct"] == 40.0
    assert s["auth_fallidos"] == 2      # token_invalido + acceso_denegado
    assert s["latencia_ms_p95"] >= 2000
    assert s["eventos"]["respuesta"] == 3


def test_summarize_log_vacio():
    s = lm.summarize([])
    assert s["consultas"] == 0 and s["tasa_abstencion_pct"] == 0.0
