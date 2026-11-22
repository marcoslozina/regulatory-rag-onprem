"""Tests del store de feedback 👍/👎 (append-only, model-agnóstico).

Herméticos: usan un archivo temporal como store (no tocan el feedback real).
"""
import feedback


def test_registrar_y_resumen(tmp_path):
    p = str(tmp_path / "fb.jsonl")
    feedback.registrar(feedback.Feedback(tenant="t1", usuario="u", voto="up", pregunta="q1"), path=p)
    feedback.registrar(feedback.Feedback(tenant="t1", usuario="u", voto="down", pregunta="q2"), path=p)
    feedback.registrar(feedback.Feedback(tenant="t2", usuario="v", voto="up", pregunta="q3"), path=p)
    # Resumen global.
    assert feedback.resumen(path=p) == {"total": 3, "up": 2, "down": 1}
    # Resumen acotado por tenant (aislamiento).
    assert feedback.resumen(tenant="t1", path=p) == {"total": 2, "up": 1, "down": 1}
    assert feedback.resumen(tenant="t2", path=p) == {"total": 1, "up": 1, "down": 0}


def test_registrar_sella_fecha_si_falta(tmp_path):
    p = str(tmp_path / "fb.jsonl")
    feedback.registrar(feedback.Feedback(tenant="t", usuario="u", voto="up", pregunta="q"), path=p)
    fb = feedback.load(p)[0]
    assert fb.fecha and "(ART)" in fb.fecha    # se sella en hora Argentina


def test_load_vacio_si_no_existe(tmp_path):
    assert feedback.load(str(tmp_path / "no-existe.jsonl")) == []
