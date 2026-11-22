"""Reporte de confiabilidad (reporte_confiabilidad.py). El render es PURO → se testea sin
IO: que la Prueba de Control de Calidad muestre las garantías, la postura y el estado."""
import reporte_confiabilidad as rc


def _datos(**over):
    base = {
        "config": {"llm_model": "qwen2.5:1.5b", "max_distance": 0.3,
                   "gate_entity_aware": True, "cita_obligatoria": True,
                   "guarda_numerica": True, "reranker": True, "verificador_semantico": False},
        "corpus": {"chunks": 12352, "docs": 48},
        "qa": {"n_trap": 12, "trap_abstention_rate": 1.0, "n_in_scope": 40,
               "answer_rate": 0.9, "citation_rate": 1.0, "contradictions": 0,
               "keyword_accuracy": 0.86},
        "audit": {"ok": True, "total": 1500, "legacy": 0, "rota_en": None},
    }
    base.update(over)
    return base


def test_render_muestra_garantias_y_postura():
    md = rc.render_markdown(_datos(), org="Municipalidad X", fecha="2026-07-03")
    assert "Municipalidad X" in md
    assert "100%" in md                          # abstención/citación
    assert "12352" in md and "48" in md          # cobertura
    assert "Íntegra" in md                       # cadena de auditoría ok
    assert "Guarda numérica" in md and "✅ Activo" in md
    assert "qwen2.5:1.5b" in md


def test_render_muestra_riqueza_keywords_y_apunta_al_plan():
    md = rc.render_markdown(_datos(), fecha="x")
    assert "Riqueza de la respuesta" in md and "86%" in md   # fila de keywords
    assert "WORKPLAN_RETRIEVAL.md" in md                     # puntero al plan de mejora


def test_render_sin_keywords_no_rompe():
    md = rc.render_markdown(_datos(qa={**_datos()["qa"], "keyword_accuracy": None}), fecha="x")
    assert "Riqueza de la respuesta" not in md               # best-effort: sin dato, no se muestra


def test_render_verificador_off_se_muestra_como_no():
    md = rc.render_markdown(_datos(), fecha="x")
    # el verificador semántico está off en los datos → "— No"
    assert "Verificador semántico (modo estricto) | — No" in md


def test_render_sin_qa_avisa_sin_corrida():
    md = rc.render_markdown(_datos(qa=None), fecha="x")
    assert "sin corrida reciente" in md


def test_render_auditoria_rota_se_marca():
    md = rc.render_markdown(_datos(audit={"ok": False, "total": 10, "rota_en": 7}), fecha="x")
    assert "ROTA" in md and "7" in md


def test_render_contradiccion_visible():
    md = rc.render_markdown(_datos(qa={**_datos()["qa"], "contradictions": 2}), fecha="x")
    assert "| **2** | 0 |" in md                 # 2 contradicciones vs objetivo 0


def test_render_pdf_produce_pdf_valido():
    pdf = rc.render_pdf(_datos(), org="Municipalidad X", fecha="2026-07-03 10:00")
    assert isinstance(pdf, (bytes, bytearray))
    assert bytes(pdf[:4]) == b"%PDF"          # cabecera de PDF
    assert len(pdf) > 1000                     # tiene contenido real


def test_render_pdf_sin_qa_no_rompe():
    """Sin corrida de eval (qa=None): el PDF igual se genera (best-effort)."""
    pdf = rc.render_pdf(_datos(qa=None), org="", fecha="")
    assert bytes(pdf[:4]) == b"%PDF"


def test_pdf_text_saca_emoji_conserva_acentos():
    out = rc._pdf_text("Integración ✅ Córdoba → fin")
    assert "Córdoba" in out                     # acentos SÍ (están en latin-1)
    assert "✅" not in out and "→" not in out    # emoji/flecha fuera
