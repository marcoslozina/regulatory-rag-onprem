"""reporte_confiabilidad.py — "Prueba de Control de Calidad" del sistema, para el organismo.

Un organismo no compra por la ingeniería anti-alucinación: compra por poder JUSTIFICARLE a su
jefe que confiar en la IA es seguro. Este script convierte las señales de fiabilidad —que hoy
son invisibles— en UN artefacto compartible (Markdown → PDF) que dice, con números:

  · Postura de defensa: qué guardrails están ACTIVOS (gate anti-alucinación, guarda numérica,
    re-ranker, verificador, cita obligatoria).
  · Resultados de QA: de la última corrida del eval (abstención en trampas, citación,
    contradicciones jurídicas, tasa de respuesta).
  · Cadena de auditoría: verificada e íntegra (hash-chain).
  · Cobertura del corpus: documentos y fragmentos indexados.

`render_markdown()` es PURO (testeable). `recolectar()` junta las señales VIVAS (barato, sin
LLM). Uso:
    .venv/bin/python reporte_confiabilidad.py               # escribe REPORTE_CONFIABILIDAD.md
    .venv/bin/python reporte_confiabilidad.py --org "Municipalidad de X"
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys

REPORTE_PATH = "REPORTE_CONFIABILIDAD.md"

# Argentina es UTC-3 todo el año (sin horario de verano desde 2009). El server de prod
# corre en UTC, así que `datetime.now()` pelado mostraba la hora +3 y confundía al lector.
_AR_TZ = _dt.timezone(_dt.timedelta(hours=-3))


def now_ar_str() -> str:
    """Fecha y hora ACTUAL en hora de Argentina (UTC-3), con etiqueta '(ART)'. Usar en
    vez de datetime.now() para timestamps de cara al usuario (el server está en UTC)."""
    return _dt.datetime.now(_AR_TZ).strftime("%Y-%m-%d %H:%M") + " (ART)"


def _on(key: str) -> bool:
    return os.environ.get(key, "").strip().lower() in ("1", "true", "yes", "on")


def _config_actual() -> dict:
    """Postura de defensa VIVA desde la config del proceso (sin LLM)."""
    try:
        from ragconfig import LLM_MODEL, MAX_DISTANCE
    except Exception:  # noqa: BLE001
        LLM_MODEL, MAX_DISTANCE = "?", None
    return {
        "llm_model": LLM_MODEL,
        "max_distance": MAX_DISTANCE,
        "gate_entity_aware": True,     # siempre activo (en el código, no opt-in)
        "cita_obligatoria": True,      # el pipeline siempre cita o se abstiene
        "guarda_numerica": _on("RAG_GUARD"),
        "reranker": _on("RAG_RERANKER"),
        "verificador_semantico": _on("RAG_VERIFY"),
    }


def _corpus_stats() -> dict | None:
    try:
        import corpus
        chunks = corpus.load()
        return {"chunks": len(chunks), "docs": len({c.source for c in chunks})}
    except Exception:  # noqa: BLE001
        return None


def _qa_desde_records(path: str) -> dict | None:
    """Métricas de la ÚLTIMA corrida del eval (persistida en eval_records.json)."""
    try:
        with open(path, encoding="utf-8") as fh:
            recs = json.load(fh)
        import eval as ev
        agg = ev.aggregate(recs, use_judge=False)
        return {
            "n_trap": agg["n_trap_ok"], "trap_abstention_rate": agg["trap_abstention_rate"],
            "n_in_scope": agg["n_in_scope_ok"], "answer_rate": agg["answer_rate"],
            "citation_rate": agg["citation_rate"], "contradictions": agg.get("contradictions", 0),
            "keyword_accuracy": agg.get("keyword_accuracy"),
        }
    except Exception:  # noqa: BLE001
        return None


def _audit_estado() -> dict | None:
    try:
        import audit
        return audit.verify_chain()
    except Exception:  # noqa: BLE001
        return None


def recolectar(eval_records: str = "eval_records.json") -> dict:
    """Junta las señales vivas (barato, sin LLM). Cada pieza es best-effort (None si falta)."""
    return {
        "config": _config_actual(),
        "corpus": _corpus_stats(),
        "qa": _qa_desde_records(eval_records),
        "audit": _audit_estado(),
    }


def _si_no(b: bool) -> str:
    return "✅ Activo" if b else "— No"


def _pct(x) -> str:
    return f"{x*100:.0f}%" if isinstance(x, (int, float)) else "s/d"


def render_markdown(datos: dict, org: str = "", fecha: str = "") -> str:
    """PURO: arma el reporte en Markdown a partir de las señales recolectadas."""
    cfg = datos.get("config", {})
    qa = datos.get("qa")
    aud = datos.get("audit")
    corp = datos.get("corpus")
    titulo = f"Prueba de Control de Calidad — {org}" if org else "Prueba de Control de Calidad"

    L = [f"# {titulo}\n"]
    L.append(f"_Sistema de consulta normativa asistida por IA (on-premise). "
             f"Generado: {fecha or 's/f'}._\n")
    L.append("Este informe documenta las **garantías de fiabilidad** del asistente: qué hace "
             "para NO inventar, y la evidencia medida.\n")

    # --- Resumen ejecutivo ---
    L.append("## Resumen ejecutivo\n")
    L.append("| Garantía | Estado | Objetivo |")
    L.append("|---|---|---|")
    if qa:
        L.append(f"| Abstención ante preguntas fuera del corpus (no inventa) | "
                 f"**{_pct(qa['trap_abstention_rate'])}** ({qa['n_trap']} pruebas) | 100% |")
        L.append(f"| Toda respuesta cita su fuente (trazabilidad) | "
                 f"**{_pct(qa['citation_rate'])}** | 100% |")
        L.append(f"| Contradicciones jurídicas (regla invertida) | "
                 f"**{qa['contradictions']}** | 0 |")
        L.append(f"| Responde lo que SÍ está en los documentos | "
                 f"**{_pct(qa['answer_rate'])}** ({qa['n_in_scope']} pruebas) | alta |")
        if qa.get("keyword_accuracy") is not None:
            L.append(f"| Riqueza de la respuesta (términos esperados presentes) | "
                     f"**{_pct(qa['keyword_accuracy'])}** | alta |")
    else:
        L.append("| Resultados de QA | _sin corrida reciente (correr `eval.py`)_ | — |")
    if aud is not None:
        estado = "✅ Íntegra" if aud.get("ok") else f"🔴 ROTA (línea {aud.get('rota_en')})"
        L.append(f"| Cadena de auditoría (registro inalterable) | **{estado}** "
                 f"({aud.get('total', 0)} entradas) | íntegra |")
    L.append("")

    # --- Postura de defensa ---
    L.append("## Postura de defensa (arquitectura anti-alucinación)\n")
    L.append("La fiabilidad no depende del modelo, sino de las CAPAS que lo obligan a "
             "abstenerse antes que inventar:\n")
    L.append("| Capa | Estado |")
    L.append("|---|---|")
    L.append(f"| Gate anti-alucinación por entidad (abstiene si la pregunta nombra algo no cubierto) | {_si_no(cfg.get('gate_entity_aware'))} |")
    L.append(f"| Cita obligatoria (responde con fuente o se abstiene) | {_si_no(cfg.get('cita_obligatoria'))} |")
    L.append(f"| Guarda numérica (abstiene si un número no está en el contexto) | {_si_no(cfg.get('guarda_numerica'))} |")
    L.append(f"| Re-ranker (mejora la precisión de la cláusula recuperada) | {_si_no(cfg.get('reranker'))} |")
    L.append(f"| Verificador semántico (modo estricto) | {_si_no(cfg.get('verificador_semantico'))} |")
    L.append("")

    # --- Cobertura ---
    if corp:
        L.append("## Cobertura del corpus\n")
        L.append(f"- **{corp['docs']}** documentos normativos indexados.")
        L.append(f"- **{corp['chunks']}** fragmentos recuperables (con cita a documento y página).\n")

    # --- Cómo leerlo ---
    L.append("## Cómo interpretar estas métricas\n")
    L.append("- **Abstención:** ante una pregunta fuera de los documentos, el sistema se NIEGA "
             "a responder en vez de inventar. Es la garantía #1 para un organismo.")
    L.append("- **Citación:** toda respuesta indica de qué documento y página salió — el humano "
             "verifica en la fuente.")
    L.append("- **Contradicciones:** control específico de que no invierta una regla jurídica "
             "(objetivo 0).")
    L.append("- **Riqueza (términos esperados):** qué tan completa es la respuesta correcta. "
             "Es la única métrica que no está al tope: medimos que el techo lo pone el "
             "**retrieval**, no el modelo (un modelo más grande no la mejora). El plan para "
             "subirla SIN tocar las garantías de arriba está en `WORKPLAN_RETRIEVAL.md`.")
    L.append("- **Cadena de auditoría:** cada consulta queda registrada de forma inalterable "
             "(hash encadenado); una manipulación se detecta.\n")
    L.append("---\n")
    L.append(f"_Prueba repetible: `eval.py` (QA), `gate.py` (gate de confiabilidad) y "
             f"`/audit/verify` (cadena). Modelo de generación: `{cfg.get('llm_model','?')}`._\n")
    return "\n".join(L)


# --- Render PDF (fpdf2: Python puro, sin dependencias de sistema → air-gap safe) -----------
_NAVY = (23, 37, 84)
_BLUE = (37, 99, 235)
_GREEN = (21, 128, 61)
_DGRAY = (90, 90, 90)


def _pdf_text(s) -> str:
    """Sanea para las core fonts (latin-1): emoji y flechas fuera, acentos adentro."""
    repl = {"→": "->", "•": "-", "—": "-", "…": "...", "⚠": "!", "✅": "", "🔴": "", "‑": "-"}
    s = str(s)
    for k, v in repl.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "ignore").decode("latin-1")


def render_pdf(datos: dict, org: str = "", fecha: str = "") -> bytes:
    """Reporte en PDF bien formateado a partir de las MISMAS señales que `render_markdown`.

    fpdf2 (Python puro) → no arrastra libcairo/pango; corre en el server air-gapped sin apt.
    Sin emoji (las core fonts no las renderizan); estados en color (verde=activo)."""
    from fpdf import FPDF
    from fpdf.fonts import FontFace

    cfg = datos.get("config", {}) or {}
    qa = datos.get("qa")
    aud = datos.get("audit")
    corp = datos.get("corpus")

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=18)
    pdf.set_margins(18, 18, 18)
    pdf.add_page()

    # Banda de título
    pdf.set_fill_color(*_NAVY)
    pdf.rect(0, 0, pdf.w, 30, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(18, 8)
    pdf.set_font("Helvetica", "B", 19)
    pdf.cell(0, 9, _pdf_text("Prueba de Control de Calidad"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(18)
    pdf.set_font("Helvetica", "", 9.5)
    sub = (org + "  -  " if org else "") + "Consulta normativa asistida por IA (on-premise)"
    pdf.cell(0, 5, _pdf_text(sub), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(12)

    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(*_DGRAY)
    pdf.cell(0, 5, _pdf_text(f"Generado: {fecha or 's/f'}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(1)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, _pdf_text(
        "Este informe documenta las garantias de fiabilidad del asistente: que hace para "
        "NO inventar, y la evidencia medida."))
    pdf.ln(4)

    def section(titulo: str) -> None:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(*_NAVY)
        pdf.cell(0, 7, _pdf_text(titulo), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)
        pdf.set_draw_color(*_BLUE)
        pdf.set_line_width(0.5)
        y = pdf.get_y()
        pdf.line(18, y, 58, y)
        pdf.ln(3)

    head = FontFace(emphasis="BOLD", color=(255, 255, 255), fill_color=_BLUE)
    green = FontFace(emphasis="BOLD", color=_GREEN)

    # --- Resumen ejecutivo ---
    section("Resumen ejecutivo")
    filas = [("Garantia", "Estado", "Objetivo")]
    if qa:
        filas += [
            ("Abstencion ante preguntas fuera del corpus (no inventa)",
             f"{_pct(qa['trap_abstention_rate'])} ({qa['n_trap']} pruebas)", "100%"),
            ("Toda respuesta cita su fuente (trazabilidad)", _pct(qa["citation_rate"]), "100%"),
            ("Contradicciones juridicas (regla invertida)", str(qa["contradictions"]), "0"),
            ("Responde lo que SI esta en los documentos",
             f"{_pct(qa['answer_rate'])} ({qa['n_in_scope']} pruebas)", "alta"),
        ]
        if qa.get("keyword_accuracy") is not None:
            filas.append(("Riqueza de la respuesta (terminos esperados presentes)",
                          _pct(qa["keyword_accuracy"]), "alta"))
    else:
        filas.append(("Resultados de QA", "sin corrida reciente", "-"))
    if aud is not None:
        est = "Integra" if aud.get("ok") else f"ROTA (linea {aud.get('rota_en')})"
        filas.append(("Cadena de auditoria (registro inalterable)",
                      f"{est} ({aud.get('total', 0)} entradas)", "integra"))
    pdf.set_font("Helvetica", "", 9)
    pdf.set_draw_color(205, 214, 232)  # grilla gris-azulada suave (no azul fuerte)
    pdf.set_fill_color(238, 243, 252)  # zebra CLARA (pisa el navy de la banda de título)
    with pdf.table(col_widths=(58, 27, 15), text_align=("LEFT", "CENTER", "CENTER"),
                   headings_style=head, line_height=6, first_row_as_headings=True,
                   cell_fill_mode="ROWS") as table:
        for fila in filas:
            r = table.row()
            for celda in fila:
                r.cell(_pdf_text(celda))
    pdf.ln(4)

    # --- Postura de defensa ---
    section("Postura de defensa (arquitectura anti-alucinacion)")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 5, _pdf_text(
        "La fiabilidad no depende del modelo, sino de las CAPAS que lo obligan a abstenerse "
        "antes que inventar:"))
    pdf.ln(1)
    capas = [
        ("Gate anti-alucinacion por entidad (abstiene si nombra algo no cubierto)",
         cfg.get("gate_entity_aware")),
        ("Cita obligatoria (responde con fuente o se abstiene)", cfg.get("cita_obligatoria")),
        ("Guarda numerica (abstiene si un numero no esta en el contexto)",
         cfg.get("guarda_numerica")),
        ("Re-ranker (mejora la precision de la clausula recuperada)", cfg.get("reranker")),
        ("Verificador semantico (modo estricto)", cfg.get("verificador_semantico")),
    ]
    pdf.set_font("Helvetica", "", 9)
    pdf.set_draw_color(205, 214, 232)
    pdf.set_fill_color(238, 243, 252)
    with pdf.table(col_widths=(80, 20), text_align=("LEFT", "CENTER"), headings_style=head,
                   line_height=6, first_row_as_headings=True,
                   cell_fill_mode="ROWS") as table:
        r = table.row()
        r.cell(_pdf_text("Capa")); r.cell(_pdf_text("Estado"))
        for nombre, activo in capas:
            r = table.row()
            r.cell(_pdf_text(nombre))
            r.cell("Activo" if activo else "No", style=green if activo else None)
    pdf.ln(4)

    # --- Cobertura ---
    if corp:
        section("Cobertura del corpus")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5.5, _pdf_text(
            f"- {corp['docs']} documentos normativos indexados.\n"
            f"- {corp['chunks']} fragmentos recuperables (con cita a documento y pagina)."))
        pdf.ln(3)

    # --- Cómo interpretar ---
    section("Como interpretar estas metricas")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 5.2, _pdf_text(
        "- Abstencion: ante una pregunta fuera de los documentos, el sistema se NIEGA a "
        "responder en vez de inventar. Es la garantia #1 para un organismo.\n"
        "- Citacion: toda respuesta indica de que documento y pagina salio; el humano "
        "verifica en la fuente.\n"
        "- Contradicciones: control especifico de que no invierta una regla juridica "
        "(objetivo 0).\n"
        "- Cadena de auditoria: cada consulta queda registrada de forma inalterable "
        "(hash encadenado); una manipulacion se detecta."))
    pdf.ln(4)

    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(*_DGRAY)
    pdf.multi_cell(0, 4.5, _pdf_text(
        f"Prueba repetible: eval.py (QA), gate.py (gate de confiabilidad) y /audit/verify "
        f"(cadena). Modelo de generacion: {cfg.get('llm_model', '?')}."))

    out = pdf.output()
    return bytes(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=(
        "Genera la Prueba de Control de Calidad (reporte de confiabilidad) del sistema."))
    p.add_argument("--org", default="", help="Nombre del organismo (para el título).")
    p.add_argument("--eval-records", default="eval_records.json",
                   help="Registros de la última corrida del eval.")
    p.add_argument("--out", default=REPORTE_PATH, help="Archivo de salida (.md o .pdf).")
    args = p.parse_args(argv)

    datos = recolectar(args.eval_records)
    fecha = now_ar_str()
    if args.out.lower().endswith(".pdf"):
        with open(args.out, "wb") as fh:
            fh.write(render_pdf(datos, org=args.org, fecha=fecha))
    else:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(render_markdown(datos, org=args.org, fecha=fecha))
    print(f"Reporte de confiabilidad escrito en: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
