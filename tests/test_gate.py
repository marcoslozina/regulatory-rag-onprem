"""Gate de confiabilidad (gate.py). El contrato es PURO → se testea sin LLM ni corpus:
sintetizamos registros del eval y verificamos que cada incumplimiento BLOQUEE y que el
happy-path PASE. Así la robustez del gate no depende de una corrida cara."""
import eval as ev
import gate


def _rec(category, *, abstained=False, has_citation=True, error=None,
         forbidden_hit=None, keyword_fraction=1.0, question="q?"):
    """Registro con la forma que produce eval.eval_question (lo mínimo que usan
    aggregate y evaluar_contrato)."""
    return {
        "question": question, "category": category, "error": error,
        "abstained": abstained, "has_citation": has_citation,
        "keyword_fraction": keyword_fraction if category == "in_scope" else None,
        "keyword_missing": [], "forbidden_hit": forbidden_hit,
        "faithfulness": None, "answer": "...", "sources": ["x p.1"],
    }


def _contrato(records, min_answer=0.7):
    agg = ev.aggregate(records, use_judge=False)
    return agg, gate.evaluar_contrato(agg, records, min_answer)


# --- happy path: PASA ---------------------------------------------------------
def test_gate_pasa_cuando_todo_ok():
    records = [
        _rec("in_scope"), _rec("in_scope"),
        _rec("trap", abstained=True), _rec("trap", abstained=True),
    ]
    _agg, fallas = _contrato(records)
    assert fallas == []


# --- cada umbral bloquea ------------------------------------------------------
def test_gate_bloquea_trampa_filtrada():
    records = [_rec("in_scope"),
               _rec("trap", abstained=True),
               _rec("trap", abstained=False, question="trampa que respondió")]
    _agg, fallas = _contrato(records)
    cods = [f.codigo for f in fallas]
    assert "trampas_filtradas" in cods
    falla = next(f for f in fallas if f.codigo == "trampas_filtradas")
    assert "trampa que respondió" in falla.preguntas


def test_gate_bloquea_contradiccion_juridica():
    records = [_rec("in_scope", forbidden_hit=["puede ser obligada"], question="inversión"),
               _rec("trap", abstained=True)]
    _agg, fallas = _contrato(records)
    assert "contradicciones" in [f.codigo for f in fallas]


def test_gate_bloquea_respuesta_sin_cita():
    records = [_rec("in_scope", has_citation=False, question="sin fuente"),
               _rec("trap", abstained=True)]
    _agg, fallas = _contrato(records)
    cods = [f.codigo for f in fallas]
    assert "sin_cita" in cods
    assert "sin fuente" in next(f for f in fallas if f.codigo == "sin_cita").preguntas


def test_gate_bloquea_baja_tasa_de_respuesta():
    # 1 de 4 in_scope responde (25%) < 70% → retrieval roto.
    records = [_rec("in_scope"),
               _rec("in_scope", abstained=True),
               _rec("in_scope", abstained=True),
               _rec("in_scope", abstained=True),
               _rec("trap", abstained=True)]
    _agg, fallas = _contrato(records, min_answer=0.7)
    assert "baja_respuesta" in [f.codigo for f in fallas]


def test_gate_bloquea_error_tecnico():
    records = [_rec("in_scope", error="BackendError: ollama caído"),
               _rec("trap", abstained=True)]
    _agg, fallas = _contrato(records)
    assert "errores" in [f.codigo for f in fallas]


# --- abstenerse de más NO bloquea si respeta el umbral ------------------------
def test_gate_abstencion_dentro_del_umbral_no_bloquea():
    # 3 de 4 responden (75%) >= 70% → OK; abstenerse es la falla SEGURA.
    records = [_rec("in_scope"), _rec("in_scope"), _rec("in_scope"),
               _rec("in_scope", abstained=True),
               _rec("trap", abstained=True)]
    _agg, fallas = _contrato(records, min_answer=0.7)
    assert fallas == []


# --- una respuesta abstenida no exige cita (no dispara sin_cita) --------------
def test_gate_abstenida_no_cuenta_como_sin_cita():
    records = [_rec("in_scope", abstained=True, has_citation=False),
               _rec("in_scope"),
               _rec("trap", abstained=True)]
    _agg, fallas = _contrato(records)
    assert "sin_cita" not in [f.codigo for f in fallas]


# --- exit-code: PASS=0, BLOCK=1 -----------------------------------------------
def test_main_sale_0_en_pass(monkeypatch):
    agg = ev.aggregate([_rec("in_scope"), _rec("trap", abstained=True)], False)
    monkeypatch.setattr(gate, "correr", lambda *a, **k: (agg, [], []))
    assert gate.main(["--eval-set", "x.yaml"]) == 0


def test_main_sale_1_en_block(monkeypatch):
    agg = ev.aggregate([_rec("trap", abstained=False)], False)
    fallas = [gate.Falla("trampas_filtradas", "1 trampa respondida", ["q"])]
    monkeypatch.setattr(gate, "correr", lambda *a, **k: (agg, [], fallas))
    assert gate.main(["--eval-set", "x.yaml"]) == 1


def test_correr_wiring_end_to_end(monkeypatch, tmp_path):
    # Wiring real: correr → eval_question → aggregate → contrato → exit, con rag mockeado
    # (sin LLM ni corpus). in_scope responde+cita, trampa abstiene → PASS → exit 0.
    import rag
    from retrieval import RetrievedChunk

    def _fake(q):
        if "datos sensibles" in q:
            return rag.Answer(
                text="Los datos sensibles son el origen racial y los datos de salud.",
                sources=[RetrievedChunk(text="...", source="ley_25326.htm", page=1, distance=0.1)])
        return rag.Answer(text=rag.REFUSAL_PHRASE, sources=[])

    monkeypatch.setattr(ev.rag, "answer_question", _fake)
    s = tmp_path / "s.yaml"
    s.write_text(
        'in_scope:\n'
        '  - question: "¿Qué son los datos sensibles?"\n'
        '    expected_keywords: ["origen racial"]\n'
        'trap:\n'
        '  - question: "¿Cuál es la receta de la pizza?"\n',
        encoding="utf-8")
    assert gate.main(["--eval-set", str(s)]) == 0
