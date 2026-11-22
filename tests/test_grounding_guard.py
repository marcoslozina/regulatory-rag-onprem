"""Guarda de fundamentación numérica/entidad (groundingguard) — anti-fabricación
POST-generación, opt-in RAG_GUARD. Validada contra contextos reales + held-out:
0% falso-positivo. Estos tests fijan el contrato: caza números/entidades no
fundamentados, NO rompe respuestas buenas (normalización, exención de echo, dígitos
de lista), y respeta el opt-in."""
import groundingguard as gg
import rag
from retrieval import RetrievedChunk


def _chunk(text: str) -> RetrievedChunk:
    return RetrievedChunk(text=text, source="ley_x.txt", page=1, distance=0.1)


# --- opt-in (cero cambio si RAG_GUARD no se setea) ---
def test_guard_disabled_by_default(monkeypatch):
    monkeypatch.delenv("RAG_GUARD", raising=False)
    assert gg.guard_enabled() is False


def test_guard_enabled_by_env(monkeypatch):
    monkeypatch.setenv("RAG_GUARD", "1")
    assert gg.guard_enabled() is True


# --- caza fabricación numérica ---
def test_flags_ungrounded_number():
    v = gg.check_answer(
        "La provincia se divide en 12 departamentos.",
        [_chunk("El territorio se divide en diecisiete departamentos.")],
    )
    assert not v.grounded and 12 in v.ungrounded_numbers


def test_flags_ungrounded_year_mandate():
    # 'cuatro años' fabricado vs contexto 'seis años'
    v = gg.check_answer(
        "El directorio dura cuatro años.",
        [_chunk("Los directores duran seis anios en sus funciones.")],
    )
    assert not v.grounded and 4 in v.ungrounded_numbers


# --- NO rompe respuestas buenas (el 0% de falso-positivo) ---
def test_word_number_normalization_grounded():
    v = gg.check_answer(
        "El mínimo es de diez (10) asociados.",
        [_chunk("Se constituye con un minimo de diez asociados.")],
    )
    assert v.grounded


def test_seis_parentesis_seis_grounded():
    v = gg.check_answer(
        "Prescribe a los seis (6) años.",
        [_chunk("La accion prescribe a los seis anios de cometido el delito.")],
    )
    assert v.grounded


def test_ignores_enumeration_digits():
    # '1.' '2.' de lista (sin unidad) no son claims -> no se chequean
    v = gg.check_answer(
        "Los requisitos son: 1. tener domicilio; 2. ser mayor.",
        [_chunk("Requisitos: tener domicilio y ser mayor de edad.")],
    )
    assert v.grounded


def test_question_number_exempted():
    v = gg.check_answer(
        "El articulo 16 fija el plazo de cinco días.",
        [_chunk("El responsable rectifica en cinco dias habiles.")],
        question="Segun el articulo 16 de la Ley 25.326, cual es el plazo?",
    )
    assert v.grounded


def test_ignores_dates():
    v = gg.check_answer(
        "La Ley 20.337 del 2/5/73 exige diez asociados.",
        [_chunk("Se requieren diez asociados como minimo.")],
    )
    assert v.grounded


# --- entidad jurisdiccional fabricada ---
def test_flags_ungrounded_entity():
    v = gg.check_answer(
        "La capital de Entre Ríos es Salta.",
        [_chunk("El territorio de Entre Rios. La capital es Parana.")],
        question="Cual es la capital de Entre Rios?",
    )
    assert not v.grounded and "salta" in v.ungrounded_entities


# --- integración con el answer path ---
def _patch_gate(monkeypatch, chunk, answer_text):
    monkeypatch.setattr(rag, "_retrieve_and_gate",
                        lambda *a, **k: rag._Gate([chunk], 0.1, "ok", None))
    monkeypatch.setattr(rag.generation, "generate_answer",
                        lambda q, chunks: answer_text)


def test_answer_abstains_on_fabricated_number(monkeypatch):
    monkeypatch.setenv("RAG_GUARD", "1")
    _patch_gate(monkeypatch, _chunk("Los directores duran seis anios."),
                "El directorio dura cuatro años.")
    ans = rag._answer_question_uncached("cuantos anios dura el directorio?", tenant="default")
    assert ans.text == rag.REFUSAL_PHRASE
    assert ans.sources == []


def test_answer_passes_grounded_with_guard_on(monkeypatch):
    monkeypatch.setenv("RAG_GUARD", "1")
    _patch_gate(monkeypatch, _chunk("Los directores duran seis anios."),
                "El directorio dura seis (6) años.")
    ans = rag._answer_question_uncached("cuantos anios dura el directorio?", tenant="default")
    assert rag.REFUSAL_PHRASE not in ans.text
    assert ans.sources  # respuesta fundamentada trae fuentes


def test_guard_off_leaves_behavior_intact(monkeypatch):
    monkeypatch.delenv("RAG_GUARD", raising=False)
    _patch_gate(monkeypatch, _chunk("Los directores duran seis anios."),
                "El directorio dura cuatro años.")  # fabricado
    ans = rag._answer_question_uncached("cuantos anios dura el directorio?", tenant="default")
    # sin la guarda, el comportamiento actual queda intacto (no abstiene)
    assert rag.REFUSAL_PHRASE not in ans.text
    assert ans.sources
