"""Tests del parser del juez de fidelidad (eval._parse_verdict).

Regresión del bug que daba 0% falso: el parser viejo devolvía NO ante
cualquier 'no' suelto (palabra comunísima en español). El veredicto
estructurado 'VEREDICTO: SI/NO' debe primar sobre cualquier 'no' del texto.
"""
import importlib

evalmod = importlib.import_module("eval")


def test_veredicto_si_explicito():
    assert evalmod._parse_verdict("VEREDICTO: SI") == "SI"
    assert evalmod._parse_verdict("veredicto: sí") == "SI"


def test_veredicto_no_explicito():
    assert evalmod._parse_verdict("VEREDICTO: NO") == "NO"


def test_regresion_no_suelto_no_engaña():
    """El bug original: 'no' en la explicación no debe forzar NO si el
    veredicto estructurado dice SI."""
    raw = "La respuesta no agrega nada externo y todo está sostenido.\nVEREDICTO: SI"
    assert evalmod._parse_verdict(raw) == "SI"


def test_razonamiento_largo_con_tag_final():
    raw = (
        "Analizo cada afirmación. La forma de gobierno aparece en el contexto. "
        "No hay datos inventados.\nVEREDICTO: SI"
    )
    assert evalmod._parse_verdict(raw) == "SI"


def test_sin_tag_usa_ultimo_token():
    # Sin etiqueta estructurada, cae al último SI/NO suelto.
    assert evalmod._parse_verdict("creo que si") == "SI"


def test_sin_señal_devuelve_error():
    assert evalmod._parse_verdict("respuesta ambigua sin veredicto") == "ERROR"
    assert evalmod._parse_verdict("") == "ERROR"


def test_strip_citations_quita_fuente_y_fragmento():
    txt = "El objeto es la protección de datos (Fuente: ley.pdf, pág. 1)."
    assert "Fuente" not in evalmod._strip_citations(txt)
    assert "protección de datos" in evalmod._strip_citations(txt)

    txt2 = "Posadas es la sede (Fragmento 3, pág. 4) de la convención."
    out = evalmod._strip_citations(txt2)
    assert "Fragmento" not in out and "Posadas es la sede" in out


def test_strip_citations_sin_citas_no_rompe():
    txt = "Una respuesta sin citas."
    assert evalmod._strip_citations(txt) == "Una respuesta sin citas."


# --- did_abstain: la frase debe ser PREDOMINANTE, no un mero substring -------


def test_abstain_frase_exacta():
    """Abstención real (gate o LLM): la respuesta ES la frase de rechazo."""
    assert evalmod.did_abstain(evalmod.REFUSAL_PHRASE) is True
    assert evalmod.did_abstain("  " + evalmod.REFUSAL_PHRASE + "  ") is True


def test_abstain_frase_con_cola_trivial():
    """Una cola corta (puntuación o una disculpa breve) sigue siendo abstención."""
    assert evalmod.did_abstain(evalmod.REFUSAL_PHRASE + " Disculpá.") is True


def test_no_abstain_respuesta_real_que_menciona_la_frase():
    """Regresión 'Capital de Misiones': responde bien Y echa la frase en el medio.
    Eso es una RESPUESTA (tiene contenido sustancial), NO una abstención."""
    txt = (
        "La capital de la Provincia de Misiones es Posadas, según el Artículo 50 "
        "(Fuente: constitucion_misiones.pdf, pág. 50). "
        + evalmod.REFUSAL_PHRASE
    )
    assert evalmod.did_abstain(txt) is False


def test_no_abstain_sin_la_frase():
    assert evalmod.did_abstain("La forma de gobierno es representativa.") is False
