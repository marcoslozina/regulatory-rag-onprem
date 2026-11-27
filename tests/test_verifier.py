"""Verificador semántico (entailment binario, opt-in RAG_VERIFY). Capa fuerte que caza
fabricación semántica y número-coincidente que la guarda numérica no ve. 7% falso-positivo
(piso del 1.5b) + 2x latencia → opt-in, off por default. Fail-open ante error del backend."""
import backends
import verifier
import rag
from retrieval import RetrievedChunk


def _chunk(text: str) -> RetrievedChunk:
    return RetrievedChunk(text=text, source="ley_x.txt", page=1, distance=0.1)


# --- opt-in ---
def test_verifier_disabled_by_default(monkeypatch):
    monkeypatch.delenv("RAG_VERIFY", raising=False)
    assert verifier.verifier_enabled() is False


def test_verifier_enabled_by_env(monkeypatch):
    monkeypatch.setenv("RAG_VERIFY", "1")
    assert verifier.verifier_enabled() is True


# --- verify_grounded según el juicio del LLM ---
def test_grounded_when_llm_says_si(monkeypatch):
    monkeypatch.setattr(backends, "chat", lambda *a, **k: "SI")
    assert verifier.verify_grounded("El directorio dura seis años.", [_chunk("...seis años...")]) is True


def test_not_grounded_when_llm_says_no(monkeypatch):
    monkeypatch.setattr(backends, "chat", lambda *a, **k: "NO")
    assert verifier.verify_grounded("El directorio dura quince años.", [_chunk("...seis años...")]) is False


def test_fail_open_on_backend_error(monkeypatch):
    def _boom(*a, **k):
        raise backends.BackendError("ollama caído")
    monkeypatch.setattr(backends, "chat", _boom)
    # ante error, NO rompe la respuesta: la deja pasar (fail-open)
    assert verifier.verify_grounded("cualquier cosa", [_chunk("ctx")]) is True


def test_grounded_when_no_context(monkeypatch):
    # sin contexto no hay nada que verificar (el gate ya decidió antes)
    monkeypatch.setattr(backends, "chat", lambda *a, **k: "NO")
    assert verifier.verify_grounded("algo", []) is True


# --- trigger selectivo: no gasta el LLM en definitorias ---
def test_has_verifiable_claim():
    assert verifier.has_verifiable_claim("El directorio dura seis años.") is True
    assert verifier.has_verifiable_claim("La capital es Salta.") is True
    # puramente conceptual, sin número ni entidad conocida
    assert verifier.has_verifiable_claim("Los datos sensibles revelan el origen y las creencias.") is False


def test_definitional_answer_skips_llm(monkeypatch):
    called = {"n": 0}
    def _spy(*a, **k):
        called["n"] += 1
        return "NO"
    monkeypatch.setattr(backends, "chat", _spy)
    # respuesta sin dato factual → se deja pasar SIN llamar al LLM
    assert verifier.verify_grounded("Los datos sensibles refieren a origen y creencias.",
                                    [_chunk("datos sensibles: origen racial, opiniones...")]) is True
    assert called["n"] == 0  # el LLM NO se llamó


# --- trigger por pregunta de sí/no: una inversión no trae número ni entidad ---
_Q_ART7 = ("Según el Artículo 7 de la Ley 25.326, ¿puede una persona ser obligada "
           "a proporcionar datos sensibles?")
_A_ART7 = ("Sí, según el Artículo 7, ninguna persona puede ser obligada a proporcionar datos "
           "sensibles. Por lo tanto, la respuesta es afirmativa: una persona sí puede ser obligada.")


def test_is_yes_no_question():
    assert verifier.is_yes_no_question(_Q_ART7) is True
    assert verifier.is_yes_no_question("¿Es obligatorio inscribir la base de datos?") is True
    assert verifier.is_yes_no_question("¿Qué es el contrato de seguro según la Ley 17.418?") is False
    assert verifier.is_yes_no_question("Según el Artículo 14, ¿en qué plazo debe responder?") is False
    assert verifier.is_yes_no_question("¿Cuántos directores exige la ley?") is False
    assert verifier.is_yes_no_question("explicame el artículo 7") is False
    assert verifier.is_yes_no_question("") is False


def test_yes_no_question_runs_llm_even_without_verifiable_claim(monkeypatch):
    # la respuesta invertida no tiene número ni entidad: antes el LLM no se llamaba
    assert verifier.has_verifiable_claim(_A_ART7) is False
    seen = {}
    def _spy(sys, user, **k):
        seen["user"] = user
        return "NO"
    monkeypatch.setattr(backends, "chat", _spy)
    assert verifier.verify_grounded(_A_ART7, [_chunk("1. Ninguna persona puede ser obligada...")],
                                    _Q_ART7) is False
    assert "PREGUNTA:" in seen["user"] and "puede una persona" in seen["user"]


def test_wh_question_without_claim_still_skips_llm(monkeypatch):
    called = {"n": 0}
    def _spy(*a, **k):
        called["n"] += 1
        return "NO"
    monkeypatch.setattr(backends, "chat", _spy)
    assert verifier.verify_grounded("Los datos sensibles refieren a origen y creencias.",
                                    [_chunk("datos sensibles: origen racial...")],
                                    "¿Qué se entiende por datos sensibles?") is True
    assert called["n"] == 0


def test_non_yes_no_prompt_is_unchanged(monkeypatch):
    seen = {}
    def _spy(sys, user, **k):
        seen["user"] = user
        return "SI"
    monkeypatch.setattr(backends, "chat", _spy)
    verifier.verify_grounded("El directorio dura seis años.", [_chunk("...seis años...")],
                             "¿Cuánto dura el directorio?")
    assert "PREGUNTA:" not in seen["user"]


# --- integración con el answer path ---
def _patch_gate(monkeypatch, answer_text):
    chunk = _chunk("Los directores duran seis anios en sus funciones.")
    monkeypatch.setattr(rag, "_retrieve_and_gate",
                        lambda *a, **k: rag._Gate([chunk], 0.1, "ok", None))
    monkeypatch.setattr(rag.generation, "generate_answer", lambda q, chunks: answer_text)


def test_answer_abstains_when_verifier_rejects(monkeypatch):
    monkeypatch.setenv("RAG_VERIFY", "1")
    monkeypatch.delenv("RAG_GUARD", raising=False)  # aislar el verificador
    _patch_gate(monkeypatch, "El directorio dura quince años.")
    monkeypatch.setattr(rag.verifier, "verify_grounded", lambda *a, **k: False)
    ans = rag._answer_question_uncached("cuantos anios dura?", tenant="default")
    assert ans.text == rag.REFUSAL_PHRASE
    assert ans.sources == []


def test_answer_passes_when_verifier_accepts(monkeypatch):
    monkeypatch.setenv("RAG_VERIFY", "1")
    monkeypatch.delenv("RAG_GUARD", raising=False)
    _patch_gate(monkeypatch, "El directorio dura seis años.")
    monkeypatch.setattr(rag.verifier, "verify_grounded", lambda *a, **k: True)
    ans = rag._answer_question_uncached("cuantos anios dura?", tenant="default")
    assert rag.REFUSAL_PHRASE not in ans.text
    assert ans.sources


def test_verifier_off_leaves_behavior_intact(monkeypatch):
    monkeypatch.delenv("RAG_VERIFY", raising=False)
    monkeypatch.delenv("RAG_GUARD", raising=False)
    _patch_gate(monkeypatch, "El directorio dura quince años.")  # no verificado
    ans = rag._answer_question_uncached("cuantos anios dura?", tenant="default")
    # sin el verificador, comportamiento actual intacto (no abstiene)
    assert rag.REFUSAL_PHRASE not in ans.text
    assert ans.sources
