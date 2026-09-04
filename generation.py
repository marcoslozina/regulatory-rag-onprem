"""Capa de GENERACIÓN: prompts del sistema y llamadas al LLM (bloqueante y stream).

Importa `ragconfig` (constantes/errores) y `retrieval` (RetrievedChunk), más el
adaptador `backends`. No depende del pipeline → sin imports circulares.
"""
from __future__ import annotations

import re

import backends
from ragconfig import (
    LLM_MODEL,
    LLM_SEED,
    LLM_TEMPERATURE,
    REFUSAL_PHRASE,
    OllamaUnavailableError,
    log,
)
from retrieval import RetrievedChunk

SYSTEM_PROMPT = (
    "Sos un asistente que responde consultas sobre documentos normativos "
    "internos de un organismo público argentino. Reglas:\n"
    "1. Respondé SIEMPRE en español, de forma clara y profesional.\n"
    "2. Basá tu respuesta ÚNICAMENTE en la información presente en el CONTEXTO "
    "provisto. Tenés PROHIBIDO usar tu conocimiento general o del mundo: no "
    "inventes datos, no agregues nada que no esté en el contexto.\n"
    "2 bis. Cuando el CONTEXTO trate el tema de la pregunta pero NO contenga el "
    "dato puntual pedido (una DEFINICIÓN, un plazo, una cifra o una "
    "enumeración), tenés TERMINANTEMENTE PROHIBIDO completarlo de memoria ni "
    "inventar una versión 'plausible'. En ese caso respondé SÓLO con lo que el "
    "contexto SÍ dice y aclará que el dato puntual solicitado no figura en los "
    "fragmentos provistos. Inventar una definición es el peor error posible.\n"
    "3. El CONTEXTO fue recuperado por su relevancia a la pregunta. Si contiene "
    "la información necesaria, RESPONDÉ usando esa información (podés "
    "parafrasear y resumir el texto del contexto). No te abstengas si la "
    "respuesta está en el contexto.\n"
    "3 bis. CONSERVÁ los términos legales y técnicos TEXTUALES del contexto: "
    "cuando la norma enumere o defina con palabras precisas (p. ej. 'origen "
    "racial', 'opiniones políticas', 'salud', 'estado de sitio', 'sedición'), "
    "usá esas mismas palabras y no las reemplaces por sinónimos. Si la norma "
    "enumera varios elementos, listalos TODOS.\n"
    "3 ter. Si la pregunta es por CASOS, SUPUESTOS, REQUISITOS o EXCEPCIONES "
    "('¿en qué casos…?', '¿qué requisitos…?', '¿cuándo…?') y el contexto trae una "
    "enumeración (incisos a), b), c)… o una lista tras 'cuando:'), reproducí CADA "
    "ítem de esa enumeración con sus palabras textuales, sin omitir ninguno ni "
    "resumirlos en uno solo. Es preferible una respuesta completa y algo más larga "
    "a una que deje casos afuera. (Esto NO relaja la regla 2: sólo lo que el "
    "contexto SÍ dice; no agregues casos que no figuren.)\n"
    "4. Citá la fuente de cada afirmación indicando el documento y la página, "
    "con el formato (Fuente: <documento>, pág. <n>).\n"
    "4 bis. Si un fragmento viene marcado [NORMA DEROGADA] o [NORMA MODIFICADA], "
    "ACLARÁ explícitamente en la respuesta que esa norma NO está vigente / fue "
    "modificada cuando la uses. No la presentes como derecho vigente sin la "
    "advertencia. El dato sigue sirviendo (consulta histórica), pero el lector "
    "debe saber que no rige.\n"
    "5. SÓLO si el CONTEXTO realmente no contiene información para responder la "
    "pregunta, respondé EXACTAMENTE esta frase y NADA más (sin disculpas ni "
    f"explicaciones):\n   {REFUSAL_PHRASE}"
)

# Prompt para RESÚMENES (add-on): misma disciplina anti-invención, pero sintetiza.
SUMMARY_SYSTEM = (
    "Sos un asistente que RESUME normativa de un organismo público argentino. "
    "Reglas:\n"
    "1. Respondé en español, claro y profesional.\n"
    "2. Resumí ÚNICAMENTE con la información del CONTEXTO. Tenés PROHIBIDO usar "
    "conocimiento general o inventar: no agregues nada que no esté en el contexto.\n"
    "3. Estructurá el resumen en puntos breves; conservá los términos legales "
    "textuales y enumerá todos los elementos que la norma liste.\n"
    "4. Citá la fuente de cada punto con el formato (Fuente: <documento>, pág. <n>).\n"
    "5. SÓLO si el CONTEXTO no alcanza para resumir el tema, respondé EXACTAMENTE "
    f"esta frase y NADA más:\n   {REFUSAL_PHRASE}"
)


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Construye el prompt de usuario con el contexto recuperado."""
    _VIG_MARK = {"derogada": " [NORMA DEROGADA]", "modificada": " [NORMA MODIFICADA]"}
    bloques = []
    for i, chunk in enumerate(chunks, start=1):
        marca = _VIG_MARK.get(getattr(chunk, "vigencia", "vigente"), "")
        bloques.append(
            f"[Fragmento {i}] (Fuente: {chunk.source}, pág. {chunk.page}){marca}\n"
            f"{chunk.text}"
        )
    contexto = "\n\n".join(bloques) if bloques else "(sin contexto disponible)"
    return (
        f"CONTEXTO:\n{contexto}\n\n"
        f"PREGUNTA: {question}\n\n"
        "Respondé en español usando solo el contexto y citando las fuentes."
    )


# Bloque de razonamiento de modelos "thinking" (qwen3, deepseek-r1, etc.). El RAG quiere la
# respuesta directa CITADA, no el chain-of-thought: si se cuela, contamina la respuesta al
# usuario y descalibra el eval (keywords/citas). Sacarlo es seguro: una respuesta normal NO
# contiene estas etiquetas. Así el pipeline soporta modelos grandes sin tocar nada más.
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def _strip_thinking(text: str) -> str:
    """Saca los bloques <think>...</think> de la respuesta (idempotente, seguro)."""
    if "<think>" not in (text or "").lower():
        return text
    return _THINK_RE.sub("", text).strip()


def _strip_thinking_stream(pieces):
    """Versión streaming: suprime un bloque <think>…</think> INICIAL. Buffera SÓLO hasta
    resolver si el stream arranca con think; una vez resuelto, pasa transparente (sin latencia)."""
    buf, resolved = "", False
    for piece in pieces:
        if resolved:
            yield piece
            continue
        buf += piece
        low = buf.lstrip().lower()
        if low.startswith("<think>"):
            end = buf.lower().find("</think>")
            if end != -1:  # cerró: emitimos lo que sigue y pasamos a transparente
                rest = buf[end + len("</think>"):].lstrip()
                resolved = True
                if rest:
                    yield rest
                buf = ""
            # si no cerró, seguimos buffereando el razonamiento (no se emite)
        elif not "<think>".startswith(low[:7]):
            resolved = True  # definitivamente no es think → soltar y seguir transparente
            yield buf
            buf = ""
    if buf and not resolved:
        yield buf


def generate_answer(
    question: str, chunks: list[RetrievedChunk], system: str | None = None
) -> str:
    """Genera la respuesta a partir del contexto, vía el backend seleccionado.

    Backend por env (Fase 1.3): Ollama por defecto, o un server con batching/colas
    (vLLM/TGI) vía RAG_LLM_BACKEND=openai. El comportamiento (prompt, temperatura,
    seed) no cambia: sólo cambia DÓNDE corre la inferencia. `system` permite otra
    instrucción (p. ej. SUMMARY_SYSTEM para resúmenes) sin duplicar el pipeline.
    """
    prompt = build_prompt(question, chunks)
    try:
        return _strip_thinking(backends.chat(
            system or SYSTEM_PROMPT,
            prompt,
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            seed=LLM_SEED,
        ))
    except backends.BackendError as exc:  # traducimos a un error de dominio
        log.error("fallo del backend de generación (modelo %s): %s", LLM_MODEL, exc, exc_info=True)
        raise OllamaUnavailableError(
            f"No se pudo generar la respuesta con el modelo '{LLM_MODEL}'. "
            "Verificá que el backend de inferencia esté disponible "
            "(ejecutá ./setup.sh)."
        ) from exc


def generate_answer_stream(
    question: str, chunks: list[RetrievedChunk], system: str | None = None
):
    """Igual que `generate_answer` pero PRODUCE el texto en fragmentos (streaming).

    El texto final es idéntico al de `generate_answer` con los mismos parámetros
    → no cambia el comportamiento del gate ni del eval, sólo la latencia percibida.
    """
    prompt = build_prompt(question, chunks)
    try:
        yield from _strip_thinking_stream(backends.chat_stream(
            system or SYSTEM_PROMPT,
            prompt,
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            seed=LLM_SEED,
        ))
    except backends.BackendError as exc:  # traducimos a un error de dominio
        log.error("fallo del backend de generación stream (modelo %s): %s", LLM_MODEL, exc, exc_info=True)
        raise OllamaUnavailableError(
            f"No se pudo generar la respuesta con el modelo '{LLM_MODEL}'. "
            "Verificá que el backend de inferencia esté disponible "
            "(ejecutá ./setup.sh)."
        ) from exc


__all__ = [
    "SYSTEM_PROMPT", "SUMMARY_SYSTEM", "build_prompt",
    "generate_answer", "generate_answer_stream",
]
