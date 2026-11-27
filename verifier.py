"""Verificador semántico (entailment binario) — capa anti-fabricación FUERTE, opt-in.

Segunda línea después de la guarda numérica ([[groundingguard]]): usa el MISMO LLM como
verificador binario "¿el contexto respalda TODO lo afirmado? SI/NO". Un chequeo binario es
tarea mucho más simple que generar, y caza lo que la guarda numérica NO puede: fabricación
SEMÁNTICA (órgano equivocado sin número) y número FABRICADO que coincide con otro dato del
contexto. Si el verificador dice que la respuesta NO está respaldada → el sistema abstiene.

Costo medido (A/B 77 pares): 7% falso-positivo (piso del 1.5b; NO baja con prompt —
aflojarlo lo dispara a 88%, es hipersensible al framing) + ~2x latencia (segundo llamado
al LLM). Por eso es OPT-IN (`RAG_VERIFY=1`) y off por default: es "modo estricto" para
alto riesgo, no el default del demo. Con un modelo verificador más grande (GPU) el 7%
baja fuerte. FAIL-OPEN: si el LLM del verificador falla, deja pasar la respuesta (no
rompe el demo por un error transitorio; la guarda numérica ya corrió antes).
"""
from __future__ import annotations

import logging
import os
import re

import backends
import groundingguard
from ragconfig import LLM_MODEL, LLM_SEED, log

__all__ = ["verifier_enabled", "verify_grounded", "has_verifiable_claim", "is_yes_no_question"]

# Palabras interrogativas: si aparece alguna al arrancar la pregunta, NO es de sí/no.
_WH_WORDS = frozenset({
    "qué", "que", "cuál", "cual", "cuáles", "cuales", "quién", "quien", "quiénes",
    "quienes", "cómo", "como", "cuándo", "cuando", "dónde", "donde", "cuánto", "cuanto",
    "cuánta", "cuanta", "cuántos", "cuantos", "cuántas", "cuantas",
})

_SYS = (
    "Sos un verificador estricto de respuestas legales. Te doy un CONTEXTO y una "
    "RESPUESTA. Decidís si TODO lo que afirma la respuesta está EXPLÍCITAMENTE "
    "respaldado por el contexto. Si algún dato (número, nombre, plazo) no está en el "
    "contexto, respondé NO. Respondé UNA sola palabra: SI o NO."
)


def verifier_enabled() -> bool:
    """¿Está habilitado el verificador semántico? OPT-IN por env (off = comportamiento
    actual). Es 'modo estricto': suma latencia y ~7% de sobre-abstención."""
    return os.environ.get("RAG_VERIFY", "").strip().lower() in ("1", "true", "yes", "on")


def has_verifiable_claim(answer: str) -> bool:
    """¿La respuesta afirma algún dato factual (número o entidad) que valga la pena
    verificar? Una respuesta puramente definitoria/conceptual no tiene nada que
    fabricar → no gastamos el llamado al LLM en ella. Reusa la detección de la guarda."""
    return bool(groundingguard._factual_numbers(answer) or groundingguard._entities(answer))


def is_yes_no_question(question: str) -> bool:
    """¿La pregunta se responde con sí/no? Mira lo que sigue al ÚLTIMO '¿' (así ignora un
    prefijo como 'Según el Artículo 7 de la Ley X, ¿puede...?') y es de sí/no si ninguna de
    sus primeras 3 palabras es interrogativa ('¿En qué plazo...?' no lo es)."""
    q = question or ""
    i = q.rfind("¿")
    if i == -1:
        return False
    tokens = re.findall(r"\w+", q[i + 1:].lower())[:3]
    return bool(tokens) and not any(t in _WH_WORDS for t in tokens)


def verify_grounded(answer: str, chunks, question: str = "") -> bool:
    """¿La respuesta está respaldada por el contexto recuperado? True = fundamentada
    (dejar pasar); False = el verificador detecta afirmación no respaldada (abstener).

    TRIGGER SELECTIVO: si la respuesta no afirma ningún dato factual (número/entidad),
    no hay nada que fabricar → se deja pasar SIN llamar al LLM (ahorra la 2x latencia en
    las definitorias y evita falsos positivos en ellas).
    FAIL-OPEN: ante cualquier error del backend, devuelve True (no rompe la respuesta).
    `chunks`: lista de RetrievedChunk (usa .text) o strings."""
    context = "\n\n".join(getattr(c, "text", c) for c in chunks) if chunks else ""
    if not context:
        return True  # sin contexto no hay nada que verificar (el gate ya decidió antes)
    yes_no = is_yes_no_question(question)
    if not has_verifiable_claim(answer) and not yes_no:
        return True  # respuesta sin dato factual → nada que fabricar, no gastamos el LLM
    if yes_no:
        # Pregunta de sí/no: el riesgo no es un dato inventado sino una conclusión
        # INVERTIDA (afirma lo contrario de lo que dice la norma). Sin número ni entidad
        # la guarda no lo ve, así que el verificador corre igual y recibe la pregunta.
        user = (
            f"CONTEXTO:\n{context[:3500]}\n\nPREGUNTA: {question[:300]}\n\n"
            f"RESPUESTA: {answer[:800]}\n\n"
            "¿El contexto respalda TODO lo afirmado, incluida la conclusión sí/no? (SI/NO)"
        )
    else:
        user = (
            f"CONTEXTO:\n{context[:3500]}\n\nRESPUESTA: {answer[:800]}\n\n"
            "¿El contexto respalda TODO lo afirmado? (SI/NO)"
        )
    try:
        out = backends.chat(_SYS, user, model=LLM_MODEL, temperature=0, seed=LLM_SEED).strip().upper()
    except Exception as exc:  # noqa: BLE001 — fail-open a propósito
        log.warning("verificador no disponible, dejo pasar la respuesta: %s", exc)
        return True
    # 'NO' explícito => no fundamentada. Cualquier otra cosa (SI, ambiguo) => dejar pasar.
    return not (out.startswith("NO"))
