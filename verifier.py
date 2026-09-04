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

import backends
import groundingguard
from ragconfig import LLM_MODEL, LLM_SEED, log

__all__ = ["verifier_enabled", "verify_grounded", "has_verifiable_claim"]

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
    if not has_verifiable_claim(answer):
        return True  # respuesta sin dato factual → nada que fabricar, no gastamos el LLM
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
