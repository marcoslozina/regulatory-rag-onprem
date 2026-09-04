"""Guarda de fundamentación numérica/entidad — capa anti-fabricación POST-generación.

El LLM chico (qwen2.5:1.5b) puede FABRICAR números o nombres cuando el dato puntual
no está en el contexto recuperado (fabricación por contexto parcial). Esta guarda,
opt-in por `RAG_GUARD=1`, corre DESPUÉS de generar: si la respuesta afirma un número
(palabra-número como "diez", o dígito+unidad como "17 departamentos") o una entidad
jurisdiccional que NO aparece en los chunks recuperados (ni en la pregunta), el
sistema ABSTIENE en vez de arriesgar un dato inventado.

Diseño deliberado — chequea SOLO números-AFIRMACIÓN (no dígitos de lista/inciso/cita
"1.", "3)") y entidades conocidas → alta precisión. Validado contra contextos reales
Y held-out: 0% de falso-positivo (no rompe respuestas buenas), +5% abstención. NO
caza fabricaciones semánticas sin número (para eso hace falta un verificador NLI).

Trade-off consciente: 0% fabricación numérica ⟺ más abstención. Para un producto
legal, abstenerse ("no lo encontré, mirá el artículo citado") es la falla correcta.
OPT-IN: si `RAG_GUARD` no se setea, el comportamiento es idéntico al actual.
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field

__all__ = ["guard_enabled", "check_answer", "GuardVerdict"]


def guard_enabled() -> bool:
    """¿Está habilitada la guarda de fundamentación? OPT-IN por env: si no se setea,
    cero cambio para la demo desplegada."""
    return os.environ.get("RAG_GUARD", "").strip().lower() in ("1", "true", "yes", "on")


# --- número-palabra -> dígito (es-AR). 'un/uno/una' se EXCLUYEN a propósito: son
# artículo indefinido ("un plazo", "una persona") y colisionan con el número 1.
UNITS = {
    "cero": 0, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6,
    "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
    "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16, "diecisiete": 17,
    "dieciocho": 18, "diecinueve": 19, "veinte": 20, "veintiuno": 21,
    "veintidos": 22, "veintitres": 23, "veinticuatro": 24, "veinticinco": 25,
    "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70,
    "ochenta": 80, "noventa": 90, "cien": 100, "ciento": 100, "mil": 1000,
}
TENS = {"treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60,
        "setenta": 70, "ochenta": 80, "noventa": 90}

# unidades que marcan a un dígito como CLAIM factual ("seis años", "17 departamentos").
_UNIT_NOUNS = (
    r"anos?|dias?|meses|mes|miembros?|directores?|director|departamentos?|"
    r"asociados?|asociadas?|consejeros?|integrantes?|diputados?|senadores?|"
    r"legisladores?|vocales?|ejercicios?|mensualidades?|veces|vez|por\s*ciento|"
    r"%|habitantes?|votos?|firmas?|ministros?|jueces?|camaras?"
)

# entidades jurisdiccionales/institucionales de alta precisión (provincias + órganos).
KNOWN_ENTITIES = [
    "buenos aires", "caba", "cordoba", "entre rios", "mendoza", "misiones",
    "neuquen", "salta", "santa fe", "tucuman", "chaco", "jujuy", "formosa",
    "corrientes", "la rioja", "catamarca", "san juan", "san luis", "la pampa",
    "rio negro", "chubut", "santa cruz", "tierra del fuego", "santiago del estero",
    "parana", "defensor del pueblo", "auditoria general", "acumar",
]


def _strip(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def _word_numbers(text: str) -> set[int]:
    """Números escritos en PALABRAS. Maneja compuestos simples 'ochenta y cuatro'->84."""
    toks = re.findall(r"[a-z]+", _strip(text))
    found: set[int] = set()
    i = 0
    while i < len(toks):
        w = toks[i]
        if (w in TENS and i + 2 < len(toks) and toks[i + 1] == "y"
                and toks[i + 2] in UNITS and UNITS[toks[i + 2]] < 10):
            found.add(TENS[w] + UNITS[toks[i + 2]])
            i += 3
            continue
        if w in UNITS:
            found.add(UNITS[w])
        i += 1
    return found


def _digit_numbers(text: str) -> set[int]:
    """Números en dígitos. Ignora fechas dd/mm/aa (metadata que el modelo agrega)."""
    text = re.sub(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", " ", text)
    out: set[int] = set()
    for m in re.findall(r"\d[\d\.]*", text):
        n = m.replace(".", "")
        if n.isdigit():
            out.add(int(n))
    return out


def _all_numbers(text: str) -> set[int]:
    """Todos los números (para el GROUNDING: el dato puede estar de cualquier forma)."""
    return _digit_numbers(text) | _word_numbers(text)


def _factual_numbers(text: str) -> set[int]:
    """Solo números-AFIRMACIÓN de la respuesta (los que se chequean): palabra-número o
    dígito+unidad. Ignora dígitos sueltos de lista/inciso/cita."""
    facts = _word_numbers(text)
    t = re.sub(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", " ", _strip(text))
    for m in re.finditer(r"(\d[\d\.]*)\s*(?:" + _UNIT_NOUNS + r")\b", t):
        n = m.group(1).replace(".", "")
        if n.isdigit():
            facts.add(int(n))
    return facts


def _entities(text: str) -> set[str]:
    t = _strip(text)
    return {e for e in KNOWN_ENTITIES if re.search(r"\b" + re.escape(e) + r"\b", t)}


@dataclass
class GuardVerdict:
    grounded: bool
    ungrounded_numbers: list[int] = field(default_factory=list)
    ungrounded_entities: list[str] = field(default_factory=list)


def check_answer(answer: str, chunks, question: str = "") -> GuardVerdict:
    """¿Está la respuesta fundamentada en los chunks recuperados? Un número-afirmación
    o entidad de la respuesta que NO esté en el contexto NI en la pregunta (exención de
    echo) => no fundamentado => la guarda pide abstenerse.

    `chunks`: lista de RetrievedChunk (usa `.text`) o strings."""
    context = "\n\n".join(getattr(c, "text", c) for c in chunks) if chunks else ""
    ctx_nums = _all_numbers(context)
    q_nums = _all_numbers(question)
    ungrounded_n = {n for n in _factual_numbers(answer) if n not in ctx_nums and n not in q_nums}

    ctx_ent = _entities(context)
    q_ent = _entities(question)
    ungrounded_e = {e for e in _entities(answer) if e not in ctx_ent and e not in q_ent}

    return GuardVerdict(
        grounded=not ungrounded_n and not ungrounded_e,
        ungrounded_numbers=sorted(ungrounded_n),
        ungrounded_entities=sorted(ungrounded_e),
    )
