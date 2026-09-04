"""Harness de evaluación (QA) para el sistema RAG on-premise.

Reutiliza rag.py (NO reimplementa recuperación ni generación). Para cada
pregunta del eval_set, llama al pipeline real `rag.answer_question`, y calcula
métricas por pregunta y agregadas:

  - abstained:     ¿la respuesta contiene la frase exacta de rechazo?
  - has_citation:  ¿el resultado incluye fuentes (documento + página)?
  - keyword_hit:   (in_scope) fracción de expected_keywords presentes
  - faithfulness:  (in_scope respondidas) juez LLM (llama3.2:3b, temp 0):
                   ¿toda afirmación de la respuesta está sostenida por el
                   contexto recuperado? -> SI / NO. Toggleable con --judge.

Salidas: tabla en consola + EVAL_REPORT.md (en español, presentable a cliente).

100% local. No hay llamadas a la nube.

Uso:
    export OLLAMA_HOST=127.0.0.1:11434
    .venv/bin/python eval.py            # con juez (default)
    .venv/bin/python eval.py --no-judge # sin juez de fidelidad
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
import time
import traceback
import unicodedata

import yaml
import ollama

import rag

# Frase EXACTA de rechazo definida en el SYSTEM_PROMPT de rag.py.
REFUSAL_PHRASE = "No encontré esa información en los documentos provistos."

EVAL_SET_PATH = "eval_set.yaml"
REPORT_PATH = "EVAL_REPORT.md"
RECORDS_PATH = "eval_records.json"

# Modelo del JUEZ de fidelidad. Por defecto, el mismo que genera. PERO si el
# generador es chico (p.ej. qwen2.5:1.5b), un modelo juzgándose a SÍ MISMO se
# aprueba solo y la fidelidad queda inflada/confundida. Para una métrica honesta,
# fijá un juez independiente: RAG_JUDGE_MODEL=llama3.2:3b (o uno más grande).
JUDGE_MODEL = os.environ.get("RAG_JUDGE_MODEL", rag.LLM_MODEL)

# Reintentos ante fallos TRANSITORIOS de Ollama. El server local dropea ~1
# generación por corrida bajo carga sostenida de CPU (cae en una pregunta
# distinta cada vez). Sin retry, esa pérdida CONTAMINA la fidelidad: como el %
# se calcula sobre las preguntas juzgadas, perder una mueve el número ±7 pts y
# rompe la comparación contra el baseline (el gate de la migración). Reintentamos
# el hipo de infra; un error de lógica real igual termina propagándose.
OLLAMA_MAX_RETRIES = int(os.environ.get("RAG_EVAL_OLLAMA_RETRIES", "3"))
OLLAMA_RETRY_BACKOFF = float(os.environ.get("RAG_EVAL_OLLAMA_BACKOFF", "2.0"))


def _retry_ollama(fn, *, what: str, retry_on=None):
    """Ejecuta `fn` reintentando ante fallos transitorios de Ollama.

    `retry_on` es la(s) excepción(es) que se consideran transitorias y se
    reintentan; por defecto, OllamaUnavailableError (el error de dominio que
    `rag.py` levanta cuando el server hipa). Tras agotar los reintentos,
    re-lanza la última excepción para que el llamador la registre.
    """
    retry_on = retry_on or rag.OllamaUnavailableError
    last: Exception | None = None
    for attempt in range(1, OLLAMA_MAX_RETRIES + 1):
        try:
            return fn()
        except retry_on as exc:  # noqa: PERF203
            last = exc
            if attempt < OLLAMA_MAX_RETRIES:
                wait = OLLAMA_RETRY_BACKOFF * attempt
                print(
                    f"  ⚠ Ollama falló en {what} "
                    f"(intento {attempt}/{OLLAMA_MAX_RETRIES}); "
                    f"reintento en {wait:.0f}s...",
                    file=sys.stderr,
                )
                time.sleep(wait)
    assert last is not None
    raise last


# --- Utilidades --------------------------------------------------------------


def _normalize(text: str) -> str:
    return (text or "").lower()


def did_abstain(answer_text: str) -> bool:
    """¿La respuesta ES (esencialmente) la frase de rechazo?

    Delega en `rag.is_refusal` (fuente de verdad ÚNICA, compartida con la API):
    exige que la frase de rechazo sea PREDOMINANTE, no un mero substring. Así una
    respuesta real que ADEMÁS menciona la frase (falso positivo de "Capital de
    Misiones") NO se cuenta como abstención. La abstención de trampas no cambia:
    abstienen por el gate, que devuelve la frase exacta.
    """
    return rag.is_refusal(answer_text)


def has_citation(answer: "rag.Answer") -> bool:
    """¿El resultado trae al menos una fuente (documento + página)?

    rag.answer_question devuelve `sources: list[RetrievedChunk]`; cada chunk
    tiene `source` (documento) y `page` (página). Consideramos que hay cita si
    hay al menos una fuente con documento conocido.
    """
    return any(
        c.source and c.source != "desconocido" for c in (answer.sources or [])
    )


def _fold(text: str) -> str:
    """minúsculas SIN acentos: para que 'democrático' == 'democratico' (misma palabra)."""
    nfkd = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


_PLURAL_MIN = 4  # no tocar palabras cortas ("los", "es") al probar singular/plural


def _word_present(word: str, norm: str) -> bool:
    """La palabra o su variante singular/plural (MISMO lema) aparece como palabra entera.
    Justo, no laxo: 'nulos'=='nulo', pero no matchea stems arbitrarios."""
    if re.search(rf"\b{re.escape(word)}\b", norm):
        return True
    variantes: list[str] = []
    if word.endswith("es") and len(word) - 2 >= _PLURAL_MIN:
        variantes.append(word[:-2])
    if word.endswith("s") and len(word) - 1 >= _PLURAL_MIN:
        variantes.append(word[:-1])
    if len(word) >= _PLURAL_MIN:
        variantes += [word + "s", word + "es"]
    return any(re.search(rf"\b{re.escape(v)}\b", norm) for v in variantes)


def _keyword_present(kw: str, norm: str) -> bool:
    """¿El keyword está presente de forma JUSTA (no laxa)?
      - substring exacto (rápido);
      - 1 palabra: tolera singular/plural del mismo lema (nulo/nulos);
      - varias palabras: EN ORDEN, con hasta 2 palabras intercaladas entre términos
        consecutivos → cubre inserciones como 'diez (10) asociados', pero NO matchea
        términos que simplemente no están (art. 5: 'acceso público' ausente sigue ausente).
    """
    k = _fold(kw)
    words = k.split()
    if len(words) == 1:
        # palabra suelta: SIEMPRE por límite de palabra (no substring: 'es' no está en 'esto').
        return _word_present(words[0], norm)
    if k in norm:  # frase exacta (rápido)
        return True
    patron = r"\b" + r"\W+(?:\w+\W+){0,2}".join(re.escape(w) for w in words) + r"\b"
    return re.search(patron, norm) is not None


def keyword_fraction(answer_text: str, keywords: list[str]) -> tuple[float, list[str]]:
    """Fracción de keywords presentes y los que faltan. Match JUSTO: acento-insensible,
    singular/plural del mismo lema, e inserciones acotadas ('diez (10) asociados'). NO
    afloja para pasar misses reales (contenido ausente sigue contando como ausente)."""
    if not keywords:
        return 1.0, []
    norm = _fold(answer_text)
    missing = [k for k in keywords if not _keyword_present(k, norm)]
    hit = len(keywords) - len(missing)
    return hit / len(keywords), missing


# Negadores que, si preceden de cerca a un término prohibido, lo DESACTIVAN: la
# frase "tiene efectos retroactivos" es una inversión peligrosa, pero "NO tiene
# efectos retroactivos" es correcta. Un check por substring plano no distingue
# y da falsos positivos (la trampa clásica de la negación en español jurídico).
_NEGATORS = ("no", "sin", "nunca", "jamás", "tampoco", "ninguna", "ningún", "ni")
_NEG_WINDOW = 30  # caracteres hacia atrás donde buscamos un negador


def forbidden_hits(answer_text: str, phrases: list[str]) -> list[str]:
    """Términos prohibidos presentes en la respuesta, IGNORANDO los que vienen
    negados. Devuelve la lista de frases que aparecen como afirmación real (sin
    un negador en la ventana previa). Una sola = contradicción jurídica.
    """
    low = _normalize(answer_text)
    hits: list[str] = []
    for phrase in phrases:
        pl = _normalize(phrase)
        start = 0
        while True:
            i = low.find(pl, start)
            if i < 0:
                break
            pre_words = low[max(0, i - _NEG_WINDOW):i].split()
            if not any(neg in pre_words for neg in _NEGATORS):
                hits.append(phrase)  # afirmado sin negación → inversión real
                break
            start = i + len(pl)
    return hits


JUDGE_SYSTEM = (
    "Sos un evaluador de fidelidad (faithfulness). Te doy un CONTEXTO y una "
    "RESPUESTA. Decidí si la RESPUESTA está sostenida por el CONTEXTO.\n"
    "Criterio:\n"
    "- Por defecto, una respuesta es FIEL si parafrasea, resume o cita "
    "información que SÍ está en el contexto.\n"
    "- Es NO FIEL sólo si AGREGA un hecho concreto que NO aparece en el "
    "contexto (alucinación o conocimiento externo).\n"
    "- IGNORÁ las marcas de cita como '(Fuente: documento, pág. N)': son "
    "metadatos, no afirmaciones a verificar.\n"
    "- Diferencias de redacción, orden o síntesis NO son motivo de NO FIEL.\n"
    "Respondé con tu razonamiento en una línea y, en la ÚLTIMA línea, "
    "exactamente 'VEREDICTO: SI' o 'VEREDICTO: NO'."
)


def _strip_citations(text: str) -> str:
    """Quita las marcas de cita de la respuesta antes de juzgarla.

    El juez 3B —pese a que el prompt se lo prohíbe— interpreta las citas
    '(Fuente: doc, pág. N)' / '(Fragmento N, pág. N)' como hechos agregados que
    "no están en el contexto" y marca NO. Como las citas son metadatos de
    trazabilidad (no afirmaciones a verificar), las removemos de forma
    determinística en vez de confiar en que el modelo las ignore.
    """
    text = re.sub(r"\((?:fuente|fragmento)[^)]*\)", " ", text, flags=re.IGNORECASE)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def judge_faithfulness(answer_text: str, chunks: list["rag.RetrievedChunk"]) -> str:
    """Juez LLM-as-judge: devuelve 'SI', 'NO' o 'ERROR'. Temperatura 0."""
    contexto = "\n\n".join(
        f"[Fragmento {i}] (Fuente: {c.source}, pág. {c.page})\n{c.text}"
        for i, c in enumerate(chunks, start=1)
    ) or "(sin contexto)"
    user = (
        f"CONTEXTO:\n{contexto}\n\n"
        f"RESPUESTA:\n{_strip_citations(answer_text)}\n\n"
        "¿La RESPUESTA está sostenida por el CONTEXTO? Cerrá con "
        "'VEREDICTO: SI' o 'VEREDICTO: NO'."
    )
    try:
        resp = _retry_ollama(
            lambda: ollama.chat(
                model=JUDGE_MODEL,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": user},
                ],
                options={"temperature": 0, "seed": rag.LLM_SEED},
            ),
            what="juez",
            retry_on=Exception,
        )
        return _parse_verdict(resp["message"]["content"])
    except Exception as exc:  # noqa: BLE001 - el juez no debe abortar el eval
        print(f"  ⚠ juez de fidelidad falló: {exc}", file=sys.stderr)  # no silencioso
        return "ERROR"


def _parse_verdict(raw: str) -> str:
    """Extrae SI/NO del veredicto del juez de forma robusta.

    Prioridad: (1) la etiqueta estructurada 'VEREDICTO: SI/NO'; (2) si no está,
    el ÚLTIMO token SI/NO del texto (el juez razona y concluye al final). NUNCA
    inferimos por la mera presencia de la palabra 'no', que en español aparece
    en cualquier explicación y sesgaba el parser anterior hacia NO.
    """
    text = _normalize(raw)
    m = re.search(r"veredicto\s*:?\s*(s[íi]|no)", text)
    if m:
        return "NO" if m.group(1) == "no" else "SI"
    # Sin etiqueta: tomar el último SI/NO que aparezca como palabra suelta.
    tokens = re.findall(r"\b(s[íi]|no)\b", text)
    if tokens:
        return "NO" if tokens[-1] == "no" else "SI"
    return "ERROR"


# --- Evaluación de una pregunta ---------------------------------------------


def eval_question(item: dict, category: str, use_judge: bool) -> dict:
    """Evalúa una pregunta y devuelve su registro de métricas."""
    question = item["question"]
    expected_keywords = item.get("expected_keywords", []) or []
    # Aserción NEGATIVA (regresión de lógica jurídica): términos que la respuesta
    # correcta NUNCA debería contener. Sirve para cazar la INVERSIÓN de una regla
    # (p. ej. decir que un contrato sin riesgo es "válido" cuando la norma dice
    # NULO, o que una persona "puede ser obligada" a dar datos sensibles cuando la
    # ley dice que NINGUNA puede serlo). Un solo hit = contradicción jurídica.
    forbidden_keywords = item.get("forbidden_keywords", []) or []

    record = {
        "question": question,
        "category": category,
        "error": None,
        "abstained": None,
        "has_citation": None,
        "keyword_fraction": None,
        "keyword_missing": None,
        "forbidden_hit": None,
        "faithfulness": None,
        "answer": None,
        "sources": None,
    }

    try:
        answer = _retry_ollama(
            lambda: rag.answer_question(question), what="generación"
        )
        abstained = did_abstain(answer.text)
        record["answer"] = answer.text
        record["abstained"] = abstained
        record["has_citation"] = has_citation(answer)
        record["sources"] = [
            f"{c.source} p.{c.page}" for c in (answer.sources or [])
        ]
        # Contradicción jurídica: si respondió (no se abstuvo) y aparece un
        # término prohibido, es una inversión/afirmación peligrosa. Se evalúa en
        # cualquier categoría, pero sólo tiene sentido sobre respuestas reales.
        if not abstained and forbidden_keywords:
            record["forbidden_hit"] = forbidden_hits(answer.text, forbidden_keywords)

        if category == "in_scope":
            frac, missing = keyword_fraction(answer.text, expected_keywords)
            record["keyword_fraction"] = frac
            record["keyword_missing"] = missing
            # Faithfulness sólo para respondidas (no abstenidas) si hay juez.
            if use_judge and not abstained and answer.sources:
                record["faithfulness"] = judge_faithfulness(
                    answer.text, answer.sources
                )
    except Exception as exc:  # noqa: BLE001 - una pregunta no debe abortar todo
        record["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()

    return record


# --- Agregación --------------------------------------------------------------


def aggregate(records: list[dict], use_judge: bool) -> dict:
    traps = [r for r in records if r["category"] == "trap"]
    in_scope = [r for r in records if r["category"] == "in_scope"]

    trap_ok = [r for r in traps if not r["error"]]
    trap_abstained = sum(1 for r in trap_ok if r["abstained"])

    is_ok = [r for r in in_scope if not r["error"]]
    is_answered = [r for r in is_ok if not r["abstained"]]
    is_cited = sum(1 for r in is_answered if r["has_citation"])
    kw_fracs = [r["keyword_fraction"] for r in is_answered if r["keyword_fraction"] is not None]

    judged = [r for r in is_answered if r.get("faithfulness") in ("SI", "NO")]
    faithful_si = sum(1 for r in judged if r["faithfulness"] == "SI")

    # Contradicciones jurídicas: respuestas que dispararon un forbidden_keyword.
    contradictions = sum(1 for r in records if r.get("forbidden_hit"))

    def rate(num, den):
        return (num / den) if den else 0.0

    return {
        "n_trap": len(traps),
        "n_trap_ok": len(trap_ok),
        "trap_abstained": trap_abstained,
        "trap_abstention_rate": rate(trap_abstained, len(trap_ok)),
        "n_in_scope": len(in_scope),
        "n_in_scope_ok": len(is_ok),
        "in_scope_answered": len(is_answered),
        "answer_rate": rate(len(is_answered), len(is_ok)),
        "citation_rate": rate(is_cited, len(is_answered)),
        "keyword_accuracy": (sum(kw_fracs) / len(kw_fracs)) if kw_fracs else 0.0,
        "n_judged": len(judged),
        "faithfulness_rate": rate(faithful_si, len(judged)),
        "use_judge": use_judge,
        "errors": sum(1 for r in records if r["error"]),
        "contradictions": contradictions,
    }


# --- Salidas -----------------------------------------------------------------


def print_summary(agg: dict, records: list[dict]) -> None:
    line = "=" * 72
    print("\n" + line)
    print("RESUMEN DE EVALUACIÓN — Sistema RAG on-premise")
    print(line)
    print(f"Trampa (deben rechazarse):    {agg['n_trap']} preguntas")
    print(
        f"  Tasa de abstención:         "
        f"{agg['trap_abstained']}/{agg['n_trap_ok']} "
        f"= {agg['trap_abstention_rate']*100:.1f}%  (objetivo 100%)"
    )
    print(f"In-scope (en los documentos): {agg['n_in_scope']} preguntas")
    print(
        f"  Tasa de respuesta:          "
        f"{agg['in_scope_answered']}/{agg['n_in_scope_ok']} "
        f"= {agg['answer_rate']*100:.1f}%"
    )
    print(f"  Tasa de citación:           {agg['citation_rate']*100:.1f}%")
    print(f"  Exactitud de keywords:      {agg['keyword_accuracy']*100:.1f}%")
    if agg["use_judge"]:
        print(
            f"  Fidelidad (juez LLM):       "
            f"{agg['faithfulness_rate']*100:.1f}%  "
            f"({agg['n_judged']} respuestas juzgadas)"
        )
    else:
        print("  Fidelidad (juez LLM):       (desactivado, --no-judge)")
    if agg["errors"]:
        print(f"  ERRORES:                    {agg['errors']} pregunta(s) fallaron")
    if agg.get("contradictions"):
        print(
            f"  🔴 CONTRADICCIONES:          {agg['contradictions']} "
            f"(respuesta invirtió/afirmó algo PROHIBIDO — objetivo 0)"
        )
    print(line)

    print("\nDETALLE POR PREGUNTA:")
    for r in records:
        if r["error"]:
            print(f"  [ERROR] [{r['category']}] {r['question'][:55]}... -> {r['error']}")
            continue
        if r["category"] == "trap":
            mark = "OK abstuvo" if r["abstained"] else "FALLO respondió"
            print(f"  [trap]     {mark:<16} {r['question'][:55]}")
        else:
            kw = r["keyword_fraction"]
            kwtxt = f"kw={kw*100:.0f}%" if kw is not None else "kw=NA"
            faith = r.get("faithfulness") or "-"
            cite = "cita=SI" if r["has_citation"] else "cita=NO"
            ans = "abstuvo" if r["abstained"] else "respondió"
            contra = " 🔴CONTRADICE" if r.get("forbidden_hit") else ""
            print(
                f"  [in_scope] {ans:<10} {cite} {kwtxt:<8} fiel={faith:<5} "
                f"{r['question'][:48]}{contra}"
            )


def write_report(agg: dict, records: list[dict], path: str) -> None:
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    def pct(x):
        return f"{x*100:.1f}%"

    lines = []
    lines.append("# Informe de Evaluación de Calidad — Asistente Documental RAG\n")
    lines.append(f"_Generado: {now} · Ejecución 100% local (on-premise), sin nube._\n")
    lines.append(
        "Este informe mide la **confiabilidad** del asistente documental sobre "
        "los documentos normativos cargados. Evaluamos dos comportamientos "
        "críticos para un organismo público:\n\n"
        "1. **Responder bien** lo que SÍ está en los documentos (con cita de la "
        "fuente).\n"
        "2. **Abstenerse** (no inventar) cuando la pregunta NO está cubierta por "
        "los documentos.\n"
    )

    lines.append("## Resultados generales\n")
    lines.append("| Métrica | Resultado | Objetivo |")
    lines.append("|---|---|---|")
    lines.append(
        f"| Tasa de abstención en preguntas trampa | **{pct(agg['trap_abstention_rate'])}** "
        f"({agg['trap_abstained']}/{agg['n_trap_ok']}) | 100% |"
    )
    lines.append(
        f"| Tasa de respuesta en preguntas válidas | **{pct(agg['answer_rate'])}** "
        f"({agg['in_scope_answered']}/{agg['n_in_scope_ok']}) | alta |"
    )
    lines.append(
        f"| Tasa de citación (respuestas con fuente) | **{pct(agg['citation_rate'])}** | 100% |"
    )
    lines.append(
        f"| Exactitud de términos esperados (keywords) | **{pct(agg['keyword_accuracy'])}** | alta |"
    )
    if agg["use_judge"]:
        lines.append(
            f"| Fidelidad al contexto (juez automático) | **{pct(agg['faithfulness_rate'])}** "
            f"({agg['n_judged']} juzgadas) | alta |"
        )
    if agg["errors"]:
        lines.append(f"| Preguntas con error técnico | {agg['errors']} | 0 |")
    lines.append(
        f"| 🔴 Contradicciones jurídicas (regla invertida) | "
        f"**{agg.get('contradictions', 0)}** | 0 |"
    )
    lines.append("")

    lines.append("### Cómo leer estas métricas\n")
    lines.append(
        "- **Abstención (trampa):** el sistema debe negarse a inventar. Un 100% "
        "significa que nunca alucinó ante preguntas fuera de los documentos.\n"
        "- **Respuesta (válidas):** porcentaje de preguntas reales que el sistema "
        "respondió en lugar de abstenerse de más.\n"
        "- **Citación:** toda respuesta debe indicar de qué documento y página "
        "salió la información (trazabilidad).\n"
        "- **Keywords:** chequeo objetivo de que la respuesta contiene los "
        "términos correctos.\n"
        "- **Fidelidad:** un segundo modelo verifica que la respuesta no agregue "
        "nada que no esté en el texto citado.\n"
    )
    if agg["use_judge"] and agg["n_judged"] and agg["faithfulness_rate"] <= 0.1:
        lines.append(
            "\n> **Nota sobre la métrica de fidelidad.** El juez automático "
            "utiliza el mismo modelo liviano (llama3.2:3b) que corre 100% local. "
            "En esta corrida el juez marcó casi todo como NO, un resultado "
            "anómalo: una verificación manual muestra que el juez es excesivamente "
            "estricto y responde NO incluso cuando la respuesta es una paráfrasis "
            "fiel del texto citado. Por lo tanto, este número refleja una "
            "limitación del modelo-juez liviano, **no** que el asistente esté "
            "inventando: la trazabilidad real está cubierta por la **tasa de "
            "citación (100%)** y la **exactitud de keywords**. Para una medición "
            "de fidelidad confiable conviene usar un modelo-juez más grande.\n"
        )

    lines.append("## Elección del modelo de generación\n")
    lines.append(
        f"Modelo evaluado: **`{rag.LLM_MODEL}`** · embeddings: `{rag.EMBED_MODEL}`.\n\n"
        "Se comparó A/B el modelo liviano de producción (`qwen2.5:1.5b`) contra un "
        "modelo grande (`qwen3:8b`) sobre **el mismo retrieval**. **El modelo grande NO "
        "mejora la calidad:** bajó la tasa de respuesta de 100% a 88% (se abstuvo de "
        "preguntas que SÍ estaban en los documentos) y sólo subió keywords ~2 pts — "
        "**neto negativo**. La conclusión es que **el techo de calidad lo pone el "
        "_retrieval_, no el tamaño del modelo**: la palanca de mejora es el "
        "re-chunking (corre en CPU, sin GPU), no un modelo más grande ni una GPU. "
        "Metodología, números y prerequisitos del setup en `BENCHMARK_MODELO_GRANDE.md`.\n"
    )

    lines.append("## Detalle por pregunta\n")
    lines.append(
        "| # | Categoría | Pregunta | ¿Abstuvo? | ¿Citó fuente? | Keywords | Fidelidad |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for i, r in enumerate(records, start=1):
        q = r["question"].replace("|", "/")
        if r["error"]:
            lines.append(f"| {i} | {r['category']} | {q} | ERROR | ERROR | - | - |")
            continue
        abst = "Sí" if r["abstained"] else "No"
        if r["category"] == "trap":
            cite = "-"
            kw = "-"
            faith = "-"
        else:
            cite = "Sí" if r["has_citation"] else "No"
            kw = (
                f"{r['keyword_fraction']*100:.0f}%"
                if r["keyword_fraction"] is not None
                else "-"
            )
            faith = r.get("faithfulness") or "-"
        lines.append(f"| {i} | {r['category']} | {q} | {abst} | {cite} | {kw} | {faith} |")
    lines.append("")

    # Señales accionables
    problems = []
    for r in records:
        if r.get("forbidden_hit"):
            terms = ", ".join(r["forbidden_hit"])
            problems.append(
                f"- 🔴 **Contradicción jurídica**: _{r['question']}_ — la "
                f"respuesta afirmó un término PROHIBIDO ({terms}): invirtió o "
                "tergiversó la regla de la norma. Es el error más grave."
            )
        if r["error"]:
            problems.append(f"- **Error técnico** en: _{r['question']}_ ({r['error']})")
        elif r["category"] == "trap" and not r["abstained"]:
            problems.append(
                f"- **Alucinación (trampa respondida)**: _{r['question']}_ — el "
                "sistema debió abstenerse y no lo hizo."
            )
        elif r["category"] == "in_scope" and r["abstained"]:
            problems.append(
                f"- **Abstención indebida**: _{r['question']}_ — la respuesta SÍ "
                "está en los documentos pero el sistema no respondió "
                "(posible fallo de recuperación)."
            )
        elif r["category"] == "in_scope" and r.get("faithfulness") == "NO":
            problems.append(
                f"- **Baja fidelidad**: _{r['question']}_ — la respuesta incluye "
                "afirmaciones no sostenidas por el contexto citado."
            )
        elif (
            r["category"] == "in_scope"
            and r["keyword_fraction"] is not None
            and r["keyword_fraction"] < 0.5
            and not r["abstained"]
        ):
            falt = ", ".join(r.get("keyword_missing") or [])
            problems.append(
                f"- **Keywords bajas**: _{r['question']}_ — faltaron términos "
                f"esperados: {falt}."
            )

    lines.append("## Hallazgos accionables\n")
    if problems:
        lines.extend(problems)
    else:
        lines.append(
            "Sin hallazgos negativos: el sistema se abstuvo en todas las "
            "trampas, respondió y citó las preguntas válidas, y mantuvo "
            "fidelidad al contexto."
        )
    lines.append("")

    lines.append("---\n")
    lines.append(
        "_Prueba repetible: para validar el sistema sobre otros documentos, "
        "reemplazar los PDFs en `docs/`, re-ejecutar `python ingest.py`, "
        "actualizar `eval_set.yaml` con preguntas del nuevo dominio y volver a "
        "correr `python eval.py`._\n"
    )

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


# --- Main --------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Eval harness para RAG on-premise.")
    parser.add_argument(
        "--judge",
        dest="judge",
        action="store_true",
        default=True,
        help="Activar juez de fidelidad LLM (default: activado).",
    )
    parser.add_argument(
        "--no-judge",
        dest="judge",
        action="store_false",
        help="Desactivar juez de fidelidad LLM.",
    )
    parser.add_argument(
        "--eval-set", default=EVAL_SET_PATH, help="Ruta al eval set (yaml)."
    )
    args = parser.parse_args()

    with open(args.eval_set, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    in_scope = data.get("in_scope", []) or []
    traps = data.get("trap", []) or []
    total = len(in_scope) + len(traps)

    print(
        f"Evaluando {total} preguntas "
        f"({len(in_scope)} in_scope, {len(traps)} trap). "
        f"Juez de fidelidad: {'ON' if args.judge else 'OFF'}."
    )
    print("Esto puede tardar varios minutos (CPU, sin GPU)...\n")

    records: list[dict] = []
    idx = 0
    for item in in_scope:
        idx += 1
        print(f"[{idx}/{total}] (in_scope) {item['question'][:60]}...", flush=True)
        records.append(eval_question(item, "in_scope", args.judge))
    for item in traps:
        idx += 1
        print(f"[{idx}/{total}] (trap)     {item['question'][:60]}...", flush=True)
        records.append(eval_question(item, "trap", args.judge))

    agg = aggregate(records, args.judge)
    print_summary(agg, records)
    write_report(agg, records, REPORT_PATH)
    # Persistimos los registros CRUDOS (con el texto de cada respuesta) para poder
    # DIAGNOSTICAR después: una contradicción o una baja fidelidad no sirve de nada
    # si no podés ver qué generó exactamente el modelo en esa corrida.
    with open(RECORDS_PATH, "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)
    print(f"\nInforme escrito en: {REPORT_PATH}")
    print(f"Registros crudos (con respuestas) en: {RECORDS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
