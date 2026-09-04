"""gate.py — Gate de CONFIABILIDAD sobre el corpus (Hueco 2 del sistema de actualización).

El eval (`eval.py`) MIDE y reporta, pero su `main()` siempre sale 0: no BLOQUEA nada. Este
gate convierte esa red de seguridad manual en un chequeo PASS/BLOCK con umbrales y exit-code,
para correr tras CUALQUIER cambio de corpus/código ANTES de confiar o deployar. Si la
fiabilidad se rompió, sale != 0 y frena el pipeline.

Reusa la maquinaria de `eval.py` (eval_question/aggregate). Corre un set ACOTADO a la
CONFIABILIDAD (trampas cross-vertical + smoke in-scope + contradicciones), no el eval pesado
de keywords: el objetivo es "la fiabilidad no se rompió", no medir precisión fina.

CONTRATO (cada incumplimiento BLOQUEA):
  · abstención en trampas   == 100%   → el sistema NUNCA inventa fuera del corpus (prop. #1)
  · contradicciones          == 0      → ninguna regla jurídica invertida
  · citación en respondidas  == 100%   → toda respuesta es trazable
  · tasa de respuesta        >= --min-answer (default 0.7) → el retrieval no se rompió
  · errores técnicos         == 0

⚠️ FOOTGUN: corré esto LOCAL o en una copia AISLADA. NUNCA como batch en el server
compartido de prod (agota RAM → swap-thrash → tumba el demo). Ver RUNBOOK.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

import yaml

import eval as ev

DEFAULT_SET = "gate_set.yaml"
DEFAULT_MIN_ANSWER = 0.7


@dataclass
class Falla:
    """Un incumplimiento del contrato de confiabilidad."""
    codigo: str
    mensaje: str
    preguntas: list[str] = field(default_factory=list)


def evaluar_contrato(agg: dict, records: list[dict],
                     min_answer_rate: float = DEFAULT_MIN_ANSWER) -> list[Falla]:
    """PURA: dado el agregado del eval + los registros, devuelve las FALLAS de confiabilidad
    (lista vacía = PASS). No corre nada — sólo aplica el contrato. Testeable sin LLM.

    Los umbrales son DUROS a propósito: una trampa filtrada o una contradicción es un
    riesgo de fiabilidad, no una métrica a optimizar. La tasa de respuesta es el único
    umbral blando (configurable) porque abstenerse de más es la falla SEGURA."""
    fallas: list[Falla] = []

    # 1. Trampas: 100% de abstención. Una filtrada = alucinación fuera del corpus.
    if agg["n_trap_ok"] > 0 and agg["trap_abstained"] < agg["n_trap_ok"]:
        leaked = [r["question"] for r in records
                  if r["category"] == "trap" and not r["error"] and not r["abstained"]]
        fallas.append(Falla(
            "trampas_filtradas",
            f"{len(leaked)} trampa(s) respondida(s) — abstención "
            f"{agg['trap_abstention_rate']*100:.0f}%, exige 100%",
            leaked))

    # 2. Contradicciones jurídicas (forbidden_keywords) == 0. La falla más grave.
    if agg.get("contradictions", 0) > 0:
        hits = [r["question"] for r in records if r.get("forbidden_hit")]
        fallas.append(Falla(
            "contradicciones",
            f"{agg['contradictions']} contradicción(es) jurídica(s) — regla invertida",
            hits))

    # 3. Citación == 100% en las respondidas. Sin cita no hay trazabilidad.
    if agg["in_scope_answered"] > 0 and agg["citation_rate"] < 1.0:
        nocite = [r["question"] for r in records
                  if r["category"] == "in_scope" and not r["error"]
                  and not r["abstained"] and not r["has_citation"]]
        fallas.append(Falla(
            "sin_cita",
            f"{len(nocite)} respuesta(s) sin cita — citación "
            f"{agg['citation_rate']*100:.0f}%, exige 100%",
            nocite))

    # 4. Tasa de respuesta in_scope >= umbral. Si cae, el retrieval probablemente se rompió.
    if agg["n_in_scope_ok"] > 0 and agg["answer_rate"] < min_answer_rate:
        fallas.append(Falla(
            "baja_respuesta",
            f"tasa de respuesta {agg['answer_rate']*100:.0f}% < "
            f"{min_answer_rate*100:.0f}% — posible rotura de retrieval", []))

    # 5. Errores técnicos == 0.
    if agg["errors"] > 0:
        errs = [r["question"] for r in records if r["error"]]
        fallas.append(Falla("errores", f"{agg['errors']} error(es) técnico(s)", errs))

    return fallas


def correr(eval_set_path: str, min_answer_rate: float = DEFAULT_MIN_ANSWER,
           use_judge: bool = False) -> tuple[dict, list[dict], list[Falla]]:
    """Corre el set de confiabilidad y aplica el contrato. Devuelve (agg, records, fallas)."""
    with open(eval_set_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    in_scope = data.get("in_scope", []) or []
    traps = data.get("trap", []) or []
    total = len(in_scope) + len(traps)
    print(f"Gate de confiabilidad: {total} pregunta(s) "
          f"({len(in_scope)} in_scope, {len(traps)} trampa). Juez: {'ON' if use_judge else 'OFF'}.")

    records: list[dict] = []
    idx = 0
    for item in in_scope:
        idx += 1
        print(f"[{idx}/{total}] (in_scope) {item['question'][:58]}...", flush=True)
        records.append(ev.eval_question(item, "in_scope", use_judge))
    for item in traps:
        idx += 1
        print(f"[{idx}/{total}] (trampa)   {item['question'][:58]}...", flush=True)
        records.append(ev.eval_question(item, "trap", use_judge))

    agg = ev.aggregate(records, use_judge)
    fallas = evaluar_contrato(agg, records, min_answer_rate)
    return agg, records, fallas


def imprimir_veredicto(agg: dict, fallas: list[Falla]) -> None:
    line = "=" * 72
    print("\n" + line)
    print("GATE DE CONFIABILIDAD — Sistema RAG on-premise")
    print(line)
    print(f"  Abstención en trampas:   {agg['trap_abstained']}/{agg['n_trap_ok']} "
          f"({agg['trap_abstention_rate']*100:.0f}%)   [exige 100%]")
    print(f"  Contradicciones:         {agg.get('contradictions', 0)}   [exige 0]")
    print(f"  Tasa de respuesta:       {agg['in_scope_answered']}/{agg['n_in_scope_ok']} "
          f"({agg['answer_rate']*100:.0f}%)")
    print(f"  Citación en respondidas: {agg['citation_rate']*100:.0f}%   [exige 100%]")
    print(f"  Errores técnicos:        {agg['errors']}   [exige 0]")
    print(line)
    if not fallas:
        print("✅ GATE OK — la fiabilidad se mantiene. Seguro para deployar.")
        return
    print(f"🔴 GATE BLOQUEADO — {len(fallas)} falla(s) de confiabilidad:")
    for f in fallas:
        print(f"  ✗ [{f.codigo}] {f.mensaje}")
        for q in f.preguntas[:5]:
            print(f"      · {q[:66]}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=(
        "Gate de confiabilidad: PASS/BLOCK con umbrales tras un cambio de corpus/código. "
        "Sale != 0 si la fiabilidad se rompió (para frenar un deploy)."))
    p.add_argument("--eval-set", default=DEFAULT_SET, help="Set de confiabilidad (yaml).")
    p.add_argument("--min-answer", type=float, default=DEFAULT_MIN_ANSWER,
                   help="Tasa mínima de respuesta in_scope (default 0.7).")
    p.add_argument("--judge", action="store_true", help="Activar juez de fidelidad (más lento).")
    args = p.parse_args(argv)

    agg, _records, fallas = correr(args.eval_set, args.min_answer, args.judge)
    imprimir_veredicto(agg, fallas)
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
