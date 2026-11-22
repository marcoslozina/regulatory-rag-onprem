"""Métricas del rag.log para análisis — anonimizado (las queries ya van hasheadas
por default). Solo stdlib, corre en cualquier lado.

  python scripts/log_metrics.py [ruta_log]   # default /data/rag.log o ./rag.log

Requiere RAG_LOG_FORMAT=json (una línea JSON por evento). Calcula: volumen de
consultas, tasa de abstención (gate + LLM), latencias p50/p95, intentos de auth
fallidos y el conteo por evento. NO expone contenido de consultas.
"""
from __future__ import annotations

import json
import os
import sys

_ABSTENCION = {"abstencion", "abstencion_llm"}
_AUTH_FALLO = {"auth_token_invalido", "auth_sin_token", "auth_sin_rol", "acceso_denegado"}


def summarize(lines) -> dict:
    """Resume una secuencia de líneas de log (JSON). Tolera prefijos de consola."""
    eventos: dict[str, int] = {}
    latencias: list[float] = []
    consultas = abstenciones = auth_fallidos = 0
    for raw in lines:
        i = raw.find("{")
        if i < 0:
            continue
        try:
            e = json.loads(raw[i:])
        except (ValueError, json.JSONDecodeError):
            continue
        ev = e.get("event")
        if not ev:
            continue
        eventos[ev] = eventos.get(ev, 0) + 1
        if "latency_ms" in e:
            try:
                latencias.append(float(e["latency_ms"]))
            except (TypeError, ValueError):
                pass
        if ev == "respuesta" or ev in _ABSTENCION:
            consultas += 1
        if ev in _ABSTENCION:
            abstenciones += 1
        if ev in _AUTH_FALLO:
            auth_fallidos += 1

    latencias.sort()

    def pct(p: float) -> float:
        if not latencias:
            return 0.0
        return latencias[min(len(latencias) - 1, int(len(latencias) * p))]

    return {
        "consultas": consultas,
        "abstenciones": abstenciones,
        "tasa_abstencion_pct": round(abstenciones / consultas * 100, 1) if consultas else 0.0,
        "latencia_ms_p50": round(pct(0.50)),
        "latencia_ms_p95": round(pct(0.95)),
        "auth_fallidos": auth_fallidos,
        "eventos": dict(sorted(eventos.items(), key=lambda kv: -kv[1])),
    }


def main(argv: list[str]) -> int:
    path = argv[1] if len(argv) > 1 else ("/data/rag.log" if os.path.exists("/data/rag.log") else "rag.log")
    try:
        with open(path, encoding="utf-8") as fh:
            s = summarize(fh)
    except FileNotFoundError:
        print(f"No existe el log: {path} (¿RAG_LOG_FILE? ¿RAG_LOG_FORMAT=json?)")
        return 1
    print(f"== Métricas de {path} ==")
    print(f"  Consultas:         {s['consultas']}")
    print(f"  Abstenciones:      {s['abstenciones']} ({s['tasa_abstencion_pct']}%)")
    print(f"  Latencia p50/p95:  {s['latencia_ms_p50']} / {s['latencia_ms_p95']} ms")
    print(f"  Auth fallidos:     {s['auth_fallidos']}")
    print("  Eventos:")
    for k, v in s["eventos"].items():
        print(f"    {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
