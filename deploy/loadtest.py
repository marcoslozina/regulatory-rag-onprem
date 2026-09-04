"""loadtest.py — prueba de carga simple de la API (validación a escala).

Mide latencia (p50/p95/p99) y throughput con N consultas concurrentes. Sirve para
dimensionar si hace falta GPU/vLLM cuando la cola de un único Ollama duele.

    python deploy/loadtest.py --url http://localhost:8088 --n 100 --concurrency 10
    python deploy/loadtest.py --endpoint health --n 200 --concurrency 20   # sin LLM
    # con auth:  --token <jwt>
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

PREGUNTAS = [
    "¿Qué forma de gobierno adopta la Nación Argentina?",
    "¿Qué derechos del trabajador asegura el Artículo 14 bis?",
    "¿Cuál es la Capital de la Provincia de Misiones?",
    "¿Quién ganó el Mundial de Fútbol de 2022?",  # trampa (rápida: se abstiene)
]


def _pct(xs: list[float], p: int) -> float:
    if not xs:
        return 0.0
    return sorted(xs)[min(len(xs) - 1, int(len(xs) * p / 100))]


def main() -> int:
    ap = argparse.ArgumentParser(description="Prueba de carga de la API RAG.")
    ap.add_argument("--url", default="http://localhost:8088")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--endpoint", choices=["query", "health"], default="query")
    ap.add_argument("--token", default="")
    args = ap.parse_args()
    headers = {"Authorization": f"Bearer {args.token}"} if args.token else {}

    def req(i: int) -> tuple[float, int]:
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=120) as c:
                if args.endpoint == "health":
                    r = c.get(f"{args.url}/health", headers=headers)
                else:
                    q = PREGUNTAS[i % len(PREGUNTAS)]
                    r = c.post(f"{args.url}/query", json={"pregunta": q}, headers=headers)
            return time.perf_counter() - t0, r.status_code
        except Exception:  # noqa: BLE001
            return time.perf_counter() - t0, 0

    print(f"Cargando: n={args.n} concurrency={args.concurrency} endpoint=/{args.endpoint}")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        results = list(ex.map(req, range(args.n)))
    total = time.perf_counter() - t0

    lat = [l for l, _ in results]
    ok = sum(1 for _, code in results if code == 200)
    print(f"  OK: {ok}/{args.n}  |  throughput: {args.n / total:.1f} req/s  ({total:.1f}s)")
    print(f"  latencia: p50={_pct(lat, 50):.2f}s  p95={_pct(lat, 95):.2f}s  p99={_pct(lat, 99):.2f}s")
    if ok < args.n:
        print("  ⚠ hubo requests no-200 (¿auth? ¿backend saturado? ¿rate-limit?)")
    return 0 if ok == args.n else 1


if __name__ == "__main__":
    raise SystemExit(main())
