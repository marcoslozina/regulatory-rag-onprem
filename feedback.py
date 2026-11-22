"""feedback.py — Feedback de usuarios sobre las respuestas (👍 / 👎).

Store JSON-lines append-only (una línea por voto), model-agnóstico. Sirve como señal
de calidad y como dataset para mejorar. Análogo a `corpus.py`/`relaciones.py` pero más
simple (no necesita hash-chain como la auditoría legal). Ruta por `RAG_FEEDBACK_STORE`
(default ./feedback.jsonl).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from dataclasses import asdict, dataclass, field

_AR_TZ = _dt.timezone(_dt.timedelta(hours=-3))  # Argentina (UTC-3), server corre en UTC


@dataclass
class Feedback:
    tenant: str
    usuario: str
    voto: str                                      # "up" | "down"
    pregunta: str
    respuesta: str = ""
    fuentes: list = field(default_factory=list)    # documentos citados (para contexto)
    comentario: str = ""                           # opcional (por qué el 👎)
    fecha: str = ""


def store_path() -> str:
    return os.environ.get("RAG_FEEDBACK_STORE", "feedback.jsonl")


def registrar(fb: Feedback, path: str | None = None) -> None:
    """Agrega un voto al store (append-only). Sella la fecha en hora AR si viene vacía."""
    if not fb.fecha:
        fb.fecha = _dt.datetime.now(_AR_TZ).strftime("%Y-%m-%d %H:%M") + " (ART)"
    path = path or store_path()
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(fb), ensure_ascii=False) + "\n")


def load(path: str | None = None) -> list[Feedback]:
    """Lee todos los votos (lista vacía si el archivo no existe)."""
    path = path or store_path()
    if not os.path.exists(path):
        return []
    out: list[Feedback] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(Feedback(**json.loads(line)))
    return out


def resumen(tenant: str | None = None, path: str | None = None) -> dict:
    """Conteo de votos (up/down) — para el dashboard de calidad."""
    fbs = [f for f in load(path) if tenant is None or f.tenant == tenant]
    up = sum(1 for f in fbs if f.voto == "up")
    down = sum(1 for f in fbs if f.voto == "down")
    return {"total": len(fbs), "up": up, "down": down}
