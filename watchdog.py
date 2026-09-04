"""watchdog.py — monitor de salud con NOTIFICACIONES (on-premise).

Chequea que la API responda y AVISA cuando se cae (y cuando se recupera). Pensado
para correr por cron / systemd-timer cada minuto. Notifica por webhook interno
(Slack/Mattermost/Teams) y/o email (SMTP del organismo) — todo on-prem, sin egress.

Sólo alerta en los CAMBIOS de estado (caída → 1 aviso; recuperación → 1 aviso), no
en cada chequeo: nada de spam. Requiere `RAG_WATCHDOG_FAILS` fallos seguidos antes
de declarar caída (evita falsas alarmas por un hipo).

    # cron cada minuto:
    * * * * * /ruta/.venv/bin/python /ruta/watchdog.py

Config (env):
  RAG_HEALTH_URL       default http://localhost:8088/health
  RAG_WATCHDOG_FAILS   fallos consecutivos para declarar caída (default 2)
  RAG_WATCHDOG_STATE   archivo de estado (default .watchdog_state.json)
  RAG_ALERT_WEBHOOK    URL de webhook interno (POST JSON {"text": ...})  [opcional]
  RAG_ALERT_SMTP       host:port del SMTP interno                         [opcional]
  RAG_ALERT_EMAIL_TO / RAG_ALERT_EMAIL_FROM   para el email
"""
from __future__ import annotations

import json
import os
import smtplib
import sys
import urllib.request
from email.message import EmailMessage


def check_health(url: str, timeout: int = 5) -> bool:
    """True si la API responde 2xx en /health."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:  # noqa: BLE001 - cualquier fallo = caído
        return False


def decide(prev: dict, healthy: bool, threshold: int) -> tuple[dict, str | None]:
    """Lógica pura de transición de estado. Devuelve (nuevo_estado, mensaje|None).

    Alerta SOLO en cambios: arriba→abajo (tras `threshold` fallos) y abajo→arriba.
    """
    if healthy:
        msg = "✅ RECUPERADO: la API volvió a responder." if prev.get("status") == "down" else None
        return {"status": "up", "fails": 0}, msg
    fails = int(prev.get("fails", 0)) + 1
    if fails >= threshold and prev.get("status") != "down":
        return {"status": "down", "fails": fails}, f"🔴 CAÍDO: la API no responde ({fails} chequeos seguidos)."
    return {"status": prev.get("status", "up"), "fails": fails}, None


def send_alert(message: str) -> None:
    """Envía la alerta a los canales configurados (archivo local, webhook y/o email). On-prem."""
    full = f"[RAG on-premise] {message}"

    # Sink a archivo local (on-prem, SIN egress): el aviso nunca se pierde aunque no haya
    # webhook/SMTP. Pensado para que ops lo lea o lo pipee a un SIEM. Append + timestamp UTC.
    logfile = os.environ.get("RAG_ALERT_LOG", "").strip()
    if logfile:
        try:
            from datetime import datetime, timezone
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            with open(logfile, "a", encoding="utf-8") as fh:
                fh.write(f"{ts} {full}\n")
        except Exception as exc:  # noqa: BLE001
            print(f"watchdog: falló el alert-log: {exc}", file=sys.stderr)

    webhook = os.environ.get("RAG_ALERT_WEBHOOK", "").strip()
    if webhook:
        try:
            req = urllib.request.Request(
                webhook, data=json.dumps({"text": full}).encode(),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=10).close()
        except Exception as exc:  # noqa: BLE001
            print(f"watchdog: falló el webhook: {exc}", file=sys.stderr)

    smtp = os.environ.get("RAG_ALERT_SMTP", "").strip()
    to = os.environ.get("RAG_ALERT_EMAIL_TO", "").strip()
    if smtp and to:
        try:
            host, _, port = smtp.partition(":")
            msg = EmailMessage()
            msg["Subject"] = "[RAG on-premise] alerta de salud"
            msg["From"] = os.environ.get("RAG_ALERT_EMAIL_FROM", "rag@localhost")
            msg["To"] = to
            msg.set_content(full)
            with smtplib.SMTP(host, int(port or "25"), timeout=10) as s:
                s.send_message(msg)
        except Exception as exc:  # noqa: BLE001
            print(f"watchdog: falló el email: {exc}", file=sys.stderr)


def _state_path() -> str:
    return os.environ.get("RAG_WATCHDOG_STATE", ".watchdog_state.json")


def verify_audit() -> int:
    """Verifica la integridad de la cadena de hashes del audit log y ALERTA si se
    rompió (alguien alteró/borró una entrada pasada). Pensado para cron, corriendo
    dentro del contenedor de la API (donde están audit.py y RAG_AUDIT_LOG):

        * * * * * docker exec deploy-api-1 python watchdog.py --verify-audit
    """
    import audit  # stdlib-only; importable desde el repo

    v = audit.verify_chain()
    if not v["ok"]:
        send_alert(
            f"🔴 AUDITORÍA ALTERADA: la cadena de hashes se rompió en la línea "
            f"{v['rota_en']} ({v['total']} entradas). Posible manipulación del registro."
        )
        print(f"audit chain BROKEN at line {v['rota_en']}", file=sys.stderr)
        return 1
    print(f"audit chain OK ({v['total']} entradas, {v['legacy']} legacy)")
    return 0


def run() -> int:
    url = os.environ.get("RAG_HEALTH_URL", "http://localhost:8088/health")
    threshold = int(os.environ.get("RAG_WATCHDOG_FAILS", "2"))
    path = _state_path()
    try:
        with open(path) as fh:
            prev = json.load(fh)
    except Exception:  # noqa: BLE001 - primera corrida / archivo ausente
        prev = {"status": "up", "fails": 0}

    healthy = check_health(url)
    new_state, message = decide(prev, healthy, threshold)
    with open(path, "w") as fh:
        json.dump(new_state, fh)
    if message:
        send_alert(message)
        print(message)
    return 0 if healthy else 1


if __name__ == "__main__":
    if "--verify-audit" in sys.argv:
        raise SystemExit(verify_audit())
    raise SystemExit(run())
