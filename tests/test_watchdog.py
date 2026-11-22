"""Tests del monitor de salud (watchdog). La lógica de alerta es pura/testeable."""
import json

import watchdog


def test_verify_audit_alerta_si_la_cadena_esta_rota(monkeypatch, tmp_path):
    """verify_audit alerta (y devuelve 1) si el audit log fue alterado."""
    import audit

    p = tmp_path / "audit.log"
    monkeypatch.setenv("RAG_AUDIT_LOG", str(p))
    audit._reset_chain_cache()
    audit.write_audit(audit.make_entry(usuario="u", rol="consultor", consulta="q", abstuvo=False, sources=[]))
    assert watchdog.verify_audit() == 0  # sano → 0
    # Romper la cadena: alterar la entrada sin recalcular su hash
    rec = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
    rec["consulta"] = "ALTERADO"
    p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    alertas = []
    monkeypatch.setattr(watchdog, "send_alert", lambda m: alertas.append(m))
    assert watchdog.verify_audit() == 1
    assert alertas and "AUDITOR" in alertas[0].upper()


def test_decide_sano_sin_alerta():
    estado, msg = watchdog.decide({"status": "up", "fails": 0}, healthy=True, threshold=2)
    assert estado == {"status": "up", "fails": 0} and msg is None


def test_decide_alerta_recien_al_alcanzar_el_umbral():
    # 1er fallo: cuenta, NO alerta (status sigue up)
    e1, m1 = watchdog.decide({"status": "up", "fails": 0}, healthy=False, threshold=2)
    assert e1["fails"] == 1 and m1 is None and e1["status"] == "up"
    # 2do fallo: alcanza umbral → CAÍDO
    e2, m2 = watchdog.decide(e1, healthy=False, threshold=2)
    assert e2["status"] == "down" and m2 and "CAÍDO" in m2


def test_decide_no_repite_la_alerta_si_ya_esta_caido():
    _, msg = watchdog.decide({"status": "down", "fails": 5}, healthy=False, threshold=2)
    assert msg is None  # ya avisó, no spamea


def test_decide_avisa_recuperacion():
    estado, msg = watchdog.decide({"status": "down", "fails": 3}, healthy=True, threshold=2)
    assert estado == {"status": "up", "fails": 0} and "RECUPERADO" in msg


def test_run_alerta_cuando_cae(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_WATCHDOG_STATE", str(tmp_path / "s.json"))
    monkeypatch.setenv("RAG_WATCHDOG_FAILS", "1")
    monkeypatch.setattr(watchdog, "check_health", lambda url, timeout=5: False)
    enviados = []
    monkeypatch.setattr(watchdog, "send_alert", lambda m: enviados.append(m))
    rc = watchdog.run()
    assert rc == 1 and enviados and "CAÍDO" in enviados[0]


def test_send_alert_persiste_en_sink_de_archivo_local(monkeypatch, tmp_path):
    # RAG_ALERT_LOG: el aviso se persiste a un archivo local (on-prem, SIN egress) aunque
    # NO haya webhook ni SMTP configurados. Así el cron del centinela nunca pierde un aviso.
    logf = tmp_path / "alertas.log"
    monkeypatch.setenv("RAG_ALERT_LOG", str(logf))
    monkeypatch.delenv("RAG_ALERT_WEBHOOK", raising=False)
    monkeypatch.delenv("RAG_ALERT_SMTP", raising=False)
    watchdog.send_alert("CAMBIO NORMATIVO de prueba")
    contenido = logf.read_text(encoding="utf-8")
    assert "CAMBIO NORMATIVO de prueba" in contenido and "[RAG on-premise]" in contenido
