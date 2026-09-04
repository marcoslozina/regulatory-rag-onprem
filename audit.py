"""Audit log append-only (trazabilidad) — Fase 1.2.

Requisito legal DIRECTO del Art. 9 de la Ley 25.326 (DEPLOYMENT_COMPLIANCE.md §6):
registro append-only que documenta quién consultó qué, cuándo, qué documentos se
recuperaron y si el sistema se abstuvo. Sólo se AGREGAN entradas; nunca se
modifican ni borran.

Default: JSON-lines a archivo (`RAG_AUDIT_LOG`, por defecto ./audit.log). El
append-only a nivel SO se refuerza con `sudo chattr +a <archivo>` (el proceso
sólo abre en modo append). Para producción con DB ver `deploy/audit_postgres.sql`
(tabla con triggers que rechazan UPDATE/DELETE).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import threading
from collections import Counter
from dataclasses import asdict, dataclass

_LOCK = threading.Lock()

# Cadena de hashes (tamper-evidence): cada entrada incluye `prev` (hash de la
# anterior) y `hash` (sha256 del contenido + prev). Alterar/borrar cualquier
# línea pasada rompe la cadena → verify_chain() lo detecta. Esto da valor
# probatorio al registro (Art. 9) aun en el log file, sin depender de la DB.
_GENESIS = "0" * 64
_last_hash: dict[str, str] = {}  # path -> último hash escrito (cache por proceso)

# Clave del advisory lock transaccional de Postgres. En modo DB (HA), serializa el
# "leer último hash + insertar" entre TODOS los procesos/nodos, así la cadena no se
# bifurca cuando hay varias réplicas de la API escribiendo a la vez. Es lo que el
# archivo NO puede garantizar (por eso la auditoría en archivo bloquea multi-nodo).
_AUDIT_LOCK_KEY = 825977465  # entero arbitrario y estable


def _audit_dsn() -> str | None:
    """DSN de Postgres para auditoría en DB (opt-in, requisito de HA multi-nodo).
    Sin `RAG_AUDIT_DSN`, la auditoría va al archivo JSON-lines (default, mono-nodo)."""
    return os.environ.get("RAG_AUDIT_DSN", "").strip() or None


def _psycopg():
    import psycopg  # import perezoso: solo si se usa el backend DB
    return psycopg


def _entry_hash(record: dict) -> str:
    """Hash determinístico del registro EXCLUYENDO su propio campo `hash`
    (incluye `prev`, que es lo que encadena)."""
    payload = json.dumps(
        {k: v for k, v in record.items() if k != "hash"},
        ensure_ascii=False, sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_last_hash(path: str) -> str:
    """Último hash del archivo (o GENESIS si no existe/está vacío)."""
    if not os.path.exists(path):
        return _GENESIS
    last = None
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                last = ln
    if not last:
        return _GENESIS
    try:
        return json.loads(last).get("hash", _GENESIS)
    except json.JSONDecodeError:
        return _GENESIS


@dataclass
class AuditEntry:
    ts: str  # ISO-8601 con timezone
    usuario: str
    rol: str
    tenant: str
    consulta: str
    abstuvo: bool
    fuentes: list[dict]  # [{"documento": str, "pagina": int}]


def _audit_path() -> str:
    return os.environ.get("RAG_AUDIT_LOG", "audit.log")


def make_entry(
    usuario: str, rol: str, consulta: str, abstuvo: bool, sources, tenant: str = "default"
) -> AuditEntry:
    """Construye la entrada desde el resultado del RAG (sources = RetrievedChunk)."""
    ts = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    fuentes = [{"documento": c.source, "pagina": c.page} for c in (sources or [])]
    return AuditEntry(
        ts=ts, usuario=usuario, rol=rol, tenant=tenant,
        consulta=consulta, abstuvo=abstuvo, fuentes=fuentes,
    )


def write_audit(entry: AuditEntry) -> None:
    """Agrega una entrada al log (append-only) encadenada por hash. Thread-safe.
    Va a Postgres si `RAG_AUDIT_DSN` está seteado (HA), si no al archivo JSON-lines."""
    dsn = _audit_dsn()
    if dsn:
        _write_audit_db(entry, dsn)
        return
    with _LOCK:
        path = _audit_path()
        prev = _last_hash.get(path) or _read_last_hash(path)
        record = asdict(entry)
        record["prev"] = prev
        record["hash"] = _entry_hash(record)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        _last_hash[path] = record["hash"]


def _write_audit_db(entry: AuditEntry, dsn: str) -> None:
    """Append a la tabla audit_log con la MISMA cadena de hashes que el archivo.
    El advisory lock transaccional serializa leer-último-hash + insertar entre todos
    los procesos/nodos (sin esto, dos réplicas concurrentes bifurcarían la cadena)."""
    with _LOCK:  # serializa intra-proceso; el advisory lock serializa entre nodos
        record = asdict(entry)
        with _psycopg().connect(dsn) as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (_AUDIT_LOCK_KEY,))
            row = conn.execute(
                "SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
            record["prev"] = row[0] if row else _GENESIS
            record["hash"] = _entry_hash(record)
            conn.execute(
                "INSERT INTO audit_log (ts, usuario, rol, tenant, consulta, abstuvo, "
                "fuentes, prev, hash) VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s)",
                (record["ts"], record["usuario"], record["rol"], record["tenant"],
                 record["consulta"], record["abstuvo"],
                 json.dumps(record["fuentes"], ensure_ascii=False),
                 record["prev"], record["hash"]),
            )
            conn.commit()  # libera el advisory lock


def verify_chain(path: str | None = None) -> dict:
    """Verifica la integridad de la cadena de hashes del audit log.

    Valida que cada `prev` apunte al `hash` de la entrada encadenada anterior y
    que cada `hash` recompute igual. Las entradas LEGACY (previas a la cadena, sin
    campo `hash`) se cuentan pero no rompen la verificación: la cadena arranca en
    la primera entrada encadenada (su `prev` debe ser GENESIS). Devuelve
    {ok, total, legacy, rota_en} con `rota_en` = nº de línea de la 1ª ruptura.
    """
    dsn = _audit_dsn()
    if dsn:
        return _verify_chain_db(dsn)
    path = path or _audit_path()
    if not os.path.exists(path):
        return {"ok": True, "total": 0, "legacy": 0, "rota_en": None}
    prev = None  # None = la cadena todavía no arrancó
    total = legacy = 0
    with open(path, encoding="utf-8") as fh:
        for i, ln in enumerate(fh, start=1):
            if not ln.strip():
                continue
            total += 1
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                return {"ok": False, "total": total, "legacy": legacy, "rota_en": i}
            if "hash" not in rec:  # entrada pre-cadena (compatibilidad)
                legacy += 1
                continue
            expected_prev = _GENESIS if prev is None else prev
            if rec.get("prev") != expected_prev or rec.get("hash") != _entry_hash(rec):
                return {"ok": False, "total": total, "legacy": legacy, "rota_en": i}
            prev = rec["hash"]
    return {"ok": True, "total": total, "legacy": legacy, "rota_en": None}


_DB_COLS = "ts, usuario, rol, tenant, consulta, abstuvo, fuentes, prev, hash"


def _row_to_record(r) -> dict:
    """Fila de audit_log → dict idéntico al record que se hasheó al escribir
    (fuentes ya viene como lista desde JSONB en psycopg3)."""
    keys = ("ts", "usuario", "rol", "tenant", "consulta", "abstuvo", "fuentes", "prev", "hash")
    return dict(zip(keys, r))


def _verify_chain_db(dsn: str) -> dict:
    """Verifica la cadena de hashes en la tabla audit_log (equivalente DB de
    verify_chain). Recomputa el hash de cada fila y valida el encadenado por `prev`."""
    with _psycopg().connect(dsn) as conn:
        rows = conn.execute(
            f"SELECT {_DB_COLS} FROM audit_log ORDER BY id"
        ).fetchall()
    prev = None
    total = 0
    for r in rows:
        total += 1
        rec = _row_to_record(r)
        expected_prev = _GENESIS if prev is None else prev
        if rec["prev"] != expected_prev or rec["hash"] != _entry_hash(rec):
            return {"ok": False, "total": total, "legacy": 0, "rota_en": total}
        prev = rec["hash"]
    return {"ok": True, "total": total, "legacy": 0, "rota_en": None}


def _reset_chain_cache() -> None:
    """Limpia el cache de hashes (para tests)."""
    _last_hash.clear()


def tail_audit(n: int = 20) -> list[dict]:
    """Devuelve las últimas `n` entradas (para el endpoint de auditoría, admin)."""
    dsn = _audit_dsn()
    if dsn:
        with _psycopg().connect(dsn) as conn:
            rows = conn.execute(
                f"SELECT {_DB_COLS} FROM audit_log ORDER BY id DESC LIMIT %s", (n,)
            ).fetchall()
        return [_row_to_record(r) for r in reversed(rows)]
    path = _audit_path()
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines[-n:]]


def stats(limit: int = 5000) -> dict:
    """Agrega métricas de uso desde el audit log (para el dashboard, admin).

    Lee las últimas `limit` entradas y resume: volumen, tasa de abstención,
    consultas vs búsquedas, distribución por rol/usuario/día y documentos más
    citados. Todo on-premise: sale del propio audit log, sin servicios externos.
    """
    vacio = {
        "total": 0, "consultas": 0, "busquedas": 0, "abstenciones": 0,
        "tasa_abstencion": 0.0, "por_rol": [], "por_usuario": [],
        "por_dia": [], "top_documentos": [],
    }
    dsn = _audit_dsn()
    if dsn:
        with _psycopg().connect(dsn) as conn:
            rows = conn.execute(
                f"SELECT {_DB_COLS} FROM audit_log ORDER BY id DESC LIMIT %s", (limit,)
            ).fetchall()
        entries = [_row_to_record(r) for r in reversed(rows)]
    else:
        path = _audit_path()
        if not os.path.exists(path):
            return vacio
        with open(path, encoding="utf-8") as fh:
            lines = [ln for ln in fh.read().splitlines() if ln.strip()]
        entries = []
        for ln in lines[-limit:]:
            try:
                entries.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
    total = len(entries)
    if not total:
        return vacio
    abst = sum(1 for e in entries if e.get("abstuvo"))
    busq = sum(1 for e in entries if str(e.get("consulta", "")).startswith("[búsqueda]"))
    docs: Counter = Counter()
    for e in entries:
        for f in e.get("fuentes", []) or []:
            docs[f.get("documento", "?")] += 1
    return {
        "total": total,
        "consultas": total - busq,
        "busquedas": busq,
        "abstenciones": abst,
        "tasa_abstencion": round(abst / total * 100, 1),
        "por_rol": Counter(e.get("rol", "?") for e in entries).most_common(),
        "por_usuario": Counter(e.get("usuario", "?") for e in entries).most_common(10),
        "por_dia": sorted(Counter((e.get("ts", "")[:10]) for e in entries).items()),
        "top_documentos": docs.most_common(8),
    }
