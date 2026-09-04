-- Tabla de auditoría APPEND-ONLY para producción (Fase 1.2).
-- Equivalente en DB del JSON-lines de audit.py. Cumple el requisito del Art. 9
-- de la Ley 25.326 (DEPLOYMENT_COMPLIANCE.md §6): sólo se INSERTA; los UPDATE y
-- DELETE quedan PROHIBIDOS a nivel motor (no depende de permisos de la app).

-- ts es TEXT (ISO-8601, igual que el JSON-lines del archivo): preserva el string
-- EXACTO sobre el que se computa el hash de la cadena (un round-trip por TIMESTAMPTZ
-- podría reformatearlo y romper la verificación). ISO-8601 ordena cronológico igual.
-- `prev`/`hash`: cadena tamper-evident (idéntica al archivo) — valor probatorio Art. 9.
CREATE TABLE IF NOT EXISTS audit_log (
    id        BIGSERIAL  PRIMARY KEY,
    ts        TEXT       NOT NULL,
    usuario   TEXT       NOT NULL,
    rol       TEXT       NOT NULL,
    tenant    TEXT       NOT NULL DEFAULT 'default',
    consulta  TEXT       NOT NULL,
    abstuvo   BOOLEAN    NOT NULL,
    fuentes   JSONB      NOT NULL DEFAULT '[]'::jsonb,
    prev      TEXT       NOT NULL,
    hash      TEXT       NOT NULL
);

-- Bloqueo append-only: cualquier UPDATE/DELETE aborta con error.
CREATE OR REPLACE FUNCTION audit_log_append_only()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'audit_log es append-only: % no permitido', TG_OP;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_audit_no_update ON audit_log;
CREATE TRIGGER trg_audit_no_update
    BEFORE UPDATE OR DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION audit_log_append_only();

-- Índice para consultas de auditoría por usuario/fecha.
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log (ts DESC);
CREATE INDEX IF NOT EXISTS idx_audit_usuario ON audit_log (usuario);
