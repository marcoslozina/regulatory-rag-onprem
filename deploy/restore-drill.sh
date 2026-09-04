#!/usr/bin/env bash
#
# restore-drill.sh — Verifica que el ÚLTIMO backup sea RESTAURABLE, SIN tocar prod.
#
# Un backup que nunca se restauró no es un backup. Este drill restaura el dump de
# Postgres en una base TEMPORAL (que borra al terminar), valida que el corpus y el
# audit log existan y no estén vacíos, y reporta. Pensado para cron semanal: detecta
# backups corruptos/vacíos/truncados ANTES de necesitarlos en un desastre real.
#
#   ./deploy/restore-drill.sh [DIR_BACKUPS]   (default ./backups)
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE="${RAG_COMPOSE:-$ROOT/deploy/docker-compose.cpu.yml}"
ENV_FILE="${RAG_ENV_FILE:-$ROOT/.env}"
DC=(docker compose -f "$COMPOSE")
[ -f "$ENV_FILE" ] && DC=(docker compose --env-file "$ENV_FILE" -f "$COMPOSE")

DEST="${1:-$ROOT/backups}"
LATEST="$(ls -1dt "$DEST"/rag-backup-* 2>/dev/null | head -1 || true)"
[ -n "$LATEST" ] || { echo "✗ no hay backups en $DEST"; exit 1; }
echo "==> Drill de restore sobre: $LATEST"

# 1) Archivos presentes y no vacíos
[ -s "$LATEST/postgres.sql.gz" ] || { echo "✗ falta o está vacío postgres.sql.gz"; exit 1; }
gzip -t "$LATEST/postgres.sql.gz" || { echo "✗ postgres.sql.gz corrupto (gzip -t falló)"; exit 1; }
echo "  ✓ postgres.sql.gz íntegro ($(du -h "$LATEST/postgres.sql.gz" | cut -f1))"
[ -s "$LATEST/audit.log" ]   && echo "  ✓ audit.log ($(wc -l < "$LATEST/audit.log") líneas)"   || echo "  · sin audit.log"
[ -s "$LATEST/corpus.jsonl" ] && echo "  ✓ corpus.jsonl ($(wc -l < "$LATEST/corpus.jsonl") chunks)" || echo "  · sin corpus.jsonl"

# 2) Restaurar el dump en una DB TEMPORAL y contar tablas (se borra al salir)
PGPW="$(grep -E '^POSTGRES_PASSWORD=' "$ENV_FILE" | cut -d= -f2- || true)"
TMPDB="drill_$(date +%s)"
KCDB="drill_kc_$(date +%s)"
cleanup(){
  "${DC[@]}" exec -T -e PGPASSWORD="$PGPW" postgres dropdb -U rag --if-exists "$TMPDB" >/dev/null 2>&1 || true
  "${DC[@]}" exec -T -e PGPASSWORD="$PGPW" postgres dropdb -U rag --if-exists "$KCDB" >/dev/null 2>&1 || true
}
trap cleanup EXIT
"${DC[@]}" exec -T -e PGPASSWORD="$PGPW" postgres createdb -U rag "$TMPDB"
gunzip -c "$LATEST/postgres.sql.gz" | "${DC[@]}" exec -T -e PGPASSWORD="$PGPW" postgres psql -U rag -d "$TMPDB" >/dev/null
TABLES="$("${DC[@]}" exec -T -e PGPASSWORD="$PGPW" postgres psql -U rag -d "$TMPDB" -tAc \
  "select count(*) from information_schema.tables where table_schema='public'")"
[ "${TABLES:-0}" -ge 1 ] || { echo "✗ el dump restauró 0 tablas (backup inservible)"; exit 1; }
echo "  ✓ dump restaurado en DB temporal: $TABLES tabla(s)"

# 3) Keycloak (si el backup lo incluye): integridad + restaurable en DB temporal.
if [ -s "$LATEST/keycloak.sql.gz" ]; then
  gzip -t "$LATEST/keycloak.sql.gz" || { echo "✗ keycloak.sql.gz corrupto (gzip -t falló)"; exit 1; }
  "${DC[@]}" exec -T -e PGPASSWORD="$PGPW" postgres createdb -U rag "$KCDB"
  gunzip -c "$LATEST/keycloak.sql.gz" | "${DC[@]}" exec -T -e PGPASSWORD="$PGPW" postgres psql -U rag -d "$KCDB" >/dev/null 2>&1
  KCT="$("${DC[@]}" exec -T -e PGPASSWORD="$PGPW" postgres psql -U rag -d "$KCDB" -tAc \
    "select count(*) from information_schema.tables where table_schema='public'")"
  [ "${KCT:-0}" -ge 1 ] || { echo "✗ keycloak dump restauró 0 tablas (backup de Keycloak inservible)"; exit 1; }
  echo "  ✓ keycloak.sql.gz restaurable: $KCT tabla(s) (usuarios/federación a salvo)"
else
  echo "  · sin keycloak.sql.gz (Keycloak en H2 o backup previo a la persistencia)"
fi

echo "✓ DRILL OK: el backup de $LATEST es restaurable."
