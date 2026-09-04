#!/usr/bin/env bash
#
# backup-stack.sh — Respaldo del estado del stack DOCKERIZADO (a diferencia de
# backup.sh, que asume el layout en disco). Pensado para cron diario.
#
# Respalda lo que NO se regenera trivialmente:
#   - Postgres dump  (pgvector + auditoría en DB)
#   - corpus.jsonl   (capa 1: chunks parseados — el trabajo CARO de ingesta)
#   - audit.log      (registro de auditoría Art. 9 — inmodificable)
#
#   ./deploy/backup-stack.sh [DESTINO]   (default ./backups)   # conserva 14 (RAG_BACKUP_KEEP)
#
# Cifrá/transferí por medio controlado si los backups salen del server (no a la nube).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE="${RAG_COMPOSE:-$ROOT/deploy/docker-compose.cpu.yml}"
ENV_FILE="${RAG_ENV_FILE:-$ROOT/.env}"
DC=(docker compose -f "$COMPOSE")
[ -f "$ENV_FILE" ] && DC=(docker compose --env-file "$ENV_FILE" -f "$COMPOSE")

DEST="${1:-$ROOT/backups}"
KEEP="${RAG_BACKUP_KEEP:-14}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$DEST/rag-backup-$STAMP"
mkdir -p "$OUT"
echo "==> [$(date -u +%FT%TZ)] Respaldando en $OUT"

# Postgres (pgvector + auditoría): dump lógico comprimido. PGPASSWORD desde .env.
PGPW="$(grep -E '^POSTGRES_PASSWORD=' "$ENV_FILE" | cut -d= -f2- || true)"
"${DC[@]}" exec -T -e PGPASSWORD="$PGPW" postgres pg_dump -U rag -d rag \
  | gzip > "$OUT/postgres.sql.gz" && echo "  ✓ postgres.sql.gz ($(du -h "$OUT/postgres.sql.gz" | cut -f1))"

# Keycloak: base SEPARADA con usuarios/sesiones/config + federación AD/LDAP. Sin
# esto, persistir Keycloak en Postgres no sirve para DR (se perdería igual si muere
# el server). Tolerante: si Keycloak todavía corre sobre H2, la DB no existe → se omite.
if "${DC[@]}" exec -T -e PGPASSWORD="$PGPW" postgres psql -U rag -d postgres -tAc \
     "SELECT 1 FROM pg_database WHERE datname='keycloak'" 2>/dev/null | grep -q 1; then
  "${DC[@]}" exec -T -e PGPASSWORD="$PGPW" postgres pg_dump -U rag -d keycloak \
    | gzip > "$OUT/keycloak.sql.gz" && echo "  ✓ keycloak.sql.gz ($(du -h "$OUT/keycloak.sql.gz" | cut -f1))"
else
  echo "  · keycloak DB no existe (Keycloak en H2) — omitido"
fi

# Estado en el volumen del api (/data): corpus parseado + auditoría append-only
"${DC[@]}" cp api:/data/corpus.jsonl "$OUT/" 2>/dev/null && echo "  ✓ corpus.jsonl" || echo "  · sin corpus.jsonl"
"${DC[@]}" cp api:/data/audit.log    "$OUT/" 2>/dev/null && echo "  ✓ audit.log"    || echo "  · sin audit.log"

# Rotación: conservar los últimos $KEEP
ls -1dt "$DEST"/rag-backup-* 2>/dev/null | tail -n +"$((KEEP + 1))" | xargs -r rm -rf
echo "==> Listo ($(ls -1d "$DEST"/rag-backup-* 2>/dev/null | wc -l) backups, conservando $KEEP)."
