#!/usr/bin/env bash
#
# backup.sh — Respaldo cifrable de TODO el estado del sistema (offline).
#
# Respalda lo que NO se puede regenerar trivialmente:
#   - corpus.jsonl  (capa 1: chunks parseados — el trabajo CARO de ingesta)
#   - chroma_db/    (índice vectorial, si se usa el backend embebido)
#   - audit.log     (registro de auditoría Art. 9 — inmodificable)
#   - Postgres dump (si se usa pgvector / auditoría en DB)
#
# Uso:  ./deploy/backup.sh [DESTINO]   (default ./backups)
# Recomendado: cifrar el resultado (LUKS o gpg) y rotar. Ver DEPLOYMENT_COMPLIANCE.md §7.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/backups}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$DEST/rag-backup-$STAMP"
mkdir -p "$OUT"

echo "==> Respaldando estado en $OUT"

# Capa 1 (corpus) — lo más valioso (parseo reutilizable)
[ -f "$ROOT/corpus.jsonl" ] && cp "$ROOT/corpus.jsonl" "$OUT/" && echo "  ✓ corpus.jsonl"

# Índice embebido (si aplica)
[ -d "$ROOT/chroma_db" ] && tar czf "$OUT/chroma_db.tar.gz" -C "$ROOT" chroma_db && echo "  ✓ chroma_db"

# Auditoría
[ -f "$ROOT/audit.log" ] && cp "$ROOT/audit.log" "$OUT/" && echo "  ✓ audit.log"

# Postgres (si pgvector/auditoría en DB y hay DSN)
if [ -n "${RAG_PG_DSN:-}" ] && command -v pg_dump >/dev/null 2>&1; then
  pg_dump "$RAG_PG_DSN" > "$OUT/postgres.sql" && echo "  ✓ postgres.sql"
fi

echo "==> Listo. Cifrá y transferí por medio controlado (no subas a la nube)."
echo "    Ejemplo: tar czf - '$OUT' | gpg -c > '$OUT.tar.gz.gpg'"
