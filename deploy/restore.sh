#!/usr/bin/env bash
#
# restore.sh — Restaura el estado desde un backup de backup.sh (offline).
#
# Inversa de backup.sh. Un backup que no se sabe restaurar NO es un backup.
#
# Uso:  ./deploy/restore.sh <dir-de-backup>
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:?uso: ./deploy/restore.sh <dir-de-backup>}"
[ -d "$SRC" ] || { echo "No existe el directorio de backup: $SRC" >&2; exit 1; }

echo "==> Restaurando estado desde $SRC"

# Capa 1 (corpus) — lo más valioso
[ -f "$SRC/corpus.jsonl" ] && cp "$SRC/corpus.jsonl" "$ROOT/" && echo "  ✓ corpus.jsonl"

# Índice embebido
if [ -f "$SRC/chroma_db.tar.gz" ]; then
  rm -rf "$ROOT/chroma_db"
  tar xzf "$SRC/chroma_db.tar.gz" -C "$ROOT" && echo "  ✓ chroma_db"
fi

# Auditoría
[ -f "$SRC/audit.log" ] && cp "$SRC/audit.log" "$ROOT/" && echo "  ✓ audit.log"

# Postgres (pgvector / auditoría en DB)
if [ -f "$SRC/postgres.sql" ] && [ -n "${RAG_PG_DSN:-}" ] && command -v psql >/dev/null 2>&1; then
  psql "$RAG_PG_DSN" < "$SRC/postgres.sql" && echo "  ✓ postgres"
fi

echo "==> Restaurado. Verificá con: .venv/bin/python diagnose.py"
