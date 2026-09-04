#!/usr/bin/env bash
#
# onboard.sh — Alta de un organismo/tenant en una instancia existente, en 1 comando.
#
# Ingesta los documentos del organismo bajo SU tenant (aislamiento multi-tenant: cada
# organismo solo ve su propio corpus), verifica el índice y deja el checklist de los
# pasos manuales que requieren decisiones del organismo (AD, secretos, alertas).
#
#   ./deploy/onboard.sh <tenant> <ruta-a-los-docs>
#   # ej: ./deploy/onboard.sh hcd-acme /datos/ordenanzas-acme
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE="${RAG_COMPOSE:-$ROOT/deploy/docker-compose.cpu.yml}"
ENV_FILE="${RAG_ENV_FILE:-$ROOT/.env}"
DC=(docker compose -f "$COMPOSE")
[ -f "$ENV_FILE" ] && DC=(docker compose --env-file "$ENV_FILE" -f "$COMPOSE")

TENANT="${1:?uso: onboard.sh <tenant> <ruta-docs>}"
DOCS="${2:?uso: onboard.sh <tenant> <ruta-docs>}"
[ -d "$DOCS" ] || { echo "✗ no existe la carpeta de docs: $DOCS"; exit 1; }
DOCS_ABS="$(cd "$DOCS" && pwd)"

echo "==> Onboarding del tenant '$TENANT'"
echo "    Documentos: $DOCS_ABS"

# Ingesta AISLADA por tenant: los chunks quedan etiquetados con este tenant y
# ningún otro organismo los recupera.
"${DC[@]}" run --rm -e RAG_TENANT="$TENANT" -v "$DOCS_ABS:/app/docs:ro" api python ingest.py

echo "==> Verificando el índice del tenant…"
"${DC[@]}" run --rm -e RAG_TENANT="$TENANT" api python diagnose.py || true

cat <<CHECKLIST

==> Ingesta lista para '$TENANT'. Pasos manuales para completar el alta:
  1. Federar el AD/LDAP del organismo y mapear grupos→roles (deploy/keycloak/ldap-federation.md).
  2. Borrar los usuarios demo (consultor.demo / admin.demo) del realm.
  3. Setear secretos propios en .env (POSTGRES_PASSWORD, KEYCLOAK_ADMIN_PASSWORD, RAG_METRICS_TOKEN).
  4. Programar los cron de operación (deploy/crontab.example): watchdog, verify-audit, backup, restore-drill.
  5. Apuntar RAG_ALERT_WEBHOOK / RAG_ALERT_SMTP al canal INTERNO del organismo.
  6. Emitir tokens con el claim 'tenant'='$TENANT' para que los usuarios vean SOLO este corpus.
CHECKLIST
