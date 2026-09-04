#!/usr/bin/env bash
#
# deploy.sh — Orquesta el despliegue del stack completo en el server del organismo.
#
#   ./deploy/deploy.sh up        # build + levanta todo + chequea salud
#   ./deploy/deploy.sh down      # baja el stack
#   ./deploy/deploy.sh status    # estado + health/ready
#   ./deploy/deploy.sh logs      # logs en vivo
#
# 100% on-premise. Antes de 'up': copiá deploy/env.example a .env (raíz) y completá
# los secretos. El stack: API + Keycloak (login/RBAC) + pgvector + Redis + nginx
# (+ vLLM/TEI si hay GPU). Sin egress.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Default: compose CPU (Ollama, sin GPU — sirve para Hetzner/servers comunes).
# Para un server con GPU: RAG_COMPOSE=deploy/docker-compose.full.yml ./deploy/deploy.sh up
COMPOSE="${RAG_COMPOSE:-$ROOT/deploy/docker-compose.cpu.yml}"
ENV_FILE="${RAG_ENV_FILE:-$ROOT/.env}"
API_URL="${RAG_API_URL:-http://localhost:8088}"
DC=(docker compose -f "$COMPOSE")
[ -f "$ENV_FILE" ] && DC=(docker compose --env-file "$ENV_FILE" -f "$COMPOSE")
# Detrás de un Traefik existente: sumar el override (red compartida + labels, sin Caddy).
[ "${RAG_TRAEFIK:-}" = "1" ] && DC+=(-f "$ROOT/deploy/docker-compose.traefik.yml")

red()  { printf '\033[31m%s\033[0m\n' "$*"; }
grn()  { printf '\033[32m%s\033[0m\n' "$*"; }
die()  { red "✗ $*"; exit 1; }

check_prereqs() {
  command -v docker >/dev/null || die "Docker no está instalado."
  docker compose version >/dev/null 2>&1 || die "Falta 'docker compose' (plugin v2)."
  docker info >/dev/null 2>&1 || die "El daemon de Docker no responde (¿permisos/servicio?)."
}

check_env() {
  if [ ! -f "$ENV_FILE" ]; then
    red "✗ No existe $ENV_FILE."
    echo "  → cp deploy/env.example .env   (y completá los secretos)"
    exit 1
  fi
  # Secretos obligatorios (el compose también falla, pero avisamos antes y claro).
  req_vars="POSTGRES_PASSWORD KEYCLOAK_ADMIN_PASSWORD"
  # RAG_DOMAIN/ACME_EMAIL solo son obligatorios si levantás el Caddy propio
  # (RAG_EDGE=1, server dedicado). Detrás de un proxy existente, la API va a :8088.
  [ "${RAG_EDGE:-}" = "1" ] && req_vars="$req_vars RAG_DOMAIN ACME_EMAIL"
  for var in $req_vars; do
    val="$(grep -E "^${var}=" "$ENV_FILE" | cut -d= -f2- || true)"
    [ -n "$val" ] || die "Falta $var en $ENV_FILE (obligatorio)."
  done
  grep -qE "^RAG_AUTH_MODE=jwt" "$ENV_FILE" || red "⚠ RAG_AUTH_MODE no es 'jwt': la API correría SIN auth."
  grn "✓ $ENV_FILE OK (secretos presentes)."
}

wait_healthy() {
  echo "Esperando a que la API esté lista (/ready)..."
  for _ in $(seq 1 60); do
    if curl -fsS -m 3 "$API_URL/ready" >/dev/null 2>&1; then grn "✓ API lista en $API_URL"; return 0; fi
    sleep 3
  done
  red "⚠ La API no respondió /ready a tiempo. Revisá: $0 logs"
  return 1
}

case "${1:-}" in
  up)
    check_prereqs; check_env
    # Caddy propio (80/443) SOLO si RAG_EDGE=1 (server dedicado). Si no, la API
    # queda en :8088 detrás de tu proxy existente.
    PROFILES=(); [ "${RAG_EDGE:-}" = "1" ] && PROFILES=(--profile edge)
    # Re-ranker cross-encoder (precisión de retrieval) SOLO si RAG_RERANK=1. Recordá
    # activar TAMBIÉN RAG_RERANKER=1 en el .env para que la api lo use.
    [ "${RAG_RERANK:-}" = "1" ] && PROFILES+=(--profile rerank)
    # SHA del commit que se va a desplegar → se hornea en la imagen (build-arg) y
    # lo expone GET /version. Permite auditar QUÉ corre en prod con un curl, sin
    # entrar al contenedor. "unknown" si el server no es un checkout git.
    export GIT_SHA="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "==> Build + levantando el stack... (commit: $GIT_SHA)"
    "${DC[@]}" "${PROFILES[@]}" up -d --build
    wait_healthy || true
    echo ""
    grn "== Stack arriba. Próximos pasos (una vez): =="
    echo "  1. Bajar los modelos:   $0 models   (qwen2.5:1.5b + nomic-embed-text)"
    echo "  2. Cargar documentos:   ${DC[*]} run --rm api python ingest.py"
    echo "  3. Verificar salud:     ${DC[*]} run --rm api python diagnose.py --prod"
    echo "  4. Keycloak → conectar el AD del organismo y borrar usuarios demo"
    echo "     (consola: http://<server>:8081 — ver deploy/keycloak/README.md)"
    echo "  5. Programar backups:   crontab → 0 2 * * * $ROOT/deploy/backup.sh"
    echo "  6. Alertas de caída:    crontab → * * * * * .venv/bin/python $ROOT/watchdog.py"
    ;;
  models)
    check_prereqs
    # Baja el modelo CONFIGURADO (RAG_LLM_MODEL del .env, default 1.5b) + embeddings.
    LLM="$(grep -E '^RAG_LLM_MODEL=' "$ENV_FILE" 2>/dev/null | cut -d= -f2- || true)"
    LLM="${LLM:-qwen2.5:1.5b}"
    echo "==> Bajando modelos a Ollama: $LLM + nomic-embed-text (puede tardar)..."
    "${DC[@]}" exec -T ollama ollama pull "$LLM"
    "${DC[@]}" exec -T ollama ollama pull nomic-embed-text
    grn "✓ Modelos listos."
    ;;
  down)    check_prereqs; "${DC[@]}" down ;;
  status)  check_prereqs; "${DC[@]}" ps; echo "---"; curl -s "$API_URL/health" || true; echo; curl -s "$API_URL/ready" || true; echo ;;
  logs)    check_prereqs; "${DC[@]}" logs -f --tail=100 ;;
  *)       echo "uso: $0 {up|models|down|status|logs}"; exit 1 ;;
esac
