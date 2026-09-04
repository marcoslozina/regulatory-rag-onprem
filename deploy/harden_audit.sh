#!/usr/bin/env bash
#
# harden_audit.sh — Hace el audit log APPEND-ONLY a nivel SISTEMA OPERATIVO.
#
# El append-only de la app (open "a") no impide que un root borre/edite el archivo.
# El atributo `+a` del filesystem sí: solo se puede AGREGAR, ni modificar ni borrar
# (ni siquiera root sin antes quitar el atributo). Requisito del Art. 9 (Ley 25.326).
#
# Uso:  sudo ./deploy/harden_audit.sh [archivo]   (default ./audit.log)
set -euo pipefail

AUDIT="${1:-audit.log}"
touch "$AUDIT"
chattr +a "$AUDIT"
echo "✓ $AUDIT es ahora append-only (chattr +a). Para rotarlo/archivarlo:"
echo "    sudo chattr -a $AUDIT && mv $AUDIT $AUDIT.\$(date +%F) && touch $AUDIT && sudo chattr +a $AUDIT"
echo "  (documentá cada quita de atributo: es parte de la cadena de custodia)"
