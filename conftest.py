"""Configuración de pytest: garantiza que la raíz del proyecto esté en sys.path
para que los tests puedan importar rag/ingest/eval sin instalar el paquete."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

# Los tests corren sin auth a propósito (modo 'disabled'): habilitamos el opt-in
# explícito para no disparar el fail-closed de auth.assert_secure_startup.
os.environ.setdefault("RAG_ALLOW_INSECURE", "1")

# Cache de respuestas APAGADO por default en tests (es global y persiste entre
# tests → contaminaría). Los tests de cache lo activan explícitamente.
os.environ["RAG_CACHE"] = "0"
