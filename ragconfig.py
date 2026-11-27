"""Configuración y constantes del núcleo RAG — capa HOJA (sin dependencias internas).

Todas las constantes son sobreescribibles por variables de entorno. Vivir en un
módulo hoja evita imports circulares: chunking / retrieval / generation / rag
importan de acá, y este módulo no importa de ninguno de ellos.
"""
from __future__ import annotations

import os
import re

# Telemetría desactivada de forma defensiva (cinturón y tiradores):
# aunque el firewall del servidor bloquea todo egress, también cortamos
# la telemetría anonimizada de ChromaDB (que por defecto llama a Posthog)
# y forzamos el modo offline de HuggingFace/Transformers.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "FALSE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import logging_setup

log = logging_setup.get_logger("core")

# --- Configuración (sobreescribible por variables de entorno) ---------------

# Directorio donde ChromaDB persiste el índice vectorial.
CHROMA_DIR = os.environ.get(
    "RAG_CHROMA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db"),
)
# Carpeta donde el usuario deja los PDFs a indexar.
DOCS_DIR = os.environ.get(
    "RAG_DOCS_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs"),
)

COLLECTION_NAME = os.environ.get("RAG_COLLECTION", "normativa")

# ChromaDB en modo SERVIDOR (opcional). Si RAG_CHROMA_HOST está seteado, el
# cliente se conecta por HTTP a un `chroma run --path ./chroma_db` (habilita
# concurrencia: varios procesos contra el mismo índice). Sin esa variable se usa
# el cliente embebido PersistentClient (1 proceso, fallback por defecto). En
# ambos modos es la MISMA colección, los mismos datos y la misma distancia
# coseno: el gate de calidad no cambia. Sigue 100% on-premise (host local).
CHROMA_HOST = os.environ.get("RAG_CHROMA_HOST", "").strip()
CHROMA_PORT = int(os.environ.get("RAG_CHROMA_PORT", "8000"))

# Modelos servidos por Ollama (locales, sin nube).
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "nomic-embed-text")
# Default: qwen2.5:1.5b (Apache 2.0) → el stack queda 100% licencia permisiva de
# fábrica (ver LICENSES.md). Verificado: keywords 92%, abstención/citación 100%.
# Cambiar el modelo de GENERACIÓN no requiere recalibrar MAX_DISTANCE (eso es solo
# para el modelo de embeddings). NOTA: un A/B medido (qwen3:8b vs este 1.5b, mismo
# retrieval) mostró que un modelo grande NO mejora la calidad —de hecho baja la tasa
# de respuesta— porque el techo es el RETRIEVAL, no el modelo. La palanca es re-chunking
# (CPU), no una GPU. Ver BENCHMARK_MODELO_GRANDE.md antes de saltar a un modelo grande.
LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "qwen2.5:1.5b")

# Generación REPRODUCIBLE (crítico para confiabilidad ante un organismo): reporte
# de evaluación idéntico corrida a corrida. OJO: temperature=0 NO alcanza en
# Ollama/llama.cpp —el sampler sigue usando el RNG— hay que FIJAR el seed. Con
# temp=0 + seed fijo la salida es determinística. Subir la temperatura (p.ej.
# 0.1) da respuestas un toque más naturales a costa de varianza. Por entorno.
LLM_TEMPERATURE = float(os.environ.get("RAG_TEMPERATURE", "0"))
LLM_SEED = int(os.environ.get("RAG_SEED", "42"))

# Parámetros de chunking y recuperación.
CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "100"))
TOP_K = int(os.environ.get("RAG_TOP_K", "4"))

# Multi-tenancy (Fase 2.2): cada chunk lleva un `tenant` en su metadata. La
# recuperación (vectorial Y léxica/BM25) filtra por tenant → un organismo/área
# NUNCA recupera documentos de otro. Default "default" (instalación de un solo
# tenant: comportamiento idéntico al anterior tras re-ingestar).
TENANT = os.environ.get("RAG_TENANT", "default")

# Modelo "base general + privados por organismo": existe UN tenant que es la BASE
# compartida (la ven todos los organismos), y cada organismo tiene además sus docs
# privados en su propio tenant. La base es "default" por convención (ahí ya vive el
# corpus actual → cero migración). Configurable por si algún deploy la quiere aparte.
BASE_TENANT = os.environ.get("RAG_BASE_TENANT", "default")


def tenant_scope(tenant: str | None = None) -> list[str]:
    """Tenants que un organismo PUEDE recuperar: el suyo + la BASE compartida.

    Es el sustrato del aislamiento "base + privados": una consulta del organismo X
    ve los docs de X MÁS los de la base, y NUNCA los privados de otro organismo.
    Dedup. Si el tenant es la base (o None → default), devuelve solo la base →
    comportamiento single-tenant idéntico al anterior (cero cambio hasta que se
    configuren organismos con tenant propio en el IdP)."""
    t = tenant or TENANT
    return [BASE_TENANT] if t == BASE_TENANT else [BASE_TENANT, t]


# nomic-embed-text es un modelo *instruido*: espera un prefijo de tarea que le
# indica si está embebiendo un documento del corpus o una consulta del usuario.
# Sin estos prefijos la recuperación pierde precisión y las distancias se
# aplastan (poca discriminación). DEBEN coincidir: si cambia el prefijo de
# documento, hay que re-ingestar.
EMBED_DOCUMENT_PREFIX = "search_document: "
EMBED_QUERY_PREFIX = "search_query: "

# Umbral de distancia (coseno, rango [0,2]; menor = más relevante). Si el MEJOR
# chunk recuperado tiene una distancia peor (mayor) que este umbral, el sistema
# se abstiene SIN llamar al LLM (anti-alucinación). Calibrable por entorno.
# Medido el 23/11/2026 (eval.py, corpus de 54 fuentes públicas, 50 preguntas):
# las in_scope respondidas caen en [0.117, 0.268]; las trampas que frena este umbral,
# en [0.330, 0.359]; y 3 trampas lo pasan, con 0.265-0.295 (las frena el LLM, no el gate).
# NO hay un hueco limpio: una trampa (0.265) queda más cerca que una in_scope respondida
# (0.268). 0.30 separa a la mayoría de los casos, no a todos; por eso hay más capas.
MAX_DISTANCE = float(os.environ.get("RAG_MAX_DISTANCE", "0.30"))

# Frase EXACTA de rechazo (debe coincidir con la del SYSTEM_PROMPT y eval.py).
REFUSAL_PHRASE = "No encontré esa información en los documentos provistos."


# Largo máximo (en caracteres) del preámbulo que puede anteceder a la frase de rechazo
# sin dejar de ser una abstención.
_MAX_PREAMBLE = 400


def is_refusal(text: str) -> bool:
    """¿`text` es (esencialmente) la frase de rechazo/abstención?

    Fuente de verdad ÚNICA de "esto es una abstención", usada por el eval y por
    la API. True si la frase de rechazo es PREDOMINANTE (tras quitarla, el resto es
    despreciable, ≤12 chars) O si la respuesta ABRE con ella. Un simple substring NO
    alcanza —una respuesta real puede mencionar la frase y seguir siendo respuesta
    (p.ej. el LLM responde bien y además la echa en el medio).
    """
    norm = (text or "").lower().strip()
    phrase = REFUSAL_PHRASE.lower().strip()
    if phrase not in norm:
        return False
    remainder = re.sub(r"[\W_]+", "", norm.replace(phrase, " "), flags=re.UNICODE)
    if len(remainder) <= 12:
        return True
    # El LLM ABRE con la frase de rechazo y DESPUÉS explica por qué no lo encontró
    # (p. ej. "...la pregunta no se encuentra en los fragmentos"): sigue siendo una
    # abstención. Una respuesta REAL no empieza negando tener la información para
    # después darla. Sin esto, la abstención parafraseada se cuenta como respuesta
    # (trampa "filtrada" en el eval + fuentes citadas espurias en el pipeline).
    if norm.startswith(phrase):
        return True
    # El LLM también puede ANTEPONER un preámbulo corto ("necesitamos consultar los
    # documentos para encontrar X...") y CERRAR con la frase, a veces entre corchetes. Es
    # una abstención si no cita nada ("Fuente:") y el preámbulo es corto. Con una cita, o
    # con un preámbulo largo, sigue siendo una respuesta real.
    tail = norm.rstrip(" \t\r\n])}\"'»*_")
    if tail.endswith(phrase) and "fuente:" not in norm:
        return len(tail) - len(phrase) <= _MAX_PREAMBLE
    return False


class OllamaUnavailableError(RuntimeError):
    """Ollama no está corriendo o el modelo no está disponible."""


__all__ = [
    "log",
    "CHROMA_DIR", "DOCS_DIR", "COLLECTION_NAME", "CHROMA_HOST", "CHROMA_PORT",
    "EMBED_MODEL", "LLM_MODEL", "LLM_TEMPERATURE", "LLM_SEED",
    "CHUNK_SIZE", "CHUNK_OVERLAP", "TOP_K", "TENANT", "BASE_TENANT", "tenant_scope",
    "EMBED_DOCUMENT_PREFIX", "EMBED_QUERY_PREFIX", "MAX_DISTANCE",
    "REFUSAL_PHRASE", "is_refusal", "OllamaUnavailableError",
]
