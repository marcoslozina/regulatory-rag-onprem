"""Rate limiting in-memory (token bucket) — Fase 1.2.

Limita consultas por identidad (usuario autenticado; o IP si es anónimo).
Suficiente para UNA instancia on-prem. Para múltiples instancias detrás de un
balanceador, el estado debe moverse a Redis (el bucket por proceso no alcanza).

Config: `RAG_RATELIMIT_PER_MIN` (default 60). El bucket se rellena de forma
continua, así que admite ráfagas hasta la capacidad y luego ~rate/60 por segundo.
"""
from __future__ import annotations

import os
import threading
import time


class TokenBucket:
    """Token bucket por clave (usuario/IP). `allow()` consume 1 token."""

    def __init__(self, rate_per_min: int):
        self.capacity = float(max(1, rate_per_min))
        self.refill_per_sec = self.capacity / 60.0
        self._state: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_ts)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._state.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill_per_sec)
            if tokens < 1.0:
                self._state[key] = (tokens, now)
                return False
            self._state[key] = (tokens - 1.0, now)
            return True


class RedisRateLimiter:
    """Rate limit DISTRIBUIDO (ventana fija por minuto) en Redis.

    Para múltiples instancias de la API detrás de un balanceador: el estado vive
    en Redis, así el límite es por usuario GLOBAL y no por proceso. Se activa con
    `RAG_REDIS_URL`. Algoritmo: INCR con TTL de 60s (ventana fija, simple y correcto).
    """

    def __init__(self, url: str, per_min: int):
        import redis  # import perezoso: solo si se usa Redis

        self._r = redis.from_url(url)
        self.per_min = max(1, per_min)

    def allow(self, key: str) -> bool:
        k = f"rl:{key}"
        n = self._r.incr(k)
        if n == 1:
            self._r.expire(k, 60)
        return n <= self.per_min


_limiter = None
_login_limiter = None
_agents_limiter = None


def _build(per_min: int):
    url = os.environ.get("RAG_REDIS_URL", "").strip()
    return RedisRateLimiter(url, per_min) if url else TokenBucket(per_min)


def get_limiter():
    """Singleton perezoso de consultas: Redis si hay `RAG_REDIS_URL`, in-memory si no."""
    global _limiter
    if _limiter is None:
        _limiter = _build(int(os.environ.get("RAG_RATELIMIT_PER_MIN", "60")))
    return _limiter


def get_login_limiter():
    """Limiter DEDICADO y más estricto para /login (anti fuerza bruta de contraseñas).
    Se keyea por IP, no por usuario, así no se evade variando el usuario. Default 10/min."""
    global _login_limiter
    if _login_limiter is None:
        _login_limiter = _build(int(os.environ.get("RAG_LOGIN_RATELIMIT_PER_MIN", "10")))
    return _login_limiter


def get_agents_limiter() -> TokenBucket | RedisRateLimiter:
    """Limiter for /query/agents, separate and lower: one agent run makes up to four model
    calls, against one for /query. Keyed by user. Default 10/min (docs/adr/0006)."""
    global _agents_limiter
    if _agents_limiter is None:
        _agents_limiter = _build(int(os.environ.get("RAG_AGENTS_RATELIMIT_PER_MIN", "10")))
    return _agents_limiter


def reset_limiter() -> None:
    """Reinicia los singletons (para tests / recarga de config)."""
    global _limiter, _login_limiter, _agents_limiter
    _limiter = None
    _login_limiter = None
    _agents_limiter = None
