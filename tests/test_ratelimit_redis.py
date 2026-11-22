"""Test del rate-limiter distribuido en Redis (Fase transversal).

Se SALTEA si no hay `RAG_REDIS_URL`:

    docker run -d --rm --name ragredis -p 6379:6379 redis:7-alpine
    RAG_REDIS_URL=redis://localhost:6379/0 .venv/bin/python -m pytest tests/test_ratelimit_redis.py
"""
import os

import pytest

URL = os.environ.get("RAG_REDIS_URL")
pytestmark = pytest.mark.skipif(not URL, reason="RAG_REDIS_URL no seteado (necesita Redis)")


def test_redis_limita_por_clave():
    import ratelimit

    rl = ratelimit.RedisRateLimiter(URL, per_min=3)
    key = "test-user-pytest"
    rl._r.delete(f"rl:{key}")  # limpieza
    resultados = [rl.allow(key) for _ in range(4)]
    assert resultados == [True, True, True, False]  # 3 pasan, el 4º se corta


def test_redis_aisla_por_clave():
    import ratelimit

    rl = ratelimit.RedisRateLimiter(URL, per_min=1)
    rl._r.delete("rl:userA", "rl:userB")
    assert rl.allow("userA") is True
    assert rl.allow("userB") is True  # otra clave: límite independiente
    assert rl.allow("userA") is False
