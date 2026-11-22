"""Tests del cache de respuestas (Fase 4 — Performance)."""
import cache


def test_put_get_basico(monkeypatch):
    monkeypatch.setenv("RAG_CACHE", "1")
    cache.reset_stats()
    assert cache.get("t1", "hola") is None
    cache.put("t1", "hola", "valor")
    assert cache.get("t1", "hola") == "valor"


def test_normaliza_consulta(monkeypatch):
    monkeypatch.setenv("RAG_CACHE", "1")
    cache.reset_stats()
    cache.put("t1", "Hola   Mundo", "v")
    assert cache.get("t1", "hola mundo") == "v"  # minúsculas + espacios colapsados


def test_aislado_por_tenant(monkeypatch):
    monkeypatch.setenv("RAG_CACHE", "1")
    cache.reset_stats()
    cache.put("t1", "q", "v1")
    assert cache.get("t2", "q") is None  # otro organismo NO ve el cache (multi-tenancy)


def test_ttl_vence(monkeypatch):
    monkeypatch.setenv("RAG_CACHE", "1")
    monkeypatch.setenv("RAG_CACHE_TTL", "0")  # expira inmediatamente
    cache.reset_stats()
    cache.put("t1", "q", "v")
    assert cache.get("t1", "q") is None


def test_desactivado(monkeypatch):
    monkeypatch.setenv("RAG_CACHE", "0")
    cache.reset_stats()
    cache.put("t1", "q", "v")
    assert cache.get("t1", "q") is None


def test_clear(monkeypatch):
    monkeypatch.setenv("RAG_CACHE", "1")
    cache.reset_stats()
    cache.put("t1", "q", "v")
    assert cache.clear() == 1
    assert cache.get("t1", "q") is None


def test_clear_por_tenant_no_toca_a_otros(monkeypatch):
    monkeypatch.setenv("RAG_CACHE", "1")
    cache.reset_stats()
    cache.clear()
    cache.put("orgA", "q1", "a")
    cache.put("orgB", "q2", "b")
    assert cache.clear(tenant="orgA") == 1   # solo orgA
    assert cache.get("orgA", "q1") is None
    assert cache.get("orgB", "q2") == "b"    # orgB intacto
    assert cache.clear() == 1                # global limpia el resto (orgB)


# --- backend Redis (compartido entre procesos, persiste redeploys) ------------
class _FakeRedis:
    """Redis mínimo en memoria para testear el branch sin un Redis real."""
    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def setex(self, k, ttl, v):
        self.d[k] = v

    def scan_iter(self, match=None, count=None):
        import fnmatch
        return [k for k in list(self.d) if fnmatch.fnmatch(k, match)]

    def delete(self, *keys):
        for k in keys:
            self.d.pop(k, None)


def test_redis_backend_roundtrip_serializa_valor(monkeypatch):
    # El cache Redis debe serializar/deserializar el valor (en prod, un Answer con sources).
    import cache
    monkeypatch.setenv("RAG_CACHE", "1")   # conftest lo apaga por default en tests
    fake = _FakeRedis()
    monkeypatch.setattr(cache, "_client", lambda: fake)
    monkeypatch.setenv("RAG_CACHE_TTL", "3600")

    valor = {"text": "respuesta X", "sources": [{"source": "ley.htm", "page": 1}]}
    cache.put("default", "¿Qué es X?", valor)
    got = cache.get("default", "¿Qué es X?")
    assert got == valor                       # roundtrip completo (estructura anidada)
    # persistió como bytes (serializado), no el objeto crudo
    assert isinstance(next(iter(fake.d.values())), (bytes, bytearray))


def test_redis_backend_aisla_y_clear_por_tenant(monkeypatch):
    import cache
    monkeypatch.setenv("RAG_CACHE", "1")   # conftest lo apaga por default en tests
    fake = _FakeRedis()
    monkeypatch.setattr(cache, "_client", lambda: fake)
    cache.put("orgA", "q", "va")
    cache.put("orgB", "q", "vb")
    assert cache.get("orgA", "q") == "va" and cache.get("orgB", "q") == "vb"
    # clear por tenant no toca al otro
    assert cache.clear("orgA") == 1
    assert cache.get("orgA", "q") is None
    assert cache.get("orgB", "q") == "vb"
