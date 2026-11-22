"""Tests de relaciones normativas (deroga/modifica) + cascada de vigencia (Phase 4).

Mapean los escenarios Given/When/Then de `specs/normativa/spec.md` (R1–R6):

  R1 Identidad · R2 Extracción · R3 Resolución · R4 Store · R5 Cascada · R6 Endpoints

Herméticos y DETERMINISTAS:
  - stores aislados a archivos temporales vía `RAG_CORPUS_STORE` / `RAG_RELACIONES_STORE`
    (NUNCA tocan el corpus/relaciones reales);
  - SIN red y SIN LLM real: el extractor se prueba por su rama regex (confianza 1.0);
    el fallback LLM, cuando se prueba, se mockea (`backends.chat`);
  - los 403 admin se prueban con `RAG_AUTH_MODE=jwt` ACTIVO — en modo `disabled`
    `require_role` deja pasar TODO y un test de seguridad daría falso verde.
"""
import importlib

import jwt
import pytest
from fastapi.testclient import TestClient

import audit
import auth
import corpus
import ratelimit
import relaciones

api = importlib.import_module("api")
client = TestClient(api.app)

JWT_SECRET = "test-secret-fase-1.2-rag-onpremise-32b+"


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Aísla cada test: corpus y relaciones a archivos temporales, audit a temporal,
    auth off por defecto (los tests de seguridad lo sobreescriben a jwt), limiter alto.
    Garantiza que NUNCA se toque el corpus/relaciones reales del proyecto."""
    monkeypatch.setenv("RAG_CORPUS_STORE", str(tmp_path / "corpus.jsonl"))
    monkeypatch.setenv("RAG_RELACIONES_STORE", str(tmp_path / "relaciones.jsonl"))
    monkeypatch.setenv("RAG_AUDIT_LOG", str(tmp_path / "audit.log"))
    monkeypatch.setenv("RAG_AUTH_MODE", "disabled")
    monkeypatch.setenv("RAG_RATELIMIT_PER_MIN", "1000")
    ratelimit.reset_limiter()
    yield
    api.app.dependency_overrides.clear()
    ratelimit.reset_limiter()


def _token(rol, usuario="jperez", secret=JWT_SECRET):
    """Emite un JWT HS256 de prueba (formato Keycloak), igual que test_api.py."""
    return jwt.encode(
        {"preferred_username": usuario, "realm_access": {"roles": [rol]}},
        secret,
        algorithm="HS256",
    )


def _as_principal(usuario="curador", rol="admin", tenant="default"):
    """Sobreescribe el principal (modo disabled) para fijar tenant/rol sin IdP."""
    api.app.dependency_overrides[auth.get_principal] = lambda: auth.Principal(
        usuario=usuario, rol=rol, tenant=tenant
    )


# =============================================================================
# 4.1 — Unit: extracción por regex (R2)
#   Spec R2 / "Detección determinística" y "Modificación de artículos puntuales".
# =============================================================================


def test_deroga_singular_da_relacion_propuesta_confianza_1():
    # R2 "Deróguese la Ley N° 1234" → deroga, propuesta, conf 1.0, metodo regex.
    rels = relaciones.extraer("Deróguese la Ley N° 1234.", "decreto.pdf", "default")
    assert len(rels) == 1
    r = rels[0]
    assert r.accion == "deroga"
    assert r.destino_ref == "Ley 1234"
    assert r.articulos == []
    assert r.confianza == 1.0
    assert r.metodo == "regex"
    assert r.estado == "propuesta"
    assert "Deróguese" in r.fragmento  # se guarda el fragmento de origen (auditoría)


def test_deroga_conjugaciones_derogase_y_deroganse():
    # Cubre Derógase (singular) y Deróganse (plural del verbo).
    assert relaciones.extraer("Derógase el Decreto 99.", "o.pdf", "default")[0].destino_ref == "Decreto 99"
    assert relaciones.extraer("Deróganse las Resoluciones N° 5.", "o.pdf", "default")[0].destino_ref == "Resolucion 5"


def test_deroga_tipo_en_plural_los_decretos_nro_7():
    # BUG corregido: el plural del TIPO ("los Decretos Nro 7") debía capturarse.
    rels = relaciones.extraer("Deróganse los Decretos Nro 7 y 8.", "o.pdf", "default")
    assert rels[0].accion == "deroga" and rels[0].destino_ref == "Decreto 7"


def test_modifica_singular_un_articulo():
    # R2 "Modifícase el artículo 5 de la Ley 1234" → modifica, articulos ['5'].
    rels = relaciones.extraer("Modifícase el artículo 5 de la Ley 1234.", "o.pdf", "default")
    assert len(rels) == 1
    r = rels[0]
    assert r.accion == "modifica" and r.destino_ref == "Ley 1234"
    assert r.articulos == ["5"] and r.confianza == 1.0 and r.metodo == "regex"


def test_modifica_plural_lista_de_articulos_preserva_bis():
    # Mejora 2.4: lista "5, 6 bis y 7" → ['5','6 bis','7'] (separadores coma/y, bis preservado).
    rels = relaciones.extraer(
        "Modifícanse los artículos 5, 6 bis y 7 de la Ley N° 1234.", "o.pdf", "default"
    )
    assert rels[0].articulos == ["5", "6 bis", "7"]


def test_modifica_verbos_sustituyese_e_incorporase():
    # Sustitúyese (singular) + contracción "del Decreto" (bug corregido).
    r1 = relaciones.extraer("Sustitúyese el artículo 3 del Decreto 7.", "o.pdf", "default")[0]
    assert r1.accion == "modifica" and r1.destino_ref == "Decreto 7" and r1.articulos == ["3"]
    # Incorpóranse (plural) + separador "e".
    r2 = relaciones.extraer("Incorpóranse los artículos 1 e 2 de la Ley 50.", "o.pdf", "default")[0]
    assert r2.destino_ref == "Ley 50" and r2.articulos == ["1", "2"]


# --- Endurecimiento: redacción real del Boletín Oficial (texto ordenado) ------
# Casos extraídos del Decreto 780/2024 real (modifica el Anexo I del Decreto 206/2017),
# que ANTES daban 0 relaciones: "del Anexo I del Decreto", ordinal "8º", año "206/17",
# y la forma de incorporación "como artículo N° al Anexo I del Decreto".


def test_modifica_articulo_dentro_de_anexo_de_decreto_con_ordinal_y_anio_corto():
    rels = relaciones.extraer(
        "Sustitúyese el artículo 8º del Anexo I del Decreto Nº 206/17.", "d780.htm", "default")
    assert len(rels) == 1
    r = rels[0]
    assert r.accion == "modifica" and r.destino_ref == "Decreto 206/17"
    assert r.articulos == ["8"]  # el ordinal 'º' se limpia
    assert r.confianza == 1.0 and r.metodo == "regex"


def test_incorpora_como_articulo_al_anexo_de_decreto():
    r = relaciones.extraer(
        "Incorpórase como artículo 31 al Anexo I del Decreto N° 206/2017.", "d780.htm", "default")[0]
    assert r.accion == "modifica" and r.destino_ref == "Decreto 206/2017" and r.articulos == ["31"]


def test_deroga_numero_con_punto_de_miles_se_captura_entero():
    # "Ley N° 25.326": el número con punto debe capturarse ENTERO (antes cortaba en '25').
    r = relaciones.extraer("Deróguese la Ley N° 25.326.", "o.htm", "default")[0]
    assert r.destino_ref == "Ley 25.326"


def test_modifica_simple_del_decreto_sigue_funcionando():
    # GUARDA anti-regresión: la forma simple SIN Anexo no se rompió con el tramo opcional.
    r = relaciones.extraer("Sustitúyese el artículo 3 del Decreto 7.", "o.htm", "default")[0]
    assert r.destino_ref == "Decreto 7" and r.articulos == ["3"]


def test_deroga_parcial_de_articulo_captura_articulos():
    # "Derógase el artículo 25 de la Ley 23.737" → deroga PARCIAL (art 25), NO la ley entera.
    r = relaciones.extraer("Derógase el artículo 25 de la Ley 23.737.", "o.htm", "default")[0]
    assert r.accion == "deroga" and r.destino_ref == "Ley 23.737" and r.articulos == ["25"]


def test_deroga_parcial_lista_de_articulos():
    r = relaciones.extraer("Deróganse los artículos 5, 6 y 7 del Decreto 100.", "o.htm", "default")[0]
    assert r.accion == "deroga" and r.destino_ref == "Decreto 100" and r.articulos == ["5", "6", "7"]


def test_deroga_total_sigue_sin_articulos():
    # GUARDA anti-regresión: la derogación TOTAL no inventa artículos (articulos == []).
    r = relaciones.extraer("Deróguese la Ley N° 1234.", "o.htm", "default")[0]
    assert r.accion == "deroga" and r.destino_ref == "Ley 1234" and r.articulos == []


def test_texto_sin_formula_y_sin_verbo_no_extrae_nada():
    # Sin verbo derogatorio/modificatorio → ni regex ni fallback LLM (no dispara red).
    assert relaciones.extraer("La presente ley regula el procedimiento administrativo.", "o.pdf", "default") == []


def test_fallback_llm_se_invoca_solo_si_hay_verbo_y_se_mockea(monkeypatch):
    # Redacción atípica con verbo "deroga" pero sin fórmula regex → cae al LLM (mockeado).
    import backends
    monkeypatch.setattr(
        backends, "chat",
        lambda *a, **k: '[{"accion": "deroga", "destino_ref": "Ley 777", "articulos": []}]',
    )
    rels = relaciones.extraer("Queda derogada en lo pertinente la vieja Ley 777, según corresponda.", "o.pdf", "default")
    assert len(rels) == 1
    assert rels[0].metodo == "llm" and rels[0].confianza == 0.7 and rels[0].accion == "deroga"


def test_fallback_llm_se_desactiva_con_env_regex_only(monkeypatch):
    # RAG_RELACIONES_NO_LLM=1 (barrido baseline): verbo presente pero sin fórmula regex →
    # NO cae al LLM (devuelve []), sin tocar la red. El regex de fórmulas sigue intacto.
    monkeypatch.setenv("RAG_RELACIONES_NO_LLM", "1")
    assert relaciones.extraer("Queda derogada la vieja Ley 777, según corresponda.", "o.pdf", "default") == []
    # una fórmula canónica SÍ se sigue extrayendo por regex (el guard solo apaga el LLM).
    assert relaciones.extraer("Deróguese la Ley 777.", "o.pdf", "default")[0].destino_ref == "Ley 777"


# =============================================================================
# 4.2 — Unit: resolución de referencia (R3)
#   Spec R3: "Referencia resuelta", "Referencia sin match", "Número duplicado".
# =============================================================================


def _ids():
    return {
        "ley1234_mis.pdf": {"tipo_norma": "ley", "numero": "1234", "nivel": "provincial", "provincia": "misiones", "anio": "2000"},
        "ley1234_cor.pdf": {"tipo_norma": "ley", "numero": "1234", "nivel": "provincial", "provincia": "corrientes", "anio": "2010"},
    }


def test_resolver_referencia_resuelta_un_match():
    # R3 "Referencia resuelta": un solo candidato por número → propuesta resuelta.
    ids = {"ley1234.pdf": _ids()["ley1234_mis.pdf"]}
    assert relaciones.resolver("Ley 1234", ids, {}) == ("ley1234.pdf", "propuesta")


def test_resolver_sin_match_queda_pendiente():
    # R3 "Referencia sin match": número que no existe → pendiente_sin_resolver.
    assert relaciones.resolver("Ley 9999", _ids(), {}) == ("", "pendiente_sin_resolver")


def test_resolver_numero_duplicado_desambigua_por_jurisdiccion_del_origen():
    # R3 "Número duplicado entre jurisdicciones": elige por nivel/provincia del origen.
    ids = _ids()
    assert relaciones.resolver("Ley 1234", ids, {"nivel": "provincial", "provincia": "misiones"})[0] == "ley1234_mis.pdf"
    assert relaciones.resolver("Ley 1234", ids, {"nivel": "provincial", "provincia": "corrientes"})[0] == "ley1234_cor.pdf"


def test_resolver_tolera_anio_en_el_numero_del_corpus():
    # Endurecimiento: el corpus guarda 'Decreto 206/2017'; una referencia 'Decreto 206/17'
    # (o '206') debe resolver igual (nro base sin año). Antes NO casaba (str exacto).
    ids = {"d206.htm": {"tipo_norma": "decreto", "numero": "206/2017"}}
    assert relaciones.resolver("Decreto 206/17", ids, {}) == ("d206.htm", "propuesta")
    assert relaciones.resolver("Decreto 206", ids, {}) == ("d206.htm", "propuesta")


def test_resolver_tolera_punto_de_miles_en_el_numero():
    # 'Ley 25.326' (corpus) ↔ 'Ley 25.326' (ref): el punto de miles no debe romper el match.
    ids = {"l25326.htm": {"tipo_norma": "ley", "numero": "25.326"}}
    assert relaciones.resolver("Ley 25.326", ids, {}) == ("l25326.htm", "propuesta")


def test_num_key_canonicaliza():
    assert relaciones._num_key("206/2017") == "206"
    assert relaciones._num_key("206/17") == "206"
    assert relaciones._num_key("25.326") == "25326"
    assert relaciones._num_key("1234") == "1234"


# =============================================================================
# 4.3 — Unit: idempotencia del store (R4)
#   Spec R4: "Persistencia idempotente".
# =============================================================================


def test_store_upsert_idempotente_no_duplica(tmp_path):
    # R4: re-extraer/re-upsert la MISMA relación (misma origen+accion+destino) → mismo id, no duplica.
    p = str(tmp_path / "rel.jsonl")
    r1 = relaciones.extraer("Deróguese la Ley 1234.", "decreto.pdf", "default")[0]
    relaciones.upsert(r1, path=p)
    relaciones.upsert(r1, path=p)  # segundo upsert idéntico
    rels = relaciones.load(p)
    assert len(rels) == 1 and rels[0].id == r1.id


def test_upsert_descarta_autoreferencia(tmp_path):
    # Guard anti-ruido: una norma cuyo destino RESUELVE a su propio doc (el texto
    # menciona su número, p. ej. la Ley 25.326 dice 'Ley 25.326') no es una relación
    # válida → upsert la descarta. Las normales y las pendientes (destino sin resolver)
    # SÍ se conservan.
    p = str(tmp_path / "rel.jsonl")
    R = relaciones.Relacion
    autoref = R(id="a1", tenant="default", origen_source="ley_25326.pdf",
                accion="reglamenta", destino_ref="Ley 25.326",
                destino_source="ley_25326.pdf")          # destino == origen → ruido
    normal = R(id="n1", tenant="default", origen_source="decreto_1558.htm",
               accion="reglamenta", destino_ref="Ley 25.326",
               destino_source="ley_25326.pdf")           # docs distintos → válida
    pendiente = R(id="p1", tenant="default", origen_source="ley_25246.htm",
                  accion="deroga", destino_ref="Ley 23.737", destino_source="")  # sin resolver
    for r in (autoref, normal, pendiente):
        relaciones.upsert(r, path=p)
    ids = {r.id for r in relaciones.load(p)}
    assert "a1" not in ids            # auto-referencia descartada
    assert ids == {"n1", "p1"}        # normal y pendiente conservadas


def test_re_extraer_el_mismo_texto_da_el_mismo_id(tmp_path):
    # Determinismo del id: extraer dos veces el mismo texto → misma identidad de relación.
    a = relaciones.extraer("Deróguese la Ley 1234.", "decreto.pdf", "default")[0]
    b = relaciones.extraer("Deróguese la Ley 1234.", "decreto.pdf", "default")[0]
    assert a.id == b.id


def test_set_estado_cambia_el_estado(tmp_path):
    # R4: set_estado reescribe el store y cambia el estado de la relación apuntada.
    p = str(tmp_path / "rel.jsonl")
    r = relaciones.extraer("Deróguese la Ley 1234.", "decreto.pdf", "default")[0]
    relaciones.upsert(r, path=p)
    assert relaciones.set_estado(r.id, "rechazada", path=p) == 1
    assert relaciones.load(p)[0].estado == "rechazada"
    assert relaciones.set_estado("id-inexistente", "confirmada", path=p) == 0  # no toca nada


# =============================================================================
# 4.4 — Integration (TestClient): cascada vía endpoints (R5, R6)
#   Spec R5 "Confirmación dispara cascada" / "Reversión"; R6 "No-admin rechazado".
# =============================================================================


def _seed_origen_y_destino(tenant="default"):
    """Corpus con un decreto ORIGEN que deroga la Ley 1234 + la Ley 1234 DESTINO."""
    origen = corpus.make_chunk(
        "d-1", "decreto.pdf", 1, "Deróguese la Ley N° 1234.",
        tenant=tenant, tipo_norma="decreto", numero="99",
    )
    destino = corpus.make_chunk(
        "l-1", "ley1234.pdf", 1, "Texto de la ley vigente.",
        tenant=tenant, tipo_norma="ley", numero="1234", vigencia="vigente",
    )
    corpus.upsert_source("decreto.pdf", [origen])
    corpus.upsert_source("ley1234.pdf", [destino])


def test_flujo_extract_apply_deroga_destino_e_invalida_cache(monkeypatch):
    # R5 "Confirmación dispara cascada": extract → GET → apply → destino derogada + cache invalidado.
    _seed_origen_y_destino()
    cleared = {}
    monkeypatch.setattr(api.cache, "clear", lambda tenant=None: cleared.update(called=True, t=tenant) or 0)
    _as_principal(usuario="curador", rol="admin", tenant="default")

    # extract: detecta deroga Ley 1234 y la resuelve al source real.
    ext = client.post("/documents/relations/extract", json={"source": "decreto.pdf"})
    assert ext.status_code == 200
    rels = ext.json()["relaciones"]
    assert len(rels) == 1 and rels[0]["accion"] == "deroga"
    assert rels[0]["destino_source"] == "ley1234.pdf" and rels[0]["estado"] == "propuesta"
    rel_id = rels[0]["id"]

    # GET /relations lista la propuesta del tenant.
    lst = client.get("/documents/relations")
    assert lst.status_code == 200
    assert any(r["id"] == rel_id for r in lst.json()["relaciones"])

    # apply: dispara la cascada.
    ap = client.post("/documents/relations/apply", json={"rel_id": rel_id})
    assert ap.status_code == 200 and ap.json()["aplicadas"] == 1

    # el destino quedó derogado en el corpus.
    destino = next(c for c in corpus.load() if c.source == "ley1234.pdf")
    assert destino.vigencia == "derogada"
    # la relación quedó confirmada.
    assert relaciones.load()[0].estado == "confirmada"
    # el cache se invalidó (base → global).
    assert cleared.get("called") is True and cleared["t"] is None


def test_flujo_reject_no_cambia_vigencia(monkeypatch):
    # R5 (inverso): una propuesta pasa a rechazada y NO toca la vigencia del destino.
    _seed_origen_y_destino()
    _as_principal(usuario="curador", rol="admin", tenant="default")
    ext = client.post("/documents/relations/extract", json={"source": "decreto.pdf"})
    rel_id = ext.json()["relaciones"][0]["id"]

    rj = client.post("/documents/relations/reject", json={"rel_id": rel_id})
    assert rj.status_code == 200 and rj.json()["rechazadas"] == 1
    assert relaciones.load()[0].estado == "rechazada"
    # el destino sigue VIGENTE: rechazar no aplica cascada.
    destino = next(c for c in corpus.load() if c.source == "ley1234.pdf")
    assert destino.vigencia == "vigente"


def test_r5_reversion_cascada_por_error_se_restaura_via_endpoint_vigencia(monkeypatch):
    # R5 "Reversión": GIVEN una cascada aplicada por error / WHEN se marca la relación
    # rechazada / THEN la vigencia previa puede restaurarse vía /documents/vigencia.
    _seed_origen_y_destino()
    monkeypatch.setattr(api.cache, "clear", lambda tenant=None: 0)  # no tocar cache real
    _as_principal(usuario="curador", rol="admin", tenant="default")

    # --- Cascada aplicada POR ERROR: extract → apply → destino queda derogado ---
    ext = client.post("/documents/relations/extract", json={"source": "decreto.pdf"})
    assert ext.status_code == 200
    rel_id = ext.json()["relaciones"][0]["id"]
    ap = client.post("/documents/relations/apply", json={"rel_id": rel_id})
    assert ap.status_code == 200 and ap.json()["aplicadas"] == 1
    destino = next(c for c in corpus.load() if c.source == "ley1234.pdf")
    assert destino.vigencia == "derogada"           # estado erróneo a revertir
    assert relaciones.load()[0].estado == "confirmada"

    # --- REVERSIÓN: se marca la relación rechazada Y se restaura la vigencia previa ---
    # (1) marcar la relación como rechazada (curador desestima la cascada).
    rj = client.post("/documents/relations/reject", json={"rel_id": rel_id})
    assert rj.status_code == 200 and rj.json()["rechazadas"] == 1
    # (2) restaurar la vigencia previa (vigente) del destino vía POST /documents/vigencia.
    rv = client.post("/documents/vigencia", json={"documento": "ley1234.pdf", "vigencia": "vigente"})
    assert rv.status_code == 200 and rv.json()["vigencia"] == "vigente"

    # THEN: el destino volvió a vigente y la relación quedó rechazada (cascada deshecha).
    destino = next(c for c in corpus.load() if c.source == "ley1234.pdf")
    assert destino.vigencia == "vigente"
    assert relaciones.load()[0].estado == "rechazada"
    # AND queda traza probatoria: la cascada errónea está en el audit log (hash-chain).
    assert any("[cascada:deroga→derogada]" in e["consulta"] for e in audit.tail_audit(50))


def test_no_admin_recibe_403_en_extract_apply_y_reject(monkeypatch):
    # R6 "No-admin rechazado": consultor → 403 en los 3 endpoints de curaduría.
    # GOTCHA: el 403 SOLO se observa con auth jwt ACTIVO (en disabled require_role deja pasar).
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    h = {"Authorization": f"Bearer {_token('consultor')}"}
    assert client.post("/documents/relations/extract", json={"source": "x.pdf"}, headers=h).status_code == 403
    assert client.post("/documents/relations/apply", json={"rel_id": "abc"}, headers=h).status_code == 403
    assert client.post("/documents/relations/reject", json={"rel_id": "abc"}, headers=h).status_code == 403


def test_consultor_puede_listar_relaciones(monkeypatch):
    # R6: GET /relations lo ven admin/consultor/readonly (no es acto de curaduría).
    monkeypatch.setenv("RAG_AUTH_MODE", "jwt")
    monkeypatch.setenv("RAG_JWT_SECRET", JWT_SECRET)
    r = client.get("/documents/relations", headers={"Authorization": f"Bearer {_token('consultor')}"})
    assert r.status_code == 200 and "relaciones" in r.json()


# =============================================================================
# 4.5 — Integration: retrocompatibilidad de chunks sin identidad (R1)
#   Spec R1: "Chunks previos sin identidad".
# =============================================================================


def test_chunk_viejo_sin_tipo_norma_ni_numero_carga_sin_romper(tmp_path):
    # R1: una línea del corpus SIN tipo_norma/numero (pre-cambio) carga con "" por default.
    p = str(tmp_path / "viejo.jsonl")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write('{"id":"x-1","source":"viejo.pdf","page":1,"text":"Articulo 1. Texto.","content_hash":"h"}\n')
    out = corpus.load(p)
    assert len(out) == 1
    c = out[0]
    assert c.tipo_norma == "" and c.numero == ""  # defaults retrocompatibles
    assert c.tenant == "default" and c.nivel == "otro"  # demás defaults intactos


def test_identidad_de_chunk_viejo_es_vacia_y_no_rompe_la_resolucion(monkeypatch):
    # R1: document_identities sobre corpus viejo devuelve identidad vacía y el gate/resolución
    # siguen andando (no explota); ese source simplemente no resuelve referencias por número.
    viejo = corpus.Chunk(id="x-1", source="viejo.pdf", page=1, text="t", content_hash="h")
    monkeypatch.setattr(corpus, "load", lambda *a, **k: [viejo])
    ids = api.rag.document_identities("default")
    assert ids["viejo.pdf"]["tipo_norma"] == "" and ids["viejo.pdf"]["numero"] == ""
    # resolver contra identidades vacías no rompe: ningún match → pendiente_sin_resolver.
    assert relaciones.resolver("Ley 1234", ids, {}) == ("", "pendiente_sin_resolver")


def test_recuperacion_funciona_con_chunks_sin_identidad(monkeypatch):
    # R1: el gate (vectorial) no depende de tipo_norma/numero → recupera igual que antes.
    import generation
    import retrieval
    import vectorstore

    class _Store:
        def count(self):
            return 1

        def ids(self):
            return ["v1"]

        def query(self, embedding, top_k, where=None):
            return [vectorstore.QueryHit(
                document="el congreso se compone de dos camaras",
                metadata={"source": "viejo.pdf", "page": 1, "tenant": "default"},
                distance=0.1,
            )]

        def all_records(self):
            return (["v1"], ["el congreso..."], [{"source": "viejo.pdf", "page": 1, "tenant": "default"}])

    monkeypatch.setattr(retrieval, "get_store", lambda: _Store())
    monkeypatch.setattr(retrieval, "embed_text", lambda q, prefix="": [0.1])
    monkeypatch.setattr(generation, "generate_answer", lambda q, chunks: "respuesta")
    api.rag._BM25_CACHE.clear()
    ans = api.rag.answer_question("congreso", tenant="default")
    assert ans.sources and ans.sources[0].source == "viejo.pdf"


# =============================================================================
# Extra — Aislamiento por tenant: no se tocan relaciones/normas de OTRO organismo.
#   Spec R4 (aislado por tenant) + R5 (cascada acotada al tenant del principal).
# =============================================================================


def test_apply_cross_tenant_se_saltea_y_no_toca_la_norma_ajena(monkeypatch):
    # Una relación de orgB resuelta a un doc de orgB; orgA intenta aplicarla → salteada,
    # la norma de orgB NO se deroga (aislamiento SAGRADO por tenant).
    destino_b = corpus.make_chunk("b-1", "leyB.pdf", 1, "t", tenant="orgB",
                                  tipo_norma="ley", numero="1234", vigencia="vigente")
    corpus.upsert_source("leyB.pdf", [destino_b])
    rel_b = relaciones.Relacion(
        id="rel-de-orgB", tenant="orgB", origen_source="decretoB.pdf", accion="deroga",
        destino_ref="Ley 1234", destino_source="leyB.pdf", estado="propuesta",
        confianza=1.0, metodo="regex",
    )
    relaciones.upsert(rel_b)

    monkeypatch.setattr(api.cache, "clear", lambda tenant=None: 0)
    _as_principal(usuario="intruso", rol="admin", tenant="orgA")
    r = client.post("/documents/relations/apply", json={"rel_id": "rel-de-orgB"})
    assert r.status_code == 200
    assert r.json()["aplicadas"] == 0 and r.json()["salteadas"] == 1
    # la norma de orgB sigue vigente: orgA no la pudo tocar.
    assert next(c for c in corpus.load() if c.source == "leyB.pdf").vigencia == "vigente"
    # la relación de orgB sigue propuesta (intacta).
    assert next(r for r in relaciones.load() if r.id == "rel-de-orgB").estado == "propuesta"


def test_reject_cross_tenant_se_saltea(monkeypatch):
    # orgA tampoco puede rechazar la propuesta de orgB (se saltea, no la toca).
    rel_b = relaciones.Relacion(
        id="rel-b2", tenant="orgB", origen_source="dB.pdf", accion="deroga",
        destino_ref="Ley 9", destino_source="", estado="propuesta",
        confianza=1.0, metodo="regex",
    )
    relaciones.upsert(rel_b)
    _as_principal(usuario="intruso", rol="admin", tenant="orgA")
    r = client.post("/documents/relations/reject", json={"rel_id": "rel-b2"})
    assert r.status_code == 200 and r.json()["rechazadas"] == 0 and r.json()["salteadas"] == 1
    assert next(r for r in relaciones.load() if r.id == "rel-b2").estado == "propuesta"


def test_get_relations_no_muestra_las_de_otro_tenant(monkeypatch):
    # GET /relations es estricto por tenant: orgA no ve la relación de orgB.
    relaciones.upsert(relaciones.Relacion(
        id="rel-b3", tenant="orgB", origen_source="dB.pdf", accion="deroga",
        destino_ref="Ley 1", estado="propuesta",
    ))
    _as_principal(usuario="a", rol="admin", tenant="orgA")
    r = client.get("/documents/relations")
    assert r.status_code == 200
    assert all(rel["id"] != "rel-b3" for rel in r.json()["relaciones"])


# --- reglamenta: nueva acción para el reverso-relacional (no cambia vigencia) -----

def test_reglamenta_forma_operativa_y_sustantiva():
    # "Reglaméntase el artículo X de la Ley Y" y "Apruébase la reglamentación de la Ley Y".
    r1 = relaciones.extraer(
        "Reglaméntase el artículo 3 de la Ley N° 27.275.", "decreto780.htm", "default")
    assert len(r1) == 1 and r1[0].accion == "reglamenta"
    assert r1[0].destino_ref == "Ley 27.275"
    r2 = relaciones.extraer(
        "ARTÍCULO 1°.- Apruébase la reglamentación de la Ley Nº 27.275 de Acceso.",
        "decreto206.htm", "default")
    assert len(r2) == 1 and r2[0].accion == "reglamenta" and r2[0].destino_ref == "Ley 27.275"


def test_reglamenta_no_confunde_preambulo():
    # El sustantivo suelto del preámbulo ("una reglamentación que dé forma...") NO matchea.
    rels = relaciones.extraer(
        "Que corresponde una reglamentación que dé forma al acceso previsto por la Ley 27.275.",
        "o.htm", "default")
    assert all(r.accion != "reglamenta" for r in rels)


def test_cascade_reglamenta_confirma_pero_no_cambia_vigencia(monkeypatch):
    # CRÍTICO: reglamentar NO deroga ni modifica → la cascada confirma la relación
    # PERO deja la vigencia del destino intacta (si no, marcaría una ley vigente
    # como modificada).
    origen = corpus.make_chunk(
        "dr-1", "decreto206.pdf", 1, "Apruébase la reglamentación de la Ley N° 1234.",
        tenant="default", tipo_norma="decreto", numero="206")
    destino = corpus.make_chunk(
        "lr-1", "ley1234.pdf", 1, "Texto de la ley vigente.",
        tenant="default", tipo_norma="ley", numero="1234", vigencia="vigente")
    corpus.upsert_source("decreto206.pdf", [origen])
    corpus.upsert_source("ley1234.pdf", [destino])
    _as_principal(usuario="curador", rol="admin", tenant="default")

    ext = client.post("/documents/relations/extract", json={"source": "decreto206.pdf"})
    assert ext.status_code == 200
    rels = ext.json()["relaciones"]
    assert len(rels) == 1 and rels[0]["accion"] == "reglamenta"
    rel_id = rels[0]["id"]

    ap = client.post("/documents/relations/apply", json={"rel_id": rel_id})
    assert ap.status_code == 200
    # NO se aplicó cambio de vigencia (se salteó como "sin_cambio_vigencia").
    assert ap.json()["aplicadas"] == 0
    destino_now = next(c for c in corpus.load() if c.source == "ley1234.pdf")
    assert destino_now.vigencia == "vigente"          # <-- lo importante: NO modificada
    # pero la relación quedó confirmada (sirve para responder "¿qué reglamenta X?").
    assert next(r for r in relaciones.load() if r.id == rel_id).estado == "confirmada"


# --- Hueco 1: red de alta-recall (detectar_sospechas) -------------------------
# El extractor PRECISO (regex+LLM) puede perder una derogación atípica EN SILENCIO
# → la norma derogada queda "vigente" y el sistema cita ley muerta. La red convierte
# ese miss en una `Relacion` metodo='sospecha' para revisión humana.


def test_sospecha_caza_derogacion_atipica_que_el_regex_pierde(monkeypatch):
    # La red es la garantía OFFLINE/determinística: con el LLM desactivado (regex-only,
    # o el modelo caído en el organismo air-gapped) "queda derogada" no matchea _DEROGA
    # → el extractor preciso devuelve [] → sin la red, miss en silencio.
    monkeypatch.setenv("RAG_RELACIONES_NO_LLM", "1")
    texto = "La Ley 5678 queda derogada a partir de la sanción de la presente."
    assert relaciones.extraer(texto, "o.htm", "default") == []      # el preciso la pierde
    sosp = relaciones.detectar_sospechas(texto, "o.htm", "default", [])
    assert len(sosp) == 1
    assert sosp[0].accion == "deroga"
    assert sosp[0].destino_ref == "Ley 5678"
    assert sosp[0].metodo == "sospecha"
    assert sosp[0].confianza == 0.3
    assert sosp[0].estado == "propuesta"


def test_sospecha_no_reflagea_lo_que_el_extractor_ya_cubrio():
    texto = "Derógase la Ley 1234."
    ya = relaciones.extraer(texto, "o.htm", "default")              # regex la agarra (conf 1.0)
    assert len(ya) == 1 and ya[0].metodo == "regex"
    # la red NO debe duplicar lo ya cubierto (misma accion+número)
    assert relaciones.detectar_sospechas(texto, "o.htm", "default", ya) == []


def test_sospecha_caza_la_segunda_derogacion_cuando_el_regex_corta_en_la_primera():
    # CASO CLAVE: el extractor tiene salida temprana (si el regex saca ALGO, no llama
    # al LLM). Doc con derogación estándar + otra atípica → la 2da se pierde en silencio.
    texto = "Derógase la Ley 1234. La Ley 5678 queda derogada por la presente."
    ya = relaciones.extraer(texto, "o.htm", "default")
    assert [r.destino_ref for r in ya] == ["Ley 1234"]             # sólo agarró la 1ra
    sosp = relaciones.detectar_sospechas(texto, "o.htm", "default", ya)
    assert [r.destino_ref for r in sosp] == ["Ley 5678"]           # la red rescata la 2da


def test_sospecha_clasifica_modifica():
    texto = "El artículo 3 de la Ley 20337 resulta modificado por lo aquí dispuesto."
    sosp = relaciones.detectar_sospechas(texto, "o.htm", "default", [])
    assert len(sosp) == 1 and sosp[0].accion == "modifica"
    assert sosp[0].destino_ref == "Ley 20337"


def test_sospecha_ignora_clausula_derogatoria_generica_sin_destino():
    # "deróganse las normas que se opongan": no nombra norma → nada accionable → sin ruido.
    texto = "Deróganse todas las disposiciones que se opongan a la presente."
    assert relaciones.detectar_sospechas(texto, "o.htm", "default", []) == []


def test_sospecha_deroga_por_queda_sin_efecto():
    texto = "El Decreto 99 queda sin efecto desde la publicación de esta norma."
    sosp = relaciones.detectar_sospechas(texto, "o.htm", "default", [])
    assert len(sosp) == 1 and sosp[0].accion == "deroga"
    assert sosp[0].destino_ref == "Decreto 99"


def test_sospecha_fluye_por_alertas_y_avisa_norma_del_corpus(monkeypatch, tmp_path):
    # E2E de la red: derogación atípica de una norma QUE ESTÁ en el corpus → resuelve →
    # el centinela avisa igual (con marca SOSPECHA), aunque el extractor preciso la perdió.
    import alertas
    monkeypatch.setenv("RAG_RELACIONES_STORE", str(tmp_path / "rel.jsonl"))
    identidades = {
        "nueva.htm": {"tipo_norma": "ley", "numero": "9999", "nivel": "nacional", "provincia": "", "anio": "2024"},
        "vieja.htm": {"tipo_norma": "ley", "numero": "5678", "nivel": "nacional", "provincia": "", "anio": "2000"},
    }
    textos = {"nueva.htm": "La Ley 5678 queda derogada por la presente.", "vieja.htm": ""}
    enviados = []
    n = alertas.procesar_ingesta(
        ["nueva.htm"], tenant="default",
        identidades=identidades, fulltext=lambda s: textos[s],
        extraer=lambda *a, **k: [],                # el extractor PRECISO no la parsea
        send=lambda m: enviados.append(m),
    )
    assert n == 1
    assert "SOSPECHA" in enviados[0] and "vieja.htm" in enviados[0]


def test_sospecha_no_flagea_cita_con_modificatorias():
    # ANTI-RUIDO (crítico): "la Ley X y sus modificatorias" es CITAR la ley, no modificarla.
    # Está en casi toda referencia legal → si la flaggeáramos, ahogaríamos la señal real.
    texto = ("Las relaciones abiertas bajo la Ley N° 22.802 y sus modificatorias, así como "
             "en los términos de la Ley Nº 24.240 y sus modificaciones, se rigen por esta norma.")
    assert relaciones.detectar_sospechas(texto, "o.txt", "default", []) == []


def test_sospecha_flagea_operativo_pero_no_referencial_en_el_mismo_doc():
    # Distingue: cita ("Ley 100 y sus modificatorias") NO; operativo ("Ley 200 queda derogada") SÍ.
    texto = "Conforme la Ley 100 y sus modificatorias, la Ley 200 queda derogada por la presente."
    sosp = relaciones.detectar_sospechas(texto, "o.txt", "default", [])
    assert [(s.accion, s.destino_ref) for s in sosp] == [("deroga", "Ley 200")]
