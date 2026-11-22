"""Tests del anclaje por AUTORIDAD del entity-boost (BUG-3).

Cuando la consulta nombra una autoridad (AAIP, INAES, SSN...), un término genérico
como 'sanciones' empata con otros regímenes sancionatorios y el documento correcto
queda debajo en el ranking vectorial. `_authority_sources` ancla la consulta a los
documentos de ESA autoridad por convención de nombre de archivo.
"""
import pytest

import backends
import rag
import retrieval
import vectorstore

DOCS = [
    "aaip_res_126_2024_datos_sanciones.htm",
    "dnpdp_disp_2_2005_registro_bases.htm",
    "decreto_274_2019_lealtad_comercial.htm",
    "ley_25065_tarjetas_credito.htm",
    "res_inaes_1000_2021_constitucion.htm",
    "ssn_rgaa_38708_2014.pdf",
    "ley_25326_proteccion_datos.pdf",
]


def _patch_docs(monkeypatch):
    monkeypatch.setattr(rag, "list_documents", lambda tenant: DOCS)


def test_aaip_ancla_su_documento_y_excluye_otros_regimenes(monkeypatch):
    _patch_docs(monkeypatch)
    got = rag._authority_sources("¿Qué sanciones puede aplicar la AAIP?", "default")
    # trae SOLO el doc de la AAIP, no lealtad comercial ni tarjetas.
    assert got == ["aaip_res_126_2024_datos_sanciones.htm"]


def test_inaes_por_acronimo(monkeypatch):
    _patch_docs(monkeypatch)
    got = rag._authority_sources("requisitos que exige el INAES", "default")
    assert got == ["res_inaes_1000_2021_constitucion.htm"]


def test_ssn_por_nombre_completo(monkeypatch):
    _patch_docs(monkeypatch)
    got = rag._authority_sources(
        "obligaciones ante la Superintendencia de Seguros de la Nación", "default")
    assert got == ["ssn_rgaa_38708_2014.pdf"]


def test_sin_autoridad_no_ancla_nada(monkeypatch):
    _patch_docs(monkeypatch)
    # una pregunta genérica de sanciones SIN nombrar autoridad no fuerza ningún doc.
    assert rag._authority_sources("¿Qué sanciones existen por infracción?", "default") == []


def test_acronimo_exige_limite_de_palabra(monkeypatch):
    _patch_docs(monkeypatch)
    # 'ssn' embebido en otra palabra no debe disparar (evita falsos positivos).
    assert rag._authority_sources("la clausura del negossnegocio", "default") == []


# --- Entity-boost DEFINICIONAL: términos salientes + léxico acotado al doc -------
#
# Las consultas definitorias/enumerativas ("qué se entiende por datos sensibles")
# recuperaban el documento correcto pero el chunk equivocado: el vector-nearest
# sesga hacia la REPETICIÓN del término (régimen sancionatorio) y no hacia la
# DEFINICIÓN. El fix reduce la query a sus términos de CONTENIDO y busca léxico
# acotado al documento nombrado.


def test_salient_terms_saca_stopwords_y_referencia_normativa():
    # De "Según la Ley 25.326, ¿qué se entiende por datos sensibles?" sólo debe
    # quedar el término de contenido: ni conectores, ni 'ley', ni el número.
    assert retrieval._salient_terms(
        "Según la Ley 25.326, ¿qué se entiende por datos sensibles?"
    ) == "datos sensibles"


def test_salient_terms_saca_articulo_y_numero():
    # "Artículo 5" es ruido (ya resolvimos la norma a un source); queda el contenido.
    out = retrieval._salient_terms(
        "Según el Artículo 5 de la Ley 25.326, ¿en qué casos NO es necesario el "
        "consentimiento del titular?"
    ).split()
    assert "consentimiento" in out and "necesario" in out
    assert "ley" not in out and "artículo" not in out and "5" not in out


def test_salient_terms_vacio_si_todo_stopword():
    # Sin términos de contenido → cadena vacía (el caller cae a vector-nearest).
    assert retrieval._salient_terms("¿qué es la ley 25.326?") == ""


class _FakeCollectionMultiSource:
    """Colección con chunks del MISMO término en dos documentos distintos."""

    _DOCS = ["datos sensibles definición", "datos sensibles sanción"]
    _METAS = [
        {"source": "ley_a.pdf", "page": 3, "tenant": "default"},
        {"source": "ley_b.pdf", "page": 9, "tenant": "default"},
    ]

    def count(self):
        return 2

    def get(self, include=None):
        if include == []:
            return {"ids": ["a", "b"]}
        return {"ids": ["a", "b"], "documents": self._DOCS, "metadatas": self._METAS}


def test_lexical_search_acota_por_source():
    # El léxico con filtro `source` devuelve SOLO el documento pedido, aunque el
    # término exista en ambos (sin este scoping contaminaría con otros regímenes).
    store = vectorstore.ChromaVectorStore(_FakeCollectionMultiSource())
    hits = store.lexical_search(
        "datos sensibles", top_k=5, where={"tenant": "default", "source": "ley_a.pdf"}
    )
    assert [h.metadata["source"] for h in hits] == ["ley_a.pdf"]


def test_definitional_score_premia_termino_seguido_de_dos_puntos():
    # La DEFINICIÓN ("Datos sensibles: ...") y la ENUMERACIÓN ("...cuando: a) b)")
    # puntúan; el chunk que sólo MENCIONA el término (con punto) no.
    definicion = "— Datos sensibles: Datos personales que revelan origen racial"
    enumeracion = "No será necesario el consentimiento cuando: a) fuentes públicas"
    mencion = "Ninguna persona puede ser obligada a proporcionar datos sensibles."
    assert retrieval._definitional_score(definicion, ["datos", "sensibles"]) >= 1
    assert retrieval._definitional_score(enumeracion, ["consentimiento"]) == 1
    assert retrieval._definitional_score(mencion, ["datos", "sensibles"]) == 0


def test_definitional_score_no_cruza_punto():
    # Un punto entre el término y los dos puntos corta la ventana (no es definición).
    txt = "los datos sensibles. Otra cosa aparte: bla"
    assert retrieval._definitional_score(txt, ["sensibles"]) == 0


# --- Gate ENTITY-AWARE de cobertura (anti-alucinación con corpus amplio) ---------
#
# Con corpus multi-vertical, una consulta sobre una norma/jurisdicción que NO tenemos
# encuentra chunks cercanos de OTRO vertical y el gate por distancia la deja pasar → el
# 1.5B fabrica mezclando fuentes. `_uncovered_entity` abstiene si la consulta nombra una
# entidad específica no cubierta. 0 falsos positivos medidos sobre 40 in_scope.


def _patch_full(monkeypatch):
    _patch_docs(monkeypatch)
    monkeypatch.setattr(rag, "document_identities", lambda tenant: {s: {} for s in DOCS})


def test_covered_jurisdictions_excluye_constitucion_de_cooperativa(monkeypatch):
    _patch_docs(monkeypatch)
    cov = rag._covered_jurisdictions("default")
    # De 'constitucion_*' (política): tokens de jurisdicción. NO de 'res_inaes_..._constitucion'.
    assert "res" not in cov and "inaes" not in cov


def test_ley_no_cubierta_abstiene(monkeypatch):
    _patch_full(monkeypatch)
    # 19.550 NO está en el corpus (tenemos 20337, 25326, 17418, 25065...).
    assert rag._uncovered_entity("¿Requisitos de la Ley 19.550 para una S.A.?", "default")
    assert rag._uncovered_entity("tasa máxima según la Ley 21.526", "default")


def test_ley_cubierta_no_abstiene(monkeypatch):
    _patch_full(monkeypatch)
    # 25.326 SÍ está → no dispara el gate de cobertura.
    assert not rag._uncovered_entity("Según la Ley 25.326, ¿qué son los datos sensibles?", "default")


def test_codigo_no_cubierto_abstiene(monkeypatch):
    _patch_full(monkeypatch)
    assert rag._uncovered_entity("¿Qué pena fija el Código Penal para la estafa?", "default")


def test_constitucion_de_otra_provincia_abstiene(monkeypatch):
    _patch_full(monkeypatch)
    assert rag._uncovered_entity("¿Qué dice la Constitución de la Provincia de Córdoba?", "default")
    # Regresión: 'Buenos Aires' NO debe contar como cubierta por el substring 'res' (ai-res).
    assert rag._uncovered_entity(
        "Según la Constitución de la Ciudad Autónoma de Buenos Aires, ¿cómo se elige al Jefe?", "default"
    )


def test_constitucion_cubierta_no_abstiene(monkeypatch):
    _patch_full(monkeypatch)
    assert not rag._uncovered_entity("¿Qué garantiza la Constitución Nacional en el art. 18?", "default")
    assert not rag._uncovered_entity("¿Cuánto dura el mandato del gobernador en la Constitución de Misiones?", "default")


def test_consulta_sin_entidad_no_abstiene(monkeypatch):
    _patch_full(monkeypatch)
    # Sin norma/código/jurisdicción nombrada → el gate de cobertura no interviene.
    assert not rag._uncovered_entity("¿Qué se entiende por datos sensibles?", "default")


# --- Re-ranker cross-encoder (precisión de retrieval, opt-in) ---------------------
#
# El chunk que RESPONDE una definición/enumeración rankea bajo por vector (nomic no lo
# trae ni en el top-50) Y por frecuencia léxica; el cross-encoder, que lee query+chunk
# juntos, lo sube. Validado 4/4 en los casos rotos. OPT-IN (RAG_RERANKER) y gate-safe
# (corre en el entity-boost, DESPUÉS del gate). Si el servicio cae, degrada a la heurística.


class _Hit:
    def __init__(self, document, source="ley_x.pdf", page=1):
        self.document = document
        self.metadata = {"source": source, "page": page, "tenant": "default"}


class _FakeStore:
    """Store léxico de juguete: devuelve un pool fijo (ignora el texto de la query)."""

    def __init__(self, docs):
        self._docs = docs

    def count(self):
        return len(self._docs)

    def lexical_search(self, query, top_k, where=None):
        return [_Hit(d) for d in self._docs[:top_k]]


def _resp(payload):
    class _R:
        def raise_for_status(self):
            pass

        def json(self):
            return payload
    return _R()


def test_rerank_alinea_scores_al_orden_de_entrada(monkeypatch):
    # TEI devuelve [{index, score}] ORDENADO por score; backends.rerank lo re-alinea
    # al orden de ENTRADA para que el caller sepa qué doc es cada score.
    monkeypatch.setenv("RAG_RERANK_URL", "http://tei-rerank:80")
    payload = [{"index": 2, "score": 9.0}, {"index": 0, "score": 1.0}, {"index": 1, "score": 5.0}]
    monkeypatch.setattr(backends.httpx, "post", lambda *a, **k: _resp(payload))
    assert backends.rerank("q", ["a", "b", "c"]) == [1.0, 5.0, 9.0]


def test_rerank_sin_documentos_no_toca_la_red(monkeypatch):
    llamado = []
    monkeypatch.setattr(backends.httpx, "post", lambda *a, **k: llamado.append(1))
    assert backends.rerank("q", []) == []
    assert not llamado


def test_rerank_error_del_servicio_lanza_backenderror(monkeypatch):
    monkeypatch.setenv("RAG_RERANK_URL", "http://tei-rerank:80")
    def _boom(*a, **k):
        raise RuntimeError("connection refused")
    monkeypatch.setattr(backends.httpx, "post", _boom)
    with pytest.raises(backends.BackendError):
        backends.rerank("q", ["a"])


def test_reranker_enabled_es_opt_in(monkeypatch):
    monkeypatch.delenv("RAG_RERANKER", raising=False)
    assert retrieval.reranker_enabled() is False
    for on in ("1", "true", "yes", "on"):
        monkeypatch.setenv("RAG_RERANKER", on)
        assert retrieval.reranker_enabled() is True
    monkeypatch.setenv("RAG_RERANKER", "0")
    assert retrieval.reranker_enabled() is False


def test_lexical_in_source_usa_el_reranker_cuando_esta_on(monkeypatch):
    monkeypatch.setenv("RAG_RERANKER", "1")
    docs = ["chunk irrelevante", "chunk que DEFINE", "otro chunk"]
    monkeypatch.setattr(retrieval, "get_store", lambda: _FakeStore(docs))
    # el cross-encoder puntúa alto al 2º → debe quedar primero (el orden léxico no).
    monkeypatch.setattr(backends, "rerank", lambda q, texts: [0.1, 0.9, 0.2][: len(texts)])
    out = retrieval.lexical_in_source("qué es la cosa", "ley_x.pdf", top_k=2)
    assert [c.text for c in out] == ["chunk que DEFINE", "otro chunk"]


def test_lexical_in_source_preserva_la_definicion_si_el_reranker_la_hunde(monkeypatch):
    # Anti-regresión (MEDIDO): el cross-encoder chico a veces rankea la DEFINICIÓN
    # ("término: ...") fuera del top_k → un caso que YA andaba por la heurística se
    # perdía. El chunk definitorio debe conservarse igual, sin desalojar al reranker.
    monkeypatch.setenv("RAG_RERANKER", "1")
    docs = ["datos sensibles: origen racial y opiniones", "menciona datos sensibles", "otro"]
    monkeypatch.setattr(retrieval, "get_store", lambda: _FakeStore(docs))
    # el reranker puntúa la definición (idx 0) MÁS BAJO que los otros.
    monkeypatch.setattr(backends, "rerank", lambda q, texts: [0.1, 0.9, 0.5][: len(texts)])
    out = retrieval.lexical_in_source("qué son los datos sensibles", "ley_x.pdf", top_k=2)
    assert "datos sensibles: origen racial y opiniones" in [c.text for c in out]


def test_lexical_in_source_degrada_a_heuristica_si_el_reranker_cae(monkeypatch):
    monkeypatch.setenv("RAG_RERANKER", "1")
    # Con el servicio caído, cae a la heurística def-score: gana el chunk con "término:".
    docs = ["se mencionan los datos sensibles en el régimen.",
            "datos sensibles: origen racial y opiniones"]
    monkeypatch.setattr(retrieval, "get_store", lambda: _FakeStore(docs))
    def _boom(q, texts):
        raise backends.BackendError("servicio caido")
    monkeypatch.setattr(backends, "rerank", _boom)
    out = retrieval.lexical_in_source("definición de datos sensibles", "ley_x.pdf", top_k=2)
    assert out[0].text == "datos sensibles: origen racial y opiniones"


# --- Anclaje por JURISDICCIÓN (constitución nacional/provincial) --------------
# Con muchas constituciones casi idénticas, el vector trae la provincia equivocada
# ('gobernador de Misiones' → Mendoza/Tucumán). _jurisdiction_sources ancla la correcta.
CONST_DOCS = [
    "constitucion_nacional_argentina.pdf",
    "constitucion_misiones.pdf",
    "constitucion_mendoza.pdf",
    "constitucion_tucuman.pdf",
    "constitucion_buenos_aires.pdf",
    "ley_20337_cooperativas.txt",
    "res_inaes_1000_2021_constitucion.htm",   # constitución de una COOPERATIVA (no política)
]


def _patch_const(monkeypatch):
    monkeypatch.setattr(rag, "list_documents", lambda tenant: CONST_DOCS)


def test_jurisdiccion_provincial_ancla_la_provincia_nombrada(monkeypatch):
    _patch_const(monkeypatch)
    got = rag._jurisdiction_sources(
        "¿Cuánto dura el mandato del gobernador según la Constitución de la Provincia de Misiones?",
        "default")
    assert got == ["constitucion_misiones.pdf"]        # NO Mendoza ni Tucumán


def test_jurisdiccion_nacional_ancla_la_nacional(monkeypatch):
    _patch_const(monkeypatch)
    got = rag._jurisdiction_sources(
        "Según la Constitución Nacional, ¿cuántos años dura el mandato del Presidente?", "default")
    assert got == ["constitucion_nacional_argentina.pdf"]


def test_jurisdiccion_sin_palabra_constitucion_no_ancla(monkeypatch):
    _patch_const(monkeypatch)
    # sin 'constitución' no dispara (evita anclar de más).
    assert rag._jurisdiction_sources("¿qué hace el gobernador de Misiones?", "default") == []


def test_jurisdiccion_no_cubierta_no_ancla(monkeypatch):
    _patch_const(monkeypatch)
    # Córdoba no está en el corpus → no ancla nada (y el gate abstendrá por entidad).
    assert rag._jurisdiction_sources("Constitución de la Provincia de Córdoba", "default") == []


def test_jurisdiccion_no_matchea_constitucion_de_cooperativa(monkeypatch):
    _patch_const(monkeypatch)
    # 'res_inaes_..._constitucion' es la constitución de una COOPERATIVA, no una jurisdicción.
    got = rag._jurisdiction_sources("Constitución Nacional mandato presidente", "default")
    assert "res_inaes_1000_2021_constitucion.htm" not in got


def test_jurisdiccion_con_acento_no_falsa_abstencion(monkeypatch):
    """BUG de acentos: 'Córdoba'/'Tucumán' (con tilde en la consulta) NO matcheaban el token
    'cordoba'/'tucuman' del filename → provincia CUBIERTA tratada como no cubierta. _fold lo
    normaliza en ambos lados: ni falsa abstención ni falta de anclaje."""
    _patch_const(monkeypatch)
    # 'Tucumán' (con tilde en la consulta) vs 'tucuman' (token del filename): está en CONST_DOCS.
    assert rag._uncovered_entity(
        "Constitución de la Provincia de Tucumán, gobernador", "default") == ""  # NO abstiene
    got = rag._jurisdiction_sources("Constitución de la Provincia de Tucumán", "default")
    assert got == ["constitucion_tucuman.pdf"]                 # ancla la correcta pese al acento


def test_jurisdiccion_realmente_no_cubierta_sigue_abstiniendo(monkeypatch):
    _patch_const(monkeypatch)
    # Chubut NO está en CONST_DOCS → sigue siendo trampa (la corrección de acentos no la abre).
    assert rag._uncovered_entity("Constitución de la Provincia de Chubut", "default") != ""
    assert rag._jurisdiction_sources("Constitución de la Provincia de Chubut", "default") == []
