"""Tests de rag.explain_sources / rag._explain_one (P1 explicabilidad, feedback
usuarios ago-2026: "por qué me devolviste esto y no otra cosa").

Explicación POST-HOC del retrieval (opción elegida de 3, ver PLAN_ACCION_FEEDBACK.md):
NO participa del gate ni del ranking, solo traduce señales YA calculadas (anclaje por
autoridad/jurisdicción/norma nombrada, distancia NaN vs float, vigencia) a texto
legible para alguien sin vocabulario técnico. Por eso estos tests no tocan
retrieval.py/_retrieve_and_gate en absoluto: `_explain_one` es una función pura que
recibe los 3 sets de anclaje ya resueltos.
"""
import rag
from retrieval import RetrievedChunk


def _chunk(source="ley_x.htm", distance=0.1, vigencia="vigente"):
    return RetrievedChunk(text="texto", source=source, page=1, distance=distance, vigencia=vigencia)


def test_match_semantico_puro_similitud_alta():
    c = _chunk(distance=rag.MAX_DISTANCE * 0.3)
    razon = rag._explain_one(c, named=set(), authorities=set(), jurisdictions=set())
    assert "significado" in razon
    assert "alta" in razon
    assert "autoridad" not in razon
    assert "norma exacta" not in razon


def test_match_semantico_similitud_media():
    c = _chunk(distance=rag.MAX_DISTANCE * 0.8)
    razon = rag._explain_one(c, named=set(), authorities=set(), jurisdictions=set())
    assert "media" in razon


def test_match_semantico_similitud_baja_fuera_de_umbral():
    c = _chunk(distance=rag.MAX_DISTANCE * 2)
    razon = rag._explain_one(c, named=set(), authorities=set(), jurisdictions=set())
    assert "baja" in razon


def test_distancia_nan_es_coincidencia_textual_no_semantica():
    """NaN es la convención del pipeline para chunks que NO vinieron de similitud
    vectorial directa (lexical_in_source, reranker, hybrid_rerank léxico, boost
    reverso) — ver retrieval.py/rag.py. De cara al usuario, todos comparten el
    mismo mensaje: coincidencia textual, no de significado."""
    c = _chunk(distance=float("nan"))
    razon = rag._explain_one(c, named=set(), authorities=set(), jurisdictions=set())
    assert "textual" in razon
    assert "similitud" not in razon  # esa palabra es exclusiva de la rama con distancia real


def test_norma_nombrada_explicitamente():
    c = _chunk(source="ley_25326.htm")
    razon = rag._explain_one(c, named={"ley_25326.htm"}, authorities=set(), jurisdictions=set())
    assert "norma exacta" in razon


def test_autoridad_nombrada():
    c = _chunk(source="aaip_res_126.htm")
    razon = rag._explain_one(c, named=set(), authorities={"aaip_res_126.htm"}, jurisdictions=set())
    assert "autoridad" in razon


def test_jurisdiccion_nombrada():
    c = _chunk(source="constitucion_misiones.pdf")
    razon = rag._explain_one(
        c, named=set(), authorities=set(), jurisdictions={"constitucion_misiones.pdf"}
    )
    assert "Constitución" in razon


def test_varias_razones_se_combinan():
    """Un chunk puede ser a la vez la norma nombrada Y tener similitud semántica:
    ambos motivos son ciertos, ambos deben aparecer."""
    c = _chunk(source="ley_25326.htm", distance=rag.MAX_DISTANCE * 0.3)
    razon = rag._explain_one(c, named={"ley_25326.htm"}, authorities=set(), jurisdictions=set())
    assert "norma exacta" in razon
    assert "significado" in razon


def test_vigencia_derogada_se_marca():
    c = _chunk(vigencia="derogada")
    razon = rag._explain_one(c, named=set(), authorities=set(), jurisdictions=set())
    assert "DEROGADA" in razon


def test_vigencia_modificada_se_marca():
    c = _chunk(vigencia="modificada")
    razon = rag._explain_one(c, named=set(), authorities=set(), jurisdictions=set())
    assert "MODIFICADA" in razon


def test_vigencia_vigente_tambien_se_dice_explicitamente():
    c = _chunk(vigencia="vigente")
    razon = rag._explain_one(c, named=set(), authorities=set(), jurisdictions=set())
    assert "vigente" in razon.lower()


# --- explain_sources: orquesta las 3 llamadas de anclaje UNA vez + alinea ------


def test_explain_sources_alinea_con_chunks_en_el_mismo_orden(monkeypatch):
    monkeypatch.setattr(rag, "_named_norm_sources", lambda q, t: [])
    monkeypatch.setattr(rag, "_authority_sources", lambda q, t: ["aaip.htm"])
    monkeypatch.setattr(rag, "_jurisdiction_sources", lambda q, t: [])
    chunks = [_chunk(source="aaip.htm", distance=0.1), _chunk(source="otro.htm", distance=0.1)]
    razones = rag.explain_sources(chunks, "¿qué exige la AAIP?", "default")
    assert len(razones) == 2
    assert "autoridad" in razones[0]
    assert "autoridad" not in razones[1]


def test_explain_sources_llama_los_helpers_una_sola_vez_por_consulta(monkeypatch):
    """No debe re-escanear list_documents/document_identities por CADA chunk — son
    las mismas 3 listas para toda la consulta, se calculan una vez y se reusan."""
    calls = {"named": 0, "auth": 0, "juris": 0}

    def _named(q, t):
        calls["named"] += 1
        return []

    def _auth(q, t):
        calls["auth"] += 1
        return []

    def _juris(q, t):
        calls["juris"] += 1
        return []

    monkeypatch.setattr(rag, "_named_norm_sources", _named)
    monkeypatch.setattr(rag, "_authority_sources", _auth)
    monkeypatch.setattr(rag, "_jurisdiction_sources", _juris)
    chunks = [_chunk(source=f"doc{i}.htm") for i in range(5)]
    rag.explain_sources(chunks, "consulta", "default")
    assert calls == {"named": 1, "auth": 1, "juris": 1}


def test_explain_sources_lista_vacia_no_rompe():
    assert rag.explain_sources([], "consulta", "default") == []
