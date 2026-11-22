"""Tests de alertas de cambio normativo (alertas.py).

Herméticos y DETERMINISTAS: el núcleo es PURO o con deps inyectadas → sin red, sin
LLM, sin vector store. Construyen `Relacion` a mano y verifican:
  - el FILTRO de impacto (solo destino en el corpus, mismo tenant, no avisada);
  - el FORMATO del mensaje (deroga/modifica, artículos, baja confianza);
  - `emitir` (envía + marca + persiste + audita) con fakes inyectados;
  - IDEMPOTENCIA: re-ingestar/re-escanear NO re-spamea.

El test de idempotencia usa el extractor regex REAL (confianza 1.0) sobre una fórmula
legal canónica, pero con store y transporte FAKE → nunca toca relaciones reales.
"""
import alertas
import relaciones


def _rel(**kw):
    base = dict(id="abc", tenant="default", origen_source="ley_nueva.htm",
                accion="deroga", destino_ref="Ley 100",
                destino_source="ley_vieja.htm", confianza=1.0)
    base.update(kw)
    return relaciones.Relacion(**base)


# --- Filtro de impacto (núcleo puro) -----------------------------------------


def test_avisa_solo_si_destino_esta_en_el_corpus():
    rels = [
        _rel(id="1", destino_source="ley_vieja.htm"),   # impacta el corpus
        _rel(id="2", destino_source=""),                # destino no resuelto → no afecta
    ]
    assert [r.id for r in alertas.relaciones_a_avisar(rels, "default")] == ["1"]


def test_no_avisa_de_otro_tenant():
    rels = [_rel(id="1", tenant="otro")]
    assert alertas.relaciones_a_avisar(rels, "default") == []


def test_no_avisa_si_ya_notificada():
    assert alertas.relaciones_a_avisar([_rel(notificada=True)], "default") == []


def test_solo_deroga_o_modifica():
    assert alertas.relaciones_a_avisar([_rel(accion="cita")], "default") == []


# --- Formato del mensaje (núcleo puro) ---------------------------------------


def test_formato_modifica_lista_articulos():
    msg = alertas.formatear(_rel(accion="modifica", articulos=["5", "6 bis"]))
    assert "MODIFICÓ" in msg and "art. 5, 6 bis" in msg and "ley_vieja.htm" in msg


def test_formato_baja_confianza_marca_aviso():
    assert "baja confianza" in alertas.formatear(_rel(confianza=0.7))
    assert "baja confianza" not in alertas.formatear(_rel(confianza=1.0))


# --- emitir (con deps fake) --------------------------------------------------


def test_emitir_envia_marca_persiste_y_audita():
    enviados, upserts, auditados = [], [], []
    rels = [_rel(id="1")]
    n = alertas.emitir("default", rels=rels, send=enviados.append,
                       upsert=upserts.append,
                       audit_fn=lambda r, t: auditados.append((r.id, t)))
    assert n == 1
    assert len(enviados) == 1 and "CAMBIO NORMATIVO" in enviados[0]
    assert rels[0].notificada is True
    assert upserts and upserts[0].id == "1"
    assert auditados == [("1", "default")]


def test_emitir_dry_run_no_envia_ni_marca(capsys):
    enviados = []
    rels = [_rel(id="1")]
    n = alertas.emitir("default", rels=rels, send=enviados.append, dry_run=True)
    assert n == 1
    assert enviados == []                  # no toca el canal real
    assert rels[0].notificada is False     # no marca (re-ejecutable)
    assert "CAMBIO NORMATIVO" in capsys.readouterr().out


# --- procesar_ingesta end-to-end con store/transporte fake -------------------


def test_procesar_ingesta_detecta_y_es_idempotente():
    store: dict = {}
    identidades = {
        "ley_nueva.htm": {"numero": "200", "tipo_norma": "ley"},
        "ley_100.htm": {"numero": "100", "tipo_norma": "ley"},
    }
    textos = {"ley_nueva.htm": "Derógase la Ley N° 100.", "ley_100.htm": ""}
    enviados = []

    def corrida():
        return alertas.procesar_ingesta(
            ["ley_nueva.htm"], "default",
            identidades=identidades, fulltext=lambda s: textos[s],
            upsert=lambda r: store.__setitem__(r.id, r),
            cargar=lambda: list(store.values()),
            send=enviados.append, audit_fn=lambda r, t: None)

    # 1ª ingesta: detecta que la norma nueva deroga una norma del corpus → 1 aviso.
    assert corrida() == 1
    assert len(enviados) == 1 and "ley_100.htm" in enviados[0]
    # 2ª ingesta del MISMO doc: ya avisada → NO re-spamea (idempotente).
    assert corrida() == 0
    assert len(enviados) == 1
