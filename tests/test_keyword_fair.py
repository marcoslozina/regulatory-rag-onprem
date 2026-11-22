"""keyword_fraction JUSTO (no laxo): acento-insensible, singular/plural del mismo lema,
inserciones acotadas. CLAVE: NO debe inflar pasando misses reales (contenido ausente)."""
import eval as ev


def _present(kw, ans):
    return ev._keyword_present(ev._fold(kw), ev._fold(ans))


def test_artefactos_pasan():
    assert _present("diez asociados", "el minimo es diez (10) asociados")   # inserción
    assert _present("nulos", "el acto es insanamente nulo")                  # plural/singular
    assert _present("democrático", "defensa del sistema democratico")       # acento


def test_misses_reales_NO_inflan():
    # el contenido no está → sigue contando como ausente (honestidad)
    assert not _present("acceso público", "info del art 39 de la Ley 21.526, secreto bancario")
    assert not _present("relación contractual", "los incisos del articulo 39 de la Ley 21.526")
    assert not _present("democrático", "defensa del sistema republicano")    # dijo otra cosa
    assert not _present("inviolable", "derecho a profesar su culto libremente")


def test_palabra_corta_no_sobrematchea():
    assert not _present("es", "esto no tiene la palabra suelta")  # 'es' no está en 'esto'
    assert not _present("nulo", "anulado el contrato")            # 'nulo' no es substring


def test_fraction_cuenta_bien():
    frac, missing = ev.keyword_fraction("diez (10) asociados con esfuerzo propio",
                                        ["diez asociados", "esfuerzo propio", "un solo voto"])
    assert abs(frac - 2/3) < 1e-9 and missing == ["un solo voto"]
