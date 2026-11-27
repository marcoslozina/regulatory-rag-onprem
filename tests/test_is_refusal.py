"""is_refusal() — fuente de verdad ÚNICA de "esto es una abstención" (eval + pipeline).

El caso que motivó el startswith: el 1.5b a veces ABRE con la frase de rechazo y DESPUÉS
explica por qué ("...no se encuentra en los fragmentos"). El chequeo de predominancia
(resto ≤12) la rechazaba → la abstención parafraseada se contaba como respuesta (trampa
"fórmula química del agua" filtrada en el eval + fuentes espurias en el pipeline).
"""
from ragconfig import REFUSAL_PHRASE, is_refusal


def test_refusal_puro():
    assert is_refusal(REFUSAL_PHRASE) is True


def test_abre_con_rechazo_y_explica_es_abstencion():
    # Caso real de la trampa: abre con la frase y después justifica.
    leak = (REFUSAL_PHRASE + " La pregunta sobre la fórmula química del agua no se "
            "encuentra en los fragmentos proporcionados.")
    assert is_refusal(leak) is True


def test_respuesta_real_con_frase_en_el_medio_no_es_abstencion():
    # La frase aparece en el MEDIO de una respuesta real → NO es abstención.
    real = ("El artículo 5 enumera los datos sensibles: origen racial, salud, opiniones "
            "políticas. " + REFUSAL_PHRASE + " respecto de un punto menor, pero el resto está.")
    assert is_refusal(real) is False


def test_preambulo_corto_y_cierra_con_rechazo_entre_corchetes_es_abstencion():
    # Caso real (gate 23/11, "alícuota del Impuesto a las Ganancias"): preámbulo + frase
    # entre corchetes. Antes se contaba como respuesta, con 4 fuentes citadas.
    ganancias = (
        "Para responder a esta pregunta, necesitamos consultar los documentos proporcionados "
        "para encontrar información específica sobre la alícuota del Impuesto a las Ganancias "
        "para personas jurídicas.\n\n[" + REFUSAL_PHRASE + "]"
    )
    assert is_refusal(ganancias) is True


def test_cierra_con_rechazo_pero_cita_fuente_es_respuesta():
    # Si cita una fuente, dio una respuesta: la frase final no la convierte en abstención.
    texto = ("El mandato dura cuatro años.\n\nFuente: constitucion_x.pdf, pág. 3\n\n"
             + REFUSAL_PHRASE)
    assert is_refusal(texto) is False


def test_preambulo_largo_y_cierra_con_rechazo_es_respuesta():
    largo = ("El artículo establece varias obligaciones para el responsable del tratamiento. " * 10)
    assert is_refusal(largo + REFUSAL_PHRASE) is False


def test_respuesta_real_normal_no_es_abstencion():
    assert is_refusal("El artículo 90 establece que el mandato dura cuatro años.") is False


def test_texto_vacio_no_es_abstencion():
    assert is_refusal("") is False
    assert is_refusal(None) is False
