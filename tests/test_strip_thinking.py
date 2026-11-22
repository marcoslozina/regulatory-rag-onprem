"""Strip de bloques <think>...</think> (modelos thinking: qwen3, deepseek-r1). El RAG quiere
la respuesta directa citada; sin esto, qwen3 contamina la respuesta y descalibra el eval."""
import generation as g


def test_saca_think_bloqueante():
    assert g._strip_thinking("<think>razonando</think>\nSegún el art. 90.") == "Según el art. 90."


def test_respuesta_normal_intacta():
    assert g._strip_thinking("El artículo 90 dice cuatro años.") == "El artículo 90 dice cuatro años."


def test_think_multilinea_e_insensible():
    txt = "<THINK>\nlinea1\nlinea2\n</THINK>Respuesta."
    assert g._strip_thinking(txt) == "Respuesta."


def test_stream_con_think_tokens_partidos():
    toks = ["<th", "ink>razon", "ando", "</think>", "Según ", "el art. 90."]
    assert "".join(g._strip_thinking_stream(iter(toks))) == "Según el art. 90."


def test_stream_sin_think_pasa_transparente():
    toks = ["Según ", "el ", "art. 90."]
    assert "".join(g._strip_thinking_stream(iter(toks))) == "Según el art. 90."
