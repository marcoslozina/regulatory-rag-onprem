"""Interfaz Streamlit del demo RAG on-premise (en español).

Página única y profesional para mostrar a funcionarios públicos cómo consultar
sus documentos normativos en lenguaje natural, 100% local.
"""

from __future__ import annotations

import streamlit as st

import rag

st.set_page_config(
    page_title="Consulta de Normativa · RAG on-premise",
    page_icon="📄",
    layout="centered",
)

# --- Encabezado / branding ---------------------------------------------------

st.title("📄 Consulta de Normativa Interna")
st.caption(
    "🔒 100% on-premise · sin conexión a la nube · "
    "cumple Ley 25.326 de Protección de Datos Personales"
)
st.markdown(
    "Consultá los documentos internos del organismo en lenguaje natural. "
    "El sistema responde **solo** con información de los documentos cargados "
    "y **cita la fuente** (documento y página) de cada dato."
)

st.divider()


@st.cache_resource(show_spinner=False)
def _collection_count() -> int:
    """Cantidad de chunks indexados (cacheado por sesión)."""
    try:
        return rag.get_collection().count()
    except Exception:  # noqa: BLE001
        return 0


indexed = _collection_count()
if indexed == 0:
    st.warning(
        "No hay documentos indexados todavía. Dejá los PDFs en la carpeta "
        "`docs/` y ejecutá `python ingest.py` antes de consultar."
    )
else:
    st.info(f"Base de conocimiento: {indexed} fragmentos indexados.", icon="📚")

# --- Formulario de consulta --------------------------------------------------

with st.form("consulta"):
    pregunta = st.text_input(
        "Tu consulta",
        placeholder="Ej.: ¿Cuál es el plazo para presentar una licencia?",
    )
    enviar = st.form_submit_button("Consultar", type="primary")

if enviar:
    if not pregunta.strip():
        st.error("Escribí una consulta para continuar.")
    else:
        try:
            st.subheader("Respuesta")
            resultado = rag.StreamedAnswer()
            # write_stream renderiza el texto a medida que el modelo lo genera
            # (latencia percibida ~instantánea). Al agotarse el generador,
            # `resultado` queda con el texto final y las fuentes resueltas.
            with st.spinner("Buscando en los documentos..."):
                stream = rag.answer_question_stream(pregunta.strip(), out=resultado)
                st.write_stream(stream)
        except rag.OllamaUnavailableError as exc:
            st.error(str(exc))
        else:
            if resultado.sources:
                with st.expander(
                    f"📑 Fuentes ({len(resultado.sources)} fragmentos)"
                ):
                    for i, fuente in enumerate(resultado.sources, start=1):
                        st.markdown(
                            f"**{i}. {fuente.source} — pág. {fuente.page}**"
                        )
                        st.caption(
                            f"Relevancia (distancia coseno): {fuente.distance:.3f}"
                        )
                        st.text(fuente.text)
                        if i < len(resultado.sources):
                            st.divider()

# --- Pie ---------------------------------------------------------------------

st.divider()
st.caption(
    "Demo ejecutándose con un modelo Llama 3.2 (3B) en una notebook. "
    "En producción, sobre el servidor del organismo (32 GB + GPU), corre un "
    "modelo mayor y responde ~10x más rápido."
)
