"""Entry point: `streamlit run app.py`"""
import streamlit as st

from ui.shared import get_engine

try:
    engine = get_engine()
except RuntimeError as exc:  # e.g. the embedding model changed after ingesting
    st.error(str(exc), title="Cannot open the document library")
    st.stop()

page = st.navigation(
    [
        st.Page(
            "app_pages/chat.py",
            title="Chat",
            icon=":material/forum:",
            default=True,
            help="Ask questions across your PDFs and get answers with page-level citations.",
        ),
        st.Page(
            "app_pages/library.py",
            title="Library",
            icon=":material/library_books:",
            help="Upload PDFs, browse and search the library, summarise or delete documents.",
        ),
    ],
    position="top",
)

with st.sidebar:
    stats = engine.stats()
    st.caption(
        f":material/description: {stats['docs']:,} documents · {stats['chunks']:,} passages  \n"
        f":material/smart_toy: `{engine.settings.llm_main_model}`  \n"
        f":material/memory: {engine.models.device.upper()}"
    )
    if not engine.llm_ready:
        st.warning("Add `GROQ_API_KEY` to the `.env` file and restart the app.", title="No API key")

page.run()
