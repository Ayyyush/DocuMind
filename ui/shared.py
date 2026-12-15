"""Resources shared by every page and every browser session."""
from __future__ import annotations

import streamlit as st

from rag import RAGEngine


@st.cache_resource(show_spinner=False)
def get_engine() -> RAGEngine:
    """One engine (database handles + GPU models) per server process, shared by all sessions."""
    return RAGEngine()


@st.cache_resource(show_spinner=False)
def warm_models() -> bool:
    """Load the embedding, re-ranker and chunker models once (about 30 s on the first run)."""
    get_engine().models.warm_up()
    return True


def ensure_models_loaded() -> None:
    with st.spinner("Loading embedding and re-ranking models (first run only)…"):
        warm_models()


def relevance_label(score: float) -> str:
    if score >= 0.7:
        return "High"
    if score >= 0.4:
        return "Medium"
    return "Low"
