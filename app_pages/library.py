import pandas as pd
import streamlit as st

from rag.llm import describe_error
from ui.shared import ensure_models_loaded, get_engine

engine = get_engine()
settings = engine.settings
MAX_COLLECTION_SUMMARY = 10
ACTIONS = [":material/summarize: Summary", ":material/delete: Delete"]
LOCKED_ACTIONS = [":material/summarize: Summary"]  # protected documents can't be deleted


# --------------------------------------------------------------------------- dialogs
@st.dialog("Document summary", width="large", icon=":material/summarize:")
def summary_dialog(doc_id: str) -> None:
    doc = engine.store.get_document(doc_id)
    if doc is None:
        st.warning("This document no longer exists.")
        return
    st.markdown(f"#### {doc.display_name}")
    details = {"File": doc.filename, "Pages": str(doc.pages), "Added": doc.added_at}
    if doc.authors:
        details["Authors"] = ", ".join(doc.authors)
    st.table(details, border="horizontal", width="content", alt="Document details")

    regenerate = doc.summary is not None and st.button(
        "Regenerate", icon=":material/refresh:", type="tertiary", key="regen_summary"
    )
    if doc.summary and not regenerate:
        st.markdown(doc.summary)
        return
    progress = st.progress(0.0, text="Reading the document…")
    try:
        summary = engine.summarize_document(
            doc_id, force=bool(regenerate), on_progress=lambda f, m: progress.progress(f, text=m)
        )
    except Exception as exc:  # noqa: BLE001
        progress.empty()
        st.error(describe_error(exc), title="Could not summarise")
        return
    progress.empty()
    st.markdown(summary)


@st.dialog("Delete document?", icon=":material/delete:")
def delete_dialog(doc_id: str) -> None:
    doc = engine.store.get_document(doc_id)
    if doc is None:
        st.rerun()
    st.markdown(
        f"**{doc.display_name}** and its {doc.chunks:,} passages will be removed from the search index. "
        "This cannot be undone."
    )
    if doc.protected:
        st.warning("This document is part of the demo library and is locked.", icon=":material/lock:")
        return
    row = st.container(horizontal=True, horizontal_alignment="right")
    if row.button("Cancel", key="delete_cancel"):
        st.rerun()
    if row.button("Delete", type="primary", icon=":material/delete:", key="delete_confirm"):
        try:
            engine.delete_document(doc_id)
        except PermissionError as exc:
            st.warning(str(exc), icon=":material/lock:")
            return
        st.toast(f"Deleted {doc.filename}", icon=":material/delete:")
        st.rerun()


@st.dialog("Collection summary", width="large", icon=":material/library_books:")
def collection_dialog(doc_ids: list[str]) -> None:
    progress = st.progress(0.0, text="Starting…")
    try:
        summary = engine.summarize_collection(doc_ids, on_progress=lambda f, m: progress.progress(f, text=m))
    except Exception as exc:  # noqa: BLE001
        progress.empty()
        st.error(describe_error(exc), title="Could not summarise")
        return
    progress.empty()
    st.markdown(summary)


# --------------------------------------------------------------------------- overview
if settings.demo_mode:
    st.info(
        "The sample papers are locked. Documents you add are shared with other visitors "
        "and disappear when the demo restarts, so don't upload anything private.",
        title="This is a public demo",
        icon=":material/public:",
    )
stats = engine.stats()
with st.container(horizontal=True):
    st.metric("Documents", f"{stats['docs']:,}", border=True)
    st.metric("Pages", f"{stats['pages']:,}", border=True)
    st.metric("Searchable passages", f"{stats['chunks']:,}", border=True)

# ----------------------------------------------------------------------------- upload
with st.form("upload", clear_on_submit=True):
    st.markdown("**Add documents**")
    files = st.file_uploader(
        "PDF files", type="pdf", accept_multiple_files=True, max_upload_size=settings.max_upload_mb or None
    )
    with st.container(horizontal=True, vertical_alignment="center"):
        semantic = st.toggle(
            "Semantic chunking", value=True,
            help="Split text where the topic changes instead of at fixed sizes. Better passages, about 2x slower.",
        )
        extract_meta = st.toggle(
            "Extract title and authors", value=engine.settings.extract_metadata,
            help="One quick LLM call per document. Turn off for very large batches to avoid rate limits.",
        )
        st.space("stretch")
        submitted = st.form_submit_button("Add to library", type="primary", icon=":material/upload:")
    limits = []
    if settings.max_upload_mb:
        limits.append(f"{settings.max_upload_mb} MB")
    if settings.max_pdf_pages:
        limits.append(f"{settings.max_pdf_pages} pages")
    if limits:
        st.caption(f"Each PDF can be up to {' and '.join(limits)}. Text-based PDFs only (no scans).")
    else:
        st.caption(
            "Each PDF is processed on its own; the existing library is never re-indexed. "
            "For thousands of files, use `python scripts/bulk_ingest.py <folder>`."
        )

if submitted and files:
    ensure_models_loaded()
    added = failed = 0
    with st.status(f"Adding {len(files)} document(s)", expanded=True) as status:
        bar = st.progress(0.0)
        for i, file in enumerate(files):
            def on_progress(fraction: float, message: str, i: int = i, name: str = file.name) -> None:
                bar.progress(min((i + fraction) / len(files), 1.0), text=f"{name}: {message}")

            result = engine.ingest(
                file.getvalue(), file.name, semantic=semantic, extract_meta=extract_meta, on_progress=on_progress
            )
            if result.status == "added":
                added += 1
                title = f" · *{result.title}*" if result.title else ""
                st.markdown(
                    f":green[:material/check_circle:] **{file.name}**{title} · {result.pages} pages, "
                    f"{result.chunks} passages in {result.seconds:.1f} s"
                )
            elif result.status == "duplicate":
                st.markdown(f":gray[:material/content_copy:] **{file.name}** skipped: {result.message}")
            else:
                failed += 1
                st.markdown(f":red[:material/error:] **{file.name}** failed: {result.message}")
        bar.empty()
        status.update(
            label=f"Added {added} of {len(files)} document(s)" + (f", {failed} failed" if failed else ""),
            state="error" if failed and not added else "complete",
        )
    if added:
        st.toast(f"Added {added} document(s)", icon=":material/check_circle:")

# ----------------------------------------------------------------------------- browse
st.markdown("**Your documents**")
term = st.text_input(
    "Search the library", type="search", live="300ms", placeholder="Search by filename, title or author",
    label_visibility="collapsed", key="library_search",
)
docs = engine.store.search_documents(term, limit=5000) if term else engine.list_documents()

if not docs:
    st.info("No documents match." if term else "No documents yet. Upload some PDFs above.", icon=":material/info:")
    st.stop()

table = pd.DataFrame(
    {
        "Document": [d.display_name for d in docs],
        "Authors": [", ".join(d.authors[:3]) + (" et al." if len(d.authors) > 3 else "") for d in docs],
        "Pages": [d.pages for d in docs],
        "Passages": [d.chunks for d in docs],
        "Added": [d.added_at for d in docs],
        "Summary": [d.summary is not None for d in docs],
        "Actions": [LOCKED_ACTIONS if d.protected else ACTIONS for d in docs],
    }
)
event = st.dataframe(
    table,
    hide_index=True,
    key="library_table",
    on_select="rerun",
    selection_mode="multi-row",
    alt="Documents in the library, newest first",
    column_config={
        "Document": st.column_config.TextColumn(width="large", pinned=True),
        "Summary": st.column_config.CheckboxColumn(help="A summary has already been generated and saved."),
        "Actions": st.column_config.ButtonColumn("Actions", key="doc_action", type="tertiary"),
    },
)

selected_rows = event.selection.rows
if selected_rows:
    picked = [docs[i].doc_id for i in selected_rows]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"{len(picked)} selected")
        too_many = len(picked) > MAX_COLLECTION_SUMMARY
        if st.button(
            "Summarise together", icon=":material/library_books:", disabled=too_many,
            help=f"Up to {MAX_COLLECTION_SUMMARY} documents at a time." if too_many else None,
        ):
            collection_dialog(picked)
else:
    st.caption("Select rows to summarise several documents together.")

click = st.session_state.get("doc_action")
if click is not None and 0 <= click.row < len(docs):
    doc_id = docs[click.row].doc_id
    if click.label.endswith("Delete"):
        delete_dialog(doc_id)
    else:
        summary_dialog(doc_id)
