import re
import time
import uuid

import streamlit as st

from rag import Prepared
from rag.engine import normalize_citations
from rag.llm import describe_error
from ui.shared import ensure_models_loaded, get_engine, relevance_label

engine = get_engine()

SUGGESTIONS = {
    ":material/lightbulb: Main contributions": "What are the main contributions of these documents?",
    ":material/science: Methodology": "Explain the methodology in detail.",
    ":material/compare_arrows: Compare approaches": "Compare the approaches discussed across the documents.",
    ":material/warning: Limitations": "What limitations do the authors mention?",
}

if "messages" not in st.session_state:
    st.session_state.messages = []
messages: list[dict] = st.session_state.messages


def new_chat() -> None:
    st.session_state.messages = []


def escape_markdown(text: str) -> str:
    """Show raw PDF text literally (no accidental bold, links or LaTeX)."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|~$])", r"\\\1", text)


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=new_chat, key="new_chat")

    st.subheader("Search scope")
    scope = st.segmented_control(
        "Search in",
        ["All documents", "Selected"],
        default="All documents",
        required=True,
        key="scope_mode",
        persist_state="session",
    )
    doc_ids: list[str] | None = None
    if scope == "Selected":
        term = st.text_input(
            "Find documents",
            type="search",
            live="300ms",
            placeholder="Filename, title or author",
            key="scope_search",
            persist_state="session",
        )
        # Only a bounded set of matches goes to the browser, so this scales to huge libraries.
        selected = st.session_state.get("scope_docs", [])
        names = {d.doc_id: d.display_name for d in engine.store.get_documents(selected).values()}
        st.session_state.scope_docs = [d for d in selected if d in names]  # drop deleted docs
        names.update({d.doc_id: d.display_name for d in engine.store.search_documents(term or "", limit=50)})
        doc_ids = st.multiselect(
            "Documents",
            options=list(names),
            format_func=lambda d: names[d],
            placeholder="Pick one or more documents",
            key="scope_docs",
            persist_state="session",
        ) or None
        if not doc_ids:
            st.caption("No documents picked, so all documents are searched.")

    st.subheader("Answer quality")
    use_multi = st.toggle(
        "Multi-query", value=True, key="opt_multi", persist_state="session",
        help="Also search with two rephrasings of your question to find more relevant passages.",
    )
    use_hyde = st.toggle(
        "HyDE", value=True, key="opt_hyde", persist_state="session",
        help="Also search with a hypothetical answer passage, which often matches the wording of the documents better.",
    )
    use_verify = st.toggle(
        "Verify answers", value=False, key="opt_verify", persist_state="session",
        help="A second pass checks the answer against the sources and fixes unsupported claims. Slower.",
    )


# --------------------------------------------------------------------------- rendering
def render_steps(steps: list[dict], seconds: float) -> None:
    with st.status(f"Searched in {seconds:.1f} s", type="compact", state="complete"):
        for step in steps:
            with st.status(step["label"], type="step", state="complete"):
                st.markdown(step["detail"])


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", icon=":material/menu_book:"):
        for i, src in enumerate(sources, 1):
            st.markdown(
                f"**[{i}] {escape_markdown(src['filename'])}**, page {src['page']} · "
                f"relevance {relevance_label(src['score'])} ({src['score']:.2f})"
            )
            st.caption(escape_markdown(src["text"]))


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        if msg.get("error"):
            st.error(msg["content"], title="Something went wrong")
            return
        if msg.get("steps"):
            render_steps(msg["steps"], msg["seconds"])
        st.markdown(msg["content"])
        if msg.get("note"):
            st.caption(msg["note"])
        render_sources(msg.get("sources", []))


def describe(prepared: Prepared) -> list[dict]:
    plan = prepared.plan
    lines = [f"**Question type:** {plan.query_type} · **answer style:** {plan.answer_style}"]
    if plan.standalone_question.strip().lower() != prepared.question.strip().lower():
        lines.insert(0, f"**Interpreted as:** {plan.standalone_question}")
    if plan.rewrites:
        lines.append("**Also searched for:**\n" + "\n".join(f"- {r}" for r in plan.rewrites))
    if plan.hyde:
        lines.append("**Hypothetical answer used for search (HyDE):**\n> " + plan.hyde.replace("\n", " "))
    if plan.source == "heuristic":
        lines.append("*The planner was unavailable, so keyword rules were used.*")
    steps = [{"label": "Understood the question", "detail": "\n\n".join(lines)}]

    if prepared.sources:
        docs = list(dict.fromkeys(s.chunk.filename for s in prepared.sources))
        t = prepared.timings
        detail = (
            f"Searched {prepared.docs_searched:,} documents with vector and keyword search, "
            f"then re-ranked the best candidates.\n\n"
            f"**Kept {len(prepared.sources)} passages from {len(docs)} documents:** "
            + ", ".join(escape_markdown(d) for d in docs)
        )
        if t:
            detail += "\n\n" + " · ".join(f"{k} {v:.1f} s" for k, v in t.items())
        steps.append({"label": f"Found {len(prepared.sources)} relevant passages", "detail": detail})
    return steps


# ------------------------------------------------------------------------------ page
for msg in messages:
    render_message(msg)

prompt = st.chat_input("Ask a question about your documents", submit_mode="disable", key="question")

if not messages and engine.stats()["docs"] > 0:
    suggestions = st.empty()
    with suggestions.container():
        picked = st.pills("Try asking", list(SUGGESTIONS), label_visibility="collapsed", key="suggestion")
        if engine.settings.demo_mode:
            names = ", ".join(f"*{d.display_name}*" for d in engine.list_documents()[:5])
            st.caption(
                f":material/info: This demo comes with {names}. "
                "Add your own PDFs on the **Library** page."
            )
    if picked and not prompt:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions.empty()
elif not messages:
    st.info(
        "Your library is empty. Add PDFs on the **Library** page, then come back to ask questions.",
        icon=":material/upload_file:",
    )

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in messages if not m.get("error")]
    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        reply: dict = {"id": uuid.uuid4().hex, "role": "assistant"}
        try:
            ensure_models_loaded()
            started = time.perf_counter()
            with st.status(":shimmer[Understanding the question]", type="compact") as status:
                prepared = engine.prepare(
                    prompt,
                    history=history,
                    doc_ids=doc_ids,
                    use_hyde=use_hyde,
                    use_multi_query=use_multi,
                    on_progress=lambda _f, message: status.update(label=f":shimmer[{message}]"),
                )
                steps = describe(prepared)
                for step in steps:
                    with st.status(step["label"], type="step", state="complete"):
                        st.markdown(step["detail"])
                seconds = time.perf_counter() - started
                status.update(label=f"Searched in {seconds:.1f} s", state="complete")

            answer_slot = st.empty()
            answer = answer_slot.write_stream(engine.stream_answer(prepared), cursor=":primary[▍]")
            answer = answer if isinstance(answer, str) else "".join(map(str, answer))
            cleaned = normalize_citations(answer)
            if cleaned != answer:  # fix citation style once the stream has finished
                answer = cleaned
                answer_slot.markdown(answer)

            notes = []
            if prepared.fallback_note:
                notes.append(f":material/swap_horiz: {prepared.fallback_note}")
            if use_verify and prepared.sources and prepared.direct_answer is None:
                with st.spinner("Checking the answer against the sources…"):
                    revised = engine.verify(prepared, answer)
                if revised:
                    answer, issues = revised
                    answer_slot.markdown(answer)
                    notes.append(f":material/fact_check: Revised after checking the sources. {issues}".strip())
                else:
                    notes.append(":material/fact_check: Checked against the sources: no problems found.")
            note = "  \n".join(notes) or None
            if note:
                st.caption(note)

            sources = [
                {"filename": s.chunk.filename, "page": s.chunk.page, "score": s.score, "text": s.chunk.text}
                for s in prepared.sources
            ]
            render_sources(sources)
            reply.update(content=answer, sources=sources, steps=steps, seconds=seconds, note=note)
        except Exception as exc:  # noqa: BLE001 - show any failure (rate limits, network) in the chat
            reply.update(content=describe_error(exc), error=True)
            st.error(reply["content"], title="Something went wrong")
        messages.append(reply)
