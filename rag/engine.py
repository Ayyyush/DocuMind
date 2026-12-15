"""The RAG engine: the only object the UI (or any other caller) needs to talk to.

It is UI-agnostic: progress is reported through an optional `on_progress(fraction, message)` callback,
and conversation history is passed in by the caller, so one engine can serve many users.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Sequence

from .config import Settings, get_settings
from .ingest import IngestResult, ingest_pdf
from groq import RateLimitError

from .llm import LLM, Tier, describe_error
from .models import Models
from .retrieval import Retriever, ScoredChunk
from .store import DocumentRecord, Store

ProgressFn = Callable[[float, str], None]
History = Sequence[dict]  # [{"role": "user"|"assistant", "content": str}, ...]

QUERY_TYPES = ("factoid", "summary", "comparison", "extraction", "reasoning")
ANSWER_STYLES = ("direct", "bullets", "steps")
METADATA_FIELDS = ("authors", "title", "abstract", "institutions")
DIRECT_METADATA_MAX_DOCS = 5

# --------------------------------------------------------------------------- prompts
_PLAN_PROMPT = """You plan retrieval for a question-answering system over a library of documents.

{history}NEW QUESTION: {question}

Return a JSON object with these keys:
- "standalone_question": the new question rewritten to be fully self-contained, resolving pronouns and follow-ups ("it", "that paper", "what about X") from the conversation. Copy it unchanged if it is already self-contained.
- "query_type": one of {query_types}
- "answer_style": one of {styles}
- "needs_multi_docs": true if answering likely needs evidence from more than one document
- "requires_comparison": true if the user asks to compare or contrast
- "metadata_field": one of {metadata} ONLY when the user asks purely for that bibliographic field of the document(s); otherwise null
- "about_the_document": true if the question is about the document itself (its title, authors, contribution, what it proposes)
- "k": integer 5-12, how many passages to retrieve (more for broad or comparison questions)
{optional}"""

_PLAN_REWRITES = '- "rewrites": array of 2 alternative phrasings of the standalone question using different vocabulary\n'
_PLAN_HYDE = '- "hyde": a 3-4 sentence passage written as if quoted from a document that answers the standalone question\n'

_ANSWER_SYSTEM = """You are an expert research assistant answering questions about the user's documents.

Rules:
1. Answer the question directly in the first sentence. No preamble.
2. Use ONLY the numbered sources. Cite them inline as [Source N] right after each claim they support.
3. Be specific: keep numbers, names and technical terms exactly as the sources state them.
4. If the sources do not fully answer the question, say what is missing ("The provided sources do not cover ...") and answer what you can. Never invent facts.
5. Be concise. No repetition or filler. Format with Markdown."""

_STYLE_HINTS = {
    "direct": "Answer in a short paragraph (2-4 sentences) followed by supporting details if useful.",
    "bullets": "Use concise bullet points after a one-sentence direct answer.",
    "steps": "Use numbered steps to explain the process, after a one-sentence direct answer.",
}

_COMPARISON_HINT = """This is a COMPARISON question. Open with a one-sentence verdict on the comparison, then give a
bullet list (or a Markdown table if there are 3+ attributes) of concrete differences and similarities,
each with citations. Name which document each side comes from."""

_VERIFY_PROMPT = """You are reviewing a draft answer produced from the numbered sources below.

SOURCES:
{sources}

QUESTION: {question}

DRAFT ANSWER:
{answer}

Check the draft for: (1) claims not supported by the sources or wrongly cited, (2) parts of the question left
unanswered although the sources cover them, (3) not answering directly in the first sentence, (4) filler.

Return a JSON object:
- "verdict": "ok" if the draft has no material problems, otherwise "revise"
- "issues": short description of the problems (empty string if ok)
- "answer": the full corrected answer in Markdown with [Source N] citations if verdict is "revise", else empty string"""

_MAP_PROMPT = """Summarise the key points of this section of the document "{name}" in 3-6 bullet points.
Keep concrete facts, numbers and named methods.

SECTION:
{text}"""

_REDUCE_PROMPT = """Write a well-structured summary of the document "{name}" from these section notes.

Use this Markdown structure:
### Overview
2-3 sentences: what the document is and what problem it addresses.
### Main points
Bullet points covering the key themes, methods or arguments.
### Key findings & details
3-6 bullets with the most important results, numbers or claims.
### Takeaway
1-2 sentences on its overall significance.

SECTION NOTES:
{notes}"""

_COLLECTION_PROMPT = """Below are summaries of {n} documents. Write a synthesis that covers:
### Overview
What the collection is about as a whole.
### Per-document highlights
One bullet per document (bold the document name) with its main contribution.
### Common themes and differences
Where the documents agree, differ, or build on each other.

SUMMARIES:
{summaries}"""


# ------------------------------------------------------------------------- data types
@dataclass
class QueryPlan:
    standalone_question: str
    query_type: str = "extraction"
    answer_style: str = "direct"
    needs_multi_docs: bool = False
    requires_comparison: bool = False
    metadata_field: str | None = None
    about_the_document: bool = False
    k: int = 8
    rewrites: list[str] = field(default_factory=list)
    hyde: str | None = None
    source: str = "llm"  # "llm" or "heuristic"


@dataclass
class Prepared:
    question: str
    plan: QueryPlan
    sources: list[ScoredChunk]
    system: str = ""
    prompt: str = ""
    direct_answer: str | None = None  # set when no generation is needed (metadata lookups, empty library)
    docs_searched: int = 0
    timings: dict[str, float] = field(default_factory=dict)
    fallback_note: str | None = None  # set when the main model was rate-limited and the fast one answered


# ----------------------------------------------------------------------------- engine
class RAGEngine:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.store = Store(self.settings.sqlite_path, self.settings.chroma_dir, self.settings.embedding_model)
        self.models = Models(self.settings)
        self.retriever = Retriever(self.store, self.models)
        self._llm: LLM | None = None

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = LLM(self.settings)
        return self._llm

    @property
    def llm_ready(self) -> bool:
        return bool(self.settings.groq_api_key)

    # ---------------------------------------------------------------- library
    def ingest(
        self,
        data: bytes,
        filename: str,
        *,
        semantic: bool = True,
        extract_meta: bool | None = None,
        source_path: str | None = None,
        on_progress: ProgressFn | None = None,
    ) -> IngestResult:
        return ingest_pdf(
            data,
            filename,
            store=self.store,
            models=self.models,
            llm=self.llm if self.llm_ready else None,
            settings=self.settings,
            semantic=semantic,
            extract_meta=extract_meta,
            source_path=source_path,
            on_progress=on_progress,
        )

    def list_documents(self) -> list[DocumentRecord]:
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> None:
        self.store.delete_document(doc_id)

    def stats(self) -> dict:
        return self.store.stats()

    # --------------------------------------------------------------- planning
    def plan(self, question: str, history: History, use_multi_query: bool, use_hyde: bool) -> QueryPlan:
        optional = (_PLAN_REWRITES if use_multi_query else "") + (_PLAN_HYDE if use_hyde else "")
        prompt = _PLAN_PROMPT.format(
            history=_format_history(history, label="CONVERSATION SO FAR"),
            question=question,
            query_types="|".join(QUERY_TYPES),
            styles="|".join(ANSWER_STYLES),
            metadata="|".join(METADATA_FIELDS),
            optional=optional,
        )
        try:
            data = self.llm.complete_json(prompt, tier="fast")
        except Exception:  # noqa: BLE001 - routing must never block answering
            return heuristic_plan(question)

        qt = str(data.get("query_type", "extraction")).lower()
        style = str(data.get("answer_style", "direct")).lower()
        field_ = data.get("metadata_field")
        comparison = bool(data.get("requires_comparison")) or qt == "comparison"
        try:
            k = max(5, min(int(data.get("k", 8)), 12))
        except (TypeError, ValueError):
            k = 8
        rewrites = [str(r).strip() for r in data.get("rewrites") or [] if str(r).strip()][:2]
        hyde = data.get("hyde") if isinstance(data.get("hyde"), str) and data["hyde"].strip() else None
        return QueryPlan(
            standalone_question=str(data.get("standalone_question") or question).strip(),
            query_type=qt if qt in QUERY_TYPES else "extraction",
            answer_style=style if style in ANSWER_STYLES else "direct",
            needs_multi_docs=bool(data.get("needs_multi_docs")) or comparison,
            requires_comparison=comparison,
            metadata_field=field_ if field_ in METADATA_FIELDS else None,
            about_the_document=bool(data.get("about_the_document")),
            k=k,
            rewrites=rewrites if use_multi_query else [],
            hyde=hyde if use_hyde else None,
        )

    # -------------------------------------------------------------- answering
    def prepare(
        self,
        question: str,
        history: History = (),
        doc_ids: Sequence[str] | None = None,
        use_hyde: bool = True,
        use_multi_query: bool = True,
        on_progress: ProgressFn | None = None,
    ) -> Prepared:
        """Everything up to (not including) answer generation."""
        progress = on_progress or (lambda _f, _m: None)
        timings: dict[str, float] = {}
        doc_ids = list(doc_ids) if doc_ids else None
        docs_searched = len(doc_ids) if doc_ids else self.store.stats()["docs"]

        if docs_searched == 0:
            return Prepared(question, heuristic_plan(question), [], docs_searched=0,
                            direct_answer="The library is empty. Add some PDFs on the **Library** page first.")

        t = time.perf_counter()
        progress(0.1, "Understanding the question")
        plan = self.plan(question, history, use_multi_query, use_hyde)
        timings["plan"] = time.perf_counter() - t

        if plan.metadata_field:
            prepared = self._metadata_answer(plan, doc_ids)
            if prepared:
                prepared.question, prepared.docs_searched, prepared.timings = question, docs_searched, timings
                return prepared

        t = time.perf_counter()
        progress(0.35, "Searching the library (vector + keyword)")
        header_boost = plan.about_the_document or plan.metadata_field is not None
        queries = [plan.standalone_question, *plan.rewrites] + ([plan.hyde] if plan.hyde else [])
        candidates = self.retriever.search(queries, plan.k, doc_ids, header_boost=header_boost)
        candidates = candidates[: self.settings.rerank_candidates]

        if plan.needs_multi_docs and docs_searched > 1:
            candidates = self.retriever.diversify(
                plan.standalone_question, candidates, doc_ids,
                target_docs=min(3, docs_searched), per_doc=max(2, plan.k // 3),
            )
        timings["retrieve"] = time.perf_counter() - t

        t = time.perf_counter()
        progress(0.65, f"Re-ranking {len(candidates)} passages")
        sources = self.retriever.rerank(
            plan.standalone_question, candidates, top_k=plan.k,
            comparison=plan.requires_comparison, header_boost=header_boost,
        )
        timings["rerank"] = time.perf_counter() - t

        if not sources:
            return Prepared(question, plan, [], docs_searched=docs_searched, timings=timings,
                            direct_answer="I couldn't find anything relevant to that in the selected documents.")

        progress(0.8, "Writing the answer")
        system, prompt = self._answer_prompt(question, plan, sources, history)
        return Prepared(question, plan, sources, system, prompt, docs_searched=docs_searched, timings=timings)

    def stream_answer(self, prepared: Prepared) -> Iterator[str]:
        if prepared.direct_answer is not None:
            yield prepared.direct_answer
            return
        tiers: list[Tier] = ["main"]
        if self.settings.llm_fast_model != self.settings.llm_main_model:
            tiers.append("fast")
        for i, tier in enumerate(tiers):
            stream = self.llm.stream(prepared.prompt, system=prepared.system, tier=tier)
            try:
                first = next(stream, None)  # the request is sent here, so rate limits surface here
            except RateLimitError as exc:
                if i == len(tiers) - 1:
                    raise
                reason = describe_error(exc).split(" To spread")[0]
                prepared.fallback_note = f"Answered by `{self.llm.model_for('fast')}`. {reason}"
                continue
            if first is not None:
                yield first
            yield from stream
            return

    def verify(self, prepared: Prepared, answer: str) -> tuple[str, str] | None:
        """Returns (revised_answer, issues) when the reviewer finds material problems, else None."""
        if prepared.direct_answer is not None or not prepared.sources:
            return None
        prompt = _VERIFY_PROMPT.format(
            sources=_format_sources(prepared.sources),
            question=prepared.plan.standalone_question,
            answer=answer,
        )
        try:
            data = self.llm.complete_json(prompt, tier="main", max_tokens=6000)
        except Exception:  # noqa: BLE001 - verification is best-effort
            return None
        revised = normalize_citations(str(data.get("answer") or "").strip())
        if str(data.get("verdict", "ok")).lower() == "revise" and len(revised) > 20:
            return revised, str(data.get("issues") or "").strip()
        return None

    def answer(self, question: str, **kwargs) -> tuple[str, Prepared]:
        """Non-streaming convenience wrapper (scripts, tests)."""
        verify = kwargs.pop("verify", False)
        prepared = self.prepare(question, **kwargs)
        text = normalize_citations("".join(self.stream_answer(prepared)))
        if verify:
            revised = self.verify(prepared, text)
            if revised:
                text = revised[0]
        return text, prepared

    # ----------------------------------------------------------------- helpers
    def _answer_prompt(self, question: str, plan: QueryPlan, sources: list[ScoredChunk], history: History) -> tuple[str, str]:
        hint = _COMPARISON_HINT if plan.requires_comparison else _STYLE_HINTS[plan.answer_style]
        system = f"{_ANSWER_SYSTEM}\n\nFormat: {hint}"
        resolved = ""
        if plan.standalone_question.strip().lower() != question.strip().lower():
            resolved = f"(Interpreted as: {plan.standalone_question})\n"
        prompt = (
            f"{_format_history(history, label='PREVIOUS CONVERSATION (for resolving follow-ups only)')}"
            f"SOURCES:\n{_format_sources(sources)}\n\n"
            f"QUESTION: {question}\n{resolved}"
        )
        return system, prompt

    def _metadata_answer(self, plan: QueryPlan, doc_ids: list[str] | None) -> Prepared | None:
        """Answer 'who are the authors / what is the title' straight from the registry when the target
        documents are unambiguous. With a large unscoped library we fall back to normal retrieval
        (with first-page boosting), which finds the paper the question is actually about."""
        if doc_ids:
            if len(doc_ids) > DIRECT_METADATA_MAX_DOCS:
                return None
            docs = list(self.store.get_documents(doc_ids).values())
        else:
            stats = self.store.stats()
            if stats["docs"] > DIRECT_METADATA_MAX_DOCS:
                return None
            docs = self.store.list_documents()

        docs = match_named_documents(plan.standalone_question, docs)
        if not docs:
            return None  # the question names a document we can't pin down: let retrieval find it

        field_ = plan.metadata_field
        values = []
        for doc in docs:
            value = getattr(doc, field_)
            if not value:
                return None  # metadata missing for some doc: let retrieval handle it
            values.append((doc, value))

        label = {"authors": "Authors", "title": "Title", "abstract": "Abstract", "institutions": "Institutions"}[field_]
        lines = []
        for doc, value in values:
            text = ", ".join(value) if isinstance(value, list) else value
            sep = "\n\n" if field_ == "abstract" else " "
            lines.append(f"**{doc.filename}** — {label}:{sep}{text}")
        answer = "\n\n".join(lines) + "\n\n*Read from each document's first pages.*"

        sources = []
        for doc, _ in values:
            first = self.store.document_chunks(doc.doc_id)[:1]
            sources.extend(ScoredChunk(c, 1.0) for c in first)
        return Prepared("", plan, sources, direct_answer=answer)

    # -------------------------------------------------------------- summaries
    def summarize_document(self, doc_id: str, force: bool = False, on_progress: ProgressFn | None = None) -> str:
        progress = on_progress or (lambda _f, _m: None)
        doc = self.store.get_document(doc_id)
        if doc is None:
            raise ValueError("Unknown document.")
        if doc.summary and not force:
            return doc.summary

        chunks = self.store.document_chunks(doc_id)
        batches, current, size = [], [], 0
        budget = 14000  # characters per map call (~3.5k tokens)
        for chunk in chunks:
            if current and size + len(chunk.text) > budget:
                batches.append("\n\n".join(current))
                current, size = [], 0
            current.append(chunk.text)
            size += len(chunk.text)
        if current:
            batches.append("\n\n".join(current))

        name = doc.display_name
        if len(batches) <= 2:
            notes = "\n\n".join(batches)  # short document: summarise directly
        else:
            notes_list = []
            for i, batch in enumerate(batches):
                progress(0.05 + 0.8 * i / len(batches), f"Reading section {i + 1} of {len(batches)}")
                notes_list.append(self.llm.complete(_MAP_PROMPT.format(name=name, text=batch), tier="fast", max_tokens=2048))
            notes = "\n\n".join(notes_list)

        progress(0.9, "Writing the summary")
        summary = self.llm.complete(_REDUCE_PROMPT.format(name=name, notes=notes), tier="main")
        self.store.update_document(doc_id, summary=summary)
        progress(1.0, "Done")
        return summary

    def summarize_collection(self, doc_ids: Sequence[str], on_progress: ProgressFn | None = None) -> str:
        progress = on_progress or (lambda _f, _m: None)
        docs = self.store.get_documents(doc_ids)
        parts = []
        for i, doc_id in enumerate(doc_ids):
            doc = docs[doc_id]
            progress(0.9 * i / len(doc_ids), f"Summarising {doc.display_name}")
            parts.append(f"## {doc.display_name}\n{self.summarize_document(doc_id)}")
        if len(parts) == 1:
            return parts[0]
        progress(0.92, "Synthesising across documents")
        return self.llm.complete(_COLLECTION_PROMPT.format(n=len(parts), summaries="\n\n".join(parts)), tier="main")


# ---------------------------------------------------------------------- module helpers
# Words that say *what* is asked about a document, not *which* document.
_GENERIC_WORDS = frozenset(
    """a an and are as at by for from in is it its of on or the this that these those to was were which
    who whom whose what when where how list give show name names tell me us please wrote written write
    author authors authored title titles titled called abstract abstracts institution institutions
    affiliation affiliations organisation organization organisations organizations university
    paper papers document documents doc docs pdf pdfs article articles work works study studies each all
    both every one two three library file files""".split()
)


def _document_keys(doc: DocumentRecord) -> tuple[set[str], str]:
    """(distinctive words of the title and filename, acronym of the title's capitalised words)."""
    name = f"{doc.title or ''} {doc.filename.rsplit('.', 1)[0]}"
    words = {w for w in re.findall(r"[a-z0-9]+", name.lower()) if len(w) > 1 and w not in _GENERIC_WORDS}
    acronym = "".join(w[0] for w in re.findall(r"[A-Za-z][A-Za-z0-9]*", doc.title or "") if w[0].isupper())
    return words, acronym.lower()


def match_named_documents(question: str, docs: Sequence[DocumentRecord]) -> list[DocumentRecord]:
    """Narrow `docs` to the ones a metadata question names ("the BERT paper", "the RAG paper").

    * No document-specific words ("who wrote these papers?")  -> every document.
    * Names that match some documents                        -> the best-matching ones.
    * Names that match nothing                               -> [] (the caller falls back to retrieval).
    """
    terms = [w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 1 and w not in _GENERIC_WORDS]
    if not terms:
        return list(docs)
    scores = []
    for doc in docs:
        words, acronym = _document_keys(doc)
        # An acronym counts when it matches the start of a title's capitalised words (RAG, BERT...).
        scores.append(sum(t in words or (len(t) >= 3 and acronym.startswith(t)) for t in terms))
    best = max(scores, default=0)
    return [d for d, s in zip(docs, scores) if s == best] if best else []


_NATIVE_CITATION = re.compile(r"【\s*(?:Source\s*)?(\d+)[^】]*】")


def normalize_citations(text: str) -> str:
    """gpt-oss sometimes cites in its native style (【Source 4】, 【4†L1-L5】); rewrite as [Source 4]."""
    return _NATIVE_CITATION.sub(r"[Source \1]", text)


def heuristic_plan(question: str) -> QueryPlan:
    q = question.lower()
    comparison = any(w in q for w in ("compare", "difference", "differ", " versus", " vs", "contrast"))
    if comparison:
        qt, k, style = "comparison", 12, "bullets"
    elif any(w in q for w in ("summarize", "summarise", "overview", "key points", "main findings")):
        qt, k, style = "summary", 10, "bullets"
    elif any(w in q for w in ("explain", "how does", "how do", "process", "steps", "methodology")):
        qt, k, style = "reasoning", 10, "steps"
    elif any(q.startswith(w) for w in ("what is", "who ", "when ", "define", "which ")):
        qt, k, style = "factoid", 6, "direct"
    else:
        qt, k, style = "extraction", 8, "direct"
    return QueryPlan(
        standalone_question=question,
        query_type=qt,
        answer_style=style,
        needs_multi_docs=comparison or any(w in q for w in ("both", "each document", "all documents", "across")),
        requires_comparison=comparison,
        about_the_document=any(w in q for w in ("this paper", "the paper", "this work", "propose", "contribution")),
        k=k,
        source="heuristic",
    )


def _format_sources(sources: Sequence[ScoredChunk]) -> str:
    return "\n\n".join(
        f"[Source {i}] ({s.chunk.filename}, page {s.chunk.page})\n{s.chunk.text}" for i, s in enumerate(sources, 1)
    )


def _format_history(history: History, label: str, turns: int = 3, max_chars: int = 1500) -> str:
    recent = list(history)[-turns * 2 :]
    if not recent:
        return ""
    lines = []
    for msg in recent:
        content = msg["content"]
        if len(content) > max_chars:
            content = content[:max_chars] + " …"
        lines.append(f"{msg['role'].capitalize()}: {content}")
    return f"{label}:\n" + "\n".join(lines) + "\n\n"
