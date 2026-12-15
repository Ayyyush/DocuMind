"""Fast tests: no model downloads, no API calls. Run with `pytest -q`."""
from __future__ import annotations

import time

import numpy as np
import pytest

from rag.chunking import recursive_split, semantic_split
from rag.engine import heuristic_plan, match_named_documents, normalize_citations
from rag.llm import describe_error, parse_json_object
from rag.retrieval import mmr, reciprocal_rank_fusion
from rag.store import Chunk, DocumentRecord, Store, fts_query

DIM = 16


def fake_embed(texts):
    """Deterministic pseudo-embeddings: same text -> same unit vector."""
    out = []
    for t in texts:
        rng = np.random.default_rng(abs(hash(t)) % (2**32))
        v = rng.normal(size=DIM)
        out.append(v / np.linalg.norm(v))
    return np.asarray(out, dtype=np.float32)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "rag.db", tmp_path / "chroma", embedding_model="fake")


def add_doc(store: Store, doc_id: str, texts: list[str], filename: str = "a.pdf"):
    store.begin_document(doc_id, filename, None, 100)
    chunks = [Chunk(f"{doc_id}-{i:05d}", doc_id, page=1 + i // 3, position=i, text=t, is_header=i < 3)
              for i, t in enumerate(texts)]
    store.add_chunks(chunks, fake_embed(texts))
    store.update_document(doc_id, pages=chunks[-1].page, chunks=len(chunks), status="done")
    return chunks


# ------------------------------------------------------------------------ store
def test_keyword_search_and_scoping(store):
    add_doc(store, "d1", ["Transformers use self-attention.", "Recurrent networks are sequential."], "t.pdf")
    add_doc(store, "d2", ["BERT is pre-trained with masked language modelling."], "b.pdf")
    assert store.keyword_search("self-attention transformers", 5)[0] == "d1-00000"
    assert store.keyword_search("masked language", 5) == ["d2-00000"]
    assert store.keyword_search("masked language", 5, doc_ids=["d1"]) == []


def test_keyword_search_survives_fts_syntax(store):
    add_doc(store, "d1", ['He said "hello" (AND) NOT world*'])
    # Raw FTS5 operators/quotes in user input must not raise.
    assert store.keyword_search('"hello" AND (NOT) world* -:^', 5) == ["d1-00000"]
    assert fts_query("the of and") is None


def test_vector_search_filters_by_document(store):
    add_doc(store, "d1", ["alpha text one", "alpha text two"])
    add_doc(store, "d2", ["beta text"])
    q = fake_embed(["beta text"])[0]
    ids, vecs = store.vector_search(q, 3)
    assert ids[0] == "d2-00000" and vecs.shape == (3, DIM)
    ids, _ = store.vector_search(q, 3, doc_ids=["d1"])
    assert set(ids) == {"d1-00000", "d1-00001"}


def test_delete_removes_from_every_index(store):
    add_doc(store, "d1", ["unique zebra sentence"])
    store.delete_document("d1")
    assert store.get_document("d1") is None
    assert store.keyword_search("zebra", 5) == []
    assert store.vector_count() == 0


def test_protected_documents_cannot_be_deleted(store):
    add_doc(store, "seed", ["locked demo paper"])
    store.update_document("seed", protected=True)
    with pytest.raises(PermissionError):
        store.delete_document("seed")
    assert store.get_document("seed").protected
    store.delete_document("seed", force=True)
    assert store.get_document("seed") is None


def test_old_databases_gain_the_protected_column(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "rag.db")  # a library created before the column existed
    db.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, filename TEXT NOT NULL, source_path TEXT, "
               "size_bytes INTEGER, pages INTEGER DEFAULT 0, chunks INTEGER DEFAULT 0, title TEXT, "
               "authors TEXT DEFAULT '[]', institutions TEXT DEFAULT '[]', abstract TEXT, header_text TEXT, "
               "summary TEXT, status TEXT NOT NULL DEFAULT 'pending', added_at TEXT NOT NULL)")
    db.execute("INSERT INTO documents (doc_id, filename, status, added_at) VALUES ('old', 'o.pdf', 'done', '')")
    db.commit()
    db.close()
    store = Store(tmp_path / "rag.db", tmp_path / "chroma", "fake")
    assert store.get_document("old").protected is False


def test_ingest_limits(store, tmp_path):
    from types import SimpleNamespace

    from rag.ingest import ingest_pdf

    pdf = _make_pdf(pages=3)
    settings = SimpleNamespace(extract_metadata=False, max_library_docs=0, max_pdf_pages=2)
    result = ingest_pdf(pdf, "long.pdf", store=store, models=None, llm=None, settings=settings)
    assert result.status == "failed" and "limit is 2" in result.message

    add_doc(store, "d1", ["already here"])
    settings = SimpleNamespace(extract_metadata=False, max_library_docs=1, max_pdf_pages=0)
    result = ingest_pdf(pdf, "new.pdf", store=store, models=None, llm=None, settings=settings)
    assert result.status == "failed" and "full" in result.message


def _make_pdf(pages: int) -> bytes:
    import io

    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pending_documents_are_cleaned_up_on_restart(tmp_path):
    s1 = Store(tmp_path / "rag.db", tmp_path / "chroma", "fake")
    s1.begin_document("half", "x.pdf", None, 1)
    s1.add_chunks([Chunk("half-00000", "half", 1, 0, "orphan text")], fake_embed(["orphan text"]))
    s2 = Store(tmp_path / "rag.db", tmp_path / "chroma", "fake")  # simulates an app restart
    assert s2.get_document("half") is None
    assert s2.keyword_search("orphan", 5) == []


def test_embedding_model_mismatch_is_refused(tmp_path):
    Store(tmp_path / "rag.db", tmp_path / "chroma", "model-a")
    with pytest.raises(RuntimeError, match="model-a"):
        Store(tmp_path / "rag.db", tmp_path / "chroma", "model-b")


def test_ingest_cost_does_not_grow_with_library_size(store):
    """The original notebook rebuilt every index on each upload. Appending must stay flat."""
    texts = [f"chunk number {i} about topic {i % 7} with some filler words" for i in range(60)]

    def timed_add(n):
        t = time.perf_counter()
        add_doc(store, f"doc{n}", texts)
        return time.perf_counter() - t

    first = [timed_add(n) for n in range(5)]
    for n in range(5, 150):
        add_doc(store, f"doc{n}", texts)
    last = [timed_add(n) for n in range(150, 155)]
    assert store.stats()["chunks"] == 155 * 60
    # Allow generous noise; a rebuild-everything design would be ~30x slower here.
    assert np.median(last) < np.median(first) * 4


# --------------------------------------------------------------------- chunking
def test_recursive_split_respects_limits():
    text = ("Sentence number one is here. " * 80).strip()
    chunks = recursive_split(text, max_chars=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_semantic_split_no_tiny_fragments_and_max_size():
    text = " ".join(f"Sentence {i} talks about subject {i}." for i in range(60))
    chunks = semantic_split(text, fake_embed, max_chars=400, min_chars=120, threshold=0.99)
    assert all(len(c) <= 400 for c in chunks)
    assert all(len(c) >= 120 for c in chunks[:-1])


@pytest.mark.parametrize("n_full", [1, 2, 3])
def test_semantic_split_folds_tiny_tail_into_previous_chunk(n_full):
    """Regression: the tail fold used to crash with 2 chunks and corrupt chunks with 3+."""
    full = [f"Block {b} sentence {i} has enough words to count." for b in range(n_full) for i in range(5)]
    text = " ".join(full + ["Tiny end."])

    def embed(sentences):
        # Same vector within a block, orthogonal across blocks: every block boundary is a topic shift.
        out = np.zeros((len(sentences), DIM), dtype=np.float32)
        for row, s in enumerate(sentences):
            out[row, int(s.split()[1]) if s.startswith("Block") else DIM - 1] = 1.0
        return out

    chunks = semantic_split(text, embed, max_chars=400, min_chars=100, threshold=0.5)
    assert len(chunks) == n_full
    assert chunks[-1].endswith("Tiny end.")
    # Every sentence appears exactly once: nothing duplicated or overwritten.
    assert " ".join(chunks) == text


# -------------------------------------------------------------------- retrieval
def test_rrf_prefers_items_ranked_well_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert set(fused[:2]) == {"a", "b"} and fused[-1] in {"c", "d"}


def test_mmr_skips_near_duplicates():
    q = np.array([1.0, 0.0])
    # doc 1 is a near-copy of doc 0; doc 2 is less relevant but adds new information.
    docs = np.array([[0.98, 0.2], [0.97, 0.24], [0.8, -0.6]])
    docs = docs / np.linalg.norm(docs, axis=1, keepdims=True)
    assert mmr(q, docs, k=2, lambda_mult=0.5) == [0, 2]


# ------------------------------------------------------------------------- misc
def test_heuristic_plan():
    assert heuristic_plan("Compare BERT and GPT-3").requires_comparison
    assert heuristic_plan("Explain how attention works").answer_style == "steps"


def _doc(doc_id, filename, title):
    return DocumentRecord(doc_id, filename, pages=1, chunks=1, status="done", added_at="", title=title)


LIBRARY = [
    _doc("attn", "1706.03762.pdf", "Attention Is All You Need"),
    _doc("bert", "1810.04805.pdf", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"),
    _doc("rag", "2005.11401.pdf", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"),
]


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Who are the authors of the BERT paper?", ["bert"]),  # regression: used to list all three
        ("Who wrote the RAG paper?", ["rag"]),  # acronym of the title
        ("What is the abstract of Attention Is All You Need?", ["attn"]),
        ("Who are the authors of these papers?", ["attn", "bert", "rag"]),  # no specific paper named
        ("Who wrote the GPT-3 paper?", []),  # names a paper that isn't there: fall back to retrieval
    ],
)
def test_metadata_questions_pick_the_named_document(question, expected):
    assert [d.doc_id for d in match_named_documents(question, LIBRARY)] == expected


def test_native_citations_are_normalized():
    text = "BERT is bidirectional【Source 4】【Source 3】 and uses MLM【5†L10-L15】 [Source 1]."
    assert normalize_citations(text) == (
        "BERT is bidirectional[Source 4][Source 3] and uses MLM[Source 5] [Source 1]."
    )


def test_rate_limit_error_is_explained_plainly():
    import httpx
    from groq import RateLimitError

    body = ("Rate limit reached for model `openai/gpt-oss-120b` in organization `org_x` service tier `on_demand` "
            "on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s.")
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
    message = describe_error(RateLimitError(body, response=response, body=None))
    assert message.startswith("Groq's daily request limit for `openai/gpt-oss-120b` is used up. Try again in 14m24s.")
    assert "org_x" not in message and ".." not in message


def test_parse_json_object_tolerates_fences():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}


class _FakeLLM:
    """Main model is rate-limited; the fast model answers."""

    def __init__(self):
        import httpx
        from groq import RateLimitError

        self.calls = []
        response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
        self.error = RateLimitError(
            "Rate limit reached for model `big` in organization `org_x` on requests per day (RPD): "
            "Limit 100, Used 100, Requested 1. Please try again in 5m2s.", response=response, body=None)

    def model_for(self, tier):
        return {"main": "big", "fast": "small"}[tier]

    def stream(self, prompt, *, system=None, tier="main"):
        self.calls.append(tier)
        if tier == "main":
            raise self.error
        yield "Hello "
        yield "world"


def test_answer_falls_back_to_fast_model_when_main_is_rate_limited():
    from types import SimpleNamespace

    from rag.engine import Prepared, QueryPlan, RAGEngine

    engine = RAGEngine.__new__(RAGEngine)  # no models or database needed for this path
    engine.settings = SimpleNamespace(llm_main_model="big", llm_fast_model="small")
    engine._llm = _FakeLLM()
    prepared = Prepared("q", QueryPlan("q"), sources=[], prompt="p")

    assert "".join(engine.stream_answer(prepared)) == "Hello world"
    assert engine._llm.calls == ["main", "fast"]
    assert prepared.fallback_note == (
        "Answered by `small`. Groq's daily request limit for `big` is used up. Try again in 5m2s."
    )
