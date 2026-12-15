# Multi-Document RAG

Ask questions across a library of PDFs, with cited answers. It's built to scale to **thousands of
documents**. Adding a PDF only processes that PDF and never rebuilds the indexes.

- **LLM:** Groq. `openai/gpt-oss-120b` writes answers; `openai/gpt-oss-20b` plans queries and reads
  metadata. If the big model's quota runs out, the small one answers instead (set in `.env`)
- **Retrieval:** hybrid dense search (BGE embeddings in Chroma, with MMR) and BM25 keyword
  search (SQLite FTS5), fused with Reciprocal Rank Fusion and re-ranked by a cross-encoder
- **Query planning:** one fast LLM call classifies the question, rewrites follow-ups
  ("what about its limitations?") into standalone questions, and generates multi-query variants and a HyDE passage
- **UI:** Streamlit, with a chat interface, a document library, and per-document summaries

## Setup (Windows, NVIDIA GPU)

```powershell
cd "d:\placement projects\rag_final"
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
copy .env.example .env      # then put your GROQ_API_KEY in .env
```

## Run

```powershell
streamlit run app.py                                     # the web app
python scripts/bulk_ingest.py "D:\papers" --recursive    # import a whole folder
pytest                                                   # fast tests (no GPU / API needed)
```

The first run downloads the embedding and re-ranker models (about 3.6 GB) from Hugging Face into
`.models/` inside the project, so nothing large is written to `C:`.

## Deploy to Hugging Face Spaces

`scripts/build_space.py` packages the app as a Docker Space on Hugging Face's free CPU hardware
(2 vCPU, 16 GB RAM). It ships with the sample papers already indexed and locked, so visitors can ask
questions straight away.

1. Create a Hugging Face account, then an access token with **write** permission
   (*Settings → Access Tokens*).
2. Log in once: `hf auth login` (or set the `HF_TOKEN` environment variable).
3. Build and upload:
   ```powershell
   python scripts/build_space.py --space YOUR_NAME/documind --github-url https://github.com/Ayyyush/DocuMind --set-groq-secret
   ```
   `--set-groq-secret` copies `GROQ_API_KEY` from `.env` into the Space's private secrets. Leave it out
   to add the key yourself under the Space's *Settings → Secrets*. Without `--space`, the script only
   builds `build/space/` so you can inspect it.
4. The first build takes a few minutes. The app then runs at `https://huggingface.co/spaces/YOUR_NAME/documind`.

Without a GPU, the Space uses smaller models: `bge-small-en-v1.5` for embeddings and
`ms-marco-MiniLM-L-6-v2` for re-ranking. On 2 CPU threads they take about 1 s per question, where the
GPU models would take about 30 s. Searching takes about 4 s, and a 19-page PDF uploads in about 35 s.

Good to know:
- Free Spaces sleep when nobody uses them, and wake up (more slowly) on the next visit.
- Visitors' uploads are shared and disappear when the Space restarts. The demo limits PDFs to
  40 pages and the library to 30 documents (`MAX_PDF_PAGES`, `MAX_LIBRARY_DOCS`).
- Every visitor shares your Groq quota (about 100 requests per day per model on the free tier).
- To change the demo papers, put PDFs in a folder and pass `--pdfs FOLDER`.

## How it scales

| | Original notebook | This version |
|---|---|---|
| Adding a PDF | re-embeds **every** chunk and rebuilds BM25 | embeds only the new PDF and appends to both indexes |
| Persistence | in-memory, lost on restart | `data/` (Chroma and SQLite) survives restarts |
| Keyword search | `rank_bm25` in Python over all chunks | SQLite FTS5, an indexed on-disk BM25 |
| Duplicates | by filename | by SHA-256 of the file contents |
| Crash mid-ingest | — | half-written documents are removed on next start |
| Metadata questions | lists every document | scoped to the selected documents, or answered through retrieval |
| Summaries | map-reduce over the whole library on every click | per document, cached in the database |
| LLM calls per question | up to 5 | 2 (plan and answer, on two models), plus 1 if *Verify* is on |

Big imports: use `--no-metadata` to skip the per-document title/author LLM call, which avoids
Groq rate limits. Use `--fast-chunking` to roughly halve GPU time. The import is resumable, so
re-running it skips files that are already in the library.

## Layout

```
app.py              Streamlit UI (no RAG logic)
rag/config.py       all settings, read from .env
rag/llm.py          Groq client wrapper (main / fast model tiers)
rag/store.py        SQLite registry + FTS5 + Chroma vectors
rag/ingest.py       PDF → chunks → embeddings → store
rag/chunking.py     semantic and recursive chunkers
rag/models.py       embedding, re-ranker and chunker models (lazy; fp16/fp32 picked per GPU)
rag/retrieval.py    hybrid search, MMR, RRF, diversity, re-ranking
rag/engine.py       query planning, answering, verification, summaries
scripts/bulk_ingest.py
scripts/build_space.py   packages the app for Hugging Face Spaces
tests/
```

Changing `EMBEDDING_MODEL` after documents are ingested is refused, because vectors from
different models can't be mixed. Delete `data/` and re-ingest to switch.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `The paging file is too small for this operation to complete. (os error 1455)` | Windows ran out of virtual memory while loading a model (they need 1.3 GB and 2.3 GB). Usually the page file sits on a full `C:` drive. Free space on `C:` or move the page file to another drive: Win+R → `SystemPropertiesPerformance` → Advanced → Virtual memory → Change, then restart. |
| Questions take 10 s or more to re-rank | The GPU runs fp16 slowly (GTX 16xx cards do). `auto` precision detects this at start-up; check `EMBEDDING_PRECISION` / `RERANKER_PRECISION` in `.env` aren't forced to `fp16`. |
| `CAS Client Error` while downloading models | Hugging Face's Xet download servers are unreachable on this network. Plain HTTP downloads are on by default (`HF_HUB_DISABLE_XET=1`), so check that it hasn't been set to `0`. |
| "Groq's daily request limit … is used up" | The Groq free tier allows about 100 requests per day **per model**. Questions use one request on each model, and every PDF import uses one more for title and authors (turn *Extract title and authors* off for big batches). Wait for the reset, or point `LLM_MAIN_MODEL` / `LLM_FAST_MODEL` at other Groq models. |
