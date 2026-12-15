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
pytest                                                   # fast tests: pip install -r requirements-dev.txt
```

The first run downloads the embedding and re-ranker models (about 3.6 GB) from Hugging Face into
`.models/` inside the project, so nothing large is written to `C:`.

## Deploy (free): Streamlit Community Cloud

The repository is ready to deploy as a public demo. Free hosting has no GPU and about 2.7 GB of
memory, so the `cloud` profile (`profiles/cloud.env`) switches to small CPU models
(`bge-small-en-v1.5` and `ms-marco-MiniLM-L-6-v2`). It also turns on demo mode, and serves the
pre-built library in `demo_data/`, where the sample papers are already indexed and locked. Measured
on 2 CPU threads: about 1.3 GB of RAM, about 4 s to search, and about 35 s to upload a 19-page PDF.

1. Push this repository to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, then choose
   **Create app → Deploy a public app from GitHub**.
3. Pick the repository and branch, and set the main file to `app.py`.
4. Under **Advanced settings**, choose Python **3.12** and paste these secrets:
   ```toml
   GROQ_API_KEY = "your-groq-key"
   RAG_PROFILE = "cloud"
   ```
5. Click **Deploy**. The first start installs the packages and downloads the models (about 300 MB),
   so it takes a few minutes.

Good to know:
- Apps sleep after 12 hours without visitors, and wake up on the next visit.
- Visitors' uploads are shared with everyone and disappear when the app restarts. PDFs are limited
  to 40 pages and the library to 30 documents (`MAX_PDF_PAGES`, `MAX_LIBRARY_DOCS`).
- Every visitor shares your Groq quota (about 100 requests per day per model on the free tier).
- To ship other papers, run `python scripts/build_demo_data.py --pdfs FOLDER` and commit `demo_data/`.
  It indexes with the cloud profile's models, which the hosted app has to search with.

### Hugging Face Spaces (needs a PRO subscription)

Hugging Face now charges for Docker Spaces, even on free CPU hardware. With a PRO account,
`python scripts/build_space.py --space YOUR_NAME/documind --set-groq-secret` builds and uploads a
Docker Space with the same `cloud` profile and the models baked into the image. It logs in with
`hf auth login` or `HF_TOKEN`.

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
scripts/build_demo_data.py  builds demo_data/, the library a public deployment ships with
scripts/build_space.py      packages the app for Hugging Face Spaces
profiles/cloud.env  settings for free CPU hosting (RAG_PROFILE=cloud)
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
