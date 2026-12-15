"""Build (and optionally upload) a Hugging Face Space that hosts this app as a public demo.

The Space runs on free CPU hardware, so it uses small, fast models (set below), and ships with a
pre-built, locked library so visitors can ask questions immediately:

    python scripts/build_space.py                                  # build into build/space/
    python scripts/build_space.py --space YOUR_NAME/documind       # build and upload
    python scripts/build_space.py --space YOUR_NAME/documind --set-groq-secret

Uploading needs a Hugging Face access token with write permission, in the HF_TOKEN environment
variable or saved by `hf auth login`. --set-groq-secret copies GROQ_API_KEY from your .env into the
Space's private secrets; otherwise add it yourself under the Space's Settings -> Secrets.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Settings for the Space (free "CPU Basic": 2 vCPU, 16 GB RAM, no GPU). On 2 CPU threads the
# laptop models take ~24 s (re-ranker) and ~5 s (embeddings) per question; these take ~1 s each.
SPACE_ENV = {
    "DEMO_MODE": "true",
    "DEVICE": "cpu",
    "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
    "RERANKER_MODEL": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "RERANK_CANDIDATES": "20",
    "MAX_UPLOAD_MB": "15",
    "MAX_PDF_PAGES": "40",
    "MAX_LIBRARY_DOCS": "30",
    # Torch would otherwise start one thread per *host* core and thrash the 2 vCPUs it gets.
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "TOKENIZERS_PARALLELISM": "false",
}
APP_DIR = "/home/user/app"  # Hugging Face runs Docker Spaces as user 1000; the repo lives here
CODE = ["app.py", "app_pages", "ui", "rag"]
PACKAGES = ["sentence-transformers", "chromadb", "pypdf", "groq", "streamlit", "python-dotenv", "pandas", "numpy"]


# ------------------------------------------------------------------------------- files
def dockerfile() -> str:
    env = "\n".join(f"    {k}={v} \\" for k, v in SPACE_ENV.items())
    return f"""FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR {APP_DIR}

# CPU-only PyTorch (the default wheel bundles ~3 GB of CUDA libraries a CPU Space can't use).
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch=={_base_version("torch")} --index-url https://download.pytorch.org/whl/cpu \\
 && pip install --no-cache-dir -r requirements.txt

ENV {env.strip().rstrip(" \\")} \\
    DATA_DIR={APP_DIR}/demo_data \\
    HF_HOME={APP_DIR}/.models \\
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Bake the models into the image so a cold start doesn't download them again.
COPY --chown=user rag rag
RUN python -c "from rag.config import get_settings; from rag.models import Models; Models(get_settings()).warm_up()"

COPY --chown=user . .
EXPOSE 7860
# XSRF protection blocks file uploads inside the Hugging Face iframe (its cookies are third-party
# there). The demo has no accounts or private data for a cross-site request to abuse.
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", \\
     "--server.headless=true", "--server.enableXsrfProtection=false"]
"""


def readme(github_url: str | None, docs: list[str]) -> str:
    code = f"\nSource code: {github_url}\n" if github_url else ""
    papers = "\n".join(f"- {d}" for d in docs)
    return f"""---
title: DocuMind
emoji: 📚
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Ask questions across PDFs and get answers with citations
---

# DocuMind: multi-document RAG

Ask questions across a library of PDFs and get answers that cite the page they came from.

- Hybrid retrieval: dense vectors (BGE in Chroma, with MMR) plus BM25 keyword search (SQLite FTS5),
  fused with Reciprocal Rank Fusion and re-ranked by a cross-encoder
- Query planning rewrites follow-up questions, and adds multi-query and HyDE searches
- Answers by `openai/gpt-oss-120b` on Groq, with `gpt-oss-20b` for planning and as a fallback

The demo comes with:
{papers}

You can add your own PDFs (up to {SPACE_ENV["MAX_PDF_PAGES"]} pages) on the Library page. They are
shared with other visitors and removed when the Space restarts.

This Space runs on free CPU hardware, so it uses smaller models (`{SPACE_ENV["EMBEDDING_MODEL"]}` and
`{SPACE_ENV["RERANKER_MODEL"]}`) than the GPU version (`bge-large-en-v1.5` and `bge-reranker-v2-m3`).
{code}"""


def requirements() -> str:
    return "\n".join(f"{p}=={version(p)}" for p in PACKAGES) + "\n"


def _base_version(package: str) -> str:
    return version(package).split("+")[0]  # 2.14.1+cu126 -> 2.14.1


def write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")  # LF: the files run on Linux


# ------------------------------------------------------------------------------ library
def build_library(out: Path, pdf_dir: Path, source_db: Path) -> list[str]:
    """Index the PDFs with the Space's models, copy known metadata, and lock every document."""
    data_dir = out / "demo_data"
    os.environ.update({k: v for k, v in SPACE_ENV.items() if k != "DEVICE"})  # build on the local GPU
    os.environ.update(DATA_DIR=str(data_dir), EMBEDDING_PRECISION="fp32", DEMO_MODE="false")

    from rag import RAGEngine  # imported late: settings are read from the environment above

    engine = RAGEngine()
    known = _known_metadata(source_db)
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs in {pdf_dir}")
    for pdf in pdfs:
        data = pdf.read_bytes()
        from rag.ingest import document_id

        meta = known.get(document_id(data))
        result = engine.ingest(data, pdf.name, extract_meta=meta is None and engine.llm_ready)
        if result.status != "added":
            raise SystemExit(f"{pdf.name}: {result.status} ({result.message})")
        engine.store.update_document(result.doc_id, protected=True, **(meta or {}))
        print(f"  indexed {pdf.name}: {result.pages} pages, {result.chunks} passages"
              + (" (metadata reused)" if meta else ""))
    names = [d.display_name for d in engine.list_documents()]
    engine.store.close()
    return names


def _known_metadata(db_path: Path) -> dict[str, dict]:
    """Titles, authors and summaries already extracted by the local library (saves Groq calls)."""
    if not db_path.exists():
        return {}
    import json

    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    rows = db.execute("SELECT * FROM documents WHERE status = 'done'").fetchall()
    db.close()
    return {
        r["doc_id"]: {
            "title": r["title"],
            "authors": json.loads(r["authors"] or "[]"),
            "institutions": json.loads(r["institutions"] or "[]"),
            "abstract": r["abstract"],
            "summary": r["summary"],
        }
        for r in rows
    }


# ------------------------------------------------------------------------------- upload
def hf_token() -> str | None:
    """HF_TOKEN, or the token `hf auth login` saved (read directly: this project moves HF_HOME)."""
    if os.getenv("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    path = Path(os.getenv("HF_TOKEN_PATH") or Path.home() / ".cache" / "huggingface" / "token")
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


def upload(out: Path, space: str, private: bool, set_groq_secret: bool) -> None:
    from huggingface_hub import HfApi

    token = hf_token()
    if not token:
        raise SystemExit("No Hugging Face token. Run `hf auth login` or set HF_TOKEN, then try again.")
    api = HfApi(token=token)
    url = api.create_repo(space, repo_type="space", space_sdk="docker", private=private, exist_ok=True)
    print(f"Uploading to {url} …")
    api.upload_folder(folder_path=str(out), repo_id=space, repo_type="space",
                      commit_message="Deploy DocuMind demo",
                      # drop files a previous deploy left behind in the folders this script owns
                      delete_patterns=["app_pages/**", "ui/**", "rag/**", "demo_data/**"])
    if set_groq_secret:
        from rag.config import get_settings

        key = get_settings().groq_api_key
        if not key:
            raise SystemExit("GROQ_API_KEY is not set in .env, so the secret was not added.")
        api.add_space_secret(space, "GROQ_API_KEY", key)
        print("Added GROQ_API_KEY to the Space's secrets.")
    print(f"Done. The Space builds for a few minutes, then runs at {url}")


# --------------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "space", help="output folder")
    parser.add_argument("--pdfs", type=Path, default=ROOT / "samples", help="PDFs for the demo library")
    parser.add_argument("--github-url", help="link to the source code, shown on the Space page")
    parser.add_argument("--space", help="upload to this Space, e.g. YOUR_NAME/documind")
    parser.add_argument("--private", action="store_true", help="create the Space as private")
    parser.add_argument("--set-groq-secret", action="store_true",
                        help="copy GROQ_API_KEY from .env into the Space's secrets")
    args = parser.parse_args()

    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    print(f"Building the Space in {out}")
    for name in CODE:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, out / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(src, out / name)
    write(out / "requirements.txt", requirements())
    write(out / "Dockerfile", dockerfile())
    docs = build_library(out, args.pdfs.resolve(), ROOT / "data" / "rag.db")
    write(out / "README.md", readme(args.github_url, docs))
    print(f"Built {len(docs)} locked documents.")

    if args.space:
        upload(out, args.space, args.private, args.set_groq_secret)
    else:
        print("Not uploaded. Re-run with --space YOUR_NAME/SPACE_NAME to publish it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
