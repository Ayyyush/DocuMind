"""Build (and optionally upload) a Hugging Face Space that hosts this app as a public demo.

Hugging Face now requires a PRO subscription for Docker Spaces, even on free CPU hardware. For a free
deployment, use Streamlit Community Cloud instead (see the README).

    python scripts/build_space.py                                  # build into build/space/
    python scripts/build_space.py --space YOUR_NAME/documind --set-groq-secret

The Space runs with RAG_PROFILE=cloud (profiles/cloud.env: small CPU models, demo mode) and ships the
pre-built library in demo_data/ (scripts/build_demo_data.py builds it if it's missing).
Uploading needs a Hugging Face token with write permission, in HF_TOKEN or saved by `hf auth login`.
--set-groq-secret copies GROQ_API_KEY from your .env into the Space's private secrets.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from build_demo_data import DEMO_DATA, build_library, library_titles  # noqa: E402

PROFILE = dotenv_values(ROOT / "profiles" / "cloud.env")
APP_DIR = "/home/user/app"  # Hugging Face runs Docker Spaces as user 1000; the repo lives here
FILES = ["app.py", "app_pages", "ui", "rag", "profiles", "requirements.txt"]


# ------------------------------------------------------------------------------- files
def dockerfile() -> str:
    torch_version = version("torch").split("+")[0]  # 2.14.1+cu126 -> 2.14.1
    return f"""FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR {APP_DIR}

# CPU-only PyTorch first (the default wheel bundles ~3 GB of CUDA libraries a CPU Space can't use);
# requirements.txt then finds torch=={torch_version} already installed.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch=={torch_version} --index-url https://download.pytorch.org/whl/cpu \\
 && pip install --no-cache-dir -r requirements.txt

ENV RAG_PROFILE=cloud HF_HOME={APP_DIR}/.models STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Bake the models into the image so a cold start doesn't download them again.
COPY --chown=user rag rag
COPY --chown=user profiles profiles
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

You can add your own PDFs (up to {PROFILE["MAX_PDF_PAGES"]} pages) on the Library page. They are
shared with other visitors and removed when the Space restarts.

This Space runs on CPU, so it uses smaller models (`{PROFILE["EMBEDDING_MODEL"]}` and
`{PROFILE["RERANKER_MODEL"]}`) than the GPU version (`bge-large-en-v1.5` and `bge-reranker-v2-m3`).
{code}"""


def write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")  # LF: the files run on Linux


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
                      delete_patterns=["app_pages/**", "ui/**", "rag/**", "profiles/**", "demo_data/**"])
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
    if not (DEMO_DATA / "rag.db").exists():
        print("demo_data/ is missing, so building it first:")
        build_library(DEMO_DATA, (ROOT / "samples").resolve(), ROOT / "data" / "rag.db")
    for name in [*FILES, "demo_data"]:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, out / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(src, out / name)
    write(out / "Dockerfile", dockerfile())
    docs = library_titles(DEMO_DATA)
    write(out / "README.md", readme(args.github_url, docs))
    print(f"Built the Space with {len(docs)} locked documents.")

    if args.space:
        upload(out, args.space, args.private, args.set_groq_secret)
    else:
        print("Not uploaded. Re-run with --space YOUR_NAME/SPACE_NAME to publish it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
