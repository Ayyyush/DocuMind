"""Build demo_data/: the pre-indexed, locked sample library that public deployments ship with.

    python scripts/build_demo_data.py                    # index samples/*.pdf
    python scripts/build_demo_data.py --pdfs D:/papers   # index other PDFs

It indexes with the models of the "cloud" profile (profiles/cloud.env), which is what the hosted app
searches with, but runs on this machine's GPU if it has one. Titles, authors and summaries already
extracted by your local library (data/) are reused, so no Groq requests are spent on them.
Commit the result: hosts like Streamlit Community Cloud deploy only what is in the repository.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_DATA = ROOT / "demo_data"


def build_library(data_dir: Path, pdf_dir: Path, source_db: Path) -> list[str]:
    """Index the PDFs with the cloud profile's models, copy known metadata, and lock every document."""
    if data_dir.exists():
        shutil.rmtree(data_dir)
    os.environ.update(
        RAG_PROFILE="cloud",
        DATA_DIR=str(data_dir),
        DEVICE="auto",  # build on the local GPU; the vectors are the same as on CPU
        EMBEDDING_PRECISION="fp32",
        DEMO_MODE="false",
        MAX_LIBRARY_DOCS="0",
        MAX_PDF_PAGES="0",
    )
    sys.path.insert(0, str(ROOT))
    from rag import RAGEngine  # imported late: settings are read from the environment set above
    from rag.ingest import document_id

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs in {pdf_dir}")
    engine = RAGEngine()
    known = _known_metadata(source_db)
    for pdf in pdfs:
        data = pdf.read_bytes()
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


def library_titles(data_dir: Path) -> list[str]:
    db = sqlite3.connect(f"file:{data_dir / 'rag.db'}?mode=ro", uri=True)
    rows = db.execute("SELECT COALESCE(title, filename) FROM documents WHERE status = 'done' "
                      "ORDER BY added_at DESC").fetchall()
    db.close()
    return [r[0] for r in rows]


def _known_metadata(db_path: Path) -> dict[str, dict]:
    """Titles, authors and summaries already extracted by the local library."""
    if not db_path.exists():
        return {}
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdfs", type=Path, default=ROOT / "samples", help="PDFs for the demo library")
    args = parser.parse_args()
    print(f"Building {DEMO_DATA}")
    names = build_library(DEMO_DATA, args.pdfs.resolve(), ROOT / "data" / "rag.db")
    print(f"Built {len(names)} locked documents. Commit demo_data/ to ship them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
