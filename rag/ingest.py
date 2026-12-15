"""PDF ingestion: hash → dedupe → parse → chunk → embed (batched) → append to the indexes."""
from __future__ import annotations

import hashlib
import io
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from pypdf import PdfReader

from .chunking import clean_text, recursive_split, semantic_split
from .config import Settings
from .llm import LLM, describe_error
from .models import Models
from .store import Chunk, Store

ProgressFn = Callable[[float, str], None]

_METADATA_PROMPT = """Extract bibliographic metadata from the first pages of a document.
Return a JSON object with exactly these keys:
- "title": the document title (string, or null if none)
- "authors": author names (array of strings, empty if none)
- "institutions": affiliations / organisations (array of strings, empty if none)
- "abstract": the abstract or executive summary verbatim if present (string, or null)

Use only what is written in the text. Do not invent anything.

TEXT:
{text}"""


@dataclass
class IngestResult:
    doc_id: str
    filename: str
    status: str  # "added" | "duplicate" | "failed"
    pages: int = 0
    chunks: int = 0
    seconds: float = 0.0
    title: str | None = None
    authors: list[str] | None = None
    message: str = ""


def document_id(data: bytes) -> str:
    """Content hash, so the same PDF is recognised whatever it is called or wherever it lives."""
    return hashlib.sha256(data).hexdigest()[:24]


def read_pages(data: bytes) -> list[str]:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise ValueError("PDF is password-protected.") from exc
    return [clean_text(page.extract_text() or "") for page in reader.pages]


def chunk_pages(
    pages: list[str], doc_id: str, settings: Settings, models: Models | None, semantic: bool
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_index, text in enumerate(pages):
        if not text:
            continue
        if semantic and models is not None:
            pieces = semantic_split(
                text,
                models.embed_sentences,
                max_chars=settings.chunk_max_chars,
                min_chars=settings.chunk_min_chars,
                threshold=settings.semantic_threshold,
            )
        else:
            pieces = recursive_split(text, settings.chunk_max_chars, settings.chunk_overlap)
        for piece in pieces:
            if len(piece) < 20:  # page numbers, running headers, stray symbols
                continue
            position = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}-{position:05d}",
                    doc_id=doc_id,
                    page=page_index + 1,  # 1-based, as humans count pages
                    position=position,
                    text=piece,
                    is_header=page_index == 0,
                )
            )
    return chunks


def extract_metadata(llm: LLM, pages: list[str]) -> dict:
    header = "\n\n".join(pages[:2])[:6000]
    if not header.strip():
        return {}
    data = llm.complete_json(_METADATA_PROMPT.format(text=header), tier="fast")
    as_list = lambda v: [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []  # noqa: E731
    as_str = lambda v: str(v).strip() if isinstance(v, str) and v.strip() else None  # noqa: E731
    return {
        "title": as_str(data.get("title")),
        "authors": as_list(data.get("authors")),
        "institutions": as_list(data.get("institutions")),
        "abstract": as_str(data.get("abstract")),
    }


def ingest_pdf(
    data: bytes,
    filename: str,
    *,
    store: Store,
    models: Models,
    llm: LLM | None,
    settings: Settings,
    semantic: bool = True,
    extract_meta: bool | None = None,
    source_path: str | None = None,
    on_progress: ProgressFn | None = None,
) -> IngestResult:
    started = time.perf_counter()
    progress = on_progress or (lambda _f, _m: None)
    extract_meta = settings.extract_metadata if extract_meta is None else extract_meta

    doc_id = document_id(data)
    existing = store.get_document(doc_id)
    if existing and existing.status == "done":
        return IngestResult(doc_id, filename, "duplicate", existing.pages, existing.chunks,
                            message=f"Already in the library as '{existing.filename}'.")
    if existing:  # leftover from an interrupted ingest
        store.delete_document(doc_id, force=True)
    if settings.max_library_docs and store.stats()["docs"] >= settings.max_library_docs:
        return IngestResult(doc_id, filename, "failed",
                            message=f"The library is full ({settings.max_library_docs} documents).")

    progress(0.05, "Reading PDF")
    try:
        pages = read_pages(data)
    except Exception as exc:  # noqa: BLE001
        return IngestResult(doc_id, filename, "failed", message=f"Could not read PDF: {exc}")
    if settings.max_pdf_pages and len(pages) > settings.max_pdf_pages:
        return IngestResult(doc_id, filename, "failed", len(pages),
                            message=f"It has {len(pages)} pages; the limit is {settings.max_pdf_pages}.")
    if not any(pages):
        return IngestResult(doc_id, filename, "failed", len(pages),
                            message="No extractable text (scanned PDF? OCR it first).")

    store.begin_document(doc_id, filename, source_path, len(data))
    try:
        progress(0.15, f"Chunking {len(pages)} pages")
        chunks = chunk_pages(pages, doc_id, settings, models, semantic)
        if not chunks:
            raise ValueError("No usable text chunks were produced.")

        # Embed in slices so the progress bar moves on large documents.
        vectors = []
        step = max(settings.embed_batch_size * 4, 64)
        for start in range(0, len(chunks), step):
            progress(0.25 + 0.55 * start / len(chunks), f"Embedding chunks {start + 1}-{min(start + step, len(chunks))} of {len(chunks)}")
            vectors.append(models.embed_passages([c.text for c in chunks[start : start + step]]))
        store.add_chunks(chunks, np.vstack(vectors))

        meta: dict = {}
        if extract_meta and llm is not None:
            progress(0.85, "Extracting title and authors")
            try:
                meta = extract_metadata(llm, pages)
            except Exception as exc:  # noqa: BLE001 - metadata is a nice-to-have, never fatal
                meta = {}
                progress(0.9, f"Metadata extraction skipped: {describe_error(exc)}")

        store.update_document(
            doc_id,
            pages=len(pages),
            chunks=len(chunks),
            header_text="\n\n".join(pages[:2])[:3000],
            status="done",
            **meta,
        )
    except Exception as exc:  # noqa: BLE001
        store.delete_document(doc_id, force=True)
        return IngestResult(doc_id, filename, "failed", len(pages), message=str(exc))

    progress(1.0, "Done")
    return IngestResult(
        doc_id,
        filename,
        "added",
        pages=len(pages),
        chunks=len(chunks),
        seconds=time.perf_counter() - started,
        title=meta.get("title"),
        authors=meta.get("authors"),
    )
