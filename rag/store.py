"""Persistent, incremental storage.

* SQLite holds the document registry, the chunk text, and an FTS5 index (BM25 keyword search).
* Chroma holds the chunk embeddings (HNSW vector index).

Both are append-only per document: adding a PDF never touches existing data, so ingest cost
depends only on the size of the new document, not on the size of the library.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import chromadb
import numpy as np

COLLECTION = "chunks"

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id        TEXT PRIMARY KEY,
    filename      TEXT NOT NULL,
    source_path   TEXT,
    size_bytes    INTEGER,
    pages         INTEGER DEFAULT 0,
    chunks        INTEGER DEFAULT 0,
    title         TEXT,
    authors       TEXT DEFAULT '[]',
    institutions  TEXT DEFAULT '[]',
    abstract      TEXT,
    header_text   TEXT,
    summary       TEXT,
    protected     INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'pending',
    added_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    rowid      INTEGER PRIMARY KEY,
    chunk_id   TEXT UNIQUE NOT NULL,
    doc_id     TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    page       INTEGER NOT NULL,
    position   INTEGER NOT NULL,
    is_header  INTEGER NOT NULL DEFAULT 0,
    text       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id, position);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='rowid', tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
END;
"""

# Words that only add noise to an OR-ed keyword query.
_STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in into
    is it its me my of on or our over so than that the their them then there these they this those to
    up us was we were what when where which while who whom why will with would you your about tell
    explain describe please paper document""".split()
)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    position: int
    text: str
    is_header: bool = False
    filename: str = ""


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    pages: int
    chunks: int
    status: str
    added_at: str
    source_path: str | None = None
    size_bytes: int | None = None
    title: str | None = None
    authors: list[str] = field(default_factory=list)
    institutions: list[str] = field(default_factory=list)
    abstract: str | None = None
    header_text: str | None = None
    summary: str | None = None
    protected: bool = False  # locked against deletion (e.g. the pre-loaded documents of a public demo)

    @property
    def display_name(self) -> str:
        return self.title or self.filename


def fts_query(text: str) -> str | None:
    """Turn free text into a safe FTS5 OR-query (user text must never reach MATCH unescaped)."""
    terms = []
    for token in re.findall(r"\w+", text.lower()):
        if len(token) > 1 and token not in _STOPWORDS and token not in terms:
            terms.append(token)
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms[:32])


class Store:
    def __init__(self, sqlite_path: Path, chroma_dir: Path, embedding_model: str):
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        chroma_dir.mkdir(parents=True, exist_ok=True)
        # Streamlit serves sessions from several threads; one lock serialises all DB access.
        self._lock = threading.RLock()
        self._db = sqlite3.connect(sqlite_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        self._migrate()

        self._chroma = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = self._chroma.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine", "embedding_model": embedding_model}
        )
        stored_model = (self._collection.metadata or {}).get("embedding_model")
        if stored_model and stored_model != embedding_model:
            raise RuntimeError(
                f"The vector index was built with '{stored_model}' but EMBEDDING_MODEL is "
                f"'{embedding_model}'. Restore the setting, or delete the data/ folder and re-ingest."
            )
        self._max_batch = self._chroma.get_max_batch_size()
        self.cleanup_incomplete()

    def _migrate(self) -> None:
        """Add columns introduced after a database was created, so existing libraries keep working."""
        with self._lock, self._db:
            columns = {row[1] for row in self._db.execute("PRAGMA table_info(documents)")}
            if "protected" not in columns:
                self._db.execute("ALTER TABLE documents ADD COLUMN protected INTEGER NOT NULL DEFAULT 0")

    # ------------------------------------------------------------- documents
    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return _to_record(row) if row else None

    def list_documents(self, status: str = "done") -> list[DocumentRecord]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM documents WHERE status = ? ORDER BY added_at DESC", (status,)
            ).fetchall()
        return [_to_record(r) for r in rows]

    def get_documents(self, doc_ids: Iterable[str]) -> dict[str, DocumentRecord]:
        ids = list(dict.fromkeys(doc_ids))
        if not ids:
            return {}
        with self._lock:
            rows = self._db.execute(
                f"SELECT * FROM documents WHERE doc_id IN ({_marks(ids)})", ids
            ).fetchall()
        return {r["doc_id"]: _to_record(r) for r in rows}

    def search_documents(self, term: str, limit: int = 50) -> list[DocumentRecord]:
        """Find documents by filename, title or author (for pickers over large libraries)."""
        pattern = f"%{term.strip()}%"
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM documents WHERE status = 'done' AND "
                "(filename LIKE ? OR title LIKE ? OR authors LIKE ?) ORDER BY added_at DESC LIMIT ?",
                (pattern, pattern, pattern, limit),
            ).fetchall()
        return [_to_record(r) for r in rows]

    def stats(self) -> dict:
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) AS docs, COALESCE(SUM(pages),0) AS pages, COALESCE(SUM(chunks),0) AS chunks "
                "FROM documents WHERE status = 'done'"
            ).fetchone()
        return dict(row)

    def begin_document(self, doc_id: str, filename: str, source_path: str | None, size_bytes: int) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO documents (doc_id, filename, source_path, size_bytes, status, added_at) "
                "VALUES (?, ?, ?, ?, 'pending', ?)",
                (doc_id, filename, source_path, size_bytes, datetime.now().strftime("%Y-%m-%d %H:%M")),
            )

    def update_document(self, doc_id: str, **fields) -> None:
        allowed = {
            "pages", "chunks", "title", "authors", "institutions", "abstract", "header_text", "summary", "status",
            "protected",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unknown document fields: {unknown}")
        for key in ("authors", "institutions"):
            if key in fields:
                fields[key] = json.dumps(fields[key] or [])
        if not fields:
            return
        assignments = ", ".join(f"{k} = ?" for k in fields)
        with self._lock, self._db:
            self._db.execute(f"UPDATE documents SET {assignments} WHERE doc_id = ?", [*fields.values(), doc_id])

    def delete_document(self, doc_id: str, force: bool = False) -> None:
        """Remove a document from every index. Protected documents need `force=True`."""
        with self._lock:
            doc = self.get_document(doc_id)
            if doc and doc.protected and not force:
                raise PermissionError(f"'{doc.display_name}' is locked and can't be deleted.")
            self._collection.delete(where={"doc_id": doc_id})
            with self._db:
                # ON DELETE CASCADE removes chunks; the trigger keeps FTS in sync.
                self._db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def cleanup_incomplete(self) -> int:
        """Remove documents left half-written by a crash or interrupted ingest."""
        with self._lock:
            ids = [r[0] for r in self._db.execute("SELECT doc_id FROM documents WHERE status = 'pending'")]
        for doc_id in ids:
            self.delete_document(doc_id, force=True)
        return len(ids)

    # ---------------------------------------------------------------- chunks
    def add_chunks(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        with self._lock:
            with self._db:
                self._db.executemany(
                    "INSERT INTO chunks (chunk_id, doc_id, page, position, is_header, text) VALUES (?, ?, ?, ?, ?, ?)",
                    [(c.chunk_id, c.doc_id, c.page, c.position, int(c.is_header), c.text) for c in chunks],
                )
            for start in range(0, len(chunks), self._max_batch):
                batch = chunks[start : start + self._max_batch]
                self._collection.add(
                    ids=[c.chunk_id for c in batch],
                    embeddings=embeddings[start : start + len(batch)].tolist(),
                    metadatas=[
                        {"doc_id": c.doc_id, "page": c.page, "is_header": bool(c.is_header)} for c in batch
                    ],
                )

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return {}
        with self._lock:
            rows = self._db.execute(
                f"SELECT c.*, d.filename FROM chunks c JOIN documents d USING (doc_id) "
                f"WHERE c.chunk_id IN ({_marks(ids)})",
                ids,
            ).fetchall()
        return {r["chunk_id"]: _to_chunk(r) for r in rows}

    def document_chunks(self, doc_id: str) -> list[Chunk]:
        with self._lock:
            rows = self._db.execute(
                "SELECT c.*, d.filename FROM chunks c JOIN documents d USING (doc_id) "
                "WHERE c.doc_id = ? ORDER BY c.position",
                (doc_id,),
            ).fetchall()
        return [_to_chunk(r) for r in rows]

    # ---------------------------------------------------------------- search
    def keyword_search(
        self, query: str, k: int, doc_ids: Sequence[str] | None = None, headers_only: bool = False
    ) -> list[str]:
        """BM25 keyword search over chunk text. Returns chunk ids, best first."""
        match = fts_query(query)
        if not match:
            return []
        sql = (
            "SELECT c.chunk_id FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid "
            "JOIN documents d ON d.doc_id = c.doc_id "
            "WHERE chunks_fts MATCH ? AND d.status = 'done'"
        )
        params: list = [match]
        if doc_ids:
            sql += f" AND c.doc_id IN ({_marks(doc_ids)})"
            params.extend(doc_ids)
        if headers_only:
            sql += " AND c.is_header = 1"
        sql += " ORDER BY bm25(chunks_fts) LIMIT ?"
        params.append(k)
        with self._lock:
            return [r[0] for r in self._db.execute(sql, params)]

    def vector_search(
        self, embedding: np.ndarray, k: int, doc_ids: Sequence[str] | None = None
    ) -> tuple[list[str], np.ndarray]:
        """Nearest neighbours by cosine similarity. Returns (chunk ids, their embeddings)."""
        if self._collection.count() == 0:
            return [], np.empty((0, len(embedding)))
        where = None
        if doc_ids:
            where = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": list(doc_ids)}}
        with self._lock:
            result = self._collection.query(
                query_embeddings=[embedding.tolist()],
                n_results=k,
                where=where,
                include=["embeddings"],
            )
        ids = result["ids"][0]
        embeddings = np.asarray(result["embeddings"][0], dtype=np.float32) if ids else np.empty((0, len(embedding)))
        return ids, embeddings

    def vector_count(self) -> int:
        return self._collection.count()

    def close(self) -> None:
        """Fold the write-ahead log into rag.db and close it, so the folder can be copied as-is."""
        with self._lock:
            self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._db.close()


def _marks(values: Sequence) -> str:
    return ",".join("?" * len(values))


def _to_chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        page=row["page"],
        position=row["position"],
        text=row["text"],
        is_header=bool(row["is_header"]),
        filename=row["filename"],
    )


def _to_record(row: sqlite3.Row) -> DocumentRecord:
    data = dict(row)
    data["authors"] = json.loads(data.get("authors") or "[]")
    data["institutions"] = json.loads(data.get("institutions") or "[]")
    data["protected"] = bool(data.get("protected", 0))
    return DocumentRecord(**data)
