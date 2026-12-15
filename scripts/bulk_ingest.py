"""Ingest a whole folder of PDFs from the command line.

Resumable: files already in the library are recognised by content hash and skipped, so you can
stop it at any time (Ctrl+C) and run it again.

    python scripts/bulk_ingest.py "D:/papers" --recursive
    python scripts/bulk_ingest.py "D:/papers" --no-metadata --fast-chunking   # fastest
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import RAGEngine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="folder containing PDF files")
    parser.add_argument("--recursive", "-r", action="store_true", help="include sub-folders")
    parser.add_argument("--no-metadata", action="store_true",
                        help="skip the LLM title/author extraction (no API calls; avoids rate limits)")
    parser.add_argument("--fast-chunking", action="store_true",
                        help="fixed-size chunks instead of semantic chunking (about 2x faster)")
    parser.add_argument("--limit", type=int, default=0, help="stop after N new documents (0 = no limit)")
    args = parser.parse_args()

    if not args.folder.is_dir():
        parser.error(f"not a folder: {args.folder}")
    pattern = "**/*.pdf" if args.recursive else "*.pdf"
    files = sorted(p for p in args.folder.glob(pattern) if p.is_file())
    if not files:
        print("No PDF files found.")
        return 1

    engine = RAGEngine()
    print(f"Found {len(files)} PDFs. Library currently holds {engine.stats()['docs']} documents.")
    print(f"Device: {engine.models.device} | embeddings: {engine.settings.embedding_model}\n")

    added = skipped = failed = 0
    total_chunks = 0
    started = time.perf_counter()
    try:
        for i, path in enumerate(files, 1):
            result = engine.ingest(
                path.read_bytes(),
                path.name,
                semantic=not args.fast_chunking,
                extract_meta=False if args.no_metadata else None,
                source_path=str(path.resolve()),
            )
            tag = f"[{i}/{len(files)}]"
            if result.status == "added":
                added += 1
                total_chunks += result.chunks
                rate = result.chunks / result.seconds if result.seconds else 0
                print(f"{tag} added   {path.name}  ({result.pages} pages, {result.chunks} chunks, "
                      f"{result.seconds:.1f}s, {rate:.0f} chunks/s)")
            elif result.status == "duplicate":
                skipped += 1
                print(f"{tag} skipped {path.name}  ({result.message})")
            else:
                failed += 1
                print(f"{tag} FAILED  {path.name}  ({result.message})")
            if args.limit and added >= args.limit:
                break
    except KeyboardInterrupt:
        print("\nInterrupted. Progress so far is saved; re-run to continue.")

    elapsed = time.perf_counter() - started
    print(f"\nDone in {elapsed:.0f}s: {added} added ({total_chunks} chunks), {skipped} skipped, {failed} failed.")
    print(f"Library now holds {engine.stats()['docs']} documents / {engine.stats()['chunks']} chunks.")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
