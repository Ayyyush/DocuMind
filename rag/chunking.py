"""Text chunkers. Both work page-by-page so every chunk keeps an exact page number for citations."""
from __future__ import annotations

import re
from typing import Callable, Sequence

import numpy as np

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join words hyphenated across line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in _SENTENCE_SPLIT.split(flat) if s.strip()]


def recursive_split(
    text: str,
    max_chars: int,
    overlap: int,
    separators: Sequence[str] = ("\n\n", "\n", ". ", " ", ""),
) -> list[str]:
    """Split on the coarsest separator that works, then greedily pack pieces with overlap."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    sep = next((s for s in separators if s and s in text), "")
    pieces = text.split(sep) if sep else [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
    finer = separators[separators.index(sep) + 1 :] if sep in separators else ("",)

    atoms: list[str] = []
    for piece in pieces:
        if len(piece) > max_chars:
            atoms.extend(recursive_split(piece, max_chars, overlap, finer))
        elif piece.strip():
            atoms.append(piece.strip())

    chunks: list[str] = []
    current = ""
    for atom in atoms:
        candidate = f"{current}{sep}{atom}" if current else atom
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
        tail = current[-overlap:] if overlap and current else ""
        # Start the overlap tail on a word boundary.
        tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
        current = f"{tail}{sep}{atom}" if tail and len(tail) + len(atom) + len(sep) <= max_chars else atom
    if current:
        chunks.append(current)
    return chunks


def semantic_split(
    text: str,
    embed: Callable[[list[str]], np.ndarray],
    max_chars: int,
    min_chars: int,
    threshold: float,
) -> list[str]:
    """Group consecutive sentences while they stay on-topic.

    A topic shift (cosine similarity between neighbouring sentences below `threshold`) starts a new
    chunk, but only once the current chunk has at least `min_chars`, so we never emit one-sentence
    fragments. Chunks never exceed `max_chars`; oversized sentences (tables, references) are
    hard-split.
    """
    sentences: list[str] = []
    for sentence in split_sentences(text):
        if len(sentence) > max_chars:
            sentences.extend(recursive_split(sentence, max_chars, 0))
        else:
            sentences.append(sentence)
    if not sentences:
        return []
    if len(sentences) == 1:
        return sentences

    vectors = embed(sentences)
    similarities = np.sum(vectors[:-1] * vectors[1:], axis=1)  # vectors are L2-normalised

    chunks: list[str] = []
    current = [sentences[0]]
    size = len(sentences[0])
    for i in range(1, len(sentences)):
        sentence = sentences[i]
        too_big = size + 1 + len(sentence) > max_chars
        topic_shift = similarities[i - 1] < threshold and size >= min_chars
        if too_big or topic_shift:
            chunks.append(" ".join(current))
            current, size = [sentence], len(sentence)
        else:
            current.append(sentence)
            size += 1 + len(sentence)
    chunks.append(" ".join(current))

    # Fold a tiny trailing chunk into its predecessor when it fits.
    if len(chunks) > 1 and len(chunks[-1]) < min_chars and len(chunks[-2]) + len(chunks[-1]) + 1 <= max_chars:
        tail = chunks.pop()  # pop first: the list must shrink before we index its new last element
        chunks[-1] = f"{chunks[-1]} {tail}"
    return chunks
