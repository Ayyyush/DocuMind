"""Local neural models. Each loads lazily, so memory is only spent when needed.

Precision is chosen per model. fp16 halves VRAM, but some GPUs (e.g. the GTX 16xx series) run fp16
math several times *slower* than fp32, so in "auto" mode a short benchmark decides.
"""
from __future__ import annotations

import threading
import time
from functools import cached_property
from typing import Callable, Sequence, TypeVar

import numpy as np

from .config import Settings

# BGE English v1.5 retrieval models expect this prefix on short queries (not on passages).
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# Below this much VRAM, the embedder and re-ranker do not both fit in fp32 (~3.6 GB of weights).
_FP32_BOTH_MIN_VRAM_GB = 6.0

T = TypeVar("T")


def fp16_is_fast(device: str) -> bool:
    """True if fp16 matrix multiplies are clearly faster than fp32 on this GPU (~0.1 s to measure)."""
    import torch

    def seconds(dtype) -> float:
        a = torch.randn(2048, 2048, device=device, dtype=dtype)
        for _ in range(2):
            a @ a
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(5):
            a @ a
        torch.cuda.synchronize(device)
        return time.perf_counter() - start

    try:
        return seconds(torch.float16) < 0.8 * seconds(torch.float32)
    except Exception:  # noqa: BLE001 - when in doubt, use the safe choice (fp32 math)
        return False
    finally:
        torch.cuda.empty_cache()


def _load(loader: Callable[..., T], name: str, **kwargs) -> T:
    """Load from the local cache without touching the network; download only if it is missing."""
    try:
        return loader(name, local_files_only=True, **kwargs)
    except OSError:
        return loader(name, **kwargs)


class Models:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = settings.resolved_device()
        self._lock = threading.Lock()
        self._embedder = None
        self._reranker = None
        self._chunker = None

    # --------------------------------------------------------------- precision
    @cached_property
    def precision(self) -> dict[str, str]:
        """{"embedding": "fp16"|"fp32", "reranker": ...}; only meaningful on CUDA."""
        if not self.device.startswith("cuda"):
            return {"embedding": "fp32", "reranker": "fp32"}
        wanted = {"embedding": self.settings.embedding_precision, "reranker": self.settings.reranker_precision}
        if "auto" in wanted.values():
            import torch

            if fp16_is_fast(self.device):
                auto = {"embedding": "fp16", "reranker": "fp16"}
            else:
                # The re-ranker runs on every question, so it gets fast fp32. The embedder too, if both fit.
                vram_gb = torch.cuda.get_device_properties(torch.device(self.device)).total_memory / 2**30
                auto = {"embedding": "fp32" if vram_gb >= _FP32_BOTH_MIN_VRAM_GB else "fp16", "reranker": "fp32"}
            wanted = {k: auto[k] if v == "auto" else v for k, v in wanted.items()}
        return wanted

    def _model_kwargs(self, which: str) -> dict:
        if not self.device.startswith("cuda"):
            return {}
        import torch

        return {"torch_dtype": torch.float16 if self.precision[which] == "fp16" else torch.float32}

    # ----------------------------------------------------------------- loaders
    @property
    def embedder(self):
        with self._lock:
            if self._embedder is None:
                from sentence_transformers import SentenceTransformer

                self._embedder = _load(
                    SentenceTransformer, self.settings.embedding_model,
                    device=self.device, model_kwargs=self._model_kwargs("embedding"),
                )
            return self._embedder

    @property
    def reranker(self):
        with self._lock:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder

                self._reranker = _load(
                    CrossEncoder, self.settings.reranker_model,
                    device=self.device, max_length=512, model_kwargs=self._model_kwargs("reranker"),
                )
            return self._reranker

    @property
    def chunker(self):
        with self._lock:
            if self._chunker is None:
                from sentence_transformers import SentenceTransformer

                # Small (22M parameters): fp32 everywhere.
                self._chunker = _load(SentenceTransformer, self.settings.chunker_model, device=self.device)
            return self._chunker

    def warm_up(self) -> None:
        _ = self.embedder, self.reranker, self.chunker

    # --------------------------------------------------------------- inference
    def embed_passages(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        vectors = self.embedder.encode(
            list(texts),
            batch_size=batch_size or self.settings.embed_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def embed_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Short questions get the BGE instruction prefix; long texts (HyDE passages) do not."""
        prefix = _BGE_QUERY_PREFIX if "bge" in self.settings.embedding_model.lower() else ""
        texts = [q if len(q) > 300 else prefix + q for q in queries]
        return self.embed_passages(texts)

    @property
    def embedding_dim(self) -> int:
        return self.embedder.get_sentence_embedding_dimension()

    def rerank(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.empty(0, dtype=np.float32)
        import torch

        # Always map to 0-1 probabilities: BGE re-rankers apply a sigmoid themselves, but others (e.g. the
        # ms-marco MiniLM used on CPU) return raw logits, which would break the relevance labels.
        scores = self.reranker.predict(
            [(query, p) for p in passages], batch_size=16, show_progress_bar=False, convert_to_numpy=True,
            activation_fn=torch.nn.Sigmoid(),
        )
        return np.asarray(scores, dtype=np.float32)

    def embed_sentences(self, sentences: Sequence[str]) -> np.ndarray:
        return self.chunker.encode(
            list(sentences), batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
