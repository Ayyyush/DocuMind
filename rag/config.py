"""Central configuration. Every tunable lives here and can be overridden from `.env`."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = PROJECT_ROOT / "profiles"


def _load_environment() -> None:
    """Fill os.environ from, in order of precedence:

    1. the real environment (including a host's secrets),
    2. profiles/<RAG_PROFILE>.env: committed defaults for one kind of deployment, e.g. "cloud"
       (small CPU models, demo mode),
    3. the local .env file.

    load_dotenv never overrides a variable that is already set, so loading in that order is enough.
    """
    env_file = PROJECT_ROOT / ".env"
    name = (os.getenv("RAG_PROFILE") or dotenv_values(env_file).get("RAG_PROFILE") or "").strip()
    if name:
        path = PROFILES_DIR / f"{name}.env"
        if not path.is_file():
            known = ", ".join(sorted(p.stem for p in PROFILES_DIR.glob("*.env")))
            raise ValueError(f"RAG_PROFILE={name!r} has no profiles/{name}.env (available: {known}).")
        load_dotenv(path)
    load_dotenv(env_file)


# Before anything reads the environment: the profile can set thread counts and the model cache.
_load_environment()

# Keep downloaded Hugging Face models (~3 GB) next to the project instead of the user profile on C:.
# Must run before sentence-transformers / huggingface_hub are imported anywhere.
os.environ.setdefault("HF_HOME", os.getenv("MODEL_CACHE_DIR") or str(PROJECT_ROOT / ".models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# The Xet download backend's CDN is unreachable on some networks ("CAS Client Error"); plain HTTP
# downloads are slower to start but resumable and work everywhere. Set HF_HUB_DISABLE_XET=0 to re-enable.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_choice(name: str, default: str, choices: tuple[str, ...] = ("auto", "fp16", "fp32")) -> str:
    value = _env(name, default).lower()
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)} (got {value!r}).")
    return value


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- LLM (Groq) ---------------------------------------------------------
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY", ""))
    # "main" writes answers/summaries, "fast" does routing, query rewriting, HyDE and metadata
    # extraction. Groq rate limits are per model (free tier: 100 requests/day each), so a separate,
    # smaller fast model halves the load on the main model and answers routing calls quicker.
    llm_main_model: str = field(default_factory=lambda: _env("LLM_MAIN_MODEL", "openai/gpt-oss-120b"))
    llm_fast_model: str = field(default_factory=lambda: _env("LLM_FAST_MODEL", "openai/gpt-oss-20b"))
    llm_main_reasoning: str = field(default_factory=lambda: _env("LLM_MAIN_REASONING", "medium"))
    llm_fast_reasoning: str = field(default_factory=lambda: _env("LLM_FAST_REASONING", "low"))

    # --- Local models ---------------------------------------------------------
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5"))
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"))
    chunker_model: str = field(
        default_factory=lambda: _env("CHUNKER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    # "auto" picks CUDA when available.
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))
    embed_batch_size: int = field(default_factory=lambda: _env_int("EMBED_BATCH_SIZE", 32))
    # GPU precision per model: auto | fp16 | fp32. "auto" benchmarks the GPU once at start-up, because
    # fp16 saves VRAM but is several times slower than fp32 on some cards (e.g. GTX 16xx).
    embedding_precision: str = field(default_factory=lambda: _env_choice("EMBEDDING_PRECISION", "auto"))
    reranker_precision: str = field(default_factory=lambda: _env_choice("RERANKER_PRECISION", "auto"))

    # --- Storage --------------------------------------------------------------
    # A relative DATA_DIR is relative to the project, not to wherever the app was started from.
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / _env("DATA_DIR", "data"))

    # --- Chunking -------------------------------------------------------------
    chunk_max_chars: int = field(default_factory=lambda: _env_int("CHUNK_MAX_CHARS", 1000))
    chunk_min_chars: int = field(default_factory=lambda: _env_int("CHUNK_MIN_CHARS", 200))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 150))
    semantic_threshold: float = field(default_factory=lambda: float(_env("SEMANTIC_THRESHOLD", "0.5")))

    # --- Ingestion ------------------------------------------------------------
    extract_metadata: bool = field(default_factory=lambda: _env_bool("EXTRACT_METADATA", True))

    # --- Retrieval ------------------------------------------------------------
    rerank_candidates: int = field(default_factory=lambda: _env_int("RERANK_CANDIDATES", 30))

    # --- Public hosting (all off by default; see scripts/build_space.py) ------
    # Demo mode tells visitors the library is shared and temporary, and locks pre-loaded documents.
    demo_mode: bool = field(default_factory=lambda: _env_bool("DEMO_MODE", False))
    # 0 = no limit (uploads then fall back to Streamlit's own 200 MB cap).
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 0))
    max_pdf_pages: int = field(default_factory=lambda: _env_int("MAX_PDF_PAGES", 0))
    max_library_docs: int = field(default_factory=lambda: _env_int("MAX_LIBRARY_DOCS", 0))

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "rag.db"

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"


def get_settings() -> Settings:
    return Settings()
