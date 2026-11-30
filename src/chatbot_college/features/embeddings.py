"""Sentence embeddings with on-disk caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def embed(
    texts: list[str],
    cache_path: Path | None = None,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 256,
) -> np.ndarray:
    """L2-normalised float32 embeddings (cosine sim = dot product).

    If `cache_path` exists and has the same number of rows it is loaded instead.
    """
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        if len(cached) == len(texts):
            return cached

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device())
    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, emb)
    return emb


def align_embeddings(
    subset: pd.DataFrame, full: pd.DataFrame, emb_full: np.ndarray
) -> np.ndarray:
    """Rows of `emb_full` (aligned with `full`) matching `subset` on (source, source_id)."""
    key = ["source", "source_id"]
    pos = full[key].astype(str).assign(_pos=np.arange(len(full)))
    m = subset[key].astype(str).merge(pos, on=key, how="left", validate="one_to_one")
    if m["_pos"].isna().any():
        raise KeyError(f"{m['_pos'].isna().sum()} rows of subset not found in full")
    return emb_full[m["_pos"].to_numpy(dtype=int)]
