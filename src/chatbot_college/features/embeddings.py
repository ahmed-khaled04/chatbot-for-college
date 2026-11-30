"""Sentence embeddings with on-disk caching."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def text_digest(texts):
    digest = hashlib.sha256()
    for text in texts:
        raw = text.encode("utf-8")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


@lru_cache(maxsize=2)
def encoder(model_name, revision):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, revision=revision, device=device())


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def embed(
    texts: list[str],
    cache_path: Path | None = None,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 256,
    revision: str | None = None,
) -> np.ndarray:
    """Encode in input order. Reuse only verified arrays for a pinned encoder."""
    revision = revision or (MODEL_REVISION if model_name == DEFAULT_MODEL else None)
    if cache_path is not None:
        manifest = cache_path.with_suffix(".manifest.json")
        signature = {
            "texts": text_digest(texts),
            "model": model_name,
            "revision": revision,
        }
        if revision and manifest.exists() and cache_path.exists():
            try:
                metadata = json.loads(manifest.read_text())
            except (ValueError, OSError):
                metadata = {}
            if isinstance(metadata, dict) and metadata.get("input") == signature:
                with cache_path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() == metadata.get(
                        "sha256"
                    ):
                        f.seek(0)
                        return np.load(f, allow_pickle=False)

    model = encoder(model_name, revision)
    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > batch_size,
        convert_to_numpy=True,
    ).astype(np.float32)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_path.parent, delete=False) as f:
            np.save(f, emb)
            tmp = Path(f.name)
        with tmp.open("rb") as f:
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        with NamedTemporaryFile(mode="w", dir=cache_path.parent, delete=False) as f:
            json.dump({"input": signature, "sha256": checksum}, f)
            meta_tmp = f.name
        tmp.replace(cache_path)
        os.replace(meta_tmp, manifest)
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
