"""Exact cosine top-k search with torch (replaces FAISS).

FAISS and torch ship separate libomp copies on macOS, which crashes a process
that uses both. 140k x 384 vectors are small enough for brute-force matmul.
"""

from __future__ import annotations

import numpy as np
import torch


def topk_cosine(
    queries: np.ndarray,
    corpus: np.ndarray,
    k: int = 10,
    batch_size: int = 4096,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """For L2-normalised vectors, return (sims, idx), each shaped (n_queries, k).

    CPU is the default: benchmarked ~24s for 140k x 140k on M-series vs ~200s on MPS.
    """
    dev = device
    c = torch.from_numpy(np.ascontiguousarray(corpus, dtype=np.float32)).to(dev)
    k = min(k, len(corpus))
    sims, idx = [], []
    for start in range(0, len(queries), batch_size):
        q = torch.from_numpy(
            np.ascontiguousarray(queries[start : start + batch_size], dtype=np.float32)
        ).to(dev)
        s, i = torch.topk(q @ c.T, k, dim=1)
        sims.append(s.cpu().numpy())
        idx.append(i.cpu().numpy())
    return np.concatenate(sims), np.concatenate(idx)
