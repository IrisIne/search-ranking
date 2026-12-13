import numpy as np
from numba import njit


@njit(cache=True)
def per_query_ndcg(y, pred, sizes):
    """Input is contiguous by search, with item_id lexicographically ascending."""
    out = np.full(len(sizes), np.nan)
    start = 0
    for j in range(len(sizes)):
        size = sizes[j]
        end = start + size
        yy = y[start:end]
        pp = pred[start:end]
        ideal = np.sort(yy)[::-1]
        idx = np.argsort(-pp, kind="mergesort")
        a = 0.0
        b = 0.0
        for k in range(min(10, size)):
            w = 1 / np.log2(k + 2.0)
            a += yy[idx[k]] * w
            b += ideal[k] * w
        if b > 0:
            out[j] = a / b
        start = end
    return out


def ndcg(y, p, sizes):
    return float(
        np.nanmean(
            per_query_ndcg(
                np.asarray(y, dtype=np.float64),
                np.asarray(p, dtype=np.float64),
                np.asarray(sizes, dtype=np.int64),
            )
        )
    )


def query_idcg(y, sizes):
    out = np.zeros(len(y))
    start = 0
    for size in sizes:
        end = start + size
        ideal = np.sort(y[start:end])[::-1][:10]
        v = np.sum(ideal / np.log2(np.arange(len(ideal)) + 2))
        out[start:end] = v
        start = end
    return out
