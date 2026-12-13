import numpy as np
import pandas as pd
from metric import ndcg


def reference(y, p, groups, items):
    d = pd.DataFrame(dict(y=y, p=p, g=groups, i=items))
    vals = []
    for _, q in d.groupby("g"):
        if q.y.max() == 0:
            continue
        w = 1 / np.log2(np.arange(min(10, len(q))) + 2)
        got = (
            q.sort_values(["p", "i"], ascending=[False, True]).y.to_numpy()[:10] * w
        ).sum()
        ideal = (q.y.sort_values(ascending=False).to_numpy()[:10] * w).sum()
        vals.append(got / ideal)
    return np.mean(vals)


rng = np.random.default_rng(42)
sizes = rng.integers(1, 70, 200)
groups = np.repeat(np.arange(len(sizes)), sizes)
items = np.concatenate([np.array([f"{i:04d}" for i in range(sz)]) for sz in sizes])
y = rng.choice([0, 1, 3], len(groups), p=[0.97, 0.025, 0.005])
p = rng.integers(0, 20, len(groups)).astype(float)
got = ndcg(y, p, sizes)
expected = reference(y, p, groups, items)
assert np.isclose(got, expected, rtol=0, atol=1e-12), (got, expected)
assert (
    ndcg(
        np.array([0.0, 1.0, 3.0, 0.0]), np.array([0.0, 1.0, 3.0, 5.0]), np.array([3, 1])
    )
    == 1.0
)
assert np.isclose(
    ndcg(np.array([0.0, 1.0, 3.0]), np.ones(3), np.array([3])),
    reference([0, 1, 3], [1, 1, 1], [0, 0, 0], ["a", "b", "c"]),
)
print(
    "Exact NDCG verified against independent pandas reference, including ties, short queries and zero-action exclusions."
)
