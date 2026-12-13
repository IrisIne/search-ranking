import numpy as np
from numba import njit


@njit(cache=True)
def standardize(prediction, sizes):
    out = np.empty(len(prediction))
    start = 0
    for size in sizes:
        values = prediction[start : start + size]
        out[start : start + size] = (values - values.mean()) / max(values.std(), 1e-8)
        start += size
    return out


def transform(prediction, kind, sizes):
    if kind == "probability":
        prediction = np.clip(prediction, 1e-8, 1 - 1e-8)
        prediction = np.log(prediction / (1 - prediction))
    return standardize(prediction.astype("float64"), sizes)
