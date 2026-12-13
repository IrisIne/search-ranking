from pathlib import Path
import gc
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from features import tokenize, SUFFIX

R = Path(__file__).resolve().parent


def stem_tokens(s):
    return [SUFFIX.sub("", w) if len(w) > 4 else w for w in tokenize(s)]


def build():
    a = pd.read_pickle(R / "train.pkl")[["query", "title", "search_id"]].fillna("")
    b = pd.read_pickle(R / "test.pkl")[["query", "title", "search_id"]].fillna("")
    n = len(a)
    d = pd.concat([a, b], ignore_index=True)
    del a, b
    gc.collect()
    qi, qs = pd.factorize(d["query"], sort=False)
    ti, ts = pd.factorize(d.title, sort=False)
    features = {}
    specs = [
        (
            "tfidf_word",
            dict(
                ngram_range=(1, 2),
                min_df=3,
                max_features=220000,
                token_pattern=r"(?u)\b\w+\b",
            ),
        ),
        (
            "tfidf_stem",
            dict(
                ngram_range=(1, 2),
                min_df=3,
                max_features=180000,
                tokenizer=stem_tokens,
                token_pattern=None,
            ),
        ),
        (
            "tfidf_char",
            dict(
                analyzer="char_wb", ngram_range=(3, 4), min_df=10, max_features=180000
            ),
        ),
    ]
    for name, kw in specs:
        start = time.time()
        print("fitting", name, len(ts), "titles", flush=True)
        vectorizer = TfidfVectorizer(dtype=np.float32, sublinear_tf=True, **kw)
        tm = vectorizer.fit_transform(ts)
        qm = vectorizer.transform(qs)
        out = np.zeros(len(d), dtype=np.float32)
        for st in range(0, len(d), 25000):
            en = min(st + 25000, len(d))
            out[st:en] = np.asarray(
                tm[ti[st:en]].multiply(qm[qi[st:en]]).sum(axis=1)
            ).ravel()
        features[name] = out
        print(
            "finished",
            name,
            "vocab",
            len(vectorizer.vocabulary_),
            "seconds",
            round(time.time() - start),
            flush=True,
        )
        del tm, qm, vectorizer
        gc.collect()
    z = pd.DataFrame(features)
    for c in z.columns:
        z[c + "_rank"] = (
            z[c].groupby(d.search_id, sort=False).rank(pct=True).astype("float32")
        )
    z.iloc[:n].to_parquet(R / "text_train.parquet", index=False)
    z.iloc[n:].to_parquet(R / "text_test.parquet", index=False)
    print("saved text features", z.shape, flush=True)


if __name__ == "__main__":
    build()
