from pathlib import Path
import gc
import re
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TOKEN = re.compile(r"[a-zа-яё0-9]+")
SUFFIX = re.compile(
    r"(иями|ями|ами|ого|ему|ому|ыми|ими|ая|яя|ое|ее|ие|ые|ий|ый|ой|ам|ям|ах|ях|ов|ев|ей|ом|ем|ы|и|а|я|у|ю|е|о)$"
)


def tokenize(s):
    return TOKEN.findall(str(s).lower().replace("ё", "е"))


def text_features(d):

    pairs = d[["query", "title"]].drop_duplicates()
    q_cache = {}
    vals = []
    start = time.time()
    for j, (q, t) in enumerate(pairs.itertuples(index=False, name=None)):
        if q not in q_cache:
            qw = tokenize(q)
            qs = set(qw)
            qst = {SUFFIX.sub("", w) if len(w) > 4 else w for w in qw}
            q_cache[q] = (qw, qs, qst, set(re.findall(r"\d+", q)), " ".join(qw))
        qw, qs, qst, qn, qnorm = q_cache[q]
        tw = tokenize(t)
        ts = set(tw)
        tst = {SUFFIX.sub("", w) if len(w) > 4 else w for w in tw}
        tn = set(re.findall(r"\d+", t))
        tnorm = " ".join(tw)
        ov = len(qs & ts)
        st = len(qst & tst)
        vals.append(
            (
                len(str(q)),
                len(str(t)),
                len(qw),
                len(tw),
                ov,
                ov / max(len(qs), 1),
                ov / max(len(qs | ts), 1),
                st,
                st / max(len(qst), 1),
                st / max(len(qst | tst), 1),
                int(qnorm in tnorm),
                int(tnorm.startswith(qnorm)),
                int(qnorm == tnorm),
                len(qn),
                len(qn & tn) / max(len(qn), 1),
                len(tn - qn),
                sum(any(v.startswith(w[: max(3, len(w) - 2)]) for v in tw) for w in qw)
                / max(len(qw), 1),
                int("[скрыто]" in str(t)),
                sum(c.isdigit() for c in str(t)) / max(len(str(t)), 1),
            )
        )
        if j and j % 500000 == 0:
            print("text pairs", j, "seconds", round(time.time() - start), flush=True)
    names = [
        "q_chars",
        "t_chars",
        "q_words",
        "t_words",
        "overlap",
        "q_coverage",
        "jaccard",
        "stem_overlap",
        "stem_coverage",
        "stem_jaccard",
        "q_substring",
        "q_prefix",
        "text_exact",
        "q_numbers",
        "number_coverage",
        "extra_numbers",
        "prefix_coverage",
        "hidden_title",
        "title_digit_share",
    ]
    z = pd.DataFrame(np.asarray(vals, dtype=np.float32), columns=names)
    pairs = pd.concat([pairs.reset_index(drop=True), z], axis=1)
    return d[["query", "title"]].merge(
        pairs, on=["query", "title"], how="left", sort=False
    )[names]


def build():
    train = pd.read_pickle(ROOT / "train.pkl")
    test = pd.read_pickle(ROOT / "test.pkl")
    n = len(train)
    d = pd.concat([train.drop(columns="target"), test], ignore_index=True)
    del train, test
    gc.collect()
    d[["query", "title"]] = d[["query", "title"]].fillna("")
    print("loaded", d.shape, flush=True)
    x = d.drop(columns=["search_id", "item_id", "query", "title"]).astype("float32")

    x = x.drop(columns="day")
    x["day_of_week"] = (d.day % 7).astype("float32")
    x["log_price"] = np.log1p(d.price.clip(lower=0)).astype("float32")
    x["log_age"] = np.log1p(d.item_age_days.clip(lower=0)).astype("float32")
    x["log_user_views"] = np.log1p(d.user_views_7d).astype("float32")
    p = d.pctr.clip(1e-6, 1 - 1e-6)
    x["pctr_logit"] = np.log(p / (1 - p)).astype("float32")
    x["abs_price_vs_user"] = d.price_vs_user_logcat_median_7d.abs().astype("float32")
    x["age_fraction"] = np.mod(d.item_age_days, 1).astype("float32")
    g = d.groupby("search_id", sort=False)
    x["group_size"] = g.item_id.transform("size").astype("float32")
    for col in [
        "pctr",
        "price",
        "item_age_days",
        "user_item_views_7d",
        "price_vs_user_logcat_median_7d",
    ]:
        v = d[col]
        x[col + "_rank"] = g[col].rank(pct=True, method="average").astype("float32")
        for stat in ["mean", "std", "max", "min", "median"]:
            a = g[col].transform(stat)
            if col == "pctr":
                x[col + "_group_" + stat] = a.astype("float32")
            if stat in ["mean", "median", "max"]:
                if col in ["price", "item_age_days"]:
                    x[col + "_vs_" + stat] = (
                        np.log1p(v.clip(lower=0)) - np.log1p(a.clip(lower=0))
                    ).astype("float32")
                else:
                    x[col + "_minus_" + stat] = (v - a).astype("float32")
    x["loc_group_share"] = (
        d.groupby(["search_id", "location_id"], sort=False).item_id.transform("size")
        / x.group_size
    ).astype("float32")
    x["loc_is_majority"] = (
        x.loc_group_share
        == x.loc_group_share.groupby(d.search_id, sort=False).transform("max")
    ).astype("float32")
    for col in ["query", "title", "item_id", "location_id"]:
        x[col + "_frequency"] = d[col].map(d[col].value_counts()).astype("float32")
    for col in ["category", "location_id", "query"]:
        x[col + "_code"] = pd.factorize(d[col], sort=True)[0].astype("int32")
    z = text_features(d)
    x = pd.concat([x, z], axis=1)
    for col in ["q_coverage", "stem_coverage", "jaccard", "prefix_coverage"]:
        x[col + "_rank"] = (
            x[col].groupby(d.search_id, sort=False).rank(pct=True).astype("float32")
        )
        x[col + "_minus_max"] = (
            x[col] - x[col].groupby(d.search_id, sort=False).transform("max")
        ).astype("float32")
    x = x.replace([np.inf, -np.inf], np.nan)
    x.iloc[:n].to_parquet(ROOT / "features_train.parquet", index=False)
    x.iloc[n:].to_parquet(ROOT / "features_test.parquet", index=False)
    print("saved features", x.shape, flush=True)


if __name__ == "__main__":
    build()
