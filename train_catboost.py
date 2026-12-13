import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from metric import ndcg, query_idcg

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--features", default="features")
    parser.add_argument("--train-end", type=int, default=2)
    parser.add_argument("--valid-end", type=int, default=4)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=1300)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()

    output = ROOT / "models" / args.name
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_pickle(ROOT / "train.pkl")[["search_id", "day", "target"]]
    features = pd.read_parquet(ROOT / f"{args.features}_train.parquet")
    categorical = [
        name
        for name in features.columns
        if name.endswith("_code") or name in ["category", "location_id"]
    ]
    for name in categorical:
        features[name] = features[name].astype("int32")
    features = features.fillna(-999.0)

    relevance = frame.target.to_numpy(dtype=float)
    sizes = frame.groupby("search_id", sort=False).size().to_numpy()
    idcg = query_idcg(relevance, sizes)
    train_mask = idcg > 0
    if not args.final:
        train_mask &= frame.day.to_numpy() <= args.train_end
    valid_mask = (
        (frame.day > args.train_end) & (frame.day <= args.valid_end)
    ).to_numpy()
    eval_mask = valid_mask & (idcg > 0)
    group = pd.factorize(frame.search_id, sort=False)[0]
    train_data = Pool(
        features.loc[train_mask],
        relevance[train_mask],
        group_id=group[train_mask],
        cat_features=categorical,
    )
    model = CatBoostRanker(
        iterations=args.rounds,
        learning_rate=args.lr,
        depth=args.depth,
        l2_leaf_reg=10,
        loss_function="YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
        eval_metric="NDCG:top=10;type=Base;denominator=LogPosition",
        thread_count=args.threads,
        random_seed=args.seed,
        allow_writing_files=False,
        verbose=100,
        border_count=128,
        one_hot_max_size=50,
        max_ctr_complexity=1,
    )
    print("training", args.name, "rows", train_mask.sum(), flush=True)
    started = time.time()
    if args.final:
        model.fit(train_data)
        score = None
    else:
        valid_data = Pool(
            features.loc[eval_mask],
            relevance[eval_mask],
            group_id=group[eval_mask],
            cat_features=categorical,
        )
        model.fit(train_data, eval_set=valid_data, early_stopping_rounds=150)
        prediction = model.predict(features.loc[valid_mask])
        np.save(output / "valid.npy", prediction)
        valid_groups = (
            frame.loc[valid_mask].groupby("search_id", sort=False).size().to_numpy()
        )
        score = ndcg(relevance[valid_mask], prediction, valid_groups)
        print("NDCG@10", score, flush=True)

    model.save_model(str(output / "model.cbm"))
    (output / "metadata.json").write_text(
        json.dumps(
            dict(
                arguments=vars(args),
                best_iteration=model.tree_count_,
                validation_ndcg=score,
                seconds=time.time() - started,
            ),
            indent=2,
        )
    )
    print("saved", args.name, "seconds", round(time.time() - started), flush=True)


if __name__ == "__main__":
    main()
