import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from metric import ndcg, query_idcg

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--objective", choices=["rank_xendcg", "cross_entropy"], default="rank_xendcg"
    )
    parser.add_argument("--features", default="advanced")
    parser.add_argument("--train-end", type=int, default=2)
    parser.add_argument("--valid-end", type=int, default=4)
    parser.add_argument("--leaves", type=int, default=15)
    parser.add_argument("--rounds", type=int, default=850)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--min-leaf", type=int, default=250)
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

    relevance = frame.target.to_numpy(dtype=np.float64)
    sizes = frame.groupby("search_id", sort=False).size().to_numpy()
    idcg = query_idcg(relevance, sizes)
    train_mask = idcg > 0
    if not args.final:
        train_mask &= frame.day.to_numpy() <= args.train_end
    valid_mask = (frame.day.to_numpy() > args.train_end) & (
        frame.day.to_numpy() <= args.valid_end
    )
    eval_mask = valid_mask & (idcg > 0)
    train_groups = (
        frame.loc[train_mask].groupby("search_id", sort=False).size().to_numpy()
    )
    ranking = args.objective == "rank_xendcg"
    labels = relevance.copy()
    if ranking:
        labels[relevance == 3] = 2
    else:
        labels = relevance / np.maximum(idcg, 1.0)

    params = dict(
        objective=args.objective,
        metric="None",
        learning_rate=args.lr,
        num_leaves=args.leaves,
        min_data_in_leaf=args.min_leaf,
        feature_fraction=0.9,
        bagging_fraction=0.9,
        bagging_freq=1,
        lambda_l2=10.0,
        max_bin=127,
        num_threads=args.threads,
        verbosity=-1,
        seed=args.seed,
        feature_pre_filter=False,
        force_col_wise=True,
    )
    if ranking:
        params.update(label_gain=[0, 1, 3], lambdarank_truncation_level=13)
    train_data = lgb.Dataset(
        features.loc[train_mask],
        label=labels[train_mask],
        group=train_groups if ranking else None,
        categorical_feature=categorical,
        free_raw_data=True,
    )
    print("training", args.name, "rows", train_mask.sum(), flush=True)
    started = time.time()
    if args.final:
        model = lgb.train(params, train_data, num_boost_round=args.rounds)
        score = None
    else:
        eval_groups = (
            frame.loc[eval_mask].groupby("search_id", sort=False).size().to_numpy()
        )
        valid_data = lgb.Dataset(
            features.loc[eval_mask],
            label=labels[eval_mask],
            group=eval_groups if ranking else None,
            categorical_feature=categorical,
            reference=train_data,
        )

        def metric(prediction, data):
            return "NDCG10", ndcg(relevance[eval_mask], prediction, eval_groups), True

        model = lgb.train(
            params,
            train_data,
            num_boost_round=args.rounds,
            valid_sets=[valid_data],
            feval=metric,
            callbacks=[lgb.early_stopping(120), lgb.log_evaluation(50)],
        )
        prediction = model.predict(features.loc[valid_mask], num_threads=args.threads)
        np.save(output / "valid.npy", prediction)
        valid_groups = (
            frame.loc[valid_mask].groupby("search_id", sort=False).size().to_numpy()
        )
        score = ndcg(relevance[valid_mask], prediction, valid_groups)
        print("NDCG@10", score, flush=True)

    model.save_model(str(output / "model.txt"))
    (output / "metadata.json").write_text(
        json.dumps(
            dict(
                arguments=vars(args),
                params=params,
                best_iteration=model.best_iteration or args.rounds,
                validation_ndcg=score,
                seconds=time.time() - started,
            ),
            indent=2,
        )
    )
    print("saved", args.name, "seconds", round(time.time() - started), flush=True)


if __name__ == "__main__":
    main()
