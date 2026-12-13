from pathlib import Path
import argparse
import gc
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRanker
from pack_submission import test_fingerprint

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be positive.")
    test = pd.read_csv(
        ROOT / "data/test.csv.gz",
        usecols=["search_id", "item_id"],
        dtype={"search_id": str, "item_id": str},
        keep_default_na=False,
    )
    reference = json.loads((ROOT / "dataset.json").read_text())
    if (
        test_fingerprint(test.sort_values(["search_id", "item_id"]))
        != reference["test_fingerprint"]
    ):
        raise ValueError(
            "These weights require the original competition test candidates."
        )
    config = json.loads((ROOT / "ensemble_config.json").read_text())
    for entry in config:
        name = entry["final_model"]
        directory = ROOT / "models" / name
        cat_path = directory / "model.cbm"
        if cat_path.is_file():
            frame = pd.read_parquet(ROOT / "features_test.parquet")
            model = CatBoostRanker()
            model.load_model(str(cat_path))
            columns = model.feature_names_
            frame = frame[columns].fillna(-999.0)
            for col in columns:
                if col.endswith("_code") or col in ["category", "location_id"]:
                    frame[col] = frame[col].astype("int32")
            prediction = model.predict(frame, thread_count=args.threads)
        else:
            frame = pd.read_parquet(ROOT / "advanced_test.parquet")
            model = lgb.Booster(model_file=str(directory / "model.txt"))
            columns = model.feature_name()
            frame = frame[columns]
            for col in columns:
                if col.endswith("_code") or col in ["category", "location_id"]:
                    frame[col] = frame[col].astype("int32")
            prediction = model.predict(frame, num_threads=args.threads)
        if len(prediction) != len(test) or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid prediction array: {name}")
        np.save(directory / "test.npy", prediction)
        print(f"{name}: {len(prediction):,} finite scores", flush=True)
        del frame, model, prediction
        gc.collect()


if __name__ == "__main__":
    main()
