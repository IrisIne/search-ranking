from pathlib import Path
import json
import numpy as np
import pandas as pd
from metric import ndcg
from scoring import transform

ROOT = Path(__file__).resolve().parent


def main():
    frame = pd.read_pickle(ROOT / "train.pkl")[["search_id", "day", "target", "pctr"]]
    valid = frame[frame.day > 2]
    sizes = valid.groupby("search_id", sort=False).size().to_numpy()
    prediction = np.zeros(len(valid))
    for row in json.loads((ROOT / "ensemble_config.json").read_text()):
        values = np.load(ROOT / "models" / row["validation_model"] / "valid.npy")
        prediction += row["weight"] * transform(values, row["kind"], sizes)
    result = dict(
        train_days=[0, 1, 2],
        validation_days=[3, 4],
        baseline_ndcg=ndcg(valid.target.to_numpy(), valid.pctr.to_numpy(), sizes),
        ensemble_ndcg=ndcg(valid.target.to_numpy(), prediction, sizes),
    )
    folder = ROOT / "outputs"
    folder.mkdir(exist_ok=True)
    (folder / "local_validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
