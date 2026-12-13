from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parent
if __name__ == "__main__":
    for side in ["train", "test"]:
        x = pd.concat(
            [
                pd.read_parquet(R / f"features_{side}.parquet"),
                pd.read_parquet(R / f"text_{side}.parquet"),
            ],
            axis=1,
        )
        assert not x.columns.duplicated().any()
        x.to_parquet(R / f"advanced_{side}.parquet", index=False)
        print(side, x.shape, flush=True)
