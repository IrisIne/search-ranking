from pathlib import Path
import argparse
import shutil
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parent
REQUIRED = ("train.csv.gz", "test.csv.gz", "sample_submission.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Original competition ZIP (optional)."
    )
    args = parser.parse_args()
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    if args.archive:

        with zipfile.ZipFile(args.archive) as source:
            for name in REQUIRED:
                matches = [
                    entry
                    for entry in source.infolist()
                    if not entry.is_dir() and Path(entry.filename).name == name
                ]
                if len(matches) != 1:
                    raise ValueError(f"Expected exactly one {name} in the archive.")
                with source.open(matches[0]) as src, (folder / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    missing = [name for name in REQUIRED if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Place these files in {folder}: {missing}")
    for name in ("train", "test"):
        frame = pd.read_csv(
            folder / f"{name}.csv.gz", dtype={"search_id": str, "item_id": str}
        )
        if frame.duplicated(["search_id", "item_id"]).any():
            raise ValueError(f"Duplicate candidate pairs in {name}.")
        if not frame.search_id.is_monotonic_increasing:
            raise ValueError(f"{name} must be sorted by search_id.")
        if (
            (frame.search_id.shift() == frame.search_id)
            & (frame.item_id.shift() > frame.item_id)
        ).any():
            raise ValueError(f"{name} must be sorted by item_id within each search.")
        frame.to_pickle(ROOT / f"{name}.pkl")
        print(f"{name}: {len(frame):,} rows", flush=True)


if __name__ == "__main__":
    main()
