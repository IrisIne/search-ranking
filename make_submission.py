from pathlib import Path
import argparse
import base64
import hashlib
import json
import zlib
import numpy as np
import pandas as pd
import pack_submission as packer
from scoring import transform

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    config = json.loads((ROOT / "ensemble_config.json").read_text())
    if not np.isclose(sum(row["weight"] for row in config), 1):
        raise ValueError("Ensemble weights must sum to one.")
    test = pd.read_csv(
        ROOT / "data/test.csv.gz",
        usecols=packer.CANDIDATE_KEY,
        dtype={col: str for col in packer.CANDIDATE_KEY},
        keep_default_na=False,
    )
    if not test.search_id.is_monotonic_increasing:
        raise ValueError("Test rows must be contiguous by search_id.")
    reference = json.loads((ROOT / "dataset.json").read_text())
    if (
        packer.test_fingerprint(test.sort_values(packer.CANDIDATE_KEY))
        != reference["test_fingerprint"]
    ):
        raise ValueError("Test candidates differ from the original competition data.")
    sizes = test.groupby("search_id", sort=False).size().to_numpy()
    score = np.zeros(len(test))
    for entry in config:
        values = np.load(ROOT / "models" / entry["final_model"] / "test.npy")
        if len(values) != len(test) or not np.isfinite(values).all():
            raise ValueError(f'Invalid predictions: {entry["final_model"]}')
        score += entry["weight"] * transform(values, entry["kind"], sizes)
    sample = pd.read_csv(
        ROOT / "data/sample_submission.csv",
        dtype={col: str for col in packer.CANDIDATE_KEY},
    )
    result = sample[packer.CANDIDATE_KEY].merge(
        test.assign(score=score),
        on=packer.CANDIDATE_KEY,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if not result[packer.CANDIDATE_KEY].equals(sample[packer.CANDIDATE_KEY]):
        raise ValueError("Output order differs from sample_submission.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "submission.csv"
    result.to_csv(csv_path, index=False, float_format="%.17g")
    saved = pd.read_csv(
        csv_path,
        dtype={col: str for col in packer.CANDIDATE_KEY},
        keep_default_na=False,
        float_precision="round_trip",
    )
    aligned = packer.align_predictions(test, saved)
    packed = packer.pack_submission(aligned)
    txt_path = args.output_dir / "submission-top10.txt"
    txt_path.write_text(packed, encoding="ascii")

    canonical = aligned.sort_values(packer.CANDIDATE_KEY).copy()
    canonical["position"] = canonical.groupby("search_id", sort=False).cumcount()
    canonical_sizes = canonical.groupby("search_id", sort=False).size().to_numpy()
    expected = (
        canonical.sort_values(
            ["search_id", "score", "item_id"], ascending=[True, False, True]
        )
        .groupby("search_id", sort=False)
        .head(10)["position"]
        .to_numpy()
    )
    lines = packed.splitlines()
    dtype = packer.INDEX_DTYPES[packer.index_format(canonical_sizes.max())]
    decoded = np.frombuffer(zlib.decompress(base64.b64decode(lines[2])), dtype=dtype)
    if (
        lines[0] != packer.HEADER
        or lines[1] != packer.test_fingerprint(canonical)
        or not np.array_equal(expected, decoded)
    ):
        raise ValueError("Packed rankings failed round-trip verification.")
    report = dict(
        rows=len(result),
        searches=len(sizes),
        all_scores_finite=True,
        pairs_match_sample=True,
        packed_roundtrip_verified=True,
        sha256={
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [csv_path, txt_path]
        },
    )
    (args.output_dir / "checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
