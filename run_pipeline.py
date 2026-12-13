from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(script, arguments=(), threads=None):
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    command = [sys.executable, str(ROOT / script), *map(str, arguments)]
    if threads is not None:
        command.extend(["--threads", str(threads)])
        env["OMP_NUM_THREADS"] = str(threads)
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["prepare", "validate", "train", "predict", "all"]
    )
    parser.add_argument(
        "--archive", type=Path, help="Original competition ZIP, for prepare/all."
    )
    parser.add_argument(
        "--threads", type=int, help="Override the saved training thread counts."
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")
    if args.stage in ["prepare", "all"]:
        prepare_args = (
            ["--archive", str(args.archive.resolve())] if args.archive else []
        )
        run("prepare_data.py", prepare_args)
        run("features.py")
        run("text_vectors.py")
        run("merge_features.py")
    if args.stage == "validate":
        run("verify_metric.py")
        run(
            "train_catboost.py",
            ["--name", "cat_lexical", "--depth", "6", "--rounds", "1800"],
            args.threads or 6,
        )
        run(
            "train.py",
            [
                "--name",
                "advanced_xendcg",
                "--features",
                "advanced",
                "--objective",
                "rank_xendcg",
                "--leaves",
                "15",
                "--lr",
                ".03",
                "--min-leaf",
                "250",
                "--rounds",
                "1000",
            ],
            args.threads or 4,
        )
        run(
            "train.py",
            [
                "--name",
                "advanced_xent15",
                "--features",
                "advanced",
                "--objective",
                "cross_entropy",
                "--leaves",
                "15",
                "--lr",
                ".03",
                "--min-leaf",
                "250",
                "--rounds",
                "1600",
            ],
            args.threads or 4,
        )
        run(
            "train.py",
            [
                "--name",
                "advanced_seed7",
                "--features",
                "advanced",
                "--objective",
                "cross_entropy",
                "--leaves",
                "15",
                "--lr",
                ".03",
                "--min-leaf",
                "250",
                "--rounds",
                "700",
                "--seed",
                "7",
            ],
            args.threads or 4,
        )
        run("evaluate.py")
    if args.stage in ["train", "all"]:
        run(
            "train_catboost.py",
            ["--name", "final_cat", "--depth", "6", "--rounds", "1300", "--final"],
            args.threads or 6,
        )
        run(
            "train.py",
            [
                "--name",
                "final_xendcg",
                "--features",
                "advanced",
                "--objective",
                "rank_xendcg",
                "--leaves",
                "15",
                "--lr",
                ".03",
                "--min-leaf",
                "250",
                "--rounds",
                "850",
                "--final",
            ],
            args.threads or 6,
        )
        for seed in [42, 7]:
            run(
                "train.py",
                [
                    "--name",
                    f"final_lgb{seed}",
                    "--features",
                    "advanced",
                    "--objective",
                    "cross_entropy",
                    "--leaves",
                    "15",
                    "--lr",
                    ".03",
                    "--min-leaf",
                    "250",
                    "--rounds",
                    "600",
                    "--seed",
                    str(seed),
                    "--final",
                ],
                args.threads or 4,
            )
    if args.stage in ["predict", "all"]:
        run("predict.py", threads=args.threads or 4)
        run("make_submission.py", ["--output-dir", str(args.output_dir.resolve())])


if __name__ == "__main__":
    main()
