"""Run the ICCCN DAGFleet experiments with Python 3.10 and the supplied inputs."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["DAGFLEET_OFFLINE"] = "1"

import argparse
import csv
import gzip
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from multiprocessing import freeze_support


def reference(name="replays"):
    with gzip.open(ROOT / "reference" / (name + ".csv.gz"), "rt", encoding="utf8") as handle:
        yield from csv.DictReader(handle)


def evaluate(row):
    from dagfleet import sample
    from probe import probe

    session, seed = row["session"], int(row["seed"])
    if "panel" not in row:
        result = probe(("burst", session, seed))
    else:
        result = sample((row["panel"], row["arm"], session, seed))
    diff = {
        k: (v, str(result.get(k)))
        for k, v in row.items()
        if k not in ("arm", "panel") and str(result.get(k)) != v
    }
    return result, diff


def replay(target, workers, quick=False):
    target.mkdir(parents=True, exist_ok=True)
    errors = 0
    with ProcessPoolExecutor(workers) as pool:
        for dataset in ("replays", "contact"):
            rows = list(reference(dataset))
            if quick:
                rows = [
                    next(group)
                    for _, group in groupby(rows, lambda d: (d.get("panel"), d.get("arm")))
                ]
            print(
                "Replaying", len(rows), dataset, "cases with", workers, "processes.", flush=True
            )
            with (
                (target / (dataset + ".csv.gz")).open("wb") as raw,
                gzip.open(raw, "wt", newline="", encoding="utf8") as stream,
            ):
                fields = list(rows[0])
                if dataset == "replays":
                    fields += ["min_margin", "min_sep", "max_vz", "policy_s", "decisions"]
                writer = csv.DictWriter(stream, fields, lineterminator="\n")
                writer.writeheader()
                for i, (ref, (actual, diff)) in enumerate(
                    zip(rows, pool.map(evaluate, rows, chunksize=1 if quick else 5)), 1
                ):
                    v = {k: ref[k] if k in ("panel", "arm") else actual[k] for k in fields}
                    writer.writerow(v)
                    if diff:
                        errors += 1
                        if errors <= 12:
                            print(
                                "Mismatch:",
                                ref.get("panel"),
                                ref.get("arm"),
                                ref["session"],
                                ref["seed"],
                                diff,
                                flush=True,
                            )
                    if i % 1000 == 0 or i == len(rows):
                        print(f"  {i}/{len(rows)}", flush=True)
    if errors:
        raise RuntimeError(f"{errors} replay rows differ from the recorded counts. See {target}")
    print("Matched the archived replay fields.", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain the physical checks.")
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_mutually_exclusive_group()
    actions.add_argument(
        "--check",
        action="store_true",
        help="Replay one window per panel and configuration plus the contact audit",
    )
    actions.add_argument(
        "--report",
        action="store_true",
        help="Recompute the paper comparisons and figures from the bundled records",
    )
    actions.add_argument(
        "--all",
        action="store_true",
        help="Run all evaluation windows with the supplied checkpoints, then report",
    )
    actions.add_argument(
        "--train-ppo",
        action="store_true",
        help="Fit five PPO-C policies in a separate folder (requires CUDA PyTorch)",
    )
    actions.add_argument(
        "--train-gru",
        action="store_true",
        help="Fit five VTUDA predictors in a separate folder (requires PyTorch)",
    )
    p.add_argument("--workers", type=int, default=min(24, max(1, (os.cpu_count() or 2) - 2)))
    args = p.parse_args()
    if not 1 <= args.workers <= 61:
        p.error("--workers must be between 1 and 61")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    target = ROOT / "outputs" / stamp
    print("Output:", target, flush=True)
    if args.train_gru:
        from controllers.virtual_force import train
        import torch

        train(target / "virtual", "cuda:0" if torch.cuda.is_available() else "cpu")
    elif args.train_ppo:
        from controllers.learn import study

        study(target / "actors", max(5, min(40, args.workers)))
    elif args.check:
        replay(target, args.workers, quick=True)
    else:
        if args.all:
            replay(target, args.workers)
        from report import generate

        generate(target if args.all else ROOT / "reference", target)


if __name__ == "__main__":
    freeze_support()
    main()
