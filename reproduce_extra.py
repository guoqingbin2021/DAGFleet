"""Redraw the sensitivity figures from archived summaries, or rerun the added experiments.

The added experiments are the two optimizers of optimizers.py and the sweeps of sweeps.py.
They leave every file of the 60 s evaluation untouched.
"""

from pathlib import Path
import argparse, subprocess, sys

ROOT = Path(__file__).resolve().parent


def execute(*args):
    subprocess.run([sys.executable, "-B", "-X", "utf8", *map(str, args)], cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--replay",
        action="store_true",
        help="Recompute both optimizers and every sweep. An interrupted run resumes from replayed_extra.",
    )
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    assert 1 <= a.workers <= 60
    if a.replay:
        out = ROOT / "replayed_extra"
        out.mkdir(exist_ok=True)
        raw = out / "sweeps_raw.csv"
        execute("optimizers.py", "--workers", a.workers, "--out", out / "optimizers.csv")
        execute("sweeps.py", "fleet", "ttl", "batch", "noise", "jobnoise", "grid", "coef", "hist", "--workers", a.workers, "--out", raw)
        execute("sweep_report.py", "--raw", raw, "--optimizers", out / "optimizers.csv", "--out", out)
    else:
        execute("sweep_report.py", "--out", ROOT / "regenerated_extra")


if __name__ == "__main__":
    main()
