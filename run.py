'''Run the DAGFleet paper experiments from a clean extraction.'''
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
PYTHON = [sys.executable, "-B", "-X", "utf8", "-u"]


def integrity():
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    for line in lines:
        digest, rel = line.split("  ", 1)
        path = (ROOT / rel).resolve()
        if not path.is_relative_to(ROOT) or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"File check failed for {rel}. Extract an unchanged copy.")
    print(f"Verified {len(lines)} files.", flush=True)


def command(*args):
    args = list(map(str, args))
    print("Running", " ".join(args), flush=True)
    env = dict(os.environ, PYTHONPATH="", PYTHONOPTIMIZE="", PYTHONDONTWRITEBYTECODE="1",
               DAGFLEET_OFFLINE="1", PYTHONUTF8="1")
    subprocess.run(PYTHON + args, cwd=SRC, env=env, check=True)


def experiments(root, workers, train):
    test = root / "test"
    models = SRC / "study11/actors"
    force = ["--models", SRC / "study11/virtual"]
    if train:
        models = root / "actors"
        command("-m", "study11.learn", "--workers", workers, "--out", models)
        force = ["--train"]

    def phase(name, *args):
        command("-m", "study11." + name, "--workers", workers, "--out", root / name, *args)

    command("-m", "study11.evaluate", "--workers", workers, "--out", test, "--actors", models)
    phase("sensitivity", "--main", test)
    phase("fusion", "--main", test)
    phase("monthend", "--actors", models)
    phase("booking", "--primary", root)
    command("check_release.py", "june", root, workers)
    command("-m", "study11.virtual_force", "--workers", workers, "--out", root / "virtual",
            "--primary", test, "--secondary", root / "monthend", *force)
    command("-m", "study11.approach_audit", "--test", test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="validate the archive and run small CPU tests (default)")
    mode.add_argument("--replay", action="store_true", help="run all V11 evaluation stages with selected weights")
    mode.add_argument("--train", action="store_true", help="retrain PPO-C and GRU models and run the evaluation")
    mode.add_argument("--plots", action="store_true", help="redraw the seven experimental figures from packaged records")
    default = min(24, max(5, (os.cpu_count() or 6) // 2))
    parser.add_argument("--workers", type=int, default=os.environ.get("DAGFLEET_WORKERS", default))
    parser.add_argument("--out", type=Path, help="new output folder, relative to the package or absolute")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not disable Python assertions.")
    if args.workers < 1 or (args.train and not 5 <= args.workers <= 40):
        parser.error("Choose a positive worker count. Training requires 5 to 40 workers.")
    integrity()
    if not (args.replay or args.train or args.plots):
        command("check_release.py", "verify")
        return
    label = "figures" if args.plots else ("retrained" if args.train else "replay")
    folder = (ROOT / (args.out or Path("outputs") / label)).resolve()
    if folder.exists() or folder.is_relative_to(SRC):
        parser.error(f"Choose a new folder outside src with --out. Refusing to overwrite {folder}")
    if args.train:
        command("-c", "import torch; assert torch.cuda.is_available(), 'CUDA required for training'")
    folder.mkdir(parents=True, exist_ok=False)
    if args.plots:
        command("-m", "study11.artwork.plain", "--out", folder)
    else:
        experiments(folder, args.workers, args.train)
    print("Completed", folder)


if __name__ == "__main__":
    main()
