'''Validate the frozen inputs and compare a few real simulations against saved counts.'''
import csv
import hashlib
import json
from pathlib import Path
import sys
from study11 import BASE, evaluate, learn, virtual_force, booking, junecheck, monthend
from study10 import compactlearn, jobs
from study8 import sim
from revision.sota_a import adapter


def verify():
    import pandas
    evaluate.init()
    adapter.prepare()
    assert evaluate.protocol() == json.loads((BASE / "test/protocol.json").read_bytes())
    for module in (compactlearn, learn):
        folder = module.OUT
        assert module.sources() == json.loads((folder / "protocol.json").read_bytes())["sha256"]
        records = list(csv.DictReader((folder / "summary.csv").read_text().splitlines()))
        assert [int(r["training_seed"]) for r in records] == list(range(731, 736))
        for row in records:
            seed = row["training_seed"]
            checkpoint = folder / seed / "selected.npz"
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == row["selected_sha256"]
            module.load_policy(int(seed))
    assert [len(jobs.profiles(p)) for p in ("train", "val", "test")] == [30941, 10005, 9148]
    assert [len(sim.sessions(p)) for p in ("train", "val", "aug")] == [42, 14, 112]
    assert len(monthend.groups()["end"]) == 32 and len(junecheck.groups()["check"]) == 56
    fit = virtual_force.check_fit(virtual_force.OUT)
    assert len(fit["selected"]) == 5 and abs(fit["rmse_m"] - 51.96397) < .001
    print("Input panels, two PPO families and five GRU predictors passed.")
    expected = json.loads((BASE / "example.json").read_text(encoding="utf8"))
    for key, ref in expected.items():
        session, seed = ref["session"], ref["seed"]
        if key.startswith("VTUDA-"):
            r = virtual_force.run_one((key, 1.0, "aug", session, seed, virtual_force.OUT))
        elif key == "screen":
            r = booking.task(("aug", session, seed, "df", 60, "value"))
        else:
            r, _ = evaluate.task((key, session, seed, learn.OUT))
        for field, value in ref.items():
            assert r[field] == value, (key, field, r[field], value)
        print(f"{key:10s} {r['delivered']:3d} / {r['admitted']} delivered, {r['booked']:3d} bookings")
    print("PASS. Counts and workload fingerprints agree for the example window.")


def run_june(output, workers):
    # The June check must use the validation step from this specific run.
    booking.HOME = output / "booking"
    selection = booking.select(booking.HOME)
    saved = json.loads((booking.HOME / "selection.json").read_bytes())
    if selection != saved or selection["selected"] != "value":
        raise RuntimeError("The new May validation run did not reproduce the fixed screen.")
    junecheck.run(output / "junecheck", workers)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    if sys.argv[1:] == ["verify"]:
        verify()
    elif len(sys.argv) == 4 and sys.argv[1] == "june":
        run_june(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        raise SystemExit("Run python run.py --help from the package root.")
