"""One deadline throughout. Recompute tables and vector plots. Default input is the archived per-replay log."""

from experiment import ROOT, sim, df, PANELS, METHODS, PPO
import numpy as np
import pandas as pd, argparse, json, hashlib, gzip
from pathlib import Path

COLS = ["part", "session", "seed"]
LABELS = {
    "r+map2": "DAGFleet",
    "point": "Point",
    "ppo": "PPO-C",
    "sca": "SCA",
    "mbd": "MBD",
    "dre": "DRE-BO-SSL",
    "vtuda": "VTUDA",
    "greedy": "Greedy",
    "current_match": "Matching",
    "kmeans": "k-means",
    "weighted_kmeans": "Weighted k-means",
    "ga": "GA",
    "pso": "PSO",
    "arrival_only": "No continuation",
    "r": "No arrivals",
    "instant": "Immediate only",
    "geometric": "Geometric only",
    "flat": "No layer order",
}
PAN = {"feb": "Feb", "mar": "Mar", "apr": "Apr", "fresh": "Jun-A", "blind": "Jun-B", "jan": "Jan"}


def paired_weights(index):
    # One weight per calendar date. Reuse it for both windows, all seeds and both June panels.
    dates = index.get_level_values("day")
    rng = np.random.default_rng(20140131)
    w = np.zeros((10000, len(dates)))
    for month in dates.str[:12].unique():
        dd = sorted(d for d in dates.unique() if d.startswith(month))
        assert len(dd) == 28
        choices = ((rng.integers(0, 28, (10000, 10, 1)) + np.arange(3)) % 28).reshape(10000, -1)[
            :, :28
        ]
        count = np.zeros((10000, 28))
        np.add.at(count, (np.arange(10000)[:, None], choices), 1)
        for j, d in enumerate(dd):
            w[:, dates == d] = count[:, j : j + 1]
    assert np.all(w.sum(axis=1) == len(index))
    return w / len(index)


def verify(x, strict):
    expected = {
        (p, s, k) for p, k0 in PANELS.items() for s in sim.sessions(p) for k in range(k0, k0 + 5)
    }
    assert set(map(tuple, x[COLS].values)) == expected and len(expected) == 1680
    assert not x.duplicated([*COLS, "method"]).any()
    assert (
        x.groupby(COLS)[["admitted", "pair_hash", "oracle", "zero", "alone"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert x.scenario.eq("ttl60").all() and x.ttl.eq(60).all() and x.speed.eq(12).all()
    assert (x.fleet == 8).all() and x.batch.eq(2).all() and x.radius.eq(180).all()
    assert x.total_mhz.eq(12).all() and x.band.eq(1.5).all() and x.mb.eq(1).all()
    assert x.admitted.gt(0).all() and x.by60.eq(x.delivered).all()
    assert x.delivered.eq(x.one + x["all"]).all() and x["all"].le(x.one).all()
    assert x.grants.eq(x.booked - x.lost - x.blocked - x.absent).all()
    assert (
        x.delivered.le(x.oracle).all()
        and x.oracle.le(x.alone).all()
        and x.alone.le(x.admitted - x.zero).all()
    )
    assert x.checked.eq(60).all() and x.timeout.sum() == x.off.sum() == 0
    assert (
        x.min_margin.min() >= -1.0e-6
        and x.max_vz.max() <= 3.000001
        and x.min_sep.min() >= 179.999999
    )
    if strict:
        assert set(x.method) == set(METHODS) and x.groupby("method").size().eq(1680).all()
        assert x.groupby(COLS).method.nunique().eq(len(METHODS)).all()


def summarise(x, out, strict=True):
    verify(x, strict)
    x = x.copy()
    x["arm"] = x.method.replace(dict.fromkeys(PPO, "ppo"))
    x["day"] = x.session.str.split("_").str[0]
    x["rate"] = x.delivered / x.admitted * 100
    x["anyjob"] = 200 * x.one / x.admitted
    x["both"] = 200 * x["all"] / x.admitted
    x["bound"] = 100 * x.oracle / x.admitted
    x["partial_rate"] = 100 * x.partial / x.admitted
    x["before_end"] = 100 * x.by45 / x.admitted
    x["elapsed"] = x.delay
    rows = []
    dates = []
    parts = []
    for key, test in [("Main", x[x.part != "jan"]), ("Jan", x[x.part == "jan"])]:
        b = test.groupby(["arm", *COLS, "day"], as_index=False).mean(numeric_only=True)
        d = b.groupby(["arm", "part", "day"])[
            ["rate", "both", "anyjob", "bound", "partial_rate", "before_end"]
        ].mean()
        ref = d.loc["r+map2"]
        W = paired_weights(ref.index)
        for arm in LABELS:
            if arm not in d.index.get_level_values("arm") or not d.loc[arm].index.equals(ref.index):
                continue
            b1 = b[b.arm == arm]
            if arm == "ppo" and len(test[test.arm == arm]) != 5 * len(b1):
                continue
            raw = test[test.arm == arm]
            u = d.loc[arm]
            mt = u.mean()
            delta = ref.rate - u.rate
            ci = np.percentile(W @ delta.values, [2.5, 97.5])
            a = b1.admitted.sum()
            row = {
                "set": key,
                "method": arm,
                "label": LABELS[arm],
                "rate": mt.rate,
                "gap": delta.mean(),
                "lo": ci[0],
                "hi": ci[1],
                "win": int((delta > 1e-9).sum()),
                "tie": int((abs(delta) < 1e-9).sum()),
                "days": len(delta),
            }
            for col in [
                "admitted",
                "delivered",
                "booked",
                "grants",
                "lost",
                "absent",
                "partial",
                "one",
                "all",
                "migrations",
                "zero",
                "oracle",
                "shortened",
                "checked",
                "decisions",
                "timeout",
                "fallbacks",
                "waiting",
                "more_than_fleet",
            ]:
                row[col] = b1[col].sum()
            row.update(
                anyjob=mt.anyjob,
                both=mt.both,
                bound=mt.bound,
                partial_rate=mt.partial_rate,
                pooled=100 * row["delivered"] / a,
                grantpct=100 * row["grants"] / row["booked"],
                per_grant=row["delivered"] / row["grants"],
                mean_delay=b1.elapsed.sum() / row["delivered"],
                ms=1000 * b1.policy_s.sum() / row["checked"],
                active_ms=1000 * b1.policy_s.sum() / row["decisions"],
                max_ms=1000 * raw.max_s.max(),
                vz=raw.max_vz.max(),
                separation=raw.min_sep.min(),
                margin=raw.min_margin.min(),
            )
            rows.append(row)
            v = u.assign(gap=delta, method=arm).reset_index()
            parts.extend(
                [
                    dict(
                        part=p,
                        method=arm,
                        rate=t.rate.mean(),
                        gap=t.gap.mean(),
                        both=t.both.mean(),
                        anyjob=t.anyjob.mean(),
                        win=int((t.gap > 1e-9).sum()),
                    )
                    for p, t in v.groupby("part")
                ]
            )
            dates.append(v)
    z = pd.DataFrame(rows)
    parts = pd.DataFrame(parts)
    dates = pd.concat(dates)
    for table, name in [(z, "overall"), (parts, "panels"), (dates, "daily")]:
        table.to_csv(out / (name + ".csv"), index=False, float_format="%.9f")
    return z, parts, dates


def workflow_summary(out):
    from run import patch, radio

    detail = []
    for p, k0 in PANELS.items():
        trips = set()
        for s in sim.sessions(p):
            fr = sim.obs(p, s)
            for v in set().union(*(set(a) for a in fr[:60])):
                trips.add(v.split(":")[-1].split("-")[0])
                slots = min(4, sum(v in a for a in fr) - 1)
                for k in range(k0, k0 + 5):
                    for job in df.light(p, s, k, v, 2, "layer"):
                        assert sum(job.layers) == 64 and 4 <= job.depth <= 48
                        length = job.pred[0] + job.pred[1] * job.depth + job.pred[2]
                        assert length <= 15.0000001
                        detail.append(
                            (
                                p,
                                job.depth,
                                sum((u + 15) // 16 - 1 for u in job.layers),
                                job.length,
                                slots,
                            )
                        )
    q = pd.DataFrame(detail, columns=["part", "depth", "extra", "length", "slots"])
    q["multi"] = q.extra.gt(0)
    q["long"] = q.length.gt(15.0)
    assert len(q) == 114500
    q.groupby("part").agg(
        n=("part", "size"),
        extra=("multi", "sum"),
        over15=("long", "sum"),
        length=("length", "mean"),
    ).to_csv(out / "workload.csv", float_format="%.9f")
    q.groupby(["part", "slots"]).size().rename("jobs").to_csv(out / "contact.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results/replays.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(a.input, float_precision="round_trip")
    z, p, d = summarise(data, a.out)
    workflow_summary(a.out)
    from plots import figures

    figures(z, p, d, a.out)
    print(z[["set", "label", "rate", "gap", "lo", "hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
