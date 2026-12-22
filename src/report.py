"""Paired delivery estimates and plots from individual window-by-seed records."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp
from controllers.artwork.plain import (
    axes,
    save as graphsave,
    ink,
    blue,
    red,
    main as terrain_plots,
)

ROOT = Path(__file__).resolve().parent
LABELS = {
    "full": "DAGFleet",
    "point": "Point",
    "ppo": "PPO-C",
    "sca": "SCA",
    "mbd": "MBD",
    "dre": "DRE-BO-SSL",
    "weighted_kmeans": "Clustering",
    "greedy": "Greedy",
    "vtuda": "VTUDA",
}
ABLATIONS = {
    "now": "No approach credit",
    "inner": "In-range only",
    "outer": "Out-of-range only",
    "entry": "Binary entry",
    "flat": "No layer order",
    "head": "First job only",
    "noprop": "Geometric proposals",
    "wide": "Wider neighborhood",
}
PANELS = ("Main", "Burst", "Mix", "Short")


def pair(a, b):
    if not a.index.equals(b.index):
        raise ValueError("Unpaired dates")
    d = a - b
    m = d.mean()
    half = t.ppf(0.975, len(d) - 1) * d.sem()
    return dict(
        rate=b.mean(),
        gap=m,
        lo=m - half,
        hi=m + half,
        wins=int((d > 0).sum()),
        p=ttest_1samp(d, 0.0).pvalue,
    )


def holm(values):
    x = np.asarray(values)
    ix = x.argsort()
    return np.minimum(1, np.maximum.accumulate(x[ix] * np.arange(len(x), 0, -1)))[ix.argsort()]


def limits(main):
    from simulator.jobs import batch
    from traces import sim
    from traces.radio import bps
    from refinement import extra

    rows = []
    for row in main.itertuples():
        frames = sim.obs("aug", row.session)
        inputs = set().union(*(set(q) for q in frames[:60]))
        assert len(inputs) * 4 == row.admitted
        cap = wide = 0
        for vehicle in inputs:
            budget = 15 * sum(vehicle in a and vehicle in b for a, b in zip(frames, frames[1:]))
            jobs = batch("aug", row.session, row.seed, vehicle, 4, "layer")
            times = sorted(j.length + 8.8e6 / bps(0.0) for j in jobs)
            cap += int((np.cumsum(times) <= budget + 1e-7).sum())
            wide += sum(extra(j.layers) > 0 for j in jobs)
        assert row.delivered <= cap
        rows.append(
            dict(
                session=row.session, seed=row.seed, wide=wide, upper_pct=100 * cap / row.admitted
            )
        )
    return pd.DataFrame(rows)


def drawgain(rows, tag, art):
    assert len(rows) == (4 if tag == "load" else 3)
    q = tag == "load"
    ax = axes(
        "Workflows per vehicle" if q else "Reservations per window",
        "Delivery gain (pp)" if q else "Gap to Point (pp)",
        117 if q else 108,
        35,
    )
    ax.axhline(0, ls=":", color=ink, lw=0.7)
    names0 = ["unordered layers", "Point"] if q else ["Screened", "Unscreened"]
    lo, hi = 0, 0
    if not q:
        rows = [[vv["on"], vv["off"]] for vv in rows]
    for j in range(2):
        val = np.array([v[j]["gap"] for v in rows])
        error = np.array([v[j]["hi"] for v in rows]) - val
        lo = min(lo, (val - error).min())
        hi = max(hi, (val + error).max())
        co = [blue, red][j]
        ax.errorbar(
            np.arange(len(rows)) + ([-1, 1][j]) * (0.049 if q else 0.08),
            val,
            yerr=error,
            ls=["-", "--"][j] if q else "none",
            marker=["o", "s"][j],
            color=co,
            ms=3.45,
            capsize=2.55,
            elinewidth=0.84,
            capthick=0.78,
            lw=0.96,
            mfc=co if not j else "white",
            label=("vs. " if q else "") + names0[j],
        )
    ax.set(
        xticks=range(len(rows)),
        xticklabels=[1, 2, 4, 8] if q else [60, 90, 120],
        xlim=(-0.38, len(rows) - 0.65),
        ylim=(lo - (hi - lo) * 0.08, hi + (hi - lo) * (0.23 if not q else 0.09)),
    )
    ax.set_yticks(np.arange(-0.5, 2.55 if q else 1.55, 0.5))
    ax.legend(loc="upper left" if q else "upper center", ncol=1 if q else 2, borderpad=0.15)
    graphsave(ax, tag, art)


def generate(source, target):
    target.mkdir(exist_ok=True, parents=True)
    raw = pd.read_csv(source / "replays.csv.gz")
    assert not raw.duplicated(["panel", "arm", "session", "seed"]).any()
    assert not raw.timeout.any() and (raw.admitted >= raw.delivered).all()
    assert (raw.groupby(["panel", "arm", "session"]).seed.nunique() == 5).all()
    raw["date"] = raw.session.str.split("_").str[0]
    raw["pct"] = (raw.delivered / raw.admitted) * 100
    sets = {}
    for (panel, arm), rows in raw.groupby(["panel", "arm"]):
        sets[panel, arm] = rows.sort_values(["session", "seed"]).reset_index(drop=True)

    def daily(arm, panel="Main"):
        if arm == "ppo":
            return sum(daily("ppo" + str(s), panel) for s in range(731, 736)) / 5
        a = sets[panel, arm]
        ref = {"Z": "Z", "J": "Z", "A": "A", "B": "A"}.get(arm, "full")
        if "-" in arm and not arm.startswith("weighted"):
            ref = "full-" + arm.split("-", 1)[1]
        b = sets[panel, ref]
        for field in ["session", "seed", "admitted", "pair_hash"]:
            if not a[field].equals(b[field]):
                raise ValueError((panel, arm, ref, field))
        return a.groupby("date").pct.mean()

    # The unit of inference is one date. PPO-C also averages across five actors.
    primary = daily("full")
    assert len(primary) == 28
    main = []
    for arm, method in LABELS.items():
        row = {"Method": method, **{p: daily(arm, p).mean() for p in PANELS}}
        if arm != "full":
            row.update({k: v for k, v in pair(primary, daily(arm)).items() if k != "rate"})
        main.append(row)
    for row, p_adj in zip(main[1:], holm([v["p"] for v in main[1:]])):
        row["holm_p"] = p_adj
    frame = pd.DataFrame(main)
    frame.to_csv(target / "table_II.csv", index=False, float_format="%.9g")
    print(frame[["Method", *PANELS]].round(2).to_string(index=False))
    abl = [dict(change=label, **pair(primary, daily(arm))) for arm, label in ABLATIONS.items()]
    pd.DataFrame(abl).to_csv(target / "table_III.csv", index=False)
    cap = []
    cap_plot = []
    for n in (60, 90, 120):
        before, after, point0, point = [
            daily(q + str(n)) for q in ("Goff", "Gone", "Poff", "Pone")
        ]
        on, off = pair(after, point), pair(before, point0)
        cap_plot.append({"on": on, "off": off})
        cap.append(
            dict(
                cap=n,
                before=before.mean(),
                after=after.mean(),
                point=point.mean(),
                gap=on["gap"],
                lo=on["lo"],
                hi=on["hi"],
            )
        )
    pd.DataFrame(cap).to_csv(target / "table_IV.csv", index=False)
    records = []
    for panel, arm in sets:
        values = daily(arm, panel)
        records.append(
            dict(
                panel=panel,
                arm=arm,
                mean_pct=values.mean(),
                days=len(values),
                submitted=sets[panel, arm].admitted.sum(),
                delivered=sets[panel, arm].delivered.sum(),
            )
        )
    pd.DataFrame(records).to_csv(target / "sensitivity.csv", index=False)
    details = []
    for panel in PANELS:
        for arm, label in list(LABELS.items())[1:]:
            details.append(
                dict(panel=panel, method=label, **pair(daily("full", panel), daily(arm, panel)))
            )
    pd.DataFrame(details).to_csv(target / "paired_effects.csv", index=False)
    logs = pd.read_csv(source / "contact.csv.gz")
    assert len(logs) == len(sets["Short", "full"])
    print(
        "Short: out-of-range, geometric entries, guided entries:",
        *[int(logs[key].sum()) for key in ("old_outside", "old_reachable", "new_reachable")],
    )
    ceiling = limits(sets["Main", "full"])
    ceiling.to_csv(target / "upper_bound.csv", index=False)
    print(
        "Main: daily upper bound %.2f%%, workflows needing extra waves %d"
        % (ceiling.upper_pct.mean(), ceiling.wide.sum())
    )
    flight = []
    for group in ("flightcompare", "flightdec"):
        folder = ROOT / "simulator" / group
        summary = pd.read_csv(folder / "summary.csv")
        for row in summary.loc[summary.scope == "all"].itertuples():
            flight.append(
                dict(group=group, checker=row.arm, violations=row.over, slots=row.slots)
            )
    pd.DataFrame(flight).to_csv(target / "terrain.csv", index=False)
    art = target / "figures"
    terrain_plots(art)
    load = []
    for count in [1, 2, 4, 8]:
        suffix = "" if count == 4 else "-b" + str(count)
        load.append(
            [pair(daily("full" + suffix), daily(method + suffix)) for method in ("flat", "point")]
        )
    drawgain(load, "load", art)
    drawgain(cap_plot, "daily", art)
    print("Tables II-IV, paired effects, diagnostics and five PDF panels written.")
