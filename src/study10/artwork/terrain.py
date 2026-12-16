"""Render the measured worst historical descent and all 56 paired safety dates.

Run python -B -m study10.artwork.terrain from the inner DAGFleet directory.
Inputs are the archived flightcompare records and the original DEM. The first
two panels show a single legacy motion. The third covers both complete arms.
"""
from pathlib import Path
import csv
import gzip
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "flightcompare"
sys.path.insert(0, str(HERE.parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from revision.physics import T, elevation, terrain

W, H = 511.2, 162.
INK, TEXT, HAIR = "#11283C", "#32485A", "#B5C3C9"
NAVY, TEAL, ORANGE = "#244D76", "#00645B", "#B3420E"
RULE, GRID = "#8B9CA5", "#DBE3E7"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8., "axes.linewidth": .58, "axes.labelcolor": INK, "axes.edgecolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "axes.unicode_minus": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 8, "text.usetex": False
})


def worst_segment():
    with gzip.open(DATA / "violations.csv.gz", "rt", encoding="utf8", newline="") as f:
        row = max(csv.DictReader(f), key=lambda r: float(r["v_exact"]))
    assert row["arm"] == "legacy" and row["stage"] == "flight"
    assert (row["session"], row["seed"], row["t"], row["aircraft"]) == (
        "porto:20130928_0830", "946", "56", "3")
    a, b = [np.array([float(row["x"+i]), float(row["y"+i])]) for i in ("0", "1")]
    # Determine every DEM cell boundary over the first 1/100 of this 15 s slot.
    crossings = []
    for lo, hi, n in zip(a, b, terrain().shape[::-1]):
        t = (np.linspace(0., 5000., n) - lo) / (hi - lo)
        crossings.extend(t[(t > 0) & (t < .01)])
    assert len(crossings) == 1
    ts = 1000 * T * np.array([0., crossings[0], .01])
    def drop(milliseconds):
        p = a + np.asarray(milliseconds)[..., None] * (b - a) / (1000 * T)
        return 100 * (elevation(a) - elevation(p))
    # Derive exact one-sided speeds from the quadratic heights within each cell.
    v0, vm, v1 = [drop(x) for x in (ts[:-1], .5 * (ts[:-1]+ts[1:]), ts[1:])]
    left = (4 * vm - v1 - 3 * v0) * 10 / np.diff(ts)
    right = (3 * v1 - 4 * vm + v0) * 10 / np.diff(ts)
    np.testing.assert_allclose(left, right, atol=1.e-7)
    assert abs(right[0] - float(row["v_exact"])) < 1.e-7
    assert abs(left[1]) < 1.e-7
    mean = 10 * float(drop(ts[-1])) / ts[-1]
    assert mean < 3 < right[0]
    print("Worst archived motion", row["session"], "seed", row["seed"], "slot and UAV (zero-based)",
          row["t"], row["aircraft"], "crossing ms", ts[1], "drop cm", drop(ts[-1]),
          "mean m/s", mean, "limits m/s", right[0], left[1])
    return ts, drop(ts), mean, right[0], abs(left[1])


def dates():
    with (DATA / "date.csv").open(encoding="utf8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["scope"] == "all"]
    with (DATA / "summary.csv").open(encoding="utf8", newline="") as f:
        summary = {r["arm"]:r for r in csv.DictReader(f) if r["scope"] == "all"}
    out = {}
    for arm in ("legacy", "current"):
        data = sorted([r for r in rows if r["arm"] == arm], key=lambda r:r["date"])
        assert [r["date"] for r in data] == [f"2013{m:02d}{d:02d}" for m in (9, 11) for d in range(1,29)]
        hits, total = [sum(int(r[k]) for r in data) for k in ("over", "slots")]
        assert hits == int(summary[arm]["over"]) and total == int(summary[arm]["slots"])
        assert all(int(r["episodes"]) == 10 for r in data)
        out[arm] = np.array([float(r["over_pct"]) for r in data]), hits, total
    return out


def heading(fig, x0, x1, name):
    fig.text(x0/W, 154/H, name, fontsize=9.2, weight="bold", color=INK, ha="left", va="center")
    fig.add_artist(Line2D([x0/W, x1/W], [146.7/H] * 2, lw=.91, color=INK, transform=fig.transFigure))


def axes(fig, start, end, xlim, ylim, xt, yt, xlab, ylab):
    a = fig.add_axes([start / W, 30.5 / H, (end-start) / W, 106 / H])
    a.set(xlim=xlim, ylim=ylim, xticks=xt, yticks=yt)
    a.spines[["top", "right"]].set_visible(False)
    a.set_axisbelow(True)
    a.grid(axis="y", color=GRID, linewidth=.43)
    a.tick_params(axis="both", labelsize=7.5, pad=2.5, width=.52, length=2.2)
    a.set_xlabel(xlab, labelpad=3.5, fontsize=8.)
    a.set_ylabel(ylab, labelpad=3., fontsize=8.)
    return a


def label(a, x, y, s, color=INK, size=7.9, bold=False, ha="center"):
    return a.text(x, y, s, ha=ha, va="center", fontsize=size, weight="bold" if bold else "normal",
                  color=color, linespacing=1.05, zorder=10)


def leader(a, start, end, color=TEXT):
    a.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, lw=.66,
               shrinkA=0, shrinkB=1.6, mutation_scale=6.2), zorder=5)


def main():
    ts, h, mean, before, after = worst_segment()
    daily = dates()
    fig = plt.figure(figsize=(W / 72., H / 72.), facecolor="white")
    heading(fig, 2, 162, "(a)   One 150 ms sampling interval")
    heading(fig, 170, 333, "(b)   First 8 ms of the interval")
    heading(fig, 341, 509, "(c)   Violations in 560 paired replays")
    a = axes(fig, 27, 155, (0, 150), (0, 11.7), [0, 50, 100, 150], [0, 3, 6, 9],
             "Time in slot (ms)", "Height lost (cm)")
    a.axvspan(0, 8, color="#F6E7DD", lw=0)
    a.plot(ts, h, color=ORANGE, solid_capstyle="butt", lw=1.55, zorder=4)
    a.plot(ts[::2], h[::2], color=NAVY, lw=1.2, linestyle=(0,(4,2.2)), marker="o",
           ms=4, markeredgecolor="white", markeredgewidth=.55, clip_on=False, zorder=6)
    label(a, 75, 10.48, f"{h[1]:.2f} cm in {ts[1]:.2f} ms", ORANGE, 8.3, True)
    label(a, 43, 6.32, "Terrain\nprofile", ORANGE).set_bbox(dict(fc="white",ec="none",pad=.35))
    leader(a,(43,7.48),(43,9.1),ORANGE)
    label(a, 109, 2.43, f"Sampled mean\n{mean:.2f} m/s", NAVY, 8.2, True).set_bbox(
        dict(fc="white",ec="none",pad=.35))
    leader(a,(108,3.67),(104,mean*104/10),NAVY)
    b = axes(fig, 199, 329, (0, 8), (0, 31.5), [0, 2, 4, 6, 8], [0, 10, 20, 30],
             "Time in slot (ms)", "Vertical speed (m/s)")
    edge = ts[1]
    b.axvspan(0, edge, color="#FBF1E9", lw=0, zorder=0)
    b.axvline(edge, color=RULE, lw=.85, linestyle=(0,(2.1,1.5)))
    b.axhline(3., color=INK, lw=1., linestyle=(0,(3.5,2.1)))
    for lo, hi, v, c in ((0, edge, before, ORANGE), (edge, 8, after, TEAL)):
        b.plot([lo,hi],[v,v], lw=1.75, color=c, zorder=5, solid_capstyle="butt", clip_on=False)
        b.plot([edge],[v], "o", color=c, ms=4., mfc="white", mew=1., clip_on=False, zorder=6)
    label(b, 1.68, 23.02, f"Left limit\n{before:.2f} m/s", ORANGE, 7.95, True)
    label(b, 5.96, 26.8, f"Grid edge\n{edge:.2f} ms", TEXT, 7.9)
    leader(b,(4.74,25.1),(edge,23.3))
    label(b, 1.74, 5.64, "3 m/s limit", INK, 7.6, True)
    label(b, 5.9, 12.95, f"Right limit\n{after:.0f} m/s", TEAL, 7.95, True)
    leader(b,(5.9,10.15),(5.9,.15),TEAL)
    c = axes(fig, 368, 506, (0, 60), (-.28, 7.4), [14.5,45.5], [0,2,4,6],
             "Days 1–28 of each month", "Fleet slots above 3 m/s (%)")
    c.set_xticklabels(["September", "November"])
    c.axvline(30,color=HAIR,lw=.7,linestyle=(0,(2.1,2.)))
    for arm, color, shape, pos, name in (("legacy",ORANGE,"o",6.78,"101-point rule"),
                                          ("current",TEAL,"s",1.08,"Cellwise rule")):
        vals, hits, total = daily[arm]
        for idx, xs in enumerate([np.arange(1,29), np.arange(32,60)]):
            c.plot(xs, vals[idx*28:(idx+1)*28], ls="none", marker=shape, ms=2.65,
                   color=color, mec="white", mew=.26)
        t=label(c,30,pos,f"{name}   {hits:,} / {total:,}",color,7.85,True)
        t.set_bbox(dict(fc="white",ec="none",pad=.3))
    for x in (166,337):
        fig.add_artist(Line2D([x/W]*2,[4/H,141/H],lw=.48,color=HAIR,transform=fig.transFigure))
    meta = dict(Title="A grid crossing inside a 150 ms sample interval",
                Subject="Porto, 28 September 2013. Daily rates include horizontal return slots.",
                CreationDate=None, ModDate=None)
    fig.savefig(HERE/"terrain.pdf",format="pdf",metadata=meta)
    fig.savefig(HERE/"terrain.png",dpi=300,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
