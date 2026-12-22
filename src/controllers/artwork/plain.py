"""Rebuild the terrain diagnostics from the logged panels."""

from pathlib import Path
import csv
from simulator.artwork.terrain import dates, worst_segment
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t

root = Path(__file__).resolve().parents[1]
ink = "#1b1b1b"
blue = "#123e68"
red = "#883528"
grey = "#525252"
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 9,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "pdf.compression": 9,
        "lines.linewidth": 1.18,
        "lines.markersize": 3.4,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.borderaxespad": 0.18,
        "legend.labelspacing": 0.23,
        "legend.handletextpad": 0.4,
        "legend.handlelength": 1.8,
        "legend.columnspacing": 1.0,
    }
)


def read(f):
    with f.open(encoding="utf8", newline="") as h:
        return list(csv.DictReader(h))


def axes(xlabel, ylabel, h=112, l=32):
    fig = plt.figure(figsize=(249 / 72, h / 72))
    a = fig.add_axes((l / 249, 26 / h, (241 - l) / 249, (h - 32) / h))
    a.set_axisbelow(True)
    a.grid(axis="y", color="#dedede", linewidth=0.4)
    a.tick_params(length=2.5, width=0.55, pad=2)
    a.set_xlabel(xlabel, labelpad=1.4)
    a.set_ylabel(ylabel, labelpad=2.5)
    return a


def save(a, name, out):
    f = a.figure
    f.canvas.draw()
    bb = a.get_tightbbox(f.canvas.get_renderer())
    kwargs = (
        {}
        if min(bb.x0, bb.y0) > -1.0 and bb.x1 < f.bbox.width + 1 and bb.y1 < f.bbox.height + 1
        else {"bbox_inches": "tight"}
    )
    f.savefig(out / (name + ".pdf"), **kwargs, metadata=dict(CreationDate=None, ModDate=None))
    plt.close(f)


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    ts, drop, mean, v0, v1 = worst_segment()
    a = axes("101-point estimate (m/s)", "Cellwise peak (m/s)", 104, 32)
    import gzip

    with gzip.open(
        root.parent / "simulator/flightcompare/violations.csv.gz",
        "rt",
        encoding="utf8",
        newline="",
    ) as f:
        obs = list(csv.DictReader(f))
    assert len(obs) == 1649 and all(i["arm"] == "legacy" for i in obs)
    assert len({(i["session"], i["seed"], i["sortie"], i["t"]) for i in obs}) == 1618
    est, peak, fine = [np.array([float(i[k]) for i in obs]) for k in ("v101", "v_exact", "v1001")]
    assert max(est) < 3 < min(peak) and sum(peak > 6) == 183 and sum(fine <= 3) == 163
    assert abs(max(peak) - v0) < 1.0e-6
    for ok, col, shape, fill in [(fine > 3, blue, "o", True), (fine <= 3, red, "^", False)]:
        a.scatter(
            est[ok],
            peak[ok],
            s=6 if fill else 9,
            marker=shape,
            facecolors=col if fill else "none",
            edgecolors="none" if fill else col,
            lw=0.48,
            alpha=0.55 if fill else 0.95,
        )
    a.set_yscale("log")
    a.set(
        xlim=(-0.03, 3.05),
        ylim=(2.8, 31.5),
        xticks=[0, 0.5, 1, 1.5, 2, 2.5, 3],
        xticklabels=["0", "0.5", "1", "1.5", "2", "2.5", "3"],
        yticks=[3, 5, 8, 12, 20, 30],
        yticklabels=["3", "5", "8", "12", "20", "30"],
    )
    a.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    save(a, "peaks", out)
    a = axes("Excess speed (m/s)", "UAV segments", 104, 32)
    edges = np.arange(-5, 1.51, 0.25)
    h, _ = np.histogram(np.log10(peak - 3), edges)
    assert h.sum() == len(peak)
    a.bar((edges[1:] + edges[:-1]) * 0.5, h, width=0.222, color=blue, edgecolor="none")
    a.set(
        xticks=range(-5, 2),
        xticklabels=[r"$10^{" + str(k) + "}$" for k in range(-5, 2)],
        yticks=[0, 50, 100, 150, 200],
        ylim=(0, 210),
        xlim=(-5.08, 1.58),
    )
    print("violation histogram", h)
    save(a, "excess", out)
    raw = dates()
    a = axes("Day of month", "Slots over limit (%)", 106)
    for start, shape, col, label in [(0, "o", blue, "September"), (28, "^", red, "November")]:
        a.plot(
            range(1, 29),
            raw["legacy"][0][start : start + 28],
            shape,
            color=col,
            ms=3.15,
            mew=0.6,
            mfc=col if not start else "white",
            label=label,
        )
    assert max(raw["current"][0]) == 0
    a.set(xlim=(0.6, 28.5), ylim=(0, 7.9), xticks=[1, 7, 14, 21, 28], yticks=[0, 2, 4, 6])
    a.legend(ncol=2, loc="upper center")
    save(a, "violations", out)
