"""Vector figures, each derived from the same four-slot replays."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from pathlib import Path


def figures(z, p, d, out):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "axes.labelpad": 2,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    ink = "#183951"
    rust = "#963D2B"
    stone = "#58786D"
    lt = "#A5AFB7"

    def finish(fig, ax, name):
        ax.set_axisbelow(True)
        fig.savefig(
            out / (name + ".pdf"),
            bbox_inches="tight",
            pad_inches=0.025,
            metadata={"CreationDate": None, "ModDate": None},
        )
        plt.close(fig)

    panels = ["feb", "mar", "apr", "fresh", "blind"]
    tick = ["Feb", "Mar", "Apr", "Jun A", "Jun B"]
    fig, ax = plt.subplots(figsize=(3.98, 1.8))
    x = np.arange(5)
    q = p.pivot(index="part", columns="method", values="rate").loc[panels]
    for tag, color, marker, lab in [
        ("r+map2", ink, "o", "DAGFleet"),
        ("greedy", rust, "s", "Greedy"),
        ("weighted_kmeans", stone, "^", "Weighted $k$-means"),
    ]:
        ax.plot(
            x,
            q[tag],
            color=color,
            marker=marker,
            markersize=4.6 if marker != "^" else 5.2,
            lw=1.2,
            ls="-" if marker == "o" else "--" if marker == "s" else ":",
            label=lab,
            markeredgewidth=0.6,
            markeredgecolor="white",
        )
    ax.set_xticks(x, tick)
    ax.set_ylabel("On-time delivery (%)")
    ax.grid(axis="y", color="#d4d8db", lw=0.45)
    ax.set_ylim(74.8, 82.6)
    ax.set_yticks([75, 77, 79, 81])
    ax.set_xlim(-0.22, 4.22)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.46, 1.005),
        ncol=3,
        fontsize=7.8,
        columnspacing=0.85,
        handletextpad=0.4,
        handlelength=1.5,
        borderaxespad=0.1,
    )
    finish(fig, ax, "panels")
    fig, ax = plt.subplots(figsize=(3.98, 1.62))
    delta = d[d["part"].isin(panels) & (d.method == "greedy")].gap.to_numpy()
    bins = np.arange(np.floor(delta.min()), np.floor(delta.max()) + 2)
    freq, bins, patches = ax.hist(delta, bins=bins, color=ink, rwidth=0.88)
    for e, patch in zip(bins, patches):
        if e < 0:
            patch.set_color(rust)
    ax.set_xlabel("DAGFleet minus Greedy (pp)")
    ax.set_ylabel("Panel-days")
    ax.set_xlim(bins[0] - 0.12, bins[-1] + 0.12)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.grid(axis="y", color="#d4d8db", lw=0.45)
    finish(fig, ax, "daily")
    data = z[z["set"] == "Main"].set_index("method")
    arms = ["r+map2", "greedy", "kmeans", "weighted_kmeans", "current_match"]
    t = data.loc[arms]
    fig, ax = plt.subplots(figsize=(3.71, 1.77))
    pos = np.arange(len(t))
    ax.barh(pos, t.both, color=ink, height=0.58, label="Both")
    ax.barh(pos, t.anyjob - t.both, left=t.both, color=lt, height=0.58, label="One")
    ax.barh(pos, 100 - t.anyjob, left=t.anyjob, color=rust, height=0.58, label="Neither")
    ax.set_yticks(pos, ["DAGFleet", "Greedy", "$k$-means", "Weighted $k$-means", "Matching"])
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel("Vehicle segments (%)")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=3,
        handlelength=1.0,
        columnspacing=1,
        handletextpad=0.48,
        borderaxespad=0.1,
    )
    finish(fig, ax, "segments")
