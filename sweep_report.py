"""Tables and vector figures for the sensitivity sweeps and the two added optimizers.

Rates follow report.py: average over windows and seeds within each date, then
equally over dates and panels. Intervals pair the same dates and reuse the
circular three-day block draws of report.paired_weights.
"""

from report import paired_weights, ROOT, PPO
import numpy as np
import pandas as pd, argparse
from pathlib import Path

MAIN = ["feb", "mar", "apr", "fresh", "blind"]
DEFAULT = {"fleet": "8", "ttl": "4", "batch": "2", "noise": "0.0", "jobnoise": "0.0", "hist": "21"}
NAMES = {
    "r+map2": "DAGFleet",
    "ppo": "PPO-C",
    "point": "Point",
    "greedy": "Greedy",
    "weighted_kmeans": "Weighted $k$-means",
    "kmeans": "$k$-means",
    "current_match": "Matching",
    "pso": "PSO",
    "ga": "GA",
    "sca": "SCA",
    "mbd": "MBD",
    "vtuda": "VTUDA",
    "lra": "LRA-CMA-ES",
    "diffevo": "DiffEvo",
}


def daily(x):
    """Panel-day delivery rate per method; PPO-C averages its five actors on each input."""
    x = x.copy()
    x["arm"] = x.method.replace(dict.fromkeys(PPO, "ppo"))
    x["day"] = x.session.str.split("_").str[0]
    x["rate"] = 100.0 * x.delivered / x.admitted
    b = x.groupby(["arm", "part", "session", "seed", "day"], as_index=False).rate.mean()
    return b.groupby(["arm", "part", "day"]).rate.mean().unstack("arm")


def table(d, ref="r+map2"):
    assert len(d) == 28 * d.index.get_level_values("part").nunique() and not d.isna().any().any()
    w = paired_weights(d.index)
    rows = []
    for arm in d.columns:
        gap = d[ref] - d[arm]
        lo, hi = np.percentile(w @ gap.values, [2.5, 97.5]) if arm != ref else (0.0, 0.0)
        rows.append(
            dict(
                method=arm,
                rate=d[arm].mean(),
                gap=gap.mean(),
                lo=lo,
                hi=hi,
                win=int((gap > 1e-9).sum()),
                days=len(gap),
            )
        )
    return pd.DataFrame(rows)


def sweeps(raw):
    """Summary rows per setting and method, and the panel-day rates behind them."""
    raw = raw.copy()
    raw["value"] = raw["value"].astype(str)
    raw = raw.drop_duplicates(["kind", "value", "part", "session", "seed", "method"])
    out, days = [], []
    for (kind, value), x in raw.groupby(["kind", "value"]):
        assert x.groupby("method").size().eq(1400).all(), (kind, value)
        d = daily(x)
        days.append(d.stack().rename("rate").reset_index().assign(kind=kind, value=value))
        t = table(d)
        t.insert(0, "value", value)
        t.insert(0, "kind", kind)
        extra = x.assign(arm=x.method.replace(dict.fromkeys(PPO, "ppo"))).groupby("arm")
        t["greedy_gap"] = t.method.map(d.sub(d["greedy"], axis=0).mean()) if "greedy" in d else np.nan
        t["bound"] = t.method.map(100 * extra.oracle.sum() / extra.admitted.sum())
        t["ms"] = t.method.map(1000 * extra.policy_s.sum() / extra.checked.sum())
        t["kj"] = t.method.map(extra.energy_j.mean() / 1e3)
        out.append(t)
    z = pd.concat(out, ignore_index=True)
    assert len(z[(z.kind == "fleet") & (z.value == "8")])
    # The default setting is shared by every one-factor sweep and by both grids.
    add = []
    d0 = z[(z.kind == "fleet") & (z.value == "8")]
    for kind, value in DEFAULT.items():
        if kind != "fleet":
            add.append(d0.assign(kind=kind, value=value))
    add.append(d0[d0.method == "r+map2"].assign(kind="coef", value="0.6|2.0"))
    for f in (4, 6, 8, 10):
        for d in (2, 3, 4, 6, 8):
            src = ("fleet", str(f)) if d == 4 else ("ttl", str(d)) if f == 8 else None
            if src:
                cell = z[(z.kind == src[0]) & (z.value == src[1])]
                add.append(cell.assign(kind="grid", value=f"{f}|{d}"))
    z = pd.concat([z, *add], ignore_index=True)
    z = z[~z.duplicated(["kind", "value", "method"])].reset_index(drop=True)
    return z, pd.concat(days, ignore_index=True)[["kind", "value", "arm", "part", "day", "rate"]]


def optimizers(new, archive):
    ref = archive[archive.method.isin(["r+map2", "greedy"])]
    both = pd.concat([ref, new], ignore_index=True)
    key = ["part", "session", "seed"]
    assert both.groupby(key)[["admitted", "pair_hash", "oracle"]].nunique().eq(1).all().all()
    assert new.groupby("method").size().eq(1680).all()
    rows = []
    for name, x in [("Main", both[both.part != "jan"]), ("Jan", both[both.part == "jan"])]:
        t = table(daily(x))
        t.insert(0, "set", name)
        g = x.groupby("method")
        t["calls_per_decision"] = t.method.map(g.calls.sum() / g.decisions.sum())
        t["ms"] = t.method.map(1000 * g.policy_s.sum() / g.checked.sum())
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 7.6,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.labelpad": 2,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "hatch.linewidth": 0.5,
        }
    )
    return plt


# Colour-blind-safe palette; DAGFleet and Greedy keep the hue families of Fig. 2.
# The other direct rules stay within a few tenths of a point of Greedy and are left to sweeps.csv.
LINES = [
    ("r+map2", "#0072B2", "*", "-", 6.6),
    ("ppo", "#CC79A7", "D", "--", 3.3),
    ("point", "#E69F00", "^", "--", 4.0),
    ("greedy", "#D55E00", "o", "--", 3.7),
    ("pso", "#009E73", "s", ":", 3.3),
]
GRID = dict(color="#d9dcdf", lw=0.45)


def save(fig, out, name):
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})


def canvas(plt, left, width, bottom, height, right=0.05, top=0.06, **kwargs):
    """One axes of a fixed physical size, so that panels placed side by side line up."""
    w, h = left + width + right, bottom + height + top
    fig = plt.figure(figsize=(w, h))
    return fig, fig.add_axes([left / w, bottom / h, width / w, height / h], **kwargs)


def bare(ax):
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


BARS = [("greedy", "Lead over Greedy", "#f6b89a", "////"), ("ppo", "Lead over PPO-C", "#ecc6dc", "\\\\\\\\")]


def sensitivity(plt, z, out):
    """Per setting: delivery of six methods (top) and the paired lead of DAGFleet with its 95% interval (bottom)."""
    spec = [
        ("fleet", "sens_fleet", "Fleet size $f$", 1),
        ("ttl", "sens_deadline", "Deadline $D_{\\max}$ (s)", 15),
        ("batch", "sens_load", "Workflows per vehicle $n$", 1),
        ("jobnoise", "sens_noise", "Runtime error $\\sigma$", 1),
    ]
    top = z[z.kind.isin([k for k, *_ in spec]) & z.method.isin([m for m, *_ in BARS])].hi.max()
    handles = []
    for k, (kind, name, label, scale) in enumerate(spec):
        if kind not in set(z.kind):
            continue
        left, width, right, low, bar, gap, line, head = 0.39 if k == 0 else 0.27, 1.40, 0.05, 0.30, 0.40, 0.09, 0.78, 0.05
        w, h = left + width + right, low + bar + gap + line + head
        fig = plt.figure(figsize=(w, h))
        ax = fig.add_axes([left / w, (low + bar + gap) / h, width / w, line / h])
        bx = fig.add_axes([left / w, low / h, width / w, bar / h])
        xs = np.array(sorted(z[(z.kind == kind) & (z.method == "r+map2")].value.astype(float) * scale))
        for m, color, marker, ls, size in LINES:
            t = z[(z.kind == kind) & (z.method == m)].copy()
            t["x"] = t.value.astype(float) * scale
            t = t.sort_values("x")
            ax.plot(
                t.x,
                t.rate,
                color=color,
                marker=marker,
                ls=ls,
                lw=1.1,
                markersize=size,
                markeredgewidth=0.9 if marker == "x" else 0.45,
                markeredgecolor=color if marker == "x" else "white",
                label=NAMES[m],
                zorder=4 if m == "r+map2" else 3,
                clip_on=False,
            )
        step = 0.30 * np.diff(xs).min()
        for i, (m, text, color, hatch) in enumerate(BARS):
            t = z[(z.kind == kind) & (z.method == m)].copy()
            t["x"] = t.value.astype(float) * scale
            t = t.sort_values("x")
            bx.bar(
                t.x + (i - 0.5) * step,
                t.gap,
                width=step * 0.94,
                color=color,
                edgecolor="#2b2b2b",
                lw=0.4,
                hatch=hatch,
                label=text,
                zorder=3,
            )
            bx.errorbar(
                t.x + (i - 0.5) * step,
                t.gap,
                yerr=[t.gap - t.lo, t.hi - t.gap],
                fmt="none",
                ecolor="#1a1a1a",
                elinewidth=0.6,
                capsize=1.3,
                capthick=0.6,
                zorder=4,
            )
        pad = max(0.07 * (xs[-1] - xs[0]), 1.25 * step)
        for a in (ax, bx):
            a.set_xlim(xs[0] - pad, xs[-1] + pad)
            a.set_xticks(xs, [format(v, "g") for v in xs])
            bare(a)
        ax.tick_params(labelbottom=False)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
        ax.grid(**GRID)
        bx.grid(axis="y", **GRID)
        bx.set_ylim(0, 1.08 * top)
        bx.yaxis.set_major_locator(plt.MultipleLocator(3))
        bx.set_xlabel(label)
        if k == 0:
            ax.set_ylabel("Delivery (%)")
            bx.set_ylabel("Lead (pp)")
            fig.align_ylabels([ax, bx])
            handles = [*zip(*[a.get_legend_handles_labels() for a in (ax, bx)])]
        save(fig, out, name)
        plt.close(fig)
    lines, texts = [sum(u, []) for u in handles]
    fig = plt.figure(figsize=(6.9, 0.15))
    fig.legend(
        lines,
        texts,
        loc="center",
        ncol=len(lines),
        fontsize=7.0,
        columnspacing=1.5,
        handletextpad=0.45,
        handlelength=2.4,
        borderpad=0,
        borderaxespad=0,
    )
    save(fig, out, "sens_legend")
    plt.close(fig)


def heat(plt, table, name, out, xlabel, ylabel, xt, yt, low=None, mark=None):
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("yg", ["#fff7bc", "#c2e699", "#41ab5d", "#005a32"])
    cmap.set_under("#f1b6a0")
    rows, cols = table.shape
    fig, ax = canvas(plt, 0.40, 1.06, 0.30, 0.95, right=0.26, top=0.05)
    v = table.to_numpy()
    lo = v.min() if low is None else low
    im = ax.imshow(v, cmap=cmap, aspect="auto", origin="lower", vmin=lo, vmax=v.max())
    for (i, j), u in np.ndenumerate(v):
        shade = (u - lo) / max(v.max() - lo, 1e-9)
        ax.text(
            j,
            i,
            format(u, ".1f"),
            ha="center",
            va="center",
            fontsize=6.0,
            color="white" if shade > 0.62 else "#1a1a1a",
            fontweight="bold" if mark == (i, j) else "normal",
        )
    if mark:
        ax.add_patch(
            plt.Rectangle((mark[1] - 0.5, mark[0] - 0.5), 1, 1, fill=False, ec="#0072B2", lw=1.1, zorder=5)
        )
    ax.set_xticks(np.arange(cols), xt)
    ax.set_yticks(np.arange(rows), yt)
    ax.set_xticks(np.arange(cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="both", length=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for side in ax.spines.values():
        side.set_visible(False)
    box = ax.get_position()
    cax = fig.add_axes([box.x1 + 0.025, box.y0, 0.035, box.height])
    cb = fig.colorbar(im, cax=cax, extend="min" if v.min() < lo else "neither")
    cb.locator = plt.MaxNLocator(3, integer=True)
    cb.update_ticks()
    cb.ax.tick_params(labelsize=6.0, length=1.6, width=0.45, pad=1.5)
    cb.outline.set_linewidth(0.4)
    save(fig, out, name)
    plt.close(fig)


def joint(plt, z, out):
    from matplotlib.colors import LinearSegmentedColormap

    # (a) Paired lead of DAGFleet over Greedy when fleet size and deadline change together.
    grid = z[(z.kind == "grid") & (z.method == "greedy")].copy()
    grid[["f", "d"]] = grid.value.str.split("|", expand=True).astype(int)
    gain = grid.pivot(index="f", columns="d", values="gap")
    assert gain.shape == (4, 5) and not gain.isna().any().any()
    fig = plt.figure(figsize=(1.72, 1.36))
    ax = fig.add_axes([0.03, -0.02, 0.94, 1.10], projection="3d")
    fs, ds = gain.index.to_numpy(float), 15.0 * gain.columns.to_numpy(float)
    X, Y = np.meshgrid(np.arange(len(ds)), np.arange(len(fs)))
    blues = LinearSegmentedColormap.from_list("b", ["#deebf7", "#6baed6", "#0072B2", "#08306b"])
    ax.plot_surface(X, Y, gain.to_numpy(), cmap=blues, lw=0.35, edgecolor="#17364d", alpha=0.95, shade=False)
    ax.scatter(X, Y, gain.to_numpy(), s=3.0, color="#17364d", depthshade=False)
    ax.set_xticks(np.arange(len(ds)), [format(d, "g") for d in ds])
    ax.set_yticks(np.arange(len(fs)), [format(f, "g") for f in fs])
    ax.set_xlabel("$D_{\\max}$ (s)", labelpad=-8.2, fontsize=6.6)
    ax.set_ylabel("Fleet size $f$", labelpad=-9.5, fontsize=6.6)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel("Lead (pp)", labelpad=-10.5, fontsize=6.6, rotation=90)
    plt.setp(ax.get_yticklabels(), ha="right")
    ax.set_zlim(0, np.ceil(gain.to_numpy().max()))
    ax.zaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    ax.tick_params(axis="x", pad=-5.5, labelsize=5.8)
    ax.tick_params(axis="y", pad=-5.5, labelsize=5.8)
    ax.tick_params(axis="z", pad=-4.0, labelsize=5.8)
    ax.view_init(elev=24, azim=35)
    ax.set_box_aspect((1.25, 1.0, 0.8), zoom=0.80)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("white")
        axis.pane.set_edgecolor("#b8bdc2")
        axis.line.set_linewidth(0.5)
        axis._axinfo["grid"].update(color="#d9dcdf", linewidth=0.4)
    save(fig, out, "joint_lead")
    plt.close(fig)

    # (b) Delivery of DAGFleet over the two forward weights of the score.
    coef = z[z.kind == "coef"].copy()
    coef[["a", "g"]] = coef.value.str.split("|", expand=True).astype(float)
    weights = coef.pivot(index="a", columns="g", values="rate")
    assert weights.shape == (5, 5) and not weights.isna().any().any()
    heat(
        plt,
        weights,
        "joint_weights",
        out,
        "Arrival weight $\\gamma$",
        "Weight $\\alpha$",
        [format(g, "g") for g in weights.columns],
        [format(a, "g") for a in weights.index],
        low=np.sort(weights.to_numpy().ravel())[5] - 0.6,
        mark=(list(weights.index).index(0.6), list(weights.columns).index(2.0)),
    )


def figures(z, out):
    plt = style()
    sensitivity(plt, z, out)
    if {"grid", "coef"} <= set(z.kind):
        joint(plt, z, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        nargs="*",
        default=[],
        help="Per-replay rows written by sweeps.py. Without them the figures are redrawn from results/sweeps.csv.",
    )
    parser.add_argument("--optimizers", type=Path, default=ROOT / "results/optimizers.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.optimizers.exists():
        archive = pd.read_csv(ROOT / "results/replays.csv", float_precision="round_trip")
        o = optimizers(pd.read_csv(a.optimizers, float_precision="round_trip"), archive)
        o.to_csv(a.out / "optimizers_overall.csv", index=False, float_format="%.9f")
        print(o.round(3).to_string(index=False))
    if a.raw:
        z, days = sweeps(pd.concat([pd.read_csv(f, dtype={"value": str}) for f in a.raw], ignore_index=True))
        z.to_csv(a.out / "sweeps.csv", index=False, float_format="%.9f")
        days.to_csv(a.out / "sweeps_daily.csv", index=False, float_format="%.6f")
    else:
        z = pd.read_csv(ROOT / "results/sweeps.csv", dtype={"value": str})
    figures(z, a.out)
    print(len(z), "sweep rows")


if __name__ == "__main__":
    main()
