"""Editable schematic of a checkpoint and a later handoff during two contacts.

Run with Python 3 and Matplotlib. All geometry uses typographic points with
origin at the upper left. No raster inputs, TeX or network access are needed.
The two snapshots and the small DAG exemplify the service semantics. They
are illustrative, not a particular combination of trace observations.
"""

from pathlib import Path
import math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Ellipse, Rectangle, Arc, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.font_manager import fontManager

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
W, H = 511.2, 201.6
FONT = next(
    f
    for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
    if any(f == s.name for s in fontManager.ttflist)
)
plt.rcParams.update(
    {
        "font.family": FONT,
        "svg.fonttype": "none",
        "text.usetex": False,
        "path.simplify": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.hashsalt": "dagfleet-structure",
        "font.size": 9.0,
    }
)
ink, slate, quiet = "#121C27", "#35465A", "#586878"
blue, link, green, red = "#113F75", "#526E8B", "#00583F", "#922424"
ochre, gold, pale, white = "#664300", "#DCA42B", "#F7D979", "white"
fig = plt.figure(figsize=(W / 72, H / 72), dpi=144, facecolor=white)
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0), aspect="equal")
ax.set_axis_off()
texts = []


def line(points, c=ink, width=0.7, dash="-", z=2):
    x, y = zip(*points)
    return ax.plot(
        x,
        y,
        color=c,
        lw=width,
        ls=dash,
        zorder=z,
        solid_capstyle="round",
        dash_capstyle="butt",
        solid_joinstyle="round",
    )[0]


def poly(points, fill, c=ink, width=0.5, z=3):
    ax.add_patch(
        Polygon(
            points, closed=True, facecolor=fill, edgecolor=c, lw=width, joinstyle="round", zorder=z
        )
    )


def oval(x, y, w, h, fill, c=ink, width=0.5, z=3, dash="-"):
    ax.add_patch(Ellipse((x, y), w, h, fc=fill, ec=c, lw=width, ls=dash, zorder=z))


def rect(x, y, w, h, fill, c=ink, width=0.5, z=3, dash="-"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=c, lw=width, ls=dash, zorder=z))


def text(x, y, s, sz=9, c=ink, bold=False, italic=False, angle=0, ha="center", mask=False):
    box = dict(fc=white, ec="none", pad=1.6) if mask else None
    t = ax.text(
        x,
        y,
        s,
        fontsize=sz,
        color=c,
        ha=ha,
        va="center",
        weight="bold" if bold else "normal",
        style="italic" if italic else "normal",
        rotation=angle,
        zorder=13,
        bbox=box,
    )
    texts.append(t)
    return t


def arrow(x0, y0, x1, y1, c=ink, width=1.2, length=5, height=4, dash="-", z=2):
    d = math.hypot(x0 - x1, y0 - y1)
    u = (x1 - x0) / d
    v = (y1 - y0) / d
    x, y = x1 - length * u, y1 - length * v
    line([(x0, y0), (x + 0.3 * u, y + 0.3 * v)], c, width, dash, z)
    poly(
        [
            (x1, y1),
            (x - 0.5 * height * v, y + 0.5 * height * u),
            (x + 0.5 * height * v, y - 0.5 * height * u),
        ],
        c,
        c,
        0.2,
        z + 0.1,
    )


def road():
    pts = [
        (22, 17),
        (22, 32),
        (22, 49),
        (22, 60),
        (22, 84),
        (33, 85),
        (33, 104),
        (33, 120),
        (22, 125),
        (22, 142),
        (22, 153),
        (22, 171),
        (22, 182),
    ]
    p = MPath(pts, [MPath.MOVETO] + 12 * [MPath.CURVE4])
    for col, w, dash in (
        ("#192737", 24, "-"),
        ("#495461", 22.4, "-"),
        ("#FBF9EF", 21.2, "-"),
        ("#343B42", 19.7, "-"),
        ("#FFF6D9", 0.96, (0, (5, 4))),
    ):
        ax.add_patch(PathPatch(p, fill=False, ec=col, linewidth=w, ls=dash, zorder=1))
    arrow(28, 91, 28, 113, white, 1.2, 5, 4, z=3)
    text(9, 101, "Vehicle motion", 9, ink, True, angle=90)


def taxi(cx, cy):
    # Roof view, with a checker band on both sides and an amber roof sign.
    def pg(coords, f, c=ink, w=0.4, z=5):
        poly([(cx + x, cy + y) for x, y in coords], f, c, w, z)

    for s in [-1, 1]:
        for y in [-10, 6]:
            rect(cx + 6.4 * s - 1, cy + y, 2, 4, ink, "none", 0, 3)
    pg(
        [
            (-4.6, -13),
            (-6.6, -11),
            (-6.6, 10),
            (-5.6, 12),
            (0, 13),
            (5.6, 12),
            (6.6, 10),
            (6.6, -11),
            (4.6, -13),
        ],
        gold,
        ink,
        0.65,
    )
    pg([(-5.3, 5), (-4, 2.9), (4, 2.9), (5.3, 5), (5.5, 8), (-5.5, 8)], "#172B3F")
    pg([(-5.1, -8.4), (-4.2, -5.2), (4.2, -5.2), (5.1, -8.4)], "#182A37")
    line([(cx - 3.9, cy + 6.7), (cx + 4, cy + 6.7)], "#AEC7D2", 0.52, z=7)
    for s in (-1, 1):
        pg([(s * 4.3, -4.5), (s * 5.6, -5.7), (s * 5.6, 3.5), (s * 4.3, 2.7)], "#253F51")
        for j in range(5):
            rect(
                cx + s * 6 - 0.43,
                cy - 4.8 + j * 1.7,
                0.86,
                1.7,
                white if j % 2 else ink,
                "none",
                0,
                7,
            )
        rect(cx + s * 4.25 - 1, cy + 10.5, 2, 0.75, white, "none", 0, 7)
        rect(cx + s * 4.33 - 1, cy - 11.8, 2.1, 1.2, "#8F2318", ink, 0.25, 7)
        rect(cx + s * 7 - 0.9, cy + 3.5, 1.8, 1.3, gold, ink, 0.3, 7)
    rect(cx - 3.2, cy - 2.7, 6.4, 3.1, "#F9E69A", ochre, 0.45, 7)
    line([(cx - 1.8, cy - 0.8), (cx + 1.8, cy - 0.8)], ink, 0.9, z=8)
    oval(cx + 10.6, cy, 2.1, 2.1, blue, white, 0.15, 7)
    for r in (3.3, 5.9, 8.5):
        ax.add_patch(
            Arc((cx + 10.6, cy), 2 * r, 2 * r, theta1=-45, theta2=45, color=blue, lw=1.0, zorder=7)
        )


def rotorcraft(x, y):
    def P(shape, f, c=ink, lw=0.55, z=6):
        poly([(x + i, y + j) for i, j in shape], f, c, lw, z)

    def L(shape, c=ink, lw=0.65, z=6):
        line([(x + i, y + j) for i, j in shape], c, lw, z=z)

    # Four outriggers. The distant pair are slightly foreshortened.
    for side in (-1, 1):
        for a, b, r in [(12, -6.5, 7.5), (17.5, 1.8, 8)]:
            L([(side * 3, 0.3), (side * a, b)], ink, 2.7, 4)
            L([(side * 3, 0.1), (side * a, b - 0.3)], "#8599A7", 1, 4.1)
            rect(x + side * a - 1.55, y + b - 3.1, 3.1, 3.8, slate, ink, 0.38, 5)
            oval(x + side * a, y + b - 3.9, r * 2, 2.4, "#E5EFF3", "#617585", 0.42, 5.1)
            P(
                [
                    (a * side - r, b - 4.4),
                    (a * side - 1, b - 4.3),
                    (a * side + r, b - 3.65),
                    (a * side + 1, b - 3.48),
                ],
                ink,
                ink,
                0.36,
                5.2,
            )
            oval(x + side * a, y + b - 4.3, 2.6, 1.55, "#314D64", ink, 0.36, 5.3)
            rect(x + side * a - 1.3, y + b - 1.35, 2.6, 0.8, "#CE7A21", "none", 0, 5.4)
        L([(4 * side, 3), (7.1 * side, 9.1), (11.2 * side, 9.1)], ink, 1.05)
        L([(5.5 * side, 9.1), (10 * side, 9.1)], ink, 1.2)
    P(
        [(-9, -2), (-5, -5), (5, -5), (9, -2), (7.1, 2.6), (3.8, 4.9), (-3.8, 4.9), (-7.1, 2.6)],
        "#2B475A",
    )
    P([(-9, -2), (-5, -5), (5, -5), (9, -2), (4, 0.2), (-4, 0.2)], "#B5C7D0")
    P([(-6, -2.4), (-4, -4), (4, -4), (6, -2.4), (3, -1), (-3, -1)], "#F2F6F8", "none", 0, 7)
    P([(-4.3, 0.8), (4.3, 0.8), (3.3, 3.3), (-3.3, 3.3)], ink)
    L([(-2.6, 1.8), (2.6, 1.8)], "#E7B949", 0.8, 7)
    rect(x - 3.5, y + 4.2, 7, 3, "#A0AEB8", ink, 0.5, 8)
    for i in range(5):
        L([(-2.1 + i, 5.1), (-2.1 + i, 6.3)], slate, 0.44, 8.3)


def server(x, y):
    # Perspective rack and the 4 x 4 multicore package attached to its side.
    def p(coords, f, c=ink, w=0.5, z=5):
        poly([(x + i, y + j) for i, j in coords], f, c, w, z)

    p([(-13, -9), (-6, -12), (7, -12), (1, -9)], "#D9E1E8")
    p([(1, -9), (7, -12), (7, 7), (1, 10)], "#60788B")
    rect(x - 13, y - 9, 14, 19, "#879BA9", ink, 0.56, 5)
    for j in range(4):
        yy = y - 7.9 + j * 4.44
        rect(x - 12.2, yy, 12.4, 3.7, "#243C52", ink, 0.26, 6)
        rect(x - 11.4, yy + 0.9, 1.3, 1.3, "#B1DBC5", "none", 0, 7)
        for a in range(3):
            line(
                [(x - 8.8, yy + 0.87 + a * 0.84), (x - 1.4, yy + 0.87 + a * 0.84)],
                "#A8BBCB",
                0.38,
                z=7,
            )
    rect(x + 2, y - 1, 11.5, 11.5, green, ink, 0.55, 7)
    for i in range(4):
        for j in range(4):
            rect(x + 3.3 + 2.4 * i, y + 0.29 + 2.4 * j, 1.81, 1.81, pale, ochre, 0.13, 8)
        for j in (1.1, 14.3):
            line([(x + j, y + 1.12 + i * 2.4), (x + j + 0.75, y + 1.12 + i * 2.4)], ink, 0.4, z=6)
        for j in (-2.1, 10.45):
            line([(x + 4.1 + 2.4 * i, y + j), (x + 4.1 + 2.4 * i, y + j + 1)], ink, 0.4, z=6)


def uav(y, k):
    oval(437, y, 130, 49, white, red, 1.02, 2, (0, (5, 3.1)))
    rotorcraft(407, y - 3)
    line([(434, y - 3), (450, y - 3)], blue, 1.6, z=4)
    server(463, y - 3)
    text(407, y + 13.4, "UAV " + str(k), 9.0, ink, True)
    text(464, y + 13.4, "16 cores", 8.6, ink, True)


def state(x, y, k):
    f, c = [(slate, ink), (gold, ochre), (white, slate)][k]
    oval(x, y, 7.6, 7.6, f, c, 0.88, 5)
    if k == 0:
        line([(x - 1.9, y + 0.2), (x - 0.65, y + 1.65), (x + 2.15, y - 1.7)], white, 0.88, z=6)


def dag(y, progress):
    groups = [
        [(65, y)],
        [(86, y - 14), (86, y), (86, y + 14)],
        [(108, y - 8), (108, y + 8)],
        [(130, y - 14), (130, y), (130, y + 14)],
        [(151, y)],
    ]
    for g, h in zip(groups, groups[1:]):
        for a, b in g:
            for c, d in h:
                norm = math.hypot(c - a, d - b)
                ux, uy = (c - a) / norm, (d - b) / norm
                arrow(
                    a + 4 * ux, b + 4 * uy, c - 4.7 * ux, d - 4.7 * uy, slate, 0.66, 2.85, 2.5, z=3
                )
    for n, g in enumerate(groups):
        for x, t in g:
            state(x, t, 0 if n < progress else 1 if n == progress else 2)


def contact(y, top, bottom):
    x0 = 163
    x1 = 367
    arrow(x0, y - 6.2, x1, y - 6.2, blue, 1.5, 6.3, 5.5)
    arrow(x1, y + 6.2, x0, y + 6.2, green, 1.5, 6.3, 5.5)
    text(265, y - 14.6, top, 9.3, blue, True)
    text(265, y + 14.6, bottom, 9.3, green, True)


def draw():
    a, c, b = 44, 102, 160
    road()
    taxi(22, a)
    taxi(22, b)
    rect(49, 2.3, W - 51.5, H - 4.6, "none", "#757E86", 0.76, 1, (0, (4, 2.4)))
    for x, s in [
        (108, "Workflow state"),
        (265, "One-to-one matching"),
        (437, "Airborne edge servers"),
    ]:
        text(x, 12, s, 10, ink, True)
    text(22, 9, "Slot ξ", 9.3, ink, True)
    text(23, 191.4, "Slot ξ + k", 9.3, ink, True)
    dag(a, 0)
    dag(b, 2)
    for y in (a, b):
        line([(43, y), (59, y)], green, 1.1)
    for i, txt in enumerate(("Completed", "Ready", "Blocked")):
        y = c - 13 + 13 * i
        state(92, y, i)
        text(101, y, txt, 8.75, ink, ha="left")
    arrow(64, 58, 64, 146, green, 1.12, 5.1, 4.7, (0, (4, 2.8)))
    text(74, 102, "Saved state", 8.7, green, True, angle=90)
    for y0, y1 in [(a + 17, b - 14), (b - 17, a + 14), (a + 17, c - 7), (b - 17, c + 7)]:
        line([(164, y0), (378, y1)], link, 0.88, (0, (4, 2.5)), 1)
    text(266, c, "Other candidate links", 8.9, slate, True, mask=True)
    contact(a, "Input upload  (b MB)", "Checkpoint return  (0.1b MB)")
    contact(b, "Checkpoint upload  (0.1b MB)", "Result return  (0.1b MB)")
    for k, y in enumerate((a, c, b), 1):
        uav(y, k)
    text(108, 191.4, "Resumed workflow", 9.05, ink, True)
    text(265, 191.4, "Contact required at both slot boundaries", 8.75, ink)
    text(437, 191.4, "Three of eight UAVs shown", 8.75, ink)


def verify():
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for i, t in enumerate(texts):
        bb = t.get_window_extent(r)
        assert (
            0 < bb.x0 < bb.x1 < W * fig.dpi / 72 and 0 < bb.y0 < bb.y1 < H * fig.dpi / 72
        ), t.get_text()
        for v in texts[:i]:
            assert not bb.overlaps(v.get_window_extent(r)), (t.get_text(), v.get_text())


def verify_exports():
    import xml.etree.ElementTree as ET

    svg = ET.parse(OUT / "scene.svg")
    assert len(svg.findall(".//{http://www.w3.org/2000/svg}text")) == len(texts)
    assert not svg.findall(".//{http://www.w3.org/2000/svg}image")
    try:
        import pymupdf
    except ImportError:
        return
    with pymupdf.open(OUT / "scene.pdf") as doc:
        page = doc[0]
        assert abs(page.rect.width - W) < 0.01 and abs(page.rect.height - H) < 0.01
        assert not page.get_images()
        assert all(
            f[2] != "Type3" and len(doc.extract_font(f[0])[-1]) > 0 for f in page.get_fonts()
        )
        assert all(t.get_text() in page.get_text() for t in texts)


if __name__ == "__main__":
    draw()
    verify()
    fig.savefig(OUT / "scene.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / "scene.svg", metadata={"Date": None})
    fig.savefig(OUT / "scene.png", dpi=250)
    verify_exports()
