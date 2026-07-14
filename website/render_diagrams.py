"""Render the docs flow-charts to PNG images (embedded in docs/how-it-works.md and
docs/reference.md). Run: python website/render_diagrams.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")

# palette (works fine as a white card on light or dark backgrounds)
ADAPTER = "#F6C177"; CORE = "#8FB8DE"; CORE_BG = "#EAF2FA"
OUT     = "#9ED6A8"; EXTRA = "#C9B6E4"; SPOT = "#F2A9A0"
EDGE    = "#33475b"; TXT = "#1b2a3a"; ARR = "#5a6b7b"


def box(ax, cx, cy, w, h, text, fc, ec=EDGE, fs=11, weight="bold", tc=TXT, alpha=1.0):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                 boxstyle="round,pad=0.02,rounding_size=0.14", lw=1.5,
                 edgecolor=ec, facecolor=fc, alpha=alpha, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            weight=weight, color=tc, zorder=3, linespacing=1.35)


def arrow(ax, p1, p2, text=None, rad=0.0, fs=8.5, color=ARR, dashed=False, toff=(0, 1.1)):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=15, lw=1.6,
                 color=color, linestyle="--" if dashed else "-",
                 connectionstyle=f"arc3,rad={rad}", zorder=1,
                 shrinkA=2, shrinkB=2))
    if text:
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        ax.text(mx + toff[0], my + toff[1], text, ha="center", va="center",
                fontsize=fs, color="#3a4a5a", style="italic", zorder=4)


def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, name):
    p = os.path.join(HERE, name)
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15)
    plt.close(fig); print("wrote", p)


# ---------- 1. pipeline ----------
def pipeline():
    fig, ax = canvas(13, 3.0, (0, 128), (0, 28))
    y = 14
    box(ax, 13, y, 20, 12, "inputs\n(arrays:\ncolours +\ndictionary)", OUT, fs=9)
    box(ax, 42, y, 16, 9, "train\n(label-free)", CORE, fs=10)
    box(ax, 63, y, 14, 9, "trained\nmodel", "#B9D4EC", fs=10)
    box(ax, 84, y, 15, 9, "call every\nspot", CORE, fs=10)
    box(ax, 113, y, 18, 12, "spots\nDataFrame\n(Gene, y, x, z,\nscore, intensity)", OUT, fs=8.5)
    arrow(ax, (23, y), (34, y))
    arrow(ax, (50, y), (56, y))
    arrow(ax, (70, y), (76.5, y))
    arrow(ax, (91.5, y), (104, y))
    ax.text(63, 23, "sc.fit(colours, dictionary, gene_names, positions, intensity)",
            ha="center", fontsize=8.5, style="italic", color="#3a4a5a")
    save(fig, "pipeline.png")


# ---------- 2. training loop ----------
def training():
    fig, ax = canvas(12.5, 3.7, (0, 122), (0, 30))
    y = 20
    box(ax, 11, y, 18, 9, "spot colour\n7 × 9", SPOT, fs=10)
    box(ax, 33, y, 16, 9, "hide 2\nrandom rounds", "#F4D8B0", fs=10)
    box(ax, 56, y, 20, 9, "MLP sees the\nvisible 5 rounds", CORE, fs=10)
    box(ax, 82, y, 20, 9, "gene\nprobabilities\n(softmax / 292)", "#B9D4EC", fs=9.5)
    box(ax, 108, y, 20, 9, "rebuild HIDDEN\nrounds\n= b × barcode", "#DCEeF7", fs=9.5)
    # loss box below, receives from rebuild on its right edge
    box(ax, 80, 5, 34, 6, "loss = residual on HIDDEN rounds only", OUT, fs=10)
    arrow(ax, (20, y), (25, y))
    arrow(ax, (41, y), (46, y))
    arrow(ax, (66, y), (72, y))
    arrow(ax, (92, y), (98, y))
    arrow(ax, (108, y - 4.5), (96, 8), rad=-0.18)               # rebuild -> loss (right edge)
    arrow(ax, (63, 6.5), (56, y - 4.5), "backprop, no labels", rad=-0.28, toff=(-9, 0.5))  # loss -> MLP
    save(fig, "training.png")


# ---------- 3. prediction ----------
def prediction():
    fig, ax = canvas(11.5, 3.2, (0, 110), (0, 30))
    y = 15
    box(ax, 13, y, 20, 11, "spot colour\nall 7 rounds\nvisible", SPOT, fs=10)
    box(ax, 40, y, 17, 9, "trained MLP", CORE, fs=11)
    box(ax, 66, y, 18, 9, "softmax over\n292 genes", "#B9D4EC", fs=10)
    box(ax, 95, 22, 20, 7.5, "argmax →\ngene call", OUT, fs=10)
    box(ax, 95, 8, 20, 7.5, "max prob →\npmax (confidence)", "#E6DCF2", fs=9.5)
    arrow(ax, (23, y), (31.5, y))
    arrow(ax, (48.5, y), (57, y))
    arrow(ax, (75, y + 1), (85, 22), rad=0.12)
    arrow(ax, (75, y - 1), (85, 8), rad=-0.12)
    save(fig, "prediction.png")


# ---------- 4. architecture ----------
def architecture():
    fig, ax = canvas(10, 5.4, (0, 100), (0, 62))
    # inputs in
    box(ax, 50, 55, 60, 8, "inputs:  colours · dictionary · gene_names · positions · intensity",
        OUT, fs=8.5)
    arrow(ax, (50, 51), (50, 45.5), "", toff=(0, 0))
    # spot_caller package
    ax.add_patch(FancyBboxPatch((5, 12), 90, 32, boxstyle="round,pad=0.02,rounding_size=0.3",
                 lw=1.6, edgecolor=CORE, facecolor=CORE_BG, zorder=0))
    ax.text(50, 41, "spot_caller", ha="center", fontsize=11, weight="bold", color="#2c5a86")
    box(ax, 30, 33, 34, 7, "api.py:  fit / train / call", "#B9D4EC", fs=9.5)
    box(ax, 74, 33, 30, 7, "viz.py  (optional)", EXTRA, fs=9)
    for cx, t in [(16, "model.py"), (33, "train.py"), (50, "infer.py"),
                  (67, "export.py"), (84, "io_utils.py")]:
        box(ax, cx, 21, 15, 7, t, CORE, fs=8.5)
    # spots out
    box(ax, 50, 5, 52, 7, "spots DataFrame:  Gene, y, x, z, score, intensity", OUT, fs=8.5)
    arrow(ax, (50, 11.5), (50, 8.5), "", toff=(0, 0))
    save(fig, "architecture.png")


if __name__ == "__main__":
    pipeline(); training(); prediction(); architecture()
    print("done, 4 diagrams in", HERE)
