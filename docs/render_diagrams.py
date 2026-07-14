"""Render the README flow-charts to PNG images (so they show in any markdown viewer,
PyCharm included). Run: python docs/render_diagrams.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))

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
    fig, ax = canvas(14, 3.7, (0, 150), (0, 34))
    ax.text(33, 32, "coppafisher_experiments  (separate repo, imports coppafisher)",
            ha="center", fontsize=9, weight="bold", color="#9a6510")
    ax.text(112, 32, "spot_caller  (agnostic, no coppafisher)",
            ha="center", fontsize=9, weight="bold", color="#2c5a86")
    ax.plot([66, 66], [3, 28], ls="--", color="#9aa5ad", lw=1.3, zorder=0)
    y = 16
    box(ax, 13, y, 20, 11, "coppafisher\nnotebook", "#DfE6EC", fs=10)
    box(ax, 42, y, 24, 11, "adapter +\nmake_bundle.py", ADAPTER, fs=10)
    box(ax, 66, y, 16, 13, "input\nbundle\n(.npy)", OUT, fs=9.5)
    # spot_caller container
    ax.add_patch(FancyBboxPatch((80, 5), 52, 22, boxstyle="round,pad=0.02,rounding_size=0.3",
                 lw=1.4, edgecolor=CORE, facecolor=CORE_BG, zorder=0))
    box(ax, 91, y, 15, 9, "train\n(label-free)", CORE, fs=9.5)
    box(ax, 108, y, 13, 9, "trained\nmodel", "#B9D4EC", fs=9.5)
    box(ax, 123, y, 13, 9, "call every\nspot", CORE, fs=9.5)
    box(ax, 143, y, 13, 11, "spots\nCSV", OUT, fs=10)
    arrow(ax, (23, y), (30, y))
    arrow(ax, (54, y), (58, y), "writes", toff=(0, 3.0))
    arrow(ax, (74, y), (83.5, y), "reads", toff=(0, 3.0))
    arrow(ax, (98.5, y), (101.5, y))
    arrow(ax, (114.5, y), (116.5, y))
    arrow(ax, (129.5, y), (136.5, y))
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
    fig, ax = canvas(10, 6.6, (0, 100), (0, 78))
    # coppafisher_experiments: separate repo, dashed box
    ax.add_patch(FancyBboxPatch((5, 56), 90, 18, boxstyle="round,pad=0.02,rounding_size=0.3",
                 lw=1.5, edgecolor="#C79A3A", facecolor="#FBF1DF", ls="--", zorder=0))
    ax.text(50, 71, "coppafisher_experiments   (separate repo · own git · imports coppafisher)",
            ha="center", fontsize=9, weight="bold", color="#9a6510")
    for cx, t in [(22, "coppafisher_\nnotebook.py"), (50, "make_bundle.py"),
                  (78, "reproduce_vmf.py")]:
        box(ax, cx, 62, 24, 8, t, ADAPTER, fs=9)
    # the bundle: the only handoff
    box(ax, 50, 46, 34, 8, "input bundle   (.npy files)", OUT, fs=9.5)
    arrow(ax, (50, 58), (50, 50.2), "writes", toff=(6.5, 0))
    # spot_caller: agnostic core
    ax.add_patch(FancyBboxPatch((5, 5), 90, 32, boxstyle="round,pad=0.02,rounding_size=0.3",
                 lw=1.6, edgecolor=CORE, facecolor=CORE_BG, zorder=0))
    ax.text(50, 34, "spot_caller   (agnostic · no coppafisher)",
            ha="center", fontsize=10, weight="bold", color="#2c5a86")
    box(ax, 20, 26, 24, 8, "bundle.py\n(reads bundle)", "#B9D4EC", fs=9)
    box(ax, 76, 26, 26, 8, "viz.py\n(live Plotly, optional)", EXTRA, fs=9)
    ax.text(50, 19.5, "spot_caller/  package", ha="center", fontsize=8.5,
            weight="bold", color="#2c5a86")
    for cx, t in [(17, "model.py"), (35, "train.py"), (53, "infer.py"), (71, "export.py")]:
        box(ax, cx, 13, 16, 7, t, CORE, fs=9.5)
    arrow(ax, (46, 43), (24, 30.2), "reads", rad=0.12, toff=(-2, 1.5))
    save(fig, "architecture.png")


if __name__ == "__main__":
    pipeline(); training(); prediction(); architecture()
    print("done, 4 diagrams in", HERE)
