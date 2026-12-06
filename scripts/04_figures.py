"""Figures for the README from data/processed/classified.npz.

fig_classes.png      top view of the block: IGN classes, my classes, and where they disagree (0.5 m cells,
                     class of the highest point in each cell)
fig_profile.png      a 300 m west-east slice, 4 m wide, through the town hall: points coloured by my class
                     over the same slice coloured by the IGN class
Article style: no title inside the figure, legend outside the map.

Usage: python scripts/04_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
NAMES = ["Ground", "Building", "Vegetation", "Other", "Noise"]
COLORS = ["#b9a27a", "#d1495b", "#3a9d5d", "#4f8fc0", "#222222"]


def top_view(x, y, z, cls, x0, y0, cell=0.5, size=1000):
    n = int(size / cell)
    col = np.clip(((x - x0) / cell).astype(int), 0, n - 1)
    row = np.clip(((y0 + size - y) / cell).astype(int), 0, n - 1)
    order = np.argsort(z)                                    # highest point written last wins
    img = np.full((n, n), -1, dtype=np.int8)
    img[row[order], col[order]] = cls[order]
    return img


def main() -> None:
    d = np.load(ROOT / "data" / "processed" / "classified.npz")
    block = json.loads((ROOT / "results" / "block.json").read_text(encoding="utf-8"))["chosen"]
    x0, y0 = block["block_l93"][:2]
    x, y, z, mine, agency = d["x"], d["y"], d["z"], d["mine"].astype(int), d["agency"].astype(int)
    FIG.mkdir(exist_ok=True)

    cmap = ListedColormap(["#ffffff"] + COLORS)
    a_img = top_view(x, y, z, agency, x0, y0)
    m_img = top_view(x, y, z, mine, x0, y0)
    dis = np.where((a_img < 0) | (m_img < 0), -1, (a_img != m_img).astype(int))
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.6), constrained_layout=True)
    ext = [x0, x0 + 1000, y0, y0 + 1000]
    for a, img, lab in [(ax[0], a_img, "a) IGN LiDAR HD classes"), (ax[1], m_img, "b) This repository")]:
        a.imshow(img + 1, cmap=cmap, vmin=0, vmax=5, extent=ext, interpolation="nearest")
        a.set_xlabel(lab, fontsize=11)
    ax[2].imshow(np.ma.masked_less(dis, 0), cmap=ListedColormap(["#e8e8e8", "#e07a1f"]), vmin=0, vmax=1, extent=ext, interpolation="nearest")
    ax[2].set_xlabel("c) Disagreement (orange)", fontsize=11)
    hx, hy = block["town_hall_l93"]
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
        a.plot(hx, hy, marker="*", ms=12, mec="white", mfc="black")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)] + [Patch(color="#e07a1f", label="Classes differ")],
               loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=10)
    fig.savefig(FIG / "fig_classes.png", dpi=150, bbox_inches="tight")
    print("written:", FIG / "fig_classes.png")

    s = (np.abs(y - hy) < 2) & (np.abs(x - hx) < 150)
    fig, ax = plt.subplots(2, 1, figsize=(14, 6), sharex=True, constrained_layout=True)
    for a, cls, lab in [(ax[0], agency, "IGN LiDAR HD"), (ax[1], mine, "This repository")]:
        k = s & (cls >= 0)
        a.scatter(x[k] - hx, z[k], c=np.array(COLORS)[cls[k]], s=0.6, linewidths=0)
        a.set_ylabel(f"{lab}\nheight IGN69 (m)", fontsize=10)
        a.spines[["top", "right"]].set_visible(False)
    ax[1].set_xlabel("distance from the town hall, west to east (m)", fontsize=10)
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)], loc="lower center", ncol=5,
               frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=10)
    fig.savefig(FIG / "fig_profile.png", dpi=150, bbox_inches="tight")
    print("written:", FIG / "fig_profile.png")


if __name__ == "__main__":
    main()
