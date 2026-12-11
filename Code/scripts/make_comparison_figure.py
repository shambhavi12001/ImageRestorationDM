#!/usr/bin/env python
"""Qualitative comparison figures: HR, bicubic, references and our outputs on the same crop.

    python code/scripts/make_comparison_figure.py Results/raw Results/analysis/fig_refs --out Results/analysis/figures/qualitative

Inputs (all produced by the final runs):
    <bundles>/<Run>_final/results/fig_<Run>/images/<arm>/<dataset>/<image>__s<S>__seed<K>.png   diffusion
    <bundles>/<M>_final/results/fig_<M>/images/<dataset>/<image>.png                            references
    <refs>/{hr,lr,bicubic}/<dataset>/<image>.png

Per image it writes two figures:
    <dataset>_<image>_main.png         HR | bicubic | EDSR | SwinIR | ESRGAN | A plain | A bp | Av plain | Av bp
    <dataset>_<image>_replicates.png   HR | A, A1, A2 | Av, Av1, Av2   (plain arm)
The crop is the window of highest gradient energy in the HR image, the same for every column.
Diffusion panels are seed 0 at the chosen strength (default 1.0), runs A and Av for the main figure.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATASETS = ["bsd100", "urban100"]


def load(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def best_crop(hr: np.ndarray, size: int, stride: int = 16) -> tuple[int, int]:
    g = hr.astype(np.float32).mean(2)
    gy, gx = np.abs(np.diff(g, axis=0))[:, :-1], np.abs(np.diff(g, axis=1))[:-1, :]
    e = gx + gy
    H, W = e.shape
    best, pos = -1.0, (0, 0)
    for y in range(0, max(1, H - size), stride):
        for x in range(0, max(1, W - size), stride):
            v = float(e[y:y + size, x:x + size].sum())
            if v > best:
                best, pos = v, (y, x)
    return pos


def panels_figure(panels: list[tuple[str, np.ndarray]], full: np.ndarray, box, size: int, title: str, out: str):
    n = len(panels)
    fig = plt.figure(figsize=(2.1 * (n + 1.6), 2.6))
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1.6] + [1] * n, wspace=0.04)
    ax = fig.add_subplot(gs[0])
    ax.imshow(full)
    y, x = box
    ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), size, size, fill=False, ec="#D55E00", lw=1.6))
    ax.set_title("HR with crop", fontsize=8)
    ax.axis("off")
    for i, (name, img) in enumerate(panels):
        a = fig.add_subplot(gs[i + 1])
        a.imshow(img[y:y + size, x:x + size], interpolation="nearest")
        a.set_title(name, fontsize=8)
        a.axis("off")
    fig.suptitle(title, fontsize=9, y=1.02)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundles")
    ap.add_argument("refs")
    ap.add_argument("--out", default="Results/analysis/figures/qualitative")
    ap.add_argument("--strength", default="1.00", help="strength string as in the file names")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop", type=int, default=128)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def diff(run, arm, ds, name):
        return load(os.path.join(args.bundles, f"{run}_final", "results", f"fig_{run}", "images", arm, ds,
                                 f"{name}__s{args.strength}__seed{args.seed}.png"))

    def ref(model, ds, name):
        return load(os.path.join(args.bundles, f"{model}_final", "results", f"fig_{model}", "images", ds, f"{name}.png"))

    n_done = 0
    for ds in DATASETS:
        names = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(args.refs, "hr", ds)))
        for name in names:
            hr = load(os.path.join(args.refs, "hr", ds, f"{name}.png"))
            bic = load(os.path.join(args.refs, "bicubic", ds, f"{name}.png"))
            box = best_crop(hr, args.crop)
            main_p = [("HR", hr), ("Bicubic", bic)]
            main_p += [(m, ref(m, ds, name)) for m in ("EDSR", "SwinIR", "ESRGAN")]
            main_p += [(f"{r} {a}", diff(r, a, ds, name)) for r in ("A", "Av") for a in ("plain", "bp")]
            for n_, im in main_p:
                assert im.shape == hr.shape, f"{ds}/{name}/{n_}: size {im.shape} differs from HR {hr.shape}"
            ttl = f"{ds} {name}, s = {args.strength}, seed {args.seed}"
            panels_figure(main_p, hr, box, args.crop, ttl, os.path.join(args.out, f"{ds}_{name}_main.png"))
            rep_p = [("HR", hr)] + [(r, diff(r, "plain", ds, name)) for r in ("A", "A1", "A2", "Av", "Av1", "Av2")]
            panels_figure(rep_p, hr, box, args.crop, ttl + ", plain arm, all runs",
                          os.path.join(args.out, f"{ds}_{name}_replicates.png"))
            n_done += 1
    print(f"wrote {2 * n_done} figures to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
