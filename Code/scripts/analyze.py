"""Turn a results directory into tables, curves and plain-language statistics.

    python scripts/analyze.py --results /work/results/pilot_A --out /work/analysis/pilot_A

Reads every JSON written by scripts/run_sweep.py (both arms if present) and writes

    summary.csv      one row per (arm, dataset, strength): mean over images,
                     bootstrap 95% CI, and the cross-seed std
    tests.csv        paired tests (see below)
    curves.png       each metric against strength, both arms
    tradeoff.png     LPIPS against PSNR, one point per strength
    report.md        the same numbers as text, with the caveats

Statistics, so nobody has to guess what was done:
  * Unit of analysis is the IMAGE. Seeds are averaged inside an image first,
    because five seeds of one image are not five independent images.
  * CI: percentile bootstrap over images, 10,000 resamples, fixed seed.
  * Paired comparisons: Wilcoxon signed-rank on per-image differences, Holm
    correction across all tests in tests.csv.
  * Trend: Spearman correlation between strength and the per-image metric.
  * Back-projection effect: same image, same strength, plain minus bp.
With a pilot of a few images the tests have almost no power. Read them as a
smoke test, not as evidence.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

METRICS = ["lpips", "psnr", "ssim", "lr_consistency", "seconds"]
LABEL = {"lpips": "LPIPS (lower = more natural)", "psnr": "PSNR on Y, dB",
         "ssim": "SSIM on Y", "lr_consistency": "LR consistency, dB",
         "seconds": "seconds per image", "cross_seed_std": "cross-seed std",
         "nfe": "network evaluations"}


def boot_ci(x, n=10_000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(x) == 1:
        return float(x[0]), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def load(results):
    import pandas as pd
    from src.eval.sweep import load_results
    rows = []
    for r in load_results(results):
        m = r["mean"]
        rows.append({"arm": "bp" if r["back_projection"] else "plain",
                     "dataset": r["dataset"], "image": r["image"],
                     "strength": round(float(r["strength"]), 2), "nfe": r["nfe"],
                     "cross_seed_std": r["cross_seed_std"], **m})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy import stats

    df = load(args.results)
    if df.empty:
        print(f"  no result files under {args.results}")
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cols = [c for c in METRICS + ["cross_seed_std", "nfe"] if c in df.columns]

    # ------------------------------------------------------------ summary
    recs = []
    for (arm, ds, s), g in df.groupby(["arm", "dataset", "strength"]):
        rec = {"arm": arm, "dataset": ds, "strength": s, "n_images": len(g)}
        for c in cols:
            mu, lo, hi = boot_ci(g[c].astype(float).values)
            rec[c] = mu
            rec[c + "_lo"], rec[c + "_hi"] = lo, hi
        recs.append(rec)
    summ = pd.DataFrame(recs).sort_values(["arm", "dataset", "strength"])
    summ.to_csv(out / "summary.csv", index=False)

    # -------------------------------------------------------------- tests
    trows = []
    for (arm, ds), g in df.groupby(["arm", "dataset"]):
        wide = {c: g.pivot(index="image", columns="strength", values=c) for c in cols}
        strengths = sorted(g["strength"].unique())
        for c in ("lpips", "psnr", "lr_consistency", "cross_seed_std"):
            if c not in wide:
                continue
            w = wide[c].dropna()
            if len(w) >= 3 and len(strengths) >= 3:
                xs = np.repeat(strengths, len(w))
                ys = np.concatenate([w[s].values for s in strengths])
                if np.nanstd(ys) > 0:
                    rho, p = stats.spearmanr(xs, ys)
                    trows.append({"test": "spearman strength vs " + c, "arm": arm,
                                  "dataset": ds, "n": len(w), "effect": rho, "p": p})
            lo_s, hi_s = strengths[0], strengths[-1]
            if lo_s in w.columns and hi_s in w.columns and len(w) >= 6:
                d = w[hi_s] - w[lo_s]
                if np.any(d != 0):
                    trows.append({"test": f"wilcoxon {c}: s={hi_s} minus s={lo_s}",
                                  "arm": arm, "dataset": ds, "n": len(w),
                                  "effect": float(d.mean()),
                                  "p": stats.wilcoxon(d).pvalue})
    # back-projection effect (plain minus bp), paired by image
    if {"plain", "bp"} <= set(df["arm"]):
        for ds, g in df.groupby("dataset"):
            for s, gs in g.groupby("strength"):
                a = gs[gs.arm == "plain"].set_index("image")
                b = gs[gs.arm == "bp"].set_index("image")
                common = a.index.intersection(b.index)
                for c in ("lr_consistency", "psnr", "lpips"):
                    if c in a and len(common) >= 6:
                        d = (a.loc[common, c] - b.loc[common, c]).astype(float)
                        if np.any(d != 0):
                            trows.append({"test": f"wilcoxon {c}: plain minus bp at s={s}",
                                          "arm": "both", "dataset": ds, "n": len(common),
                                          "effect": float(d.mean()),
                                          "p": stats.wilcoxon(d).pvalue})
    tests = pd.DataFrame(trows)
    if not tests.empty:
        tests["p_holm"] = holm(tests["p"].values)
        tests.to_csv(out / "tests.csv", index=False)

    # ------------------------------------------------------------- curves
    arms = sorted(df["arm"].unique())
    datasets = sorted(df["dataset"].unique())
    show = [c for c in ("lpips", "psnr", "lr_consistency", "cross_seed_std", "seconds")
            if c in cols]
    fig, axes = plt.subplots(len(show), len(datasets), figsize=(4.2 * len(datasets), 2.6 * len(show)),
                             squeeze=False, sharex=True)
    color = {"plain": "#2a6f97", "bp": "#c1440e"}
    for j, ds in enumerate(datasets):
        for i, c in enumerate(show):
            ax = axes[i][j]
            for arm in arms:
                g = summ[(summ.arm == arm) & (summ.dataset == ds)]
                ax.plot(g.strength, g[c], marker="o", color=color.get(arm), label=arm)
                lo, hi = g[c + "_lo"].values, g[c + "_hi"].values
                if not np.all(np.isnan(lo)):
                    ax.fill_between(g.strength, lo, hi, color=color.get(arm), alpha=0.15, linewidth=0)
            if i == 0:
                ax.set_title(ds)
            if j == 0:
                ax.set_ylabel(LABEL[c], fontsize=8)
            if i == len(show) - 1:
                ax.set_xlabel("strength s")
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(args.title or Path(args.results).name, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)

    # ----------------------------------------------------------- tradeoff
    if "lpips" in cols:
        fig, axes = plt.subplots(1, len(datasets), figsize=(4.4 * len(datasets), 3.6), squeeze=False)
        for j, ds in enumerate(datasets):
            ax = axes[0][j]
            for arm in arms:
                g = summ[(summ.arm == arm) & (summ.dataset == ds)]
                ax.plot(g.psnr, g.lpips, "-o", color=color.get(arm), label=arm)
                for _, r in g.iterrows():
                    ax.annotate(f"{r.strength:g}", (r.psnr, r.lpips), fontsize=7,
                                textcoords="offset points", xytext=(4, 4))
            ax.set_xlabel("PSNR on Y, dB (higher = more faithful)")
            ax.set_ylabel("LPIPS (lower = more natural)")
            ax.set_title(ds)
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "tradeoff.png", dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------- report
    lines = [f"# Analysis of {args.results}", ""]
    for (arm, ds), g in summ.groupby(["arm", "dataset"]):
        lines += [f"## {arm} / {ds}  ({int(g.n_images.max())} images)", "",
                  "| s | NFE | LPIPS | PSNR | SSIM | LR cons. | cross-seed std | s/img |",
                  "|---|---|---|---|---|---|---|---|"]
        f = lambda r, c, d=3: (f"{r[c]:.{d}f}" if c in r and not np.isnan(r[c]) else "-")
        for _, r in g.iterrows():
            lines.append(f"| {r.strength:.2f} | {r.nfe:.0f} | {f(r,'lpips')} | {f(r,'psnr',2)} | "
                         f"{f(r,'ssim')} | {f(r,'lr_consistency',1)} | {f(r,'cross_seed_std',4)} | "
                         f"{f(r,'seconds',1)} |")
        lines.append("")
    if not tests.empty:
        lines += ["## Tests (Holm-corrected across this table)", "",
                  "| test | arm | dataset | n | effect | p | p Holm |", "|---|---|---|---|---|---|---|"]
        for _, r in tests.iterrows():
            lines.append(f"| {r.test} | {r.arm} | {r.dataset} | {r.n} | {r.effect:+.3f} | "
                         f"{r.p:.3g} | {r.p_holm:.3g} |")
        lines.append("")
    n_min = int(summ.n_images.min())
    lines += ["## Read this first", "",
              f"* Smallest group has {n_min} images. Below about 20 images the intervals are wide "
              "and the tests cannot detect anything but large effects.",
              "* LR consistency is a measurement on the clamped, quantised output. Back-projection "
              "does not make it exact (clamp to [-1,1] and 8-bit rounding); the number reported here "
              "is the number to quote.",
              "* Results from a partial checkpoint describe that checkpoint, not the final model."]
    (out / "report.md").write_text("\n".join(lines))
    print(f"  wrote {out}/summary.csv tests.csv curves.png tradeoff.png report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
