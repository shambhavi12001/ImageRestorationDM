"""Adjacent-strength tests promised in the proposal (Wilcoxon signed-rank between neighbouring
strengths, Holm corrected) plus Spearman monotonicity of each metric in s.

    python scripts/adjacent_tests.py Results/raw --out Results/analysis/adjacent

Same conventions as final_analysis.py: the image is the unit (mean over seeds, and over runs for a family),
paired bootstrap interval, Wilcoxon, Holm within the primary and the secondary test family.
Rows: family (A, Av) x arm x dataset x step s_lo -> s_hi, and ResShift (if ResShiftD_final is present).
diff = metric(s_hi) - metric(s_lo). Holm families: primary (bsd100, urban100), secondary (div2k_val).
Writes tables/adjacent_tests.csv, tables/monotonicity.csv and adjacent_tests.md.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_analysis as fa  # noqa: E402

TEST_DS = fa.PRIMARY_DS + fa.SECONDARY_DS


def _fam_of(ds):
    return "primary" if ds in fa.PRIMARY_DS else ("secondary" if ds in fa.SECONDARY_DS else None)


def adjacent(pi: pd.DataFrame, group_col: str, groups, strengths, rng) -> pd.DataFrame:
    rows = []
    for g in groups:
        for arm in fa.ARMS:
            for ds in TEST_DS + fa.DESCRIPTIVE_DS:
                for lo, hi in zip(strengths[:-1], strengths[1:]):
                    a = pi[(pi[group_col] == g) & (pi.arm == arm) & (pi.dataset == ds) & (pi.strength == lo)].sort_values("image")
                    b = pi[(pi[group_col] == g) & (pi.arm == arm) & (pi.dataset == ds) & (pi.strength == hi)].sort_values("image")
                    if a.empty or list(a.image) != list(b.image):
                        continue
                    r = dict(model=g, arm=arm, dataset=ds, s_lo=lo, s_hi=hi, n=len(a))
                    for k in fa.METRICS:
                        x = fa.paired(b[k].to_numpy(), a[k].to_numpy(), k, rng, test=ds in TEST_DS)
                        r.update({f"{k}_{y}": v for y, v in x.items() if y != "n"})
                    rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df = fa.add_holm(df, lambda r: _fam_of(r.dataset))
    return df


def monotonicity(pi: pd.DataFrame, group_col: str, groups, strengths) -> pd.DataFrame:
    rows = []
    for g in groups:
        for arm in fa.ARMS:
            for ds in TEST_DS + fa.DESCRIPTIVE_DS:
                d = pi[(pi[group_col] == g) & (pi.arm == arm) & (pi.dataset == ds) & (pi.strength.isin(strengths))]
                if d.empty:
                    continue
                r = dict(model=g, arm=arm, dataset=ds, n_images=d.image.nunique())
                for k in fa.METRICS:
                    mean_curve = d.groupby("strength")[k].mean().reindex(strengths)
                    rho_mean = spearmanr(strengths, mean_curve.to_numpy())[0]
                    per = []
                    for _, im in d.groupby("image"):
                        v = im.set_index("strength")[k].reindex(strengths)
                        if v.notna().all() and v.nunique() > 1:
                            per.append(spearmanr(strengths, v.to_numpy())[0])
                    r[f"{k}_rho_curve"] = float(rho_mean)
                    r[f"{k}_rho_median_image"] = float(np.median(per)) if per else float("nan")
                rows.append(r)
    return pd.DataFrame(rows)


def write_md(adj, mono, path):
    L = ["# Adjacent-strength tests and monotonicity", "",
         "diff = metric(s_hi) - metric(s_lo), paired over images. Holm over the primary (bsd100, urban100) and secondary (div2k_val) families separately.", ""]
    for model in adj.model.unique():
        for arm in fa.ARMS:
            for ds in TEST_DS:
                g = adj[(adj.model == model) & (adj.arm == arm) & (adj.dataset == ds)]
                if g.empty:
                    continue
                L += [f"### {model}, {arm}, {ds}", "", "| s_lo -> s_hi | dLPIPS [95% CI] | p (Holm) | dPSNR | p (Holm) | dSSIM | p (Holm) |", "|---|---|---|---|---|---|---|"]
                for _, r in g.iterrows():
                    L.append(f"| {r.s_lo:.2f} -> {r.s_hi:.2f} | {r.lpips_diff:+.4f} [{r.lpips_lo:+.4f}, {r.lpips_hi:+.4f}] | {r.lpips_p_holm:.3g} | {r.psnr_diff:+.3f} | {r.psnr_p_holm:.3g} | {r.ssim_diff:+.4f} | {r.ssim_p_holm:.3g} |")
                L.append("")
    L += ["## Spearman monotonicity of each metric in s (plain and bp)", "",
          "rho_curve: Spearman between s and the dataset-mean metric; rho_median_image: median over images of the per-image Spearman.", "",
          "| model | arm | dataset | LPIPS rho curve / image | PSNR rho curve / image | SSIM rho curve / image |", "|---|---|---|---|---|---|"]
    for _, r in mono.iterrows():
        L.append(f"| {r.model} | {r.arm} | {r.dataset} | {r.lpips_rho_curve:+.2f} / {r.lpips_rho_median_image:+.2f} | {r.psnr_rho_curve:+.2f} / {r.psnr_rho_median_image:+.2f} | {r.ssim_rho_curve:+.2f} / {r.ssim_rho_median_image:+.2f} |")
    open(path, "w", encoding="utf8").write("\n".join(L))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="Results/analysis/adjacent")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    rng = np.random.default_rng(0)
    sw = fa.load_sweeps(a.root)
    fpi = fa.family_per_image(fa.per_image(sw))
    adj = adjacent(fpi, "family", list(fa.FAMILIES), fa.STRENGTHS, rng)
    mono = monotonicity(fpi, "family", list(fa.FAMILIES), fa.STRENGTHS)
    if os.path.isdir(os.path.join(a.root, "ResShiftD_final")):
        import resshift_dial as rd
        rs = rd.load_rs(a.root)
        rpi = rd.per_image_rs(rs).assign(model="ResShift")
        adj = pd.concat([adj, adjacent(rpi, "model", ["ResShift"], rd.RS_STRENGTHS, rng)], ignore_index=True)
        mono = pd.concat([mono, monotonicity(rpi, "model", ["ResShift"], rd.RS_STRENGTHS)], ignore_index=True)
    adj.to_csv(os.path.join(a.out, "tables", "adjacent_tests.csv"), index=False)
    mono.to_csv(os.path.join(a.out, "tables", "monotonicity.csv"), index=False)
    write_md(adj, mono, os.path.join(a.out, "adjacent_tests.md"))
    print(f"wrote {a.out}: {len(adj)} adjacent comparisons, {len(mono)} monotonicity rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
