#!/usr/bin/env python
"""Final analysis: every model on the same images, seeds and tests.

    python code/scripts/final_analysis.py Results/raw --out Results/analysis

Input: the nine bundle folders (<Run>_final) copied from the cluster.
    diffusion runs  A A1 A2 (epsilon)   Av Av1 Av2 (v-prediction)   two arms each: plain, bp
    references      EDSR SwinIR ESRGAN  (pretrained, deterministic, never trained here)
Output: report.md, tables/*.csv, figures/*.png

Design
  * The image is the unit. A diffusion value for an image is the mean over its seeds, and for a
    family (A, Av) also the mean over its three training runs. Seeds and runs are never treated
    as independent samples of images.
  * Every paired test is "ours minus reference" on the same image: mean difference with a
    bootstrap 95% CI, Wilcoxon signed-rank p, and the fraction of images where ours is better.
    Holm correction is applied inside each pre-defined family of tests (primary: BSD100 and
    Urban100; secondary: DIV2K; robustness). Set5 and Set14 are too small for a rank test
    (n=5, n=14) and are descriptive only.
  * LR consistency is a dB value that is +inf when the output is bit-exact after downsampling,
    so it is never averaged. It is reported as the fraction of exact outputs and the median dB
    of the rest.
  * Run-to-run spread is reported as the min and max over the three runs of a family, not as a
    standard error: three runs cannot support a variance estimate beyond a range.
  * Integrity checks run first and are written at the top of the report. The script stops
    if one fails.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FAMILIES = {"A": ["A", "A1", "A2"], "Av": ["Av", "Av1", "Av2"]}
RUN_FAMILY = {r: f for f, rs in FAMILIES.items() for r in rs}
RUNS = [r for rs in FAMILIES.values() for r in rs]
BASELINES = ["EDSR", "SwinIR", "ESRGAN"]
ARMS = ["plain", "bp"]
PRIMARY_DS = ["bsd100", "urban100"]
SECONDARY_DS = ["div2k_val"]
DESCRIPTIVE_DS = ["set5", "set14"]
ALL_DS = PRIMARY_DS + SECONDARY_DS + DESCRIPTIVE_DS
STRENGTHS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
CONDS = ["blur1.0", "noise10", "jpeg30"]
ROBUST_S = [0.4, 1.0]
METRICS = ["lpips", "psnr", "ssim"]
BETTER = {"lpips": -1, "psnr": +1, "ssim": +1}
EXPECTED_IMAGES = {"bsd100": 100, "urban100": 100, "div2k_val": 20, "set5": 5, "set14": 14}
N_BOOT = 5000

# colour-blind-safe (Okabe-Ito) plus line style, so colour is never the only cue
STYLE = {
    ("A", "plain"): dict(color="#0072B2", ls="-", marker="o"),
    ("A", "bp"): dict(color="#0072B2", ls="--", marker="s"),
    ("Av", "plain"): dict(color="#D55E00", ls="-", marker="o"),
    ("Av", "bp"): dict(color="#D55E00", ls="--", marker="s"),
}
BASE_STYLE = {"EDSR": ("#009E73", ":"), "SwinIR": ("#CC79A7", "-."), "ESRGAN": ("#555555", (0, (1, 3))),
              "ResShift": ("#E69F00", (0, (5, 1, 1, 1)))}


# ------------------------------------------------------------------ loading

def _rows_from_group(d: dict, run: str, arm: str, extra: dict | None = None) -> list[dict]:
    out = []
    ckpt = d.get("provenance", {}).get("checkpoint", "")
    for ps in d["per_seed"]:
        r = dict(run=run, arm=arm, dataset=d["dataset"], image=d["image"],
                 strength=round(float(d["strength"]), 2), seed=int(ps["seed"]),
                 lpips=ps["lpips"], psnr=ps["psnr"], ssim=ps["ssim"], lr=ps["lr_consistency"],
                 seconds=ps["seconds"], ckpt=ckpt)
        if extra:
            r.update(extra)
        out.append(r)
    return out


def load_sweeps(root: str) -> pd.DataFrame:
    rows = []
    for run in RUNS:
        for arm in ARMS:
            for f in glob.glob(os.path.join(root, f"{run}_final", "results", f"final_{run}", arm, "*", "*.json")):
                rows += _rows_from_group(json.load(open(f)), run, arm)
    return pd.DataFrame(rows)


def load_css(root: str) -> pd.DataFrame:
    """Cross-seed deviation (mean over pixels of the per-pixel std over seeds), one value per group.
    Undefined at s=0 (no sampling), so those groups are skipped."""
    rows = []
    for run in RUNS:
        for arm in ARMS:
            for f in glob.glob(os.path.join(root, f"{run}_final", "results", f"final_{run}", arm, "*", "*.json")):
                d = json.load(open(f))
                if d.get("cross_seed_std") is None:
                    continue
                rows.append(dict(run=run, arm=arm, dataset=d["dataset"], image=d["image"],
                                 strength=round(float(d["strength"]), 2), css=float(d["cross_seed_std"])))
    return pd.DataFrame(rows)


def load_training(root: str) -> pd.DataFrame:
    """Training loss per run. For Av1/Av2 the log counts steps from 0 as well."""
    rows = []
    for run in RUNS:
        f = os.path.join(root, f"{run}_final", f"ckpt_{run}", "train_log.jsonl")
        if not os.path.exists(f):
            continue
        for line in open(f):
            if line.strip():
                d = json.loads(line)
                rows.append(dict(run=run, step=int(d["step"]), loss=float(d["loss"])))
    return pd.DataFrame(rows)


def load_robust(root: str) -> pd.DataFrame:
    rows = []
    for run in RUNS:
        for cond in CONDS:
            for arm in ARMS:
                pat = os.path.join(root, f"{run}_final", "results", f"robust_{run}_{cond}", arm, "bsd100", "*.json")
                for f in glob.glob(pat):
                    rows += _rows_from_group(json.load(open(f)), run, arm, dict(cond=cond))
    return pd.DataFrame(rows)


def _load_base(path_glob: str, model: str, extra: dict | None = None) -> list[dict]:
    rows = []
    for f in glob.glob(path_glob):
        if os.path.basename(f).startswith("._"):      # macOS AppleDouble files inside a Mac-made tarball
            continue
        d = json.load(open(f))
        r = dict(model=model, dataset=d["dataset"], image=d["image"], lpips=d["lpips"], psnr=d["psnr"],
                 ssim=d["ssim"], lr=d["lr_consistency"], seconds=d["seconds"])
        if extra:
            r.update(extra)
        rows.append(r)
    return rows


def load_baselines(root: str) -> pd.DataFrame:
    rows = []
    for m in BASELINES:
        rows += _load_base(os.path.join(root, f"{m}_final", "results", f"final_{m}", "*", "*.json"), m)
    return pd.DataFrame(rows)


def load_baselines_robust(root: str) -> pd.DataFrame:
    rows = []
    for m in BASELINES:
        for cond in CONDS:
            rows += _load_base(os.path.join(root, f"{m}_final", "results", f"robust_{m}_{cond}", "bsd100", "*.json"),
                               m, dict(cond=cond))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- integrity

def integrity(sw, rb, bl, blr) -> list[tuple[str, bool, str]]:
    res: list[tuple[str, bool, str]] = []

    def add(name, ok, detail=""):
        res.append((name, bool(ok), detail))

    # 1. result counts: every (run, arm, dataset, strength) has every image, every seed
    ok, bad = True, []
    for run in RUNS:
        for arm in ARMS:
            for ds, n_img in EXPECTED_IMAGES.items():
                for s in STRENGTHS:
                    sub = sw[(sw.run == run) & (sw.arm == arm) & (sw.dataset == ds) & (sw.strength == s)]
                    n_seed = 1 if s == 0.0 else 5
                    if sub.image.nunique() != n_img or len(sub) != n_img * n_seed:
                        ok = False
                        bad.append((run, arm, ds, s, sub.image.nunique(), len(sub)))
    add("diffusion sweeps complete: every run, arm, dataset, strength has all images and all seeds "
        "(5 seeds, 1 at s=0)", ok, f"{len(sw)} (image, strength, seed) rows" if ok else str(bad[:5]))

    # 2. identical image sets across all models and baselines
    ok = True
    for ds in EXPECTED_IMAGES:
        ref = set(bl[(bl.model == "EDSR") & (bl.dataset == ds)].image)
        for m in BASELINES:
            ok &= set(bl[(bl.model == m) & (bl.dataset == ds)].image) == ref
        for run in RUNS:
            for arm in ARMS:
                ok &= set(sw[(sw.run == run) & (sw.arm == arm) & (sw.dataset == ds)].image) == ref
    add("the same image names in every model, arm and baseline, per dataset", ok)

    # 3. provenance: each result file was written by the checkpoint of its own run
    bad = sw[sw.apply(lambda r: not r.ckpt.endswith(f"final_{r.run}.pt"), axis=1)] if len(sw) else sw
    badr = rb[rb.apply(lambda r: not r.ckpt.endswith(f"final_{r.run}.pt"), axis=1)] if len(rb) else rb
    add("every result file records the checkpoint of its own run (final_<run>.pt)",
        len(bad) == 0 and len(badr) == 0, f"{sw.ckpt.nunique()} distinct checkpoints in sweeps")

    # 4. all numbers finite except LR consistency
    fin = np.isfinite(sw[METRICS + ["seconds"]].to_numpy()).all() and np.isfinite(bl[METRICS + ["seconds"]].to_numpy()).all()
    add("lpips, psnr, ssim and seconds are finite everywhere", fin)

    # 5. s=0 is the bicubic start: identical for every run and both arms
    s0 = sw[sw.strength == 0.0].groupby(["dataset", "image"])[METRICS].agg(lambda x: x.max() - x.min())
    add("s=0 (bicubic start) is identical for every run and arm", bool((s0.abs() < 1e-5).all().all()),
        f"max spread {float(s0.abs().max().max()):.2e}")

    # 6. robustness: same 50 images everywhere, strengths, seeds
    ok = True
    ref = set(blr[(blr.model == "EDSR") & (blr.cond == "noise10")].image)
    ok &= len(ref) == 50
    for run in RUNS:
        for arm in ARMS:
            for c in CONDS:
                sub = rb[(rb.run == run) & (rb.arm == arm) & (rb.cond == c)]
                ok &= set(sub.image) == ref and len(sub) == 50 * len(ROBUST_S) * 3
    for m in BASELINES:
        for c in CONDS:
            ok &= set(blr[(blr.model == m) & (blr.cond == c)].image) == ref
    ok &= set(rb.strength.unique()) == set(ROBUST_S)
    add("robustness: 50 identical images, s in {0.4, 1.0}, 3 seeds, every run, arm, condition and baseline", ok)

    # 7. replicates are not byte-copies of each other
    a = sw[(sw.arm == "plain") & (sw.dataset == "bsd100") & (sw.strength == 1.0) & (sw.seed == 0)]
    piv = a.pivot_table(index="image", columns="run", values="lpips")
    dup = [(x, y) for i, x in enumerate(RUNS) for y in RUNS[i + 1:] if np.allclose(piv[x], piv[y])]
    add("no two training runs produce identical numbers", not dup, str(dup) if dup else "")
    return res


# ------------------------------------------------------------------- stats

def boot_ci(d: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(d), (N_BOOT, len(d)))
    m = d[idx].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(lo), float(hi)


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run, m = 0.0, len(p)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def paired(ours: np.ndarray, ref: np.ndarray, metric: str, rng, test: bool) -> dict:
    d = ours - ref
    lo, hi = boot_ci(d, rng)
    out = dict(diff=float(d.mean()), lo=lo, hi=hi, win=float(np.mean(BETTER[metric] * d > 0)), n=len(d))
    if test:
        try:
            out["p"] = float(wilcoxon(d).pvalue)
        except ValueError:
            out["p"] = 1.0
    else:
        out["p"] = float("nan")
    return out


def lr_summary(v) -> tuple[float, float]:
    v = np.asarray(v, float)
    exact = np.isinf(v)
    fin = v[~exact]
    return float(exact.mean()), (float(np.median(fin)) if fin.size else float("nan"))


# ------------------------------------------------------------------ tables

def per_image(sw: pd.DataFrame) -> pd.DataFrame:
    g = sw.groupby(["run", "arm", "dataset", "image", "strength"])[METRICS + ["seconds"]].mean().reset_index()
    g["family"] = g.run.map(RUN_FAMILY)
    return g


def family_per_image(pi: pd.DataFrame) -> pd.DataFrame:
    return pi.groupby(["family", "arm", "dataset", "image", "strength"])[METRICS + ["seconds"]].mean().reset_index()


def run_means(pi: pd.DataFrame) -> pd.DataFrame:
    return pi.groupby(["run", "arm", "dataset", "strength"])[METRICS + ["seconds"]].mean().reset_index()


def vs_baselines(fpi, bl, rng) -> pd.DataFrame:
    rows = []
    for fam in FAMILIES:
        for arm in ARMS:
            for ds in ALL_DS:
                for s in STRENGTHS:
                    ours = fpi[(fpi.family == fam) & (fpi.arm == arm) & (fpi.dataset == ds) & (fpi.strength == s)].sort_values("image")
                    for m in BASELINES:
                        ref = bl[(bl.model == m) & (bl.dataset == ds)].sort_values("image")
                        assert list(ours.image) == list(ref.image)
                        r = dict(family=fam, arm=arm, dataset=ds, strength=s, baseline=m, n=len(ours),
                                 seconds_ours=float(ours.seconds.mean()), seconds_ref=float(ref.seconds.mean()))
                        for k in METRICS:
                            c = paired(ours[k].to_numpy(), ref[k].to_numpy(), k, rng, test=(ds not in DESCRIPTIVE_DS and s > 0))
                            r.update({f"{k}_{x}": v for x, v in c.items() if x != "n"})
                            r[f"{k}_ours"] = float(ours[k].mean())
                            r[f"{k}_ref"] = float(ref[k].mean())
                        rows.append(r)
    df = pd.DataFrame(rows)
    return add_holm(df, lambda r: "primary" if r.dataset in PRIMARY_DS else ("secondary" if r.dataset in SECONDARY_DS else None))


def av_vs_a(fpi, rng) -> pd.DataFrame:
    rows = []
    for arm in ARMS:
        for ds in ALL_DS:
            for s in STRENGTHS:
                a = fpi[(fpi.family == "A") & (fpi.arm == arm) & (fpi.dataset == ds) & (fpi.strength == s)].sort_values("image")
                v = fpi[(fpi.family == "Av") & (fpi.arm == arm) & (fpi.dataset == ds) & (fpi.strength == s)].sort_values("image")
                assert list(a.image) == list(v.image)
                r = dict(arm=arm, dataset=ds, strength=s, n=len(a))
                for k in METRICS:
                    c = paired(v[k].to_numpy(), a[k].to_numpy(), k, rng, test=(ds not in DESCRIPTIVE_DS and s > 0))
                    r.update({f"{k}_{x}": val for x, val in c.items() if x != "n"})
                    r[f"{k}_Av"], r[f"{k}_A"] = float(v[k].mean()), float(a[k].mean())
                rows.append(r)
    df = pd.DataFrame(rows)
    return add_holm(df, lambda r: "primary" if r.dataset in PRIMARY_DS else ("secondary" if r.dataset in SECONDARY_DS else None))


def bp_vs_plain(fpi, rng) -> pd.DataFrame:
    """Back-projection effect: bp minus plain, paired per image, within each family."""
    rows = []
    for fam in FAMILIES:
        for ds in ALL_DS:
            for s in STRENGTHS[1:]:
                a = fpi[(fpi.family == fam) & (fpi.arm == "plain") & (fpi.dataset == ds) & (fpi.strength == s)].sort_values("image")
                b = fpi[(fpi.family == fam) & (fpi.arm == "bp") & (fpi.dataset == ds) & (fpi.strength == s)].sort_values("image")
                assert list(a.image) == list(b.image)
                r = dict(family=fam, dataset=ds, strength=s, n=len(a))
                for k in METRICS:
                    c = paired(b[k].to_numpy(), a[k].to_numpy(), k, rng, test=(ds not in DESCRIPTIVE_DS))
                    r.update({f"{k}_{x}": val for x, val in c.items() if x != "n"})
                    r[f"{k}_plain"], r[f"{k}_bp"] = float(a[k].mean()), float(b[k].mean())
                rows.append(r)
    df = pd.DataFrame(rows)
    return add_holm(df, lambda r: "primary" if r.dataset in PRIMARY_DS else ("secondary" if r.dataset in SECONDARY_DS else None))


def add_holm(df: pd.DataFrame, family_of) -> pd.DataFrame:
    df = df.copy()
    for k in METRICS:
        df[f"{k}_p_holm"] = float("nan")
    fam = df.apply(family_of, axis=1)
    for name in ("primary", "secondary", "robust"):
        idx = [(i, k) for i in df.index[fam == name] for k in METRICS if not math.isnan(df.at[i, f"{k}_p"])]
        if not idx:
            continue
        adj = holm([df.at[i, f"{k}_p"] for i, k in idx])
        for (i, k), a in zip(idx, adj):
            df.at[i, f"{k}_p_holm"] = a
    df["test_family"] = fam
    return df


def run_level_order(rm: pd.DataFrame) -> pd.DataFrame:
    """Does every Av run beat every A run (and by how much), per dataset, arm, strength, metric?"""
    rows = []
    for arm in ARMS:
        for ds in ALL_DS:
            for s in STRENGTHS:
                if s == 0:
                    continue
                sub = rm[(rm.arm == arm) & (rm.dataset == ds) & (rm.strength == s)]
                for k in METRICS:
                    a = sub[sub.run.isin(FAMILIES["A"])][k].to_numpy()
                    v = sub[sub.run.isin(FAMILIES["Av"])][k].to_numpy()
                    better = BETTER[k] * (v[:, None] - a[None, :]) > 0
                    rows.append(dict(arm=arm, dataset=ds, strength=s, metric=k,
                                     A_min=a.min(), A_max=a.max(), Av_min=v.min(), Av_max=v.max(),
                                     pairs_Av_better=int(better.sum()), pairs_total=int(better.size)))
    return pd.DataFrame(rows)


def robustness(rb, blr, sw, bl, rng):
    """Degraded-LR results, with the clean result on the same 50 images and seeds 0-2."""
    imgs = sorted(set(rb.image))
    clean = sw[(sw.dataset == "bsd100") & (sw.image.isin(imgs)) & (sw.strength.isin(ROBUST_S)) & (sw.seed.isin([0, 1, 2]))].copy()
    clean["cond"] = "clean"
    rb_all = pd.concat([rb, clean], ignore_index=True)
    pi = rb_all.groupby(["run", "arm", "cond", "image", "strength"])[METRICS].mean().reset_index()
    pi["family"] = pi.run.map(RUN_FAMILY)
    fpi = pi.groupby(["family", "arm", "cond", "image", "strength"])[METRICS].mean().reset_index()
    bclean = bl[(bl.dataset == "bsd100") & (bl.image.isin(imgs))].copy()
    bclean["cond"] = "clean"
    bpi = pd.concat([blr, bclean], ignore_index=True)

    rows = []
    for fam in FAMILIES:
        for arm in ARMS:
            for c in ["clean"] + CONDS:
                for s in ROBUST_S:
                    ours = fpi[(fpi.family == fam) & (fpi.arm == arm) & (fpi.cond == c) & (fpi.strength == s)].sort_values("image")
                    base_clean = fpi[(fpi.family == fam) & (fpi.arm == arm) & (fpi.cond == "clean") & (fpi.strength == s)].sort_values("image")
                    for m in BASELINES:
                        ref = bpi[(bpi.model == m) & (bpi.cond == c)].sort_values("image")
                        assert list(ours.image) == list(ref.image)
                        r = dict(family=fam, arm=arm, cond=c, strength=s, baseline=m, n=len(ours))
                        for k in METRICS:
                            x = paired(ours[k].to_numpy(), ref[k].to_numpy(), k, rng, test=True)
                            r.update({f"{k}_{y}": v for y, v in x.items() if y != "n"})
                            r[f"{k}_ours"] = float(ours[k].mean())
                            r[f"{k}_ours_clean"] = float(base_clean[k].mean())
                            r[f"{k}_ref"] = float(ref[k].mean())
                            r[f"{k}_ref_clean"] = float(bpi[(bpi.model == m) & (bpi.cond == "clean")].sort_values("image")[k].mean())
                        rows.append(r)
    df = pd.DataFrame(rows)
    df = add_holm(df, lambda r: "robust" if r.cond != "clean" else None)
    return df, imgs


def css_table(css: pd.DataFrame) -> pd.DataFrame:
    """Per run: mean over images of the cross-seed deviation; then family mean and min/max over runs."""
    rm = css.groupby(["run", "arm", "dataset", "strength"]).css.mean().reset_index()
    rm["family"] = rm.run.map(RUN_FAMILY)
    g = rm.groupby(["family", "arm", "dataset", "strength"]).css
    out = g.agg(mean="mean", run_min="min", run_max="max").reset_index()
    return out


def css_vs_lpips(css: pd.DataFrame, fpi: pd.DataFrame) -> pd.DataFrame:
    """Per image: does more seed variation go with a larger LPIPS gain over bicubic? Spearman rank correlation."""
    rows = []
    cf = css.assign(family=css.run.map(RUN_FAMILY)).groupby(["family", "arm", "dataset", "image", "strength"]).css.mean().reset_index()
    for fam in FAMILIES:
        for ds in PRIMARY_DS + SECONDARY_DS:
            for s in (0.4, 1.0):
                x = cf[(cf.family == fam) & (cf.arm == "plain") & (cf.dataset == ds) & (cf.strength == s)].set_index("image").css
                l0 = fpi[(fpi.family == fam) & (fpi.arm == "plain") & (fpi.dataset == ds) & (fpi.strength == 0.0)].set_index("image").lpips
                l1 = fpi[(fpi.family == fam) & (fpi.arm == "plain") & (fpi.dataset == ds) & (fpi.strength == s)].set_index("image").lpips
                gain = (l0 - l1).loc[x.index]
                r = spearmanr(x.values, gain.values)
                rows.append(dict(family=fam, dataset=ds, strength=s, n=len(x), spearman_rho=float(r.statistic), p=float(r.pvalue)))
    return pd.DataFrame(rows)


def css_bp_effect(css: pd.DataFrame, rng) -> pd.DataFrame:
    """Back-projection acts on the visible part only: does it change seed variation? bp minus plain, paired per image."""
    cf = css.assign(family=css.run.map(RUN_FAMILY)).groupby(["family", "arm", "dataset", "image", "strength"]).css.mean().reset_index()
    rows = []
    for fam in FAMILIES:
        for ds in PRIMARY_DS + SECONDARY_DS:
            for s in (0.4, 1.0):
                a = cf[(cf.family == fam) & (cf.arm == "plain") & (cf.dataset == ds) & (cf.strength == s)].sort_values("image")
                b = cf[(cf.family == fam) & (cf.arm == "bp") & (cf.dataset == ds) & (cf.strength == s)].sort_values("image")
                d = b.css.to_numpy() - a.css.to_numpy()
                lo, hi = boot_ci(d, rng)
                rows.append(dict(family=fam, dataset=ds, strength=s, plain=float(a.css.mean()), bp=float(b.css.mean()),
                                 diff=float(d.mean()), lo=lo, hi=hi, rel_change=float(d.mean() / a.css.mean())))
    return pd.DataFrame(rows)


def lr_table(sw, bl) -> pd.DataFrame:
    rows = []
    for fam, runs in FAMILIES.items():
        for arm in ARMS:
            for ds in ALL_DS:
                for s in STRENGTHS:
                    v = sw[(sw.run.isin(runs)) & (sw.arm == arm) & (sw.dataset == ds) & (sw.strength == s)].lr
                    e, med = lr_summary(v)
                    rows.append(dict(model=fam, arm=arm, dataset=ds, strength=s, exact_frac=e, median_db_rest=med))
    for m in BASELINES:
        for ds in ALL_DS:
            e, med = lr_summary(bl[(bl.model == m) & (bl.dataset == ds)].lr)
            rows.append(dict(model=m, arm="-", dataset=ds, strength=float("nan"), exact_frac=e, median_db_rest=med))
    return pd.DataFrame(rows)


# --------------------------------------------------------------- formatting

def f3(x):
    return "nan" if x != x else f"{x:.3f}"


def star(p):
    return "*" if (p == p and p < 0.05) else ""


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out + [""]


def span(vals, nd=3):
    return f"{np.mean(vals):.{nd}f} [{np.min(vals):.{nd}f}, {np.max(vals):.{nd}f}]"


# ------------------------------------------------------------------- figures

def fig_strength(rm, bl, out):
    for ds in PRIMARY_DS + SECONDARY_DS:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
        for ax, k in zip(axes, METRICS):
            for fam in FAMILIES:
                for arm in ARMS:
                    sub = rm[(rm.arm == arm) & (rm.dataset == ds) & (rm.run.isin(FAMILIES[fam]))]
                    g = sub.groupby("strength")[k]
                    mean, lo, hi = g.mean(), g.min(), g.max()
                    st = STYLE[(fam, arm)]
                    ax.plot(mean.index, mean.values, label=f"{fam} {arm}", color=st["color"], ls=st["ls"],
                            marker=st["marker"], ms=4, lw=1.6)
                    ax.fill_between(mean.index, lo.values, hi.values, color=st["color"], alpha=0.13, lw=0)
            for m in BASELINES:
                c, ls = BASE_STYLE[m]
                ax.axhline(bl[(bl.model == m) & (bl.dataset == ds)][k].mean(), color=c, ls=ls, lw=1.4, label=m)
            ax.set_xlabel("strength s")
            ax.set_ylabel({"lpips": "LPIPS (lower better)", "psnr": "PSNR dB (higher better)",
                           "ssim": "SSIM (higher better)"}[k])
            ax.grid(alpha=0.25)
        axes[0].legend(fontsize=7.5, ncol=2, frameon=False)
        fig.suptitle(f"{ds}: mean over images; line = mean of three runs, band = min to max of the runs", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"strength_{ds}.png"), dpi=170)
        plt.close(fig)


def fig_plane(rm, bl, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    for ax, ds in zip(axes, PRIMARY_DS + SECONDARY_DS):
        for fam in FAMILIES:
            for arm in ARMS:
                sub = rm[(rm.arm == arm) & (rm.dataset == ds) & (rm.strength == 1.0) & (rm.run.isin(FAMILIES[fam]))]
                st = STYLE[(fam, arm)]
                ax.scatter(sub.psnr, sub.lpips, color=st["color"], marker=st["marker"], s=34,
                           facecolors="none" if arm == "bp" else st["color"], label=f"{fam} {arm} (3 runs)")
        for m in BASELINES:
            b = bl[(bl.model == m) & (bl.dataset == ds)]
            ax.scatter(b.psnr.mean(), b.lpips.mean(), color=BASE_STYLE[m][0], marker="^", s=60, label=m)
        ax.set_xlabel("PSNR dB (higher better)")
        ax.set_ylabel("LPIPS (lower better)")
        ax.set_title(f"{ds}, s = 1.0", fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "perception_distortion.png"), dpi=170)
    plt.close(fig)


def fig_robust(rdf, out):
    conds = ["clean"] + CONDS
    for s in ROBUST_S:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, k in zip(axes, ["lpips", "psnr"]):
            labels = [f"{f} {a}" for f in FAMILIES for a in ARMS] + BASELINES
            w = 0.8 / len(labels)
            for j, lab in enumerate(labels):
                vals = []
                for c in conds:
                    if lab in BASELINES:
                        r = rdf[(rdf.baseline == lab) & (rdf.cond == c) & (rdf.strength == s)].iloc[0]
                        vals.append(r[f"{k}_ref"])
                    else:
                        f, a = lab.split()
                        r = rdf[(rdf.family == f) & (rdf.arm == a) & (rdf.cond == c) & (rdf.strength == s)].iloc[0]
                        vals.append(r[f"{k}_ours"])
                if lab in BASELINES:
                    col = BASE_STYLE[lab][0]
                    hatch = ""
                else:
                    col = STYLE[tuple(lab.split())]["color"]
                    hatch = "//" if lab.endswith("bp") else ""
                ax.bar(np.arange(len(conds)) + j * w, vals, w, color=col, hatch=hatch, edgecolor="white", label=lab)
            ax.set_xticks(np.arange(len(conds)) + 0.4 - w / 2)
            ax.set_xticklabels(conds)
            ax.set_ylabel("LPIPS (lower better)" if k == "lpips" else "PSNR dB (higher better)")
            ax.grid(axis="y", alpha=0.25)
        axes[0].legend(fontsize=7, ncol=2, frameon=False)
        fig.suptitle(f"Degraded LR input, BSD100 first 50 images, ours at s = {s}", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"robustness_s{s}.png"), dpi=170)
        plt.close(fig)


def fig_css(ct, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), sharey=False)
    for ax, ds in zip(axes, PRIMARY_DS + SECONDARY_DS):
        for fam in FAMILIES:
            for arm in ARMS:
                sub_ = ct[(ct.family == fam) & (ct.arm == arm) & (ct.dataset == ds)].sort_values("strength")
                st = STYLE[(fam, arm)]
                ax.plot(sub_.strength, sub_["mean"], color=st["color"], ls=st["ls"], marker=st["marker"], ms=4, lw=1.6,
                        label=f"{fam} {arm}")
                ax.fill_between(sub_.strength, sub_.run_min, sub_.run_max, color=st["color"], alpha=0.13, lw=0)
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel("strength s")
        ax.set_ylabel("cross-seed std (0-1 scale)")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7.5, ncol=2, frameon=False)
    fig.suptitle("Cross-seed deviation (undefined at s = 0); line = mean of three runs, band = min to max", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cross_seed_std.png"), dpi=170)
    plt.close(fig)


def fig_compute(rm, bl, out):
    """Quality against compute: seconds per image (per seed) for each strength, with the references."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, ds in zip(axes, PRIMARY_DS):
        for fam in FAMILIES:
            sub_ = rm[(rm.arm == "plain") & (rm.dataset == ds) & (rm.run.isin(FAMILIES[fam]))]
            g = sub_.groupby("strength")[["seconds", "lpips"]].mean().reset_index()
            g = g[g.strength > 0]
            st = STYLE[(fam, "plain")]
            ax.plot(g.seconds, g.lpips, color=st["color"], ls=st["ls"], marker=st["marker"], ms=5, lw=1.6, label=f"{fam} plain")
            for _, r in g.iterrows():
                ax.annotate(f"{r.strength:g}", (r.seconds, r.lpips), textcoords="offset points", xytext=(4, 4), fontsize=7)
        for m in BASELINES:
            b = bl[(bl.model == m) & (bl.dataset == ds)]
            if m == "ResShift":      # run on a Mac GPU: its seconds are not comparable with the NVIDIA runs
                continue
            ax.scatter(b.seconds.mean(), b.lpips.mean(), color=BASE_STYLE[m][0], marker="^", s=60, label=m)
        ax.set_xscale("log")
        ax.set_xlabel("seconds per image (log scale; numbers on the curves are s)")
        ax.set_ylabel("LPIPS (lower better)")
        ax.set_title(ds, fontsize=10)
        ax.grid(alpha=0.25, which="both")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "quality_vs_compute.png"), dpi=170)
    plt.close(fig)


def fig_hist(fpi, bl, out):
    """Per-image paired differences to EDSR at s = 1 (plain): LPIPS and PSNR."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for i, ds in enumerate(PRIMARY_DS):
        ref = bl[(bl.model == "EDSR") & (bl.dataset == ds)].set_index("image")
        for j, k in enumerate(["lpips", "psnr"]):
            ax = axes[i, j]
            for fam in FAMILIES:
                o = fpi[(fpi.family == fam) & (fpi.arm == "plain") & (fpi.dataset == ds) & (fpi.strength == 1.0)].set_index("image")
                d = (o[k] - ref.loc[o.index, k]).to_numpy()
                ax.hist(d, bins=24, alpha=0.55, color=STYLE[(fam, "plain")]["color"], label=f"{fam} (mean {d.mean():+.3f})" if k == "lpips" else f"{fam} (mean {d.mean():+.2f})")
            ax.axvline(0, color="k", lw=1)
            ax.set_xlabel(("LPIPS" if k == "lpips" else "PSNR dB") + " difference to EDSR (ours minus EDSR)")
            ax.set_ylabel("images")
            ax.set_title(f"{ds}, s = 1, plain", fontsize=9)
            ax.legend(fontsize=7.5, frameon=False)
            ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "per_image_vs_edsr.png"), dpi=170)
    plt.close(fig)


def fig_training(tr, out):
    if tr.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, fam in zip(axes, FAMILIES):
        for run in FAMILIES[fam]:
            d = tr[tr.run == run].sort_values("step")
            y = d.loss.rolling(40, min_periods=1).mean()
            ax.plot(d.step / 1000, y, lw=1.2, label=run)
        ax.set_yscale("log")
        ax.set_xlabel("training steps (thousands)")
        ax.set_ylabel("L1 training loss, smoothed")
        ax.set_title(("A: epsilon target" if fam == "A" else "Av: v target") + " (log scale)", fontsize=10)
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "training_loss.png"), dpi=170)
    plt.close(fig)


def fig_lr(lr, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ds = "bsd100"
    for fam in FAMILIES:
        for arm in ARMS:
            sub = lr[(lr.model == fam) & (lr.arm == arm) & (lr.dataset == ds)].sort_values("strength")
            st = STYLE[(fam, arm)]
            axes[0].plot(sub.strength, sub.median_db_rest, color=st["color"], ls=st["ls"], marker=st["marker"], ms=4, label=f"{fam} {arm}")
            axes[1].plot(sub.strength, 100 * sub.exact_frac, color=st["color"], ls=st["ls"], marker=st["marker"], ms=4, label=f"{fam} {arm}")
    for m in BASELINES:
        r = lr[(lr.model == m) & (lr.dataset == ds)].iloc[0]
        axes[0].axhline(r.median_db_rest, color=BASE_STYLE[m][0], ls=BASE_STYLE[m][1], label=m)
    axes[0].set_ylabel("LR consistency, median dB of non-exact outputs")
    axes[1].set_ylabel("outputs bit-exact after downsampling (%)")
    for ax in axes:
        ax.set_xlabel("strength s")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, ncol=2, frameon=False)
    fig.suptitle("BSD100", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "lr_consistency_bsd100.png"), dpi=170)
    plt.close(fig)


# -------------------------------------------------------------------- report

def build_report(checks, sw, bl, rm, vb, ava, order, rdf, rimgs, lr, ct, bpv, cvl, cbp, out):
    L = ["# Final analysis", "",
         "Nine models on the same images, seeds and tests: three runs of model A (epsilon), three of model Av "
         "(v-prediction, warm-started from A), each with a plain and a back-projection (bp) arm, against three "
         "pretrained references (EDSR, SwinIR, ESRGAN). The references are never trained or fine-tuned here.", "",
         "Every value is a mean over images (the unit). Diffusion values are first averaged over seeds, and for a family "
         "also over its three runs. `[a, b]` after a family mean is the min and max of the three runs. "
         "`*` marks a Holm-adjusted p < 0.05 (Wilcoxon signed-rank, within the named test family). "
         "Set5 (5 images) and Set14 (14) are descriptive only.", ""]
    L += ["## 1. Integrity checks", ""]
    L += md_table(["check", "result", "detail"], [[n, "PASS" if ok else "FAIL", d] for n, ok, d in checks])

    # ---- main table
    for ds in PRIMARY_DS + SECONDARY_DS + DESCRIPTIVE_DS:
        n = EXPECTED_IMAGES[ds]
        L += [f"## 2. {ds}  ({n} images)" + ("  [descriptive]" if ds in DESCRIPTIVE_DS else ""), ""]
        for s in ([1.0, 0.6] if ds not in DESCRIPTIVE_DS else [1.0]):
            rows = []
            for fam in FAMILIES:
                for arm in ARMS:
                    sub = rm[(rm.arm == arm) & (rm.dataset == ds) & (rm.strength == s) & (rm.run.isin(FAMILIES[fam]))]
                    e, med = lr_summary(sw[(sw.run.isin(FAMILIES[fam])) & (sw.arm == arm) & (sw.dataset == ds) & (sw.strength == s)].lr)
                    rows.append([f"{fam} {arm}", span(sub.lpips), span(sub.psnr, 2), span(sub.ssim), f"{100*e:.0f}% / {med:.1f}",
                                 f"{sub.seconds.mean():.2f}"])
            for m in BASELINES:
                b = bl[(bl.model == m) & (bl.dataset == ds)]
                e, med = lr_summary(b.lr)
                rows.append([m, f3(b.lpips.mean()), f"{b.psnr.mean():.2f}", f3(b.ssim.mean()), f"{100*e:.0f}% / {med:.1f}", "n/a (Mac GPU)" if m == "ResShift" else f"{b.seconds.mean():.2f}"])
            L += [f"**s = {s}**", ""]
            L += md_table(["model", "LPIPS", "PSNR dB", "SSIM", "LR exact / median dB", "s/img"], rows)

    # ---- paired vs baselines
    L += ["## 3. Diffusion families vs pretrained references (paired per image, ours minus reference)", "",
          "LPIPS: negative is better for ours. PSNR and SSIM: positive is better for ours. "
          "`win` is the fraction of images where ours is better. Full table, all strengths and all metrics: "
          "`tables/vs_baselines.csv`.", ""]
    for ds in PRIMARY_DS + SECONDARY_DS:
        for s in [0.6, 1.0]:
            rows = []
            for fam in FAMILIES:
                for arm in ARMS:
                    for m in BASELINES:
                        r = vb[(vb.family == fam) & (vb.arm == arm) & (vb.dataset == ds) & (vb.strength == s) & (vb.baseline == m)].iloc[0]
                        cell = lambda k, nd: (f"{r[k+'_diff']:+.{nd}f} [{r[k+'_lo']:+.{nd}f}, {r[k+'_hi']:+.{nd}f}]{star(r[k+'_p_holm'])}")
                        rows.append([f"{fam} {arm}", m, cell("lpips", 3), f"{100*r['lpips_win']:.0f}%",
                                     cell("psnr", 2), f"{100*r['psnr_win']:.0f}%", cell("ssim", 3), f"{100*r['ssim_win']:.0f}%"])
            L += [f"### {ds}, s = {s}", ""]
            L += md_table(["ours", "vs", "dLPIPS [95% CI]", "win", "dPSNR dB [CI]", "win", "dSSIM [CI]", "win"], rows)

    # ---- Av vs A
    L += ["## 4. Av family vs A family (paired per image, Av minus A)", "",
          "Image-level comparison of the two families (each averaged over its three runs and five seeds), "
          "then the run-level check: how many of the 9 (Av run, A run) pairs favour Av. "
          "Three runs per family give a range, not a variance estimate.", ""]
    for ds in PRIMARY_DS + SECONDARY_DS:
        rows = []
        for arm in ARMS:
            for s in [0.6, 1.0]:
                r = ava[(ava.arm == arm) & (ava.dataset == ds) & (ava.strength == s)].iloc[0]
                o = {k: order[(order.arm == arm) & (order.dataset == ds) & (order.strength == s) & (order.metric == k)].iloc[0] for k in METRICS}
                cell = lambda k, nd: (f"{r[k+'_diff']:+.{nd}f} [{r[k+'_lo']:+.{nd}f}, {r[k+'_hi']:+.{nd}f}]{star(r[k+'_p_holm'])}")
                rows.append([arm, f"{s}", cell("lpips", 3), f"{o['lpips'].pairs_Av_better}/9", cell("psnr", 2), f"{o['psnr'].pairs_Av_better}/9",
                             cell("ssim", 3), f"{o['ssim'].pairs_Av_better}/9"])
        L += [f"### {ds}", ""]
        L += md_table(["arm", "s", "dLPIPS [CI]", "runs favour Av", "dPSNR [CI]", "runs favour Av", "dSSIM [CI]", "runs favour Av"], rows)

    # ---- per run
    L += ["## 5. Every run separately (s = 1.0)", ""]
    rows = []
    for ds in PRIMARY_DS + SECONDARY_DS:
        for arm in ARMS:
            for run in RUNS:
                r = rm[(rm.run == run) & (rm.arm == arm) & (rm.dataset == ds) & (rm.strength == 1.0)].iloc[0]
                rows.append([ds, arm, run, f3(r.lpips), f"{r.psnr:.2f}", f3(r.ssim)])
    L += md_table(["dataset", "arm", "run", "LPIPS", "PSNR dB", "SSIM"], rows)

    # ---- robustness
    L += ["## 6. Robustness to a degraded LR input", "",
          f"BSD100, the first {len(rimgs)} images. The LR image is degraded after our bicubic downsampling "
          "(blur sigma 1.0; Gaussian noise sigma 10 on the 0-255 scale; JPEG quality 30) and the bicubic upsample is "
          "rebuilt from it. Ours: s as stated, 3 seeds, mean of three runs. The references see the same degraded LR. "
          "`clean` is the same images without degradation. dLPIPS and dPSNR are ours minus reference; "
          "`*` = Holm-adjusted p < 0.05 within the 216 robustness tests. Full table: `tables/robustness.csv`.", ""]
    for s in ROBUST_S:
        rows = []
        for fam in FAMILIES:
            for arm in ARMS:
                for c in ["clean"] + CONDS:
                    r0 = rdf[(rdf.family == fam) & (rdf.arm == arm) & (rdf.cond == c) & (rdf.strength == s)]
                    first = r0.iloc[0]
                    cells = []
                    for m in BASELINES:
                        r = r0[r0.baseline == m].iloc[0]
                        cells.append(f"{r.lpips_diff:+.3f}{star(r.lpips_p_holm)} / {r.psnr_diff:+.2f}{star(r.psnr_p_holm)}")
                    rows.append([f"{fam} {arm}", c, f3(first.lpips_ours), f"{first.psnr_ours:.2f}"] + cells)
        for m in BASELINES:
            for c in ["clean"] + CONDS:
                r = rdf[(rdf.baseline == m) & (rdf.cond == c) & (rdf.strength == s)].iloc[0]
                rows.append([m, c, f3(r.lpips_ref), f"{r.psnr_ref:.2f}", "", "", ""])
        L += [f"### ours at s = {s}", ""]
        L += md_table(["model", "input", "LPIPS", "PSNR dB", "dLPIPS / dPSNR vs EDSR", "vs SwinIR", "vs ESRGAN"], rows)

    # ---- LR consistency across strengths
    L += ["## 7. LR consistency across strengths (BSD100)", "",
          "Exact = output is bit-identical to the LR image after downsampling (+inf dB). Median dB is over the rest.", ""]
    rows = []
    for fam in FAMILIES:
        for arm in ARMS:
            row = [f"{fam} {arm}"]
            for s in STRENGTHS:
                r = lr[(lr.model == fam) & (lr.arm == arm) & (lr.dataset == "bsd100") & (lr.strength == s)].iloc[0]
                row.append(f"{100*r.exact_frac:.0f}% / {r.median_db_rest:.1f}")
            rows.append(row)
    for m in BASELINES:
        r = lr[(lr.model == m) & (lr.dataset == "bsd100")].iloc[0]
        rows.append([m] + [f"{100*r.exact_frac:.0f}% / {r.median_db_rest:.1f}"] * 6)
    L += md_table(["model"] + [f"s={s}" for s in STRENGTHS], rows)

    L += ["## 8. Cross-seed deviation (sample variance, the hallucination proxy)", "",
          "Per-pixel standard deviation across the 5 seeds, averaged over pixels, on the [0, 1] scale, "
          "then averaged over images. It measures sampler variance under our model, not hallucination itself. "
          "Family mean, with the min and max of the three runs in brackets. Zero at s = 0 by construction (no sampling).", ""]
    for ds in PRIMARY_DS + SECONDARY_DS:
        rows = []
        for fam in FAMILIES:
            for arm in ARMS:
                row = [f"{fam} {arm}"]
                for s in STRENGTHS[1:]:
                    r = ct[(ct.family == fam) & (ct.arm == arm) & (ct.dataset == ds) & (ct.strength == s)].iloc[0]
                    row.append(f"{r['mean']:.4f} [{r.run_min:.4f}, {r.run_max:.4f}]")
                rows.append(row)
        L += [f"### {ds}", ""]
        L += md_table(["model"] + [f"s={s}" for s in STRENGTHS[1:]], rows)

    L += ["## 9. Back-projection effect (bp minus plain, paired per image)", "",
          "Family means over three runs. dLPIPS, dPSNR, dSSIM with bootstrap 95% CI; `*` = Holm-adjusted p < 0.05. "
          "Full table: `tables/bp_vs_plain.csv`.", ""]
    for ds in PRIMARY_DS + SECONDARY_DS:
        rows = []
        for fam in FAMILIES:
            for s in [0.6, 1.0]:
                r = bpv[(bpv.family == fam) & (bpv.dataset == ds) & (bpv.strength == s)].iloc[0]
                cell = lambda k, nd: (f"{r[k+'_diff']:+.{nd}f} [{r[k+'_lo']:+.{nd}f}, {r[k+'_hi']:+.{nd}f}]{star(r[k+'_p_holm'])}")
                rows.append([fam, f"{s}", cell("lpips", 4), cell("psnr", 3), cell("ssim", 4)])
        L += [f"### {ds}", ""]
        L += md_table(["family", "s", "dLPIPS [CI]", "dPSNR dB [CI]", "dSSIM [CI]"], rows)

    L += ["## 10. Does seed variation go with the LPIPS gain? (per image, plain arm)", "",
          "Spearman rank correlation across images between the cross-seed deviation at strength s and the LPIPS gain over bicubic "
          "(LPIPS at s=0 minus LPIPS at s). Both are family means per image. This tests the link asked about in H2.", ""]
    rows = [[r.family, r.dataset, f"{r.strength}", f"{r.n}", f"{r.spearman_rho:+.2f}", f"{r.p:.1e}"] for r in cvl.itertuples()]
    L += md_table(["family", "dataset", "s", "images", "Spearman rho", "p"], rows)

    L += ["## 11. Back-projection and seed variation (bp minus plain, paired per image)", "",
          "Back-projection changes only the part of the image the input can see, so it should not reduce the variation "
          "between seeds that comes from invented detail.", ""]
    rows = [[r.family, r.dataset, f"{r.strength}", f"{r.plain:.4f}", f"{r.bp:.4f}", f"{r.diff:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]",
             f"{100*r.rel_change:+.1f}%"] for r in cbp.itertuples()]
    L += md_table(["family", "dataset", "s", "plain", "bp", "difference [95% CI]", "relative"], rows)

    L += ["## 12. Small sets, s = 1, plain arm (descriptive)", ""]
    rows = []
    for ds in DESCRIPTIVE_DS:
        for fam in FAMILIES:
            r = vb[(vb.family == fam) & (vb.arm == "plain") & (vb.dataset == ds) & (vb.strength == 1.0)].iloc[0]
            rows.append([ds, fam, f3(r.lpips_ours), f"{r.psnr_ours:.2f}", f3(r.ssim_ours)])
        for m in BASELINES:
            r = vb[(vb.family == "A") & (vb.arm == "plain") & (vb.dataset == ds) & (vb.strength == 1.0) & (vb.baseline == m)].iloc[0]
            rows.append([ds, m, f3(r.lpips_ref), f"{r.psnr_ref:.2f}", f3(r.ssim_ref)])
    L += md_table(["dataset", "model", "LPIPS", "PSNR dB", "SSIM"], rows)

    L += ["## 13. Files", "",
          "- `tables/vs_baselines.csv`, `tables/av_vs_a.csv`, `tables/run_means.csv`, `tables/run_level_order.csv`, "
          "`tables/robustness.csv`, `tables/lr_consistency.csv`, `tables/cross_seed_std.csv`, `tables/bp_vs_plain.csv`, "
          "`tables/css_vs_lpips.csv`, `tables/css_bp_effect.csv`",
          "- `figures/strength_<dataset>.png`, `figures/perception_distortion.png`, `figures/robustness_s*.png`, "
          "`figures/lr_consistency_bsd100.png`, `figures/cross_seed_std.png`, `figures/quality_vs_compute.png`, "
          "`figures/per_image_vs_edsr.png`, `figures/training_loss.png`", ""]
    open(os.path.join(out, "report.md"), "w").write("\n".join(L))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder holding A_final, Av_final, A1_final ... EDSR_final ...")
    ap.add_argument("--out", default="Results")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    rng = np.random.default_rng(0)

    if os.path.isdir(os.path.join(args.root, "ResShift_final")) and "ResShift" not in BASELINES:
        BASELINES.append("ResShift")   # optional 4th reference (pretrained, stochastic, 5 seeds averaged per image)
        print("  ResShift_final found: ResShift is analysed as a fourth reference")
    print("loading ...", flush=True)
    sw, rb, bl, blr = load_sweeps(args.root), load_robust(args.root), load_baselines(args.root), load_baselines_robust(args.root)
    print(f"  {len(sw)} sweep rows, {len(rb)} robustness rows, {len(bl)} + {len(blr)} baseline rows")

    checks = integrity(sw, rb, bl, blr)
    for n, ok, d in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {n} {d}")
    if not all(ok for _, ok, _ in checks):
        print("integrity check failed, stopping")
        return 1

    pi = per_image(sw)
    fpi = family_per_image(pi)
    rm = run_means(pi)
    vb = vs_baselines(fpi, bl, rng)
    ava = av_vs_a(fpi, rng)
    order = run_level_order(rm)
    rdf, rimgs = robustness(rb, blr, sw, bl, rng)
    lr = lr_table(sw, bl)
    css_raw = load_css(args.root)
    ct = css_table(css_raw)
    bpv = bp_vs_plain(fpi, rng)
    cvl = css_vs_lpips(css_raw, fpi)
    cbp = css_bp_effect(css_raw, rng)
    tr = load_training(args.root)

    t = os.path.join(args.out, "tables")
    vb.to_csv(os.path.join(t, "vs_baselines.csv"), index=False)
    ava.to_csv(os.path.join(t, "av_vs_a.csv"), index=False)
    rm.to_csv(os.path.join(t, "run_means.csv"), index=False)
    order.to_csv(os.path.join(t, "run_level_order.csv"), index=False)
    rdf.to_csv(os.path.join(t, "robustness.csv"), index=False)
    lr.to_csv(os.path.join(t, "lr_consistency.csv"), index=False)
    ct.to_csv(os.path.join(t, "cross_seed_std.csv"), index=False)
    bpv.to_csv(os.path.join(t, "bp_vs_plain.csv"), index=False)
    cvl.to_csv(os.path.join(t, "css_vs_lpips.csv"), index=False)
    cbp.to_csv(os.path.join(t, "css_bp_effect.csv"), index=False)

    fdir = os.path.join(args.out, "figures")
    fig_strength(rm, bl, fdir)
    fig_plane(rm, bl, fdir)
    fig_robust(rdf, fdir)
    fig_lr(lr, fdir)
    fig_css(ct, fdir)
    fig_compute(rm, bl, fdir)
    fig_hist(fpi, bl, fdir)
    fig_training(tr, fdir)
    build_report(checks, sw, bl, rm, vb, ava, order, rdf, rimgs, lr, ct, bpv, cvl, cbp, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
