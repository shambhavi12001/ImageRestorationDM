"""ResShift's strength dial and back-projection arm, next to A and Av.

    python scripts/resshift_dial.py Results/raw --out Results/analysis/resshift_dial

Needs  <root>/ResShiftD_final/results/final_ResShiftD/{plain,bp}/<dataset>/<image>__s0.25.json
       (and optionally robust_ResShiftD_<cond>/...)  plus the bundles final_analysis.py reads
       (A_final ... Av2_final, and ResShift_final for the cross-hardware check).
Uses final_analysis.py's loaders and statistics (image is the unit, bootstrap intervals,
Wilcoxon with Holm), so every number here is computed the same way as for our own runs.
Writes tables/*.csv, figures/*.png and resshift_dial_report.md under --out.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_analysis as fa  # noqa: E402

RS = "ResShiftD"
DS_ORDER = ["bsd100", "urban100", "div2k_val", "set5", "set14"]
RS_STRENGTHS = [0.0, 0.25, 0.5, 0.75, 1.0]
RS_ROBUST_S = [0.5, 1.0]
NFE_OURS = 50


def load_rs(root: str, folder: str = "final", cond: str | None = None) -> pd.DataFrame:
    rows = []
    sub = f"final_{RS}" if folder == "final" else f"robust_{RS}_{cond}"
    for arm in fa.ARMS:
        pat = os.path.join(root, f"{RS}_final", "results", sub, arm, "*", "*.json")
        for f in glob.glob(pat):
            if os.path.basename(f).startswith("._"):
                continue
            d = json.load(open(f))
            rows += fa._rows_from_group(d, "ResShift", arm, dict(cond=cond) if cond else None)
    return pd.DataFrame(rows)


def load_rs_css(root: str) -> pd.DataFrame:
    rows = []
    for arm in fa.ARMS:
        for f in glob.glob(os.path.join(root, f"{RS}_final", "results", f"final_{RS}", arm, "*", "*.json")):
            if os.path.basename(f).startswith("._"):
                continue
            d = json.load(open(f))
            if d.get("cross_seed_std") is None:
                continue
            rows.append(dict(model="ResShift", arm=arm, dataset=d["dataset"], image=d["image"],
                             strength=round(float(d["strength"]), 2), css=float(d["cross_seed_std"])))
    return pd.DataFrame(rows)


def per_image_rs(rs: pd.DataFrame) -> pd.DataFrame:
    k = ["arm", "dataset", "image", "strength"]
    g = rs.groupby(k)[fa.METRICS + ["seconds"]].mean()
    g["lr"] = rs.groupby(k).lr.median()
    return g.reset_index()


# ------------------------------------------------------------------ integrity

def integrity(rs, rs_pi, ours_pi, mac_bl, rb_rs) -> list[tuple[str, bool, str]]:
    out = []
    ok = True
    bad = []
    for arm in fa.ARMS:
        for ds, n in fa.EXPECTED_IMAGES.items():
            for s in RS_STRENGTHS:
                g = rs_pi[(rs_pi.arm == arm) & (rs_pi.dataset == ds) & (rs_pi.strength == s)]
                if len(g) != n:
                    ok = False; bad.append(f"{arm}/{ds}/s{s}: {len(g)}/{n}")
    out.append(("every arm x dataset x strength has all images", ok, "; ".join(bad[:6]) or "complete"))
    seeds = rs[rs.strength > 0].groupby(["arm", "dataset", "image", "strength"]).seed.nunique()
    out.append(("5 seeds per image for s>0", bool((seeds == 5).all()), f"min {seeds.min()}, max {seeds.max()}"))
    out.append(("no missing or non-finite metrics", bool(np.isfinite(rs[fa.METRICS]).all().all()), ""))
    # s=0 is bicubic, so it must equal our own s=0 numbers image by image
    o0 = ours_pi[ours_pi.strength == 0.0].groupby(["dataset", "image"])[fa.METRICS].mean()
    r0 = rs_pi[(rs_pi.strength == 0.0) & (rs_pi.arm == "plain")].set_index(["dataset", "image"])[fa.METRICS]
    j = o0.join(r0, how="inner", rsuffix="_rs")
    dmax = max((j[m] - j[m + "_rs"]).abs().max() for m in fa.METRICS) if len(j) else float("nan")
    out.append(("s=0 equals our s=0 (same images, same bicubic)", bool(len(j) > 0 and dmax < 1e-4), f"{len(j)} images, max |diff| {dmax:.2e}"))
    # back-projection must raise LR consistency at every generative strength
    lr_ok, det = True, []
    for ds in ("bsd100", "urban100"):
        for s in RS_STRENGTHS[1:]:
            a = rs_pi[(rs_pi.arm == "plain") & (rs_pi.dataset == ds) & (rs_pi.strength == s)].lr
            b = rs_pi[(rs_pi.arm == "bp") & (rs_pi.dataset == ds) & (rs_pi.strength == s)].lr
            _, ma = fa.lr_summary(a); _, mb = fa.lr_summary(b)
            det.append(f"{ds[:3]} s{s}: {ma:.0f}->{mb:.0f}")
            if not (mb > ma + 10):
                lr_ok = False
    out.append(("back-projection raises LR consistency by >10 dB everywhere", lr_ok, ", ".join(det[:4]) + " ..."))
    # same machine-independent model: s=1 plain must agree with the Mac run of the same model
    if mac_bl is not None and len(mac_bl):
        a = rs_pi[(rs_pi.arm == "plain") & (rs_pi.strength == 1.0)].set_index(["dataset", "image"]).lpips
        b = mac_bl.set_index(["dataset", "image"]).lpips
        jj = pd.concat([a, b], axis=1, join="inner", keys=["cluster", "mac"])
        d = float((jj.cluster - jj.mac).abs().mean()) if len(jj) else float("nan")
        mean_d = float((jj.cluster - jj.mac).mean()) if len(jj) else float("nan")
        out.append(("s=1 plain agrees with the Mac run (cluster vs Mac, per image LPIPS)", bool(len(jj) > 0 and abs(mean_d) < 0.01 and d < 0.03),
                    f"{len(jj)} images, mean diff {mean_d:+.4f}, mean |diff| {d:.4f}"))
    return out


# ------------------------------------------------------------------ tables

def models_table(rs_pi, fpi, rng) -> pd.DataFrame:
    rows = []
    frames = [(f, fpi[fpi.family == f]) for f in fa.FAMILIES] + [("ResShift", rs_pi)]
    for name, df in frames:
        for arm in fa.ARMS:
            for ds in DS_ORDER:
                for s in sorted(df[df.dataset == ds].strength.unique()):
                    g = df[(df.arm == arm) & (df.dataset == ds) & (df.strength == s)]
                    if g.empty:
                        continue
                    lo, hi = fa.boot_ci(g.lpips.to_numpy(), rng)
                    ex, med = fa.lr_summary(g["lr"]) if "lr" in g else (np.nan, np.nan)
                    rows.append(dict(model=name, arm=arm, dataset=ds, strength=float(s),
                                     nfe=(round(NFE_OURS * s) if name != "ResShift" else round(4 * s)),
                                     n=len(g), lpips=g.lpips.mean(), lpips_lo=lo, lpips_hi=hi, psnr=g.psnr.mean(),
                                     ssim=g.ssim.mean(), lr_median_db=med, lr_exact=ex, seconds=g.seconds.mean()))
    return pd.DataFrame(rows)


def gain_table(mt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, arm, ds), g in mt.groupby(["model", "arm", "dataset"]):
        g = g.set_index("strength")
        if 0.0 not in g.index or 1.0 not in g.index:
            continue
        L0, L1 = g.lpips[0.0], g.lpips[1.0]
        for s in g.index:
            if s in (0.0,):
                continue
            rows.append(dict(model=m, arm=arm, dataset=ds, strength=s, nfe=g.nfe[s],
                             lpips=g.lpips[s], gain_fraction=(L0 - g.lpips[s]) / (L0 - L1) if L0 != L1 else float("nan")))
    return pd.DataFrame(rows)


def bp_table(rs_pi, rng) -> pd.DataFrame:
    rows = []
    for ds in DS_ORDER:
        for s in RS_STRENGTHS[1:]:
            p = rs_pi[(rs_pi.arm == "plain") & (rs_pi.dataset == ds) & (rs_pi.strength == s)].sort_values("image")
            b = rs_pi[(rs_pi.arm == "bp") & (rs_pi.dataset == ds) & (rs_pi.strength == s)].sort_values("image")
            if p.empty or list(p.image) != list(b.image):
                continue
            r = dict(dataset=ds, strength=s, n=len(p))
            for k in fa.METRICS:
                x = fa.paired(b[k].to_numpy(), p[k].to_numpy(), k, rng, test=ds in fa.PRIMARY_DS + fa.SECONDARY_DS)
                r.update({f"{k}_{y}": v for y, v in x.items() if y != "n"})
            ex_p, med_p = fa.lr_summary(p["lr"]); ex_b, med_b = fa.lr_summary(b["lr"])
            r.update(lr_plain_db=med_p, lr_bp_db=med_b, lr_exact_plain=ex_p, lr_exact_bp=ex_b)
            rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df = fa.add_holm(df, lambda r: "primary" if r.dataset in fa.PRIMARY_DS else ("secondary" if r.dataset in fa.SECONDARY_DS else None))
    return df


def vs_ours_table(rs_pi, fpi, rng) -> pd.DataFrame:
    """ResShift minus ours at the nearest strengths: s=1 exactly, and s=0.5 vs 0.4 / 0.6."""
    rows = []
    pairs = [(1.0, 1.0), (0.5, 0.4), (0.5, 0.6)]
    for fam in fa.FAMILIES:
        for arm in fa.ARMS:
            for ds in fa.PRIMARY_DS + fa.SECONDARY_DS:
                for s_rs, s_o in pairs:
                    a = rs_pi[(rs_pi.arm == arm) & (rs_pi.dataset == ds) & (rs_pi.strength == s_rs)].sort_values("image")
                    o = fpi[(fpi.family == fam) & (fpi.arm == arm) & (fpi.dataset == ds) & (fpi.strength == s_o)].sort_values("image")
                    if a.empty or list(a.image) != list(o.image):
                        continue
                    r = dict(family=fam, arm=arm, dataset=ds, s_resshift=s_rs, s_ours=s_o, n=len(a))
                    for k in fa.METRICS:
                        x = fa.paired(o[k].to_numpy(), a[k].to_numpy(), k, rng, test=True)   # ours minus ResShift
                        r.update({f"{k}_{y}": v for y, v in x.items() if y != "n"})
                    rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df = fa.add_holm(df, lambda r: "primary" if r.dataset in fa.PRIMARY_DS else "secondary")
    return df


def robust_table(root, rs_pi, sw, rng) -> pd.DataFrame:
    parts = []
    for cond in fa.CONDS:
        r = load_rs(root, "robust", cond)
        if len(r):
            parts.append(r)
    if not parts:
        return pd.DataFrame()
    rr = pd.concat(parts, ignore_index=True)
    rpi = rr.groupby(["arm", "cond", "image", "strength"])[fa.METRICS + ["lr"]].mean().reset_index()
    ours = fa.load_robust(root)
    opi = ours.groupby(["run", "arm", "cond", "image", "strength"])[fa.METRICS].mean().reset_index()
    opi["family"] = opi.run.map(fa.RUN_FAMILY)
    ofpi = opi.groupby(["family", "arm", "cond", "image", "strength"])[fa.METRICS].mean().reset_index()
    rows = []
    for arm in fa.ARMS:
        for cond in fa.CONDS:
            for s in RS_ROBUST_S:
                a = rpi[(rpi.arm == arm) & (rpi.cond == cond) & (rpi.strength == s)].sort_values("image")
                if a.empty:
                    continue
                r = dict(arm=arm, cond=cond, s_resshift=s, n=len(a))
                for k in fa.METRICS:
                    r[f"{k}_resshift"] = float(a[k].mean())
                for fam in fa.FAMILIES:
                    s_o = 1.0 if s == 1.0 else 0.4
                    o = ofpi[(ofpi.family == fam) & (ofpi.arm == arm) & (ofpi.cond == cond) & (ofpi.strength == s_o)].sort_values("image")
                    if list(a.image) != list(o.image):
                        continue
                    for k in fa.METRICS:
                        x = fa.paired(o[k].to_numpy(), a[k].to_numpy(), k, rng, test=True)
                        r.update({f"{k}_{fam}_minus_rs": x["diff"], f"{k}_{fam}_lo": x["lo"], f"{k}_{fam}_hi": x["hi"],
                                  f"{k}_{fam}_p": x["p"]})
                    r[f"s_ours_{fam}"] = s_o
                rows.append(r)
    df = pd.DataFrame(rows)
    pc = [c for c in df.columns if c.endswith("_p") and c.split("_")[0] in ("lpips", "psnr")]
    if len(df) and pc:
        flat = [(i, c) for i in df.index for c in pc if pd.notna(df.at[i, c])]
        adj = fa.holm([df.at[i, c] for i, c in flat])
        for c in pc:
            df[c + "_holm"] = np.nan
        for (i, c), v in zip(flat, adj):
            df.at[i, c + "_holm"] = v
    return df


# ------------------------------------------------------------------ figures

def figures(mt: pd.DataFrame, out: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"A": fa.STYLE[("A", "plain")]["color"], "Av": fa.STYLE[("Av", "plain")]["color"], "ResShift": fa.BASE_STYLE["ResShift"][0]}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for j, ds in enumerate(("bsd100", "urban100")):
        for m in ("A", "Av", "ResShift"):
            for arm, ls in (("plain", "-"), ("bp", "--")):
                g = mt[(mt.model == m) & (mt.arm == arm) & (mt.dataset == ds)].sort_values("strength")
                if g.empty: continue
                ax[j].plot(g.strength, g.lpips, ls=ls, marker="o" if arm == "plain" else "s", color=col[m], label=f"{m} {arm}")
        ax[j].set_title(f"{ds}: LPIPS vs strength"); ax[j].set_xlabel("strength s"); ax[j].set_ylabel("LPIPS (lower is better)")
    ax[0].legend(fontsize=8, ncol=2)
    for m in ("A", "Av", "ResShift"):
        g = mt[(mt.model == m) & (mt.arm == "plain") & (mt.dataset == "bsd100") & (mt.strength > 0)].sort_values("nfe")
        ax[2].plot(g.nfe, g.lpips, marker="o", color=col[m], label=m)
    ax[2].set_xscale("log"); ax[2].set_xlabel("network calls per image (NFE)"); ax[2].set_ylabel("LPIPS"); ax[2].set_title("bsd100: LPIPS vs compute")
    ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "resshift_dial.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for j, ds in enumerate(("bsd100", "urban100")):
        for m in ("A", "Av", "ResShift"):
            for arm, ls in (("plain", "-"), ("bp", "--")):
                g = mt[(mt.model == m) & (mt.arm == arm) & (mt.dataset == ds) & (mt.strength > 0)].sort_values("strength")
                if g.empty: continue
                ax[j].plot(g.strength, g.lr_median_db, ls=ls, marker="o" if arm == "plain" else "s", color=col[m], label=f"{m} {arm}")
        ax[j].set_title(f"{ds}: LR consistency"); ax[j].set_xlabel("strength s"); ax[j].set_ylabel("median dB (higher is more faithful)")
    ax[0].legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "resshift_bp.png"), dpi=200); plt.close(fig)


# ------------------------------------------------------------------ report

def f3(x): return "n/a" if pd.isna(x) else f"{x:.3f}"


def report(checks, mt, gt, bt, vt, rt, ct, out):
    L = ["# ResShift strength dial and back-projection", ""]
    L += ["## Integrity checks", ""] + [f"- [{'PASS' if ok else 'FAIL'}] {n}: {d}" for n, ok, d in checks] + [""]
    L += ["## LPIPS / PSNR / LR-consistency by strength (plain arm)", ""]
    for ds in DS_ORDER:
        L += [f"### {ds}", "", "| model | s | NFE | LPIPS [95% CI] | PSNR | SSIM | LR dB (median) | s/img |", "|---|---|---|---|---|---|---|---|"]
        for m in ("A", "Av", "ResShift"):
            for _, r in mt[(mt.model == m) & (mt.arm == "plain") & (mt.dataset == ds)].sort_values("strength").iterrows():
                L.append(f"| {m} | {r.strength:.2f} | {r.nfe:.0f} | {f3(r.lpips)} [{f3(r.lpips_lo)}, {f3(r.lpips_hi)}] | {r.psnr:.2f} | {f3(r.ssim)} | {r.lr_median_db:.1f} | {r.seconds:.2f} |")
        L.append("")
    L += ["## Share of the s=0 to s=1 LPIPS gain reached at each strength (plain)", ""]
    for ds in ("bsd100", "urban100", "div2k_val"):
        L += [f"### {ds}", "", "| model | " + " | ".join(f"s={s}" for s in (0.2, 0.25, 0.4, 0.5, 0.6, 0.75, 0.8)) + " |", "|---|" + "---|" * 7]
        for m in ("A", "Av", "ResShift"):
            g = gt[(gt.model == m) & (gt.arm == "plain") & (gt.dataset == ds)].set_index("strength")
            L.append(f"| {m} | " + " | ".join((f"{100 * g.gain_fraction[s]:.0f}%" if s in g.index else "") for s in (0.2, 0.25, 0.4, 0.5, 0.6, 0.75, 0.8)) + " |")
        L.append("")
    if len(bt):
        L += ["## Back-projection on ResShift (bp minus plain, paired over images)", "",
              "| dataset | s | dLPIPS [95% CI] | dPSNR | LR dB plain -> bp | bit-exact plain -> bp |", "|---|---|---|---|---|---|"]
        for _, r in bt.iterrows():
            L.append(f"| {r.dataset} | {r.strength:.2f} | {r.lpips_diff:+.4f} [{r.lpips_lo:+.4f}, {r.lpips_hi:+.4f}] | {r.psnr_diff:+.2f} | {r.lr_plain_db:.1f} -> {r.lr_bp_db:.1f} | {100 * r.lr_exact_plain:.0f}% -> {100 * r.lr_exact_bp:.0f}% |")
        L.append("")
    if len(vt):
        L += ["## Ours minus ResShift (positive LPIPS = ours worse)", "",
              "| family | arm | dataset | s ours / s ResShift | dLPIPS [95% CI] | dPSNR | ours better on |", "|---|---|---|---|---|---|---|"]
        for _, r in vt.iterrows():
            L.append(f"| {r.family} | {r.arm} | {r.dataset} | {r.s_ours} / {r.s_resshift} | {r.lpips_diff:+.3f} [{r.lpips_lo:+.3f}, {r.lpips_hi:+.3f}] | {r.psnr_diff:+.2f} | {100 * r.lpips_win:.0f}% |")
        L.append("")
    if len(rt):
        L += ["## Robustness (50 bsd100 images, 3 seeds)", "",
              "| arm | cond | s ResShift | LPIPS ResShift | A minus RS (LPIPS) | Av minus RS (LPIPS) | PSNR ResShift |", "|---|---|---|---|---|---|---|"]
        for _, r in rt.iterrows():
            L.append(f"| {r.arm} | {r.cond} | {r.s_resshift} | {f3(r.lpips_resshift)} | {r.get('lpips_A_minus_rs', float('nan')):+.3f} | {r.get('lpips_Av_minus_rs', float('nan')):+.3f} | {r.psnr_resshift:.2f} |")
        L.append("")
    if len(ct):
        L += ["## Seed variation (mean per-pixel std over seeds)", "", "| model | arm | dataset | s | css |", "|---|---|---|---|---|"]
        for _, r in ct.iterrows():
            L.append(f"| {r.model} | {r.arm} | {r.dataset} | {r.strength:.2f} | {r.css:.4f} |")
    open(os.path.join(out, "resshift_dial_report.md"), "w", encoding="utf8").write("\n".join(L))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="Results/analysis/resshift_dial")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    rng = np.random.default_rng(0)
    if not os.path.isdir(os.path.join(a.root, f"{RS}_final")):
        print(f"FATAL: {a.root}/{RS}_final not found (unpack ResShiftD_bundle.tgz there)"); return 1
    print("loading ...", flush=True)
    sw = fa.load_sweeps(a.root)
    rs = load_rs(a.root)
    pi = fa.per_image(sw); fpi = fa.family_per_image(pi)
    rs_pi = per_image_rs(rs)
    swf = sw.assign(family=sw.run.map(fa.RUN_FAMILY))
    lrf = swf.groupby(["family", "arm", "dataset", "image", "strength"]).lr.median().rename("lr").reset_index()
    fpi = fpi.merge(lrf, on=["family", "arm", "dataset", "image", "strength"], how="left")
    ours_pi_lr = sw.groupby(["dataset", "image", "strength"])[fa.METRICS].mean().reset_index()
    mac = pd.DataFrame(fa._load_base(os.path.join(a.root, "ResShift_final", "results", "final_ResShift", "*", "*.json"), "ResShift"))
    checks = integrity(rs, rs_pi, ours_pi_lr, mac if len(mac) else None, None)
    for n, ok, d in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {n}: {d}")
    mt = models_table(rs_pi, fpi, rng); gt = gain_table(mt)
    bt = bp_table(rs_pi, rng); vt = vs_ours_table(rs_pi, fpi, rng); rt = robust_table(a.root, rs_pi, sw, rng)
    ct = load_rs_css(a.root).groupby(["model", "arm", "dataset", "strength"]).css.mean().reset_index()
    t = os.path.join(a.out, "tables")
    mt.to_csv(os.path.join(t, "dial_means.csv"), index=False); gt.to_csv(os.path.join(t, "gain_fraction.csv"), index=False)
    bt.to_csv(os.path.join(t, "bp_effect_resshift.csv"), index=False); vt.to_csv(os.path.join(t, "ours_vs_resshift.csv"), index=False)
    rt.to_csv(os.path.join(t, "robustness_resshift.csv"), index=False); ct.to_csv(os.path.join(t, "seed_variation_resshift.csv"), index=False)
    figures(mt, os.path.join(a.out, "figures"))
    report(checks, mt, gt, bt, vt, rt, ct, a.out)
    print(f"wrote {a.out}")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
