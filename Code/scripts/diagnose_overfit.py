"""Why did Gate 3 fail? Two measurements on the existing overfit checkpoint.

A. One-step denoising. Take each of the ten training crops, noise it to
   timestep t with a fixed noise draw, let the model predict the noise, and
   recover the clean image in a single step. No sampling chain is involved.
   If the model has learned the data, the recovered image beats bicubic at
   moderate t. This isolates the network from the sampler.

B. Sampling chain at several strengths. Same procedure as Gate 3 but with the
   strength s below 1. Low strengths start near the bicubic image and only
   rely on the model at low noise. If the gain over bicubic is positive at
   small s and collapses as s grows, the model is fine at fine detail and
   the failure sits in the high-noise start of the full chain.

Runs on CPU in roughly 20 to 30 minutes, or on a GPU in a few.

    python scripts/diagnose_overfit.py /work/ckpt_overfit_A/latest.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--split", default="div2k_train")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--t-list", type=int, nargs="+", default=[25, 100, 250, 500, 750, 900])
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.6, 1.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    import yaml

    from src.data.datasets import SRDataset
    from src.data.degradation import degrade
    from src.metrics import psnr
    from src.models.diffusion import GaussianDiffusion, to_image_space, to_model_space
    from src.models.unet import UNet
    from src.sampling.strength import StrengthConfig, sample_at_strength

    cfg = yaml.safe_load(Path(args.config).read_text())
    scale = cfg["degradation"]["scale"]
    data_root = cfg["data"]["root"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    T = ck.get("diffusion", {}).get("T", 1000)
    schedule = ck.get("diffusion", {}).get("schedule", "linear")
    base = ck.get("args", {}).get("base", 64)
    patch = ck.get("args", {}).get("patch", 128)

    model = UNet(image_size=patch, base=base).to(device)
    model.load_state_dict(ck["ema"] if args.ema else ck["model"])
    model.eval()
    diffusion = GaussianDiffusion(T=T, schedule=schedule, device=device)
    scfg = StrengthConfig(T=T, scale=scale)

    print(f"\n  checkpoint {args.checkpoint} (step {ck.get('step', -1) + 1}), "
          f"{'EMA' if args.ema else 'raw'} weights, device {device}")

    # The same ten crops as check_overfit.py (same rng stream).
    ds = SRDataset(data_root, args.split, scale=scale, limit=args.n)
    rng = np.random.default_rng(123)
    crops = []
    for sample in ds:
        h, w = sample.hr.shape[:2]
        y = int(rng.integers(0, h - patch + 1))
        x = int(rng.integers(0, w - patch + 1))
        hrc, lr, up = degrade(sample.hr[y:y + patch, x:x + patch], scale)
        crops.append((hrc, lr, up))

    bic = float(np.mean([psnr(up, hrc) for hrc, _, up in crops]))
    print(f"  bicubic mean PSNR over these crops: {bic:.2f} dB")

    # ---------------------------------------------------------------- A
    print("\n  A. one-step recovery of the clean crop from a noised copy")
    print(f"  {'t':>6}{'alpha_bar':>12}{'model dB':>10}{'noisy dB':>10}{'gain vs bicubic':>17}")
    print("  " + "-" * 55)
    hr_t = torch.from_numpy(np.stack([to_model_space(c[0]) for c in crops])).to(device)
    up_t = torch.from_numpy(np.stack([to_model_space(c[2]) for c in crops])).to(device)
    gen = torch.Generator(device="cpu").manual_seed(0)
    noise = torch.randn(hr_t.shape, generator=gen, dtype=hr_t.dtype).to(device)
    rows_a = []
    with torch.no_grad():
        for t in args.t_list:
            tb = torch.full((hr_t.shape[0],), t, device=device, dtype=torch.long)
            x_t = diffusion.q_sample(hr_t, tb, noise)
            # (old, replaced by v-pred support) eps = model(x_t, tb, up_t)
            # (old, replaced by v-pred support) x0 = diffusion.predict_x0_from_eps(x_t, tb, eps).clamp(-1, 1)
            out = model(x_t, tb, up_t)
            x0 = diffusion.x0_from_output(model, out, x_t, tb).clamp(-1, 1)
            m = float(np.mean([psnr(to_image_space(x0[i:i + 1]), crops[i][0])
                               for i in range(len(crops))]))
            nz = float(np.mean([psnr(to_image_space(x_t[i:i + 1].clamp(-1, 1)), crops[i][0])
                                for i in range(len(crops))]))
            ab = float(diffusion.alphas_cumprod[t])
            rows_a.append({"t": t, "alpha_bar": ab, "model_db": m, "noisy_db": nz,
                           "gain_vs_bicubic": m - bic})
            print(f"  {t:>6}{ab:>12.4f}{m:>10.2f}{nz:>10.2f}{m - bic:>+17.2f}")

    # ---------------------------------------------------------------- B
    print("\n  B. sampling chain at several strengths (seed 0)")
    print(f"  {'s':>6}{'t0':>6}{'NFE':>6}{'model dB':>10}{'gain vs bicubic':>17}")
    print("  " + "-" * 45)
    rows_b = []
    for s in args.strengths:
        res = [sample_at_strength(model, diffusion, up, lr, s=s, seed=0, cfg=scfg,
                                  device=device) for _, lr, up in crops]
        m = float(np.mean([psnr(r.image, c[0]) for r, c in zip(res, crops)]))
        rows_b.append({"s": s, "t0": res[0].t0, "nfe": res[0].nfe, "model_db": m,
                       "gain_vs_bicubic": m - bic})
        print(f"  {s:>6.2f}{res[0].t0:>6}{res[0].nfe:>6}{m:>10.2f}{m - bic:>+17.2f}", flush=True)

    # ---------------------------------------------------------------- C
    # Same noise, same steps; only the starting point changes. If the chain
    # started from the noised TRUE image does fine and the one started from
    # the noised bicubic does not, the model is the limit (it has to invent the
    # detail). If both are poor, the sampling loop itself is at fault.
    from src.sampling.ddim import SamplerConfig, ddim_sample, ddim_timesteps
    from src.sampling.strength import strength_to_t0

    print("\n  C. does the start of the chain matter? (same noise, same steps)")
    print(f"  {'s':>6}  {'start from':<26}{'noised at':<16}{'model dB':>9}")
    print("  " + "-" * 59)
    rows_c = []
    sampler_cfg = SamplerConfig(eta=0.0, clip_x0=True, scale=scale)
    for s in [v for v in args.strengths if 0 < v < 1]:
        t0 = strength_to_t0(s, T)
        ts = ddim_timesteps(t0, scfg.spacing)
        for name, base_img in (("bicubic (as implemented)", up_t), ("true image (oracle)", hr_t)):
            for label, tn in (("t0", t0), ("first step", ts[0])):
                ab = diffusion.alphas_cumprod[tn]
                x = ab.sqrt() * base_img + (1.0 - ab).sqrt() * noise
                with torch.no_grad():
                    x0, _ = ddim_sample(model, diffusion, x, up_t, ts, cfg=sampler_cfg)
                m = float(np.mean([psnr(to_image_space(x0[i:i + 1]), crops[i][0])
                                   for i in range(len(crops))]))
                rows_c.append({"s": s, "start": name, "noised_at": tn, "model_db": m})
                print(f"  {s:>6.2f}  {name:<26}{label + ' (' + str(tn) + ')':<16}{m:>9.2f}",
                      flush=True)

    # ---------------------------------------------------------------- D
    # Step-by-step trace of the full chain (s = 1.0): where does it go wrong?
    if args.trace:
        print("\n  D. trace of the full chain at s=1.0 (mean over the crops)")
        print(f"  {'t':>5}{'alpha_bar':>11}{'x0 dB':>8}{'raw |x0|>=1':>13}{'x std':>8}")
        print("  " + "-" * 45)
        ab = diffusion.alphas_cumprod
        ts1 = ddim_timesteps(strength_to_t0(1.0, T), scfg.spacing)
        a0 = ab[ts1[0]]
        x = a0.sqrt() * up_t + (1.0 - a0).sqrt() * noise
        with torch.no_grad():
            for i, t in enumerate(ts1):
                ab_t = ab[t]
                ab_prev = ab[ts1[i + 1]] if i + 1 < len(ts1) else torch.ones_like(ab_t)
                tb = torch.full((x.shape[0],), t, device=device, dtype=torch.long)
                # (old, replaced by v-pred support) eps = model(x, tb, up_t)
                # (old, replaced by v-pred support) x0_raw = (x - (1.0 - ab_t).sqrt() * eps) / ab_t.sqrt()
                out = model(x, tb, up_t)
                x0_raw = diffusion.x0_from_output(model, out, x, tb)
                x0 = x0_raw.clamp(-1, 1)
                if i % 2 == 0 or i >= len(ts1) - 6:
                    m = float(np.mean([psnr(to_image_space(x0[j:j + 1]), crops[j][0])
                                       for j in range(len(crops))]))
                    sat = float((x0_raw.abs() >= 1.0).float().mean())
                    print(f"  {t:>5}{float(ab_t):>11.5f}{m:>8.2f}{sat:>13.3f}"
                          f"{float(x.std()):>8.3f}", flush=True)
                eps_eff = (x - ab_t.sqrt() * x0) / (1.0 - ab_t).sqrt()
                x = ab_prev.sqrt() * x0 + (1.0 - ab_prev).sqrt() * eps_eff

    print("\n  How to read this:")
    print("   A positive at moderate t, B positive at small s, B negative at s=1:")
    print("     the model learned the data; the full chain from noise is the weak part.")
    print("   A negative at moderate t as well: the model itself has not learned yet.")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"checkpoint": args.checkpoint, "bicubic_db": bic, "one_step": rows_a,
             "chain": rows_b, "start_ablation": rows_c}, indent=2))
        print(f"  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
