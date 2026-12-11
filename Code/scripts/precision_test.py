"""Is the full-chain failure a numerical-precision problem at high noise?

At timestep t the clean image is recovered from the noise prediction as

    x0 = (x_t - sqrt(1 - ab) * eps_hat) / sqrt(ab)

so an error d in eps_hat becomes an error d / sqrt(ab) in x0. At the start of
the chain sqrt(ab) is about 0.008, which multiplies the error about 125 times.
bfloat16 keeps only 8 significant bits (spacing 0.0078 near 1.0), so rounding
the noise prediction to bf16 can by itself cost most of the image.

For each t this prints
  floor dB   quality of x0 if the model were PERFECT but its eps were rounded
             to bf16 (no model involved: pure arithmetic)
  fp32 dB    the model's one-step x0 estimate, computed in float32
  bf16 dB    the same, under bfloat16 autocast
  eps err    RMS error of the model's eps (fp32) and, for scale,
  need       the RMS eps error that would still give a 30 dB x0

    python scripts/precision_test.py /tmp/ck.pt --split div2k_val
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--split", default="div2k_val")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--t-list", type=int, nargs="+",
                    default=[980, 940, 900, 850, 800, 700, 600, 500, 300, 100])
    args = ap.parse_args()

    import torch
    import yaml

    from src.data.datasets import SRDataset
    from src.data.degradation import degrade
    from src.metrics import psnr
    from src.models.diffusion import GaussianDiffusion, to_image_space, to_model_space
    from src.models.unet import UNet

    cfg = yaml.safe_load(Path(args.config).read_text())
    scale = cfg["degradation"]["scale"]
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
    print(f"\n  checkpoint {args.checkpoint} (step {ck.get('step', -1) + 1}), "
          f"{'EMA' if args.ema else 'raw'} weights, device {device}")

    ds = SRDataset(cfg["data"]["root"], args.split, scale=scale, limit=args.n)
    rng = np.random.default_rng(123)
    crops = []
    for sample in ds:
        h, w = sample.hr.shape[:2]
        y = int(rng.integers(0, h - patch + 1))
        x = int(rng.integers(0, w - patch + 1))
        crops.append(degrade(sample.hr[y:y + patch, x:x + patch], scale))
    hr_t = torch.from_numpy(np.stack([to_model_space(c[0]) for c in crops])).to(device)
    up_t = torch.from_numpy(np.stack([to_model_space(c[2]) for c in crops])).to(device)
    gen = torch.Generator(device="cpu").manual_seed(0)
    noise = torch.randn(hr_t.shape, generator=gen, dtype=hr_t.dtype).to(device)

    def mean_psnr(x0):
        x0 = x0.clamp(-1, 1)
        return float(np.mean([psnr(to_image_space(x0[i:i + 1]), crops[i][0])
                              for i in range(len(crops))]))

    # RMS error in [-1,1] units that corresponds to 30 dB on the [0,1] scale
    rms30 = 2.0 * 10 ** (-30 / 20)

    print(f"\n  {'t':>5}{'sqrt(ab)':>10}{'floor dB':>10}{'fp32 dB':>9}{'bf16 dB':>9}"
          f"{'eps err':>10}{'need':>10}{'bf16 rnd':>10}")
    print("  " + "-" * 73)
    with torch.no_grad():
        for t in args.t_list:
            tb = torch.full((hr_t.shape[0],), t, device=device, dtype=torch.long)
            x_t = diffusion.q_sample(hr_t, tb, noise)
            ab = diffusion.alphas_cumprod[t]
            sa, sb = ab.sqrt(), (1.0 - ab).sqrt()

            # perfect eps, rounded to bf16
            eps_r = noise.to(torch.bfloat16).to(noise.dtype)
            floor = mean_psnr((x_t - sb * eps_r) / sa)
            rnd = float((eps_r - noise).pow(2).mean().sqrt())

            eps32 = model(x_t, tb, up_t)
            p32 = mean_psnr((x_t - sb * eps32) / sa)
            err = float((eps32 - noise).pow(2).mean().sqrt())

            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                dtype=torch.bfloat16):
                epsb = model(x_t, tb, up_t)
            pb = mean_psnr((x_t - sb * epsb.float()) / sa)

            need = rms30 * float(sa / sb)
            print(f"  {t:>5}{float(sa):>10.4f}{floor:>10.2f}{p32:>9.2f}{pb:>9.2f}"
                  f"{err:>10.5f}{need:>10.5f}{rnd:>10.5f}", flush=True)

    print("""
  How to read this:
   floor dB low at large t     bf16 rounding of the noise prediction alone limits the
                               clean-image estimate there, whatever the model learns.
   fp32 dB much below floor    the model is also far from the precision it would need.
   eps err >> need             the learned noise prediction is not accurate enough.
   fp32 and bf16 dB agree      precision at inference time is not the problem; what
                               matters is what training could learn.""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
