"""Gate 4: the s=1 setting of the strength knob is standard full-chain sampling.

Run on a trained checkpoint (any step, a partial one is fine):

    python scripts/check_gate4.py /work/ckpt_A/latest.pt

The knob at s = 1 enters the chain at t0 = T-1 from the noised bicubic upsample
sqrt(ab[t0]) * up + sqrt(1 - ab[t0]) * eps. Standard sampling starts from pure
noise eps. They differ only by the small term sqrt(ab[t0]) * up, which is
printed below. This gate checks that the difference does not matter: on the
same noise and the same step schedule, the two samples should score the same
against the ground truth.

Pass criterion: the mean PSNR against the ground truth of the two samplers
differs by at most 0.25 dB. The criterion is a heuristic, not a published one.
Two images that are visibly the same but not bit-identical will also show a
high PSNR between each other, which is printed for information.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TOL_DB = 0.25


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--n", type=int, default=4, help="validation images")
    ap.add_argument("--crop", type=int, default=256, help="square centre crop, multiple of 4")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    import yaml

    from src.data.datasets import SRDataset
    from src.data.degradation import degrade
    from src.metrics import psnr
    from src.models.diffusion import GaussianDiffusion, to_image_space, to_model_space
    from src.models.unet import UNet
    from src.sampling.ddim import SamplerConfig, ddim_sample, ddim_timesteps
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
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    diffusion = GaussianDiffusion(T=T, schedule=schedule, device=device)
    scfg = StrengthConfig(T=T, scale=scale)

    coeff = float(diffusion.alphas_cumprod[T - 1].sqrt())
    print(f"\n  checkpoint {args.checkpoint} (step {ck.get('step', -1) + 1}), device {device}")
    print(f"  the knob at s=1 mixes in sqrt(ab[T-1]) = {coeff:.4f} of the bicubic image\n")
    print(f"  {'image':<10}{'knob dB':>9}{'full-chain dB':>15}{'diff':>7}{'between dB':>12}")
    print("  " + "-" * 53)

    ds = SRDataset(data_root, "div2k_val", scale=scale, limit=args.n)
    a_scores, b_scores = [], []
    for sample in ds:
        h, w = sample.hr.shape[:2]
        c = args.crop
        y, x = (h - c) // 2, (w - c) // 2
        hrc, lr, up = degrade(sample.hr[y:y + c, x:x + c], scale)

        a = sample_at_strength(model, diffusion, up, lr, s=1.0, seed=args.seed,
                               cfg=scfg, device=device)

        # Reference: the same noise, started from pure noise instead.
        cond = torch.from_numpy(to_model_space(up))[None].to(device)
        gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
        eps = torch.randn(cond.shape, generator=gen, dtype=cond.dtype).to(device)
        timesteps = ddim_timesteps(T - 1, scfg.spacing)
        with torch.no_grad():
            x0, nfe = ddim_sample(model, diffusion, eps, cond, timesteps,
                                  cfg=SamplerConfig(eta=0.0, clip_x0=True, scale=scale))
        b_img = to_image_space(x0)

        pa, pb = psnr(a.image, hrc), psnr(b_img, hrc)
        a_scores.append(pa)
        b_scores.append(pb)
        print(f"  {sample.name:<10}{pa:>9.2f}{pb:>15.2f}{pa - pb:>+7.2f}"
              f"{psnr(a.image, b_img):>12.2f}")
        assert a.nfe == nfe, f"step counts differ: knob {a.nfe} vs chain {nfe}"

    diff = float(np.mean(a_scores) - np.mean(b_scores))
    print("  " + "-" * 53)
    print(f"  {'mean':<10}{np.mean(a_scores):>9.2f}{np.mean(b_scores):>15.2f}{diff:>+7.2f}")

    ok = abs(diff) <= TOL_DB
    print(f"\n  Gate 4 {'PASS' if ok else 'FAIL'}: samplers differ by {diff:+.2f} dB "
          f"(tolerance {TOL_DB} dB)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
