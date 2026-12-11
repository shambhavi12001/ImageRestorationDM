"""Gate 3: can the model overfit ten training images?

Run after the overfit training run (see k8s/22-gate3-overfit-job.yaml):

    python scripts/train.py --overfit 10 --steps 3000 --ema-decay 0.99 \
        --out /work/ckpt_overfit
    python scripts/check_overfit.py /work/ckpt_overfit/latest.pt

Why this gate exists. A multi-day training run that has a bug in the model,
the loss or the data path looks healthy for hours and then produces nothing.
If the model cannot memorise ten images in a few thousand steps, something is
wrong, and finding out now costs one hour instead of one week.

What it checks. For each of the ten training images it takes one fixed 128x128
crop, degrades it with the project's operator, samples a reconstruction from
pure noise (strength 1, the full chain) and compares PSNR against the bicubic
upsample of the same crop. A model that has memorised its data beats bicubic
clearly; a broken one does not.

The thresholds are heuristics. They were chosen so that a working model passes
comfortably, but they have not been calibrated on a real run, so read the
numbers as well as the verdict. If the verdict is MARGINAL, train longer
(--steps 6000) before deciding anything.

Raw weights are used by default, not EMA: with 3000 steps the EMA is still
mostly the random initialisation. Pass --ema to use it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PASS_DB = 1.0       # mean gain over bicubic, dB


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--n", type=int, default=10, help="number of training images")
    ap.add_argument("--ema", action="store_true", help="use EMA weights instead of raw")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional JSON report path")
    args = ap.parse_args()

    import torch
    import yaml

    from src.data.datasets import SRDataset
    from src.data.degradation import degrade
    from src.metrics import psnr
    from src.models.diffusion import GaussianDiffusion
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
    state = ck["ema"] if args.ema else ck["model"]
    model.load_state_dict(state)
    model.eval()
    diffusion = GaussianDiffusion(T=T, schedule=schedule, device=device)
    scfg = StrengthConfig(T=T, scale=scale)

    print(f"\n  checkpoint {args.checkpoint}  (step {ck.get('step', -1) + 1}, "
          f"{'EMA' if args.ema else 'raw'} weights, device {device})")

    ds = SRDataset(data_root, "div2k_train", scale=scale, limit=args.n)
    rng = np.random.default_rng(123)

    print(f"\n  {'image':<10}{'model dB':>10}{'bicubic dB':>12}{'gain':>8}")
    print("  " + "-" * 40)
    rows = []
    for sample in ds:
        h, w = sample.hr.shape[:2]
        y = int(rng.integers(0, h - patch + 1))
        x = int(rng.integers(0, w - patch + 1))
        crop = sample.hr[y:y + patch, x:x + patch]
        hrc, lr, up = degrade(crop, scale)

        res = sample_at_strength(model, diffusion, up, lr, s=1.0, seed=args.seed,
                                 cfg=scfg, device=device)
        p_model = psnr(res.image, hrc)
        p_bic = psnr(up, hrc)
        rows.append({"image": sample.name, "model": p_model, "bicubic": p_bic,
                     "gain": p_model - p_bic})
        print(f"  {sample.name:<10}{p_model:>10.2f}{p_bic:>12.2f}{p_model - p_bic:>+8.2f}")

    gain = float(np.mean([r["gain"] for r in rows]))
    print("  " + "-" * 40)
    print(f"  {'mean':<10}{np.mean([r['model'] for r in rows]):>10.2f}"
          f"{np.mean([r['bicubic'] for r in rows]):>12.2f}{gain:>+8.2f}")

    # Training loss trend, if the log sits next to the checkpoint.
    log = Path(args.checkpoint).parent / "train_log.jsonl"
    loss_ratio = None
    if log.exists():
        pts = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
        if len(pts) >= 2:
            first, last = pts[0]["loss"], pts[-1]["loss"]
            loss_ratio = first / max(last, 1e-12)
            print(f"\n  training loss {first:.4f} -> {last:.4f}  (x{loss_ratio:.1f} lower)")

    if gain >= PASS_DB:
        verdict = "PASS"
    elif gain >= 0.0:
        verdict = "MARGINAL"
    else:
        verdict = "FAIL"

    print(f"\n  Gate 3 {verdict}: mean gain over bicubic {gain:+.2f} dB "
          f"(pass threshold {PASS_DB:+.1f} dB)")
    if verdict == "MARGINAL":
        print("  The model is better than nothing but has not clearly memorised the "
              "images. Train longer (--steps 6000) and rerun before launching the "
              "long run.")
    if verdict == "FAIL":
        print("  The model is worse than bicubic on images it has trained on. Do not "
              "launch the long run. Send the full training log and this output.")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"checkpoint": args.checkpoint, "step": ck.get("step", -1) + 1, "verdict": verdict,
             "mean_gain_db": gain, "loss_ratio": loss_ratio, "rows": rows}, indent=2))
        print(f"  wrote {args.out}")

    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
