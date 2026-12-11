"""Pretrained reference baselines (SwinIR, ESRGAN) on the final-sweep images.

    python scripts/run_baselines.py SwinIR weights/swinir_x4.pth --results results/final_SwinIR
    python scripts/run_baselines.py ESRGAN weights/esrgan_x4.pth --results results/final_ESRGAN

One file per image, resumable, same fields as run_edsr_final.py (PSNR, SSIM, LPIPS, LR
consistency, seconds) from the same metric code, so the numbers join to the diffusion
results image by image. These models are deterministic references, not part of our
method: the weights come from the authors and are never trained or fine-tuned here.

The model is loaded with spandrel, which recognises the architecture from the state dict.
Input is the low-resolution image (not our bicubic upsample), as for EDSR.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import SRDataset
from src.metrics import lr_consistency, psnr, ssim


def load_model(weights: str, device: str):
    from spandrel import ModelLoader

    desc = ModelLoader().load_from_file(weights)
    if desc.scale != 4:
        raise SystemExit(f"{weights}: model scale is {desc.scale}, expected 4")
    return desc.to(device).eval()


def _tiled(desc, x, tile: int, overlap: int, scale: int):
    """Run `desc` on overlapping LR tiles and stitch, trimming the overlap."""
    import torch

    _, _, h, w = x.shape
    out = x.new_zeros((1, 3, h * scale, w * scale))
    step = tile - 2 * overlap
    for top in range(0, h, step):
        for left in range(0, w, step):
            t0, l0 = max(top - overlap, 0), max(left - overlap, 0)
            t1, l1 = min(top + step + overlap, h), min(left + step + overlap, w)
            y = desc(x[:, :, t0:t1, l0:l1])
            ot, ol = (top - t0) * scale, (left - l0) * scale
            hh, ww = min(step, h - top) * scale, min(step, w - left) * scale
            out[:, :, top * scale : top * scale + hh, left * scale : left * scale + ww] = \
                y[:, :, ot : ot + hh, ol : ol + ww]
    return out


def make_runner(desc, device: str, tile: int = 0, overlap: int = 16):
    import torch

    @torch.inference_mode()
    def run(lr: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(lr).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(device)
        try:
            y = _tiled(desc, x, tile, overlap, 4) if tile else desc(x)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            y = _tiled(desc, x, 128, overlap, 4)
        y = y.clamp(0, 1).mul(255.0).round().byte()
        return y[0].permute(1, 2, 0).cpu().numpy()

    return run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="label written into the results, e.g. SwinIR or ESRGAN")
    ap.add_argument("weights")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--results", default=None)
    ap.add_argument("--datasets", nargs="*", default=["bsd100", "urban100", "set5", "set14"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tile", type=int, default=0, help="LR tile size; 0 = whole image")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--save-images", type=int, default=0,
                    help="keep the SR PNG of the first N images of each dataset, under images/<dataset>/")
    args = ap.parse_args()
    results = Path(args.results or f"results/final_{args.name}")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    desc = load_model(args.weights, device)
    run = make_runner(desc, device, tile=args.tile)
    lpips_fn = None
    if not args.no_lpips:
        from src.metrics.perceptual import LPIPS
        lpips_fn = LPIPS(net="alex", device=device)

    done = skipped = 0
    for name in args.datasets:
        ds = SRDataset(args.data_root, name, scale=4, limit=args.limit)
        for i in range(len(ds)):
            s = ds[i]
            out = results / name / f"{s.name}.json"
            if out.exists() and out.stat().st_size > 0 and (
                    i >= args.save_images
                    or (results / "images" / name / f"{s.name}.png").exists()):
                skipped += 1
                continue
            t0 = time.perf_counter()
            sr = run(s.lr)
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if sr.shape != s.hr.shape:
                raise RuntimeError(f"{s.name}: got {sr.shape}, expected {s.hr.shape}")
            row = {
                "dataset": name, "image": s.name, "model": args.name,
                "psnr": psnr(sr, s.hr), "ssim": ssim(sr, s.hr),
                "lr_consistency": lr_consistency(sr, s.lr, 4), "seconds": dt,
            }
            if lpips_fn is not None:
                row["lpips"] = float(lpips_fn(sr, s.hr))
            if i < args.save_images:
                from PIL import Image
                (results / "images" / name).mkdir(parents=True, exist_ok=True)
                Image.fromarray(sr).save(results / "images" / name / f"{s.name}.png")
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(row, indent=2))
            tmp.replace(out)
            done += 1
            if done % 10 == 0:
                print(f"  {name} {i + 1}/{len(ds)}  done {done} skipped {skipped}", flush=True)

    print(f"\n  {args.name} finished: {done} written, {skipped} already present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
