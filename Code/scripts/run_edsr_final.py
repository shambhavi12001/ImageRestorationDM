"""EDSR on the same images as the final sweep: one file per image, resumable.

    python scripts/run_edsr_final.py weights/edsr_x4.pt --results results/final_EDSR

Writes results/final_EDSR/<dataset>/<image>.json with PSNR, SSIM, LPIPS and LR
consistency computed by the same code as the sweep, so the numbers can be joined
to the diffusion results image by image. EDSR is deterministic, so there are no
seeds and no strengths.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import SRDataset
from src.metrics import lr_consistency, psnr, ssim
from src.models.edsr import EDSRRunner, load_edsr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--results", default="results/final_EDSR")
    ap.add_argument("--datasets", nargs="*", default=["bsd100", "urban100"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--save-images", type=int, default=0,
                    help="keep the SR PNG of the first N images of each dataset, under images/<dataset>/")
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    runner = EDSRRunner(load_edsr(args.weights, scale=4, device=device), device=device)
    lpips_fn = None
    if not args.no_lpips:
        from src.metrics.perceptual import LPIPS
        lpips_fn = LPIPS(net="alex", device=device)

    done = skipped = 0
    for name in args.datasets:
        ds = SRDataset(args.data_root, name, scale=4, limit=args.limit)
        for i in range(len(ds)):
            s = ds[i]
            out = Path(args.results) / name / f"{s.name}.json"
            if out.exists() and out.stat().st_size > 0 and (
                    i >= args.save_images
                    or (Path(args.results) / "images" / name / f"{s.name}.png").exists()):
                skipped += 1
                continue
            t0 = time.perf_counter()
            sr = runner(s.lr)
            dt = time.perf_counter() - t0
            if sr.shape != s.hr.shape:
                raise RuntimeError(f"{s.name}: got {sr.shape}, expected {s.hr.shape}")
            row = {
                "dataset": name, "image": s.name, "model": "edsr_x4",
                "psnr": psnr(sr, s.hr), "ssim": ssim(sr, s.hr),
                "lr_consistency": lr_consistency(sr, s.lr, 4), "seconds": dt,
            }
            if lpips_fn is not None:
                row["lpips"] = float(lpips_fn(sr, s.hr))
            if i < args.save_images:
                from PIL import Image
                (Path(args.results) / "images" / name).mkdir(parents=True, exist_ok=True)
                Image.fromarray(sr).save(Path(args.results) / "images" / name / f"{s.name}.png")
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(row, indent=2))
            tmp.replace(out)
            done += 1
            if done % 10 == 0:
                print(f"  {name} {i + 1}/{len(ds)}  done {done} skipped {skipped}", flush=True)

    print(f"\n  EDSR finished: {done} written, {skipped} already present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
