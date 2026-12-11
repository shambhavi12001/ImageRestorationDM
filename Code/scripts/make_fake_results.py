"""Write SYNTHETIC result files so the analysis code can be tried without a GPU.

    python scripts/make_fake_results.py --out /tmp/fake_results
    python scripts/analyze.py --results /tmp/fake_results --out /tmp/fake_analysis

The numbers are invented from simple formulas and mean nothing. Never copy a
number from here into a report. Every file carries "synthetic": true.
This exists so Shlok (no GPU) can run and read the full analysis path today.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", type=int, default=12)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    out = Path(args.out)
    for arm in ("plain", "bp"):
        for ds in ("bsd100", "urban100"):
            (out / arm / ds).mkdir(parents=True, exist_ok=True)
            for i in range(args.images):
                base = rng.normal(0, 0.8)
                for s in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                    psnr = 26.5 + base - 2.5 * s ** 1.5 + rng.normal(0, 0.15)
                    lpips = 0.45 - 0.25 * s ** 0.7 + rng.normal(0, 0.01)
                    lrc = 38 - 12 * s + rng.normal(0, 0.5) + (8 if arm == "bp" else 0)
                    row = {
                        "synthetic": True, "dataset": ds, "image": f"img{i:03d}",
                        "strength": s, "t0": int(s * 1000), "nfe": int(round(50 * s)),
                        "back_projection": arm == "bp", "n_seeds": 1 if s == 0 else 5,
                        "per_seed": [],
                        "mean": {"psnr": psnr, "ssim": 0.75 - 0.1 * s, "lr_consistency": lrc,
                                 "seconds": 0.6 * 50 * s * 0.1, "lpips": lpips},
                        "cross_seed_std": None if s == 0 else 0.004 + 0.02 * s + abs(rng.normal(0, 0.002)),
                    }
                    (out / arm / ds / f"img{i:03d}__s{s:.2f}.json").write_text(json.dumps(row))
    print(f"  wrote synthetic results to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
