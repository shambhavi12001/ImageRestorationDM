"""Side-by-side strips of saved sweep images: HR | bicubic | s=0.2 ... s=1.0.

    python scripts/run_sweep.py ... --save-images 12      # writes images/<arm>/<dataset>/
    python scripts/make_strip.py --results /work/results/pilot_A --out /work/analysis/pilot_A/strips

One PNG per (arm, dataset, image, seed): the figure for the report.
Needs a crop because a 2K image shrunk to a strip is unreadable.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--crop", type=int, default=160, help="HR crop size shown")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from src.data.datasets import SRDataset

    root = Path(args.results) / "images"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pat = re.compile(r"(?P<img>.+)__s(?P<s>\d\.\d\d)__seed(?P<seed>\d+)\.png$")
    n = 0
    for arm_dir in sorted(p for p in root.glob("*") if p.is_dir()):
        for ds_dir in sorted(p for p in arm_dir.glob("*") if p.is_dir()):
            ds = SRDataset(args.data_root, ds_dir.name)
            by_name = {Path(p).stem: i for i, p in enumerate(ds.paths)}
            found: dict[str, dict[float, Path]] = {}
            for f in ds_dir.glob("*.png"):
                m = pat.match(f.name)
                if m and int(m["seed"]) == args.seed:
                    found.setdefault(m["img"], {})[float(m["s"])] = f
            for name, per_s in found.items():
                if name not in by_name:
                    continue
                sample = ds[by_name[name]]
                h, w = sample.hr.shape[:2]
                c = min(args.crop, h, w)
                y, x = (h - c) // 2, (w - c) // 2
                tiles = [sample.hr[y:y+c, x:x+c], sample.up[y:y+c, x:x+c]]
                for s in sorted(per_s):
                    if s == 0.0:
                        continue
                    im = np.asarray(Image.open(per_s[s]).convert("RGB"))
                    tiles.append(im[y:y+c, x:x+c])
                gap = np.full((c, 4, 3), 255, np.uint8)
                row = tiles[0]
                for t in tiles[1:]:
                    row = np.concatenate([row, gap, t], axis=1)
                fn = out / f"{arm_dir.name}__{ds_dir.name}__{name}__seed{args.seed}.png"
                Image.fromarray(row).save(fn)
                n += 1
                print(f"  {fn.name}: HR | bicubic | " +
                      " | ".join(f"s={s:.1f}" for s in sorted(per_s) if s > 0))
    print(f"  wrote {n} strips to {out}")
    return 0 if n else 1


if __name__ == "__main__":
    raise SystemExit(main())
