"""Save the HR, LR and bicubic-upsampled version of the first N images of each dataset.

    python scripts/save_reference_images.py --results Results/analysis/fig_refs --datasets bsd100 urban100 --limit 4

These sit next to the saved model outputs so a figure can show HR, LR, bicubic and every model
side by side. Same dataset code as the sweeps, so the images are exactly what the models saw.
CPU only. Layout: <results>/{hr,lr,bicubic}/<dataset>/<image>.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from src.data.datasets import SRDataset


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--results", default="Results/analysis/fig_refs")
    ap.add_argument("--datasets", nargs="*", default=["bsd100", "urban100"])
    ap.add_argument("--limit", type=int, default=4)
    args = ap.parse_args()
    res = Path(args.results)
    n = 0
    for name in args.datasets:
        ds = SRDataset(args.data_root, name, scale=4, limit=args.limit)
        for i in range(len(ds)):
            s = ds[i]
            for tag, arr in (("hr", s.hr), ("lr", s.lr), ("bicubic", s.up)):
                d = res / tag / name
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(d / f"{s.name}.png")
            n += 1
    print(f"  saved references for {n} images to {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
