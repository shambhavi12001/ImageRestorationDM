"""Plot the training loss and speed from train_log.jsonl.

    python scripts/plot_training.py /work/ckpt_A /work/ckpt_B --out training.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="checkpoint directories containing train_log.jsonl")
    ap.add_argument("--out", default="training.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for d in args.dirs:
        log = Path(d) / "train_log.jsonl"
        if not log.exists():
            print(f"  [skip] no log in {d}")
            continue
        pts = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
        if not pts:
            continue
        ax[0].plot([p["step"] for p in pts], [p["loss"] for p in pts], label=Path(d).name)
        ax[1].plot([p["step"] for p in pts], [p["it_per_s"] for p in pts], label=Path(d).name)
        print(f"  {d}: {pts[-1]['step']} steps, loss {pts[-1]['loss']:.4f}, {pts[-1]['it_per_s']:.2f} it/s")
    ax[0].set_xlabel("step"); ax[0].set_ylabel("L1 loss (epsilon)"); ax[0].set_yscale("log")
    ax[1].set_xlabel("step"); ax[1].set_ylabel("it/s (cumulative mean)")
    for a in ax:
        a.grid(alpha=0.3); a.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
