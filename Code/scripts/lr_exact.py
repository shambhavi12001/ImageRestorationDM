"""How often is the output exactly consistent with the input?

    python scripts/lr_exact.py --results ../bundles/A_bundle/results/pilot_A_step300000 --out lr_exact_A.md

LR consistency is the PSNR between the downsampled output and the low-resolution
input. It is infinite when the two agree in every pixel after 8-bit rounding, and
an average that contains an infinity is infinite, so the analysis tables show `inf`
without saying how many outputs were exact. This script counts them.

For every (arm, dataset, strength) it reports, over all (image, seed) pairs:
  exact     number of pairs with infinite LR consistency (zero error after rounding)
  frac      exact / pairs
  median    median LR consistency in dB over the pairs that are NOT exact
  min, max  range of the same finite values
It never averages an infinity.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="a results/pilot_* folder")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.results)
    groups: dict[tuple, list[float]] = defaultdict(list)
    n_files = 0
    for arm in ("plain", "bp"):
        for p in sorted((root / arm).rglob("*.json")):
            try:
                r = json.loads(p.read_text())          # python reads Infinity natively
            except json.JSONDecodeError:
                print(f"  [warn] unreadable: {p}")
                continue
            n_files += 1
            key = (arm, r["dataset"], round(float(r["strength"]), 2))
            for ps in r["per_seed"]:
                groups[key].append(float(ps["lr_consistency"]))
    if not groups:
        print(f"no result files under {root}")
        return 1

    def med(v):
        v = sorted(v)
        n = len(v)
        return float("nan") if n == 0 else (v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]))

    lines = [f"LR consistency, exact counts. Source: {root} ({n_files} files)", "",
             "| arm | dataset | s | pairs | exact | frac exact | median dB (not exact) | min | max |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(groups):
        arm, ds, s = key
        v = groups[key]
        fin = [x for x in v if math.isfinite(x)]
        ex = len(v) - len(fin)
        f = lambda x: "-" if not fin else f"{x:.1f}"
        lines.append(f"| {arm} | {ds} | {s:.2f} | {len(v)} | {ex} | {ex/len(v):.2f} | "
                     f"{f(med(fin)) if fin else '-'} | {f(min(fin)) if fin else '-'} | "
                     f"{f(max(fin)) if fin else '-'} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
