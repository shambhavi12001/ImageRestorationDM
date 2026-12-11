"""Evaluate the pretrained ResShift bicubic x4 model with our protocol and metrics.

    python scripts/run_resshift.py --resshift-dir /work/resshift \
        --data-root /work/data --results /work/results/pilot_R_steppretrained \
        --limit-bsd 10 --limit-urban 5 --seeds 0 1 2

What it does
  * takes the same images as the pilots (first N of BSD100 and Urban100, sorted),
  * makes the low-resolution input with OUR degradation (src/data/degradation.py),
  * runs ResShift's own inference script on those LR images, once per seed,
  * scores every output with OUR metrics (PSNR/SSIM on Y, LPIPS, LR consistency,
    cross-seed std) and writes result files in the same layout as run_sweep.py,
    so scripts/analyze.py and scripts/make_strip.py read them unchanged.

Strengths (--strengths, default 0 1.0): s=0 is bicubic (no network); s=k/4 runs the
last k of ResShift's 4 steps, entered from its own forward process with the bicubic
latent as x_0 (scripts/resshift_on_device.py, RS_STEPS). s=1.0 is ResShift's normal
full chain. NFE = k. Only multiples of 1/4 exist for this 4-step model.

The ResShift code is not ours and is not vendored: scripts/resshift_setup.sh clones
it. Only its command line is used (inference_resshift.py: -i, -o, --task bicsr,
--scale, --seed). Only the in-between strengths need one internal (the sampling
loop), which scripts/resshift_on_device.py replaces without editing ResShift's files.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import SRDataset                       # noqa: E402
from src.metrics import cross_seed_std, lr_consistency, psnr, ssim   # noqa: E402

MODEL_TAG = "resshift_bicsrx4_s4"
NFE = 4          # diffusion steps of the released bicubic model (checkpoint name: s4)


def log(*a):
    print(*a, flush=True)


def count_outputs(out_dir: Path) -> int:
    if not out_dir.exists():
        return 0
    return sum(1 for p in out_dir.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def run_resshift_once(rs_dir: Path, lr_dir: Path, out_dir: Path, seed: int,
                      chop_size: int, python: str, rs_device: str = "cuda",
                      raw_log: Path | None = None, bar=None, steps: int = 0) -> float:
    """One call of ResShift's own inference script. Returns wall-clock seconds.

    rs_device "cuda" calls inference_resshift.py directly (as on NRP); "mps" or "cpu"
    goes through scripts/resshift_on_device.py, which runs the same script on that device.
    While it runs, the progress bar advances by one for every output image that appears.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    args = ["-i", str(lr_dir), "-o", str(out_dir),
            "--task", "bicsr", "--scale", "4", "--seed", str(seed),
            "--chop_size", str(chop_size), "--bs", "1"]
    env = dict(os.environ)
    if rs_device == "cuda" and not steps:
        cmd = [python, "inference_resshift.py"] + args
    else:
        cmd = [python, str(Path(__file__).resolve().parent / "resshift_on_device.py")] + args
        env["RS_DEVICE"] = rs_device
    env.pop("RS_STEPS", None)
    if steps:
        env["RS_STEPS"] = str(steps)
    (bar.write if bar is not None else log)("  $ " + " ".join(cmd))
    raw_log = raw_log or (out_dir.parent / f"{out_dir.name}.log")
    raw_log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(raw_log, "a") as fh:
        fh.write(f"\n===== seed {seed}  steps {steps or 'all'}  {time.strftime('%Y-%m-%d %H:%M:%S')}  $ {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=rs_dir, stdout=fh, stderr=subprocess.STDOUT, env=env)
        seen = 0
        while proc.poll() is None:
            time.sleep(0.5)
            n = count_outputs(out_dir)
            if bar is not None and n > seen:
                bar.update(n - seen)
            seen = max(seen, n)
        n = count_outputs(out_dir)
        if bar is not None and n > seen:
            bar.update(n - seen)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        lines = raw_log.read_text(errors="replace").strip().splitlines()
        tail = "\n".join(lines[-25:])
        raise SystemExit(f"FATAL: ResShift inference failed (exit {proc.returncode}).\n"
                         f"--- last lines of {raw_log} ---\n{tail}\n--- run the ResShift setup again "
                         f"and read its summary ---")
    return dt


def find_output(out_dir: Path, stem: str) -> Path:
    """ResShift names outputs after the input file; find it without assuming more."""
    hits = [p for p in out_dir.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")
            and p.stem == stem]
    if len(hits) != 1:
        listing = sorted(q.name for q in out_dir.rglob("*") if q.is_file())[:12]
        raise SystemExit(f"FATAL: expected exactly one output for '{stem}' in {out_dir}, "
                         f"found {len(hits)}. Files there: {listing}")
    return hits[0]


def write_row(results: Path, dataset: str, name: str, strength: float, per_seed: list,
              images: list, hr_shape, prov: dict, nfe: int) -> None:
    keys = [k for k in per_seed[0] if k != "seed"]
    row = {
        "dataset": dataset, "image": name, "strength": strength,
        "t0": nfe, "nfe": nfe,
        "back_projection": False, "n_seeds": len(per_seed), "per_seed": per_seed,
        "mean": {k: float(np.mean([r[k] for r in per_seed])) for k in keys},
        "cross_seed_std": cross_seed_std(images) if len(images) > 1 else None,
        "hr_shape": list(hr_shape), "model": MODEL_TAG, "provenance": prov,
    }
    p = results / "plain" / dataset / f"{name}__s{strength:.2f}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(row, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resshift-dir", required=True, help="clone of ResShift (resshift_setup.sh)")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--results", required=True)
    ap.add_argument("--datasets", nargs="*", default=["bsd100", "urban100"])
    ap.add_argument("--limit-bsd", type=int, default=10)
    ap.add_argument("--limit-urban", type=int, default=5)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--strengths", nargs="*", type=float, default=[0.0, 1.0],
                    help="0 = bicubic; k/4 = last k of ResShift's 4 steps (0.25 0.5 0.75 1.0)")
    ap.add_argument("--chop-size", type=int, default=512)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--device", default=None, help="device for LPIPS (default: cuda if available, else cpu)")
    ap.add_argument("--rs-device", default="cuda", choices=["cuda", "mps", "cpu"],
                    help="device ResShift runs on: cuda (NRP), mps (Mac GPU) or cpu")
    ap.add_argument("--rs-log", default=None, help="file for ResShift's own console output")
    ap.add_argument("--save-images", type=int, default=2,
                    help="keep the PNGs of the first N images per dataset (for figures)")
    args = ap.parse_args()

    rs_dir = Path(args.resshift_dir).resolve()
    if not (rs_dir / "inference_resshift.py").is_file():
        raise SystemExit(f"FATAL: {rs_dir}/inference_resshift.py not found. Run resshift_setup.sh.")
    results = Path(args.results)
    limits = {"bsd100": args.limit_bsd, "urban100": args.limit_urban}

    device = args.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    lpips_fn = None
    if not args.no_lpips:
        from src.metrics.perceptual import LPIPS
        lpips_fn = LPIPS(net="alex", device=device)

    rs_precision = ("fp16-autocast" if args.rs_device == "cuda"
                    or os.environ.get("RS_AMP", "0") == "1" else "fp32")
    prov = {"model": MODEL_TAG, "resshift_dir": str(rs_dir), "device": device,
            "resshift_device": args.rs_device, "resshift_precision": rs_precision,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "note": "LR made with our degradation; output scored with our metrics",
            "strength_def": "s=k/4: last k of 4 steps, entered at x_{k-1} = z_y + kappa*sqrt(eta_{k-1})*eps "
                            "(z_y = latent of the bicubic upsample); s=1.0 = ResShift's own full chain"}
    if (rs_dir / "RESSHIFT_COMMIT").is_file():          # Mac setup: pinned zip, no .git
        prov["resshift_commit"] = (rs_dir / "RESSHIFT_COMMIT").read_text().strip()[:7]
    else:
        try:
            prov["resshift_commit"] = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], cwd=rs_dir, capture_output=True,
                text=True, timeout=10).stdout.strip() or "unknown"
        except Exception:
            prov["resshift_commit"] = "unknown"

    raw_log = Path(args.rs_log) if args.rs_log else results / "resshift_console.log"

    steps_of = {}
    for st in args.strengths:
        if st == 0.0:
            continue
        k = round(st * NFE)
        if not 1 <= k <= NFE or abs(k / NFE - st) > 1e-6:
            raise SystemExit(f"FATAL: strength {st} is not one of 0.25, 0.5, 0.75, 1.0 "
                             f"(ResShift's bicubic model has {NFE} steps)")
        steps_of[st] = k
    gen_strengths = sorted(steps_of)

    # Plan first, so one progress bar can cover every image x seed x strength.
    plan = []
    for dsname in args.datasets:
        ds = SRDataset(args.data_root, dsname, scale=4, limit=limits.get(dsname))
        samples = [ds[i] for i in range(len(ds))]
        log(f"== {dsname}: {len(samples)} images: {[s.name for s in samples]}")
        per_st = []
        for st in gen_strengths:
            todo = [s for s in samples
                    if not (results / "plain" / dsname / f"{s.name}__s{st:.2f}.json").exists()]
            if not todo:
                log(f"  s={st:.2f}: all finished already (skipped_existing)")
            per_st.append((st, todo))
        plan.append((dsname, samples, per_st))

    total = sum(len(todo) * len(args.seeds) for _, _, per_st in plan for _, todo in per_st)
    bar = tqdm(total=total, desc="ResShift", unit="img", ncols=90, mininterval=1.0,
               bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} images "
                          "[{elapsed} elapsed, ~{remaining} left]")

    for dsname, samples, per_st in plan:
        # s = 0: bicubic, deterministic, no network (identical to the pilots' s=0 rows)
        for s in samples:
            f0 = results / "plain" / dsname / f"{s.name}__s0.00.json"
            if f0.exists():
                continue
            row = {"seed": int(args.seeds[0]), "psnr": psnr(s.up, s.hr), "ssim": ssim(s.up, s.hr),
                   "lr_consistency": lr_consistency(s.up, s.lr, 4), "seconds": 0.0}
            if lpips_fn is not None:
                row["lpips"] = float(lpips_fn(s.up, s.hr))
            write_row(results, dsname, s.name, 0.0, [row], [s.up], s.hr.shape, prov, 0)

        for st, todo in per_st:
            if not todo:
                continue
            k = steps_of[st]
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                lr_dir = tmp / "lr"
                lr_dir.mkdir()
                for s in todo:
                    Image.fromarray(s.lr).save(lr_dir / f"{s.name}.png")

                per_image = {s.name: [] for s in todo}
                imgs = {s.name: [] for s in todo}
                for seed in args.seeds:
                    bar.set_description_str(f"ResShift {dsname} s={st:.2f} seed {seed}")
                    out_dir = tmp / f"out_seed{seed}"
                    # s=1.0 runs ResShift's own full chain (no override): the numbers of the
                    # first pilot run and of a fresh run are the same.
                    dt = run_resshift_once(rs_dir, lr_dir, out_dir, seed, args.chop_size, args.python,
                                           rs_device=args.rs_device, raw_log=raw_log, bar=bar,
                                           steps=0 if k == NFE else k)
                    per_img_s = dt / max(1, len(todo))
                    bar.write(f"  {dsname} s={st:.2f} (nfe {k}) seed {seed}: {dt:.1f} s total, "
                              f"{per_img_s:.2f} s/image (includes model loading)")
                    for s in todo:
                        out = np.array(Image.open(find_output(out_dir, s.name)).convert("RGB"))
                        if out.shape != s.hr.shape:
                            raise SystemExit(f"FATAL: {s.name}: output {out.shape} != HR {s.hr.shape}. "
                                             "ResShift changed the size; check --chop-size and the input size.")
                        row = {"seed": int(seed), "psnr": psnr(out, s.hr), "ssim": ssim(out, s.hr),
                               "lr_consistency": lr_consistency(out, s.lr, 4), "seconds": per_img_s}
                        if lpips_fn is not None:
                            row["lpips"] = float(lpips_fn(out, s.hr))
                        per_image[s.name].append(row)
                        imgs[s.name].append(out)

                keep = {s.name for s in samples[:args.save_images]}
                for s in todo:
                    write_row(results, dsname, s.name, st, per_image[s.name], imgs[s.name],
                              s.hr.shape, prov, k)
                    if s.name in keep:
                        d = results / "images" / "plain" / dsname
                        d.mkdir(parents=True, exist_ok=True)
                        for seed, im in zip(args.seeds, imgs[s.name]):
                            Image.fromarray(im).save(d / f"{s.name}__s{st:.2f}__seed{seed}.png")
                            if seed == args.seeds[0]:
                                Image.fromarray(s.up).save(d / f"{s.name}__s0.00__seed{seed}.png")
            bar.write(f"  wrote {len(todo)} images at s={st:.2f} under {results}/plain/{dsname}")
    bar.close()
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
