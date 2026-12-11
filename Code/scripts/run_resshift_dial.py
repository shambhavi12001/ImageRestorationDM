"""Pretrained ResShift (bicubic x4) on the full protocol with a strength dial and a
back-projection arm, scored with our degradation and our metrics.

    python scripts/run_resshift_dial.py --resshift-dir /work/resshift --data-root /work/data \
        --results /work/results/final_ResShiftD --datasets bsd100 urban100 set5 set14 \
        --limits bsd100=100 urban100=100 --seeds 0 1 2 3 4 \
        --strengths 0.25 0.5 0.75 1.0 --arms plain bp --rs-device cuda --device cuda

ResShift has 4 steps, so its dial has the points s = k/4, k = 1..4 (NFE = k). s = 0 is the
bicubic upsample (no network). Strength and back-projection run through
scripts/resshift_on_device.py (RS_STEPS, RS_BP): same ResShift code and weights, nothing
edited. Output: <results>/<arm>/<dataset>/<image>__s0.25.json, the layout of the pilot and of
our own sweeps (mean over seeds in "mean", every seed in "per_seed").

Resumable: a finished (image, strength, arm) file is skipped. A crash loses at most one
(dataset, strength, arm) group. FSR_CROP and FSR_LR_DEG are read from the environment by
src/data/datasets.py, as for every other run.

Seconds: the GPU-synchronised sampling time per image (RS_TIME_FILE), excluding model
loading and file input/output, first image of each call dropped as warm-up. They are
comparable with the other NVIDIA runs; the GPU name is in "provenance".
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from run_resshift import count_outputs, find_output, log      # noqa: E402
from src.data.datasets import SRDataset                          # noqa: E402
from src.metrics import cross_seed_std, lr_consistency, psnr, ssim   # noqa: E402

MODEL_TAG = "resshift_bicsrx4_s4"
NFE = 4


def parse_limits(items):
    out = {}
    for it in items or []:
        k, v = it.split("=")
        out[k] = int(v)
    return out


def call_resshift(rs_dir: Path, lr_dir: Path, out_dir: Path, seed: int, k: int, bp: bool,
                  chop: int, python: str, rs_device: str, raw_log: Path, bar) -> tuple[float, float]:
    """One ResShift call. Returns (wall seconds, sampling seconds per image)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tfile = out_dir.parent / f"time_{out_dir.name}.txt"
    if tfile.exists():
        tfile.unlink()
    env = dict(os.environ)
    env.update({"RS_DEVICE": rs_device, "RS_SLICE_ATTN": "1", "RS_TIME_FILE": str(tfile),
                "FSR_REPO": str(REPO), "RS_BP": "1" if bp else "0",
                "RS_STEPS": "" if k == NFE else str(k)})
    cmd = [python, str(HERE / "resshift_on_device.py"), "-i", str(lr_dir), "-o", str(out_dir),
           "--task", "bicsr", "--scale", "4", "--seed", str(seed), "--chop_size", str(chop), "--bs", "1"]
    raw_log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(raw_log, "a") as fh:
        fh.write(f"\n===== seed {seed} k={k} bp={int(bp)} {time.strftime('%Y-%m-%d %H:%M:%S')} $ {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=rs_dir, stdout=fh, stderr=subprocess.STDOUT, env=env)
        seen = 0
        while proc.poll() is None:
            time.sleep(0.5)
            n = count_outputs(out_dir)
            if n > seen:
                bar.update(n - seen)
            seen = max(seen, n)
        n = count_outputs(out_dir)
        if n > seen:
            bar.update(n - seen)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = "\n".join(raw_log.read_text(errors="replace").strip().splitlines()[-25:])
        raise SystemExit(f"FATAL: ResShift failed (exit {proc.returncode}, k={k}, bp={int(bp)}).\n"
                         f"--- last lines of {raw_log} ---\n{tail}")
    secs = [float(x) for x in tfile.read_text().split()] if tfile.exists() else []
    if len(secs) > 1:
        per_img = float(np.mean(secs[1:]))              # first call of a process is warm-up
    elif secs:
        per_img = secs[0]
    else:
        per_img = float("nan")
    return wall, per_img


def write_row(results: Path, arm: str, ds: str, name: str, st: float, per_seed: list, imgs: list,
              hr_shape, prov: dict, nfe: int):
    keys = [k for k in per_seed[0] if k != "seed"]
    row = {"dataset": ds, "image": name, "strength": st, "t0": nfe, "nfe": nfe,
           "back_projection": arm == "bp", "n_seeds": len(per_seed), "per_seed": per_seed,
           "mean": {k: float(np.mean([r[k] for r in per_seed])) for k in keys},
           "cross_seed_std": cross_seed_std(imgs) if len(imgs) > 1 else None,
           "hr_shape": list(hr_shape), "model": MODEL_TAG, "provenance": prov}
    p = results / arm / ds / f"{name}__s{st:.2f}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=1))
    tmp.replace(p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resshift-dir", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--limits", nargs="*", default=[], help="dataset=N (first N images, sorted)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--strengths", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--arms", nargs="+", default=["plain", "bp"], choices=["plain", "bp"])
    ap.add_argument("--chop-size", type=int, default=512)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--device", default="cpu", help="device for LPIPS")
    ap.add_argument("--rs-device", default="cuda", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--save-images", type=int, default=0, help="keep seed-0 PNGs of the first N images")
    ap.add_argument("--rs-log", default=None)
    args = ap.parse_args()

    rs_dir = Path(args.resshift_dir).resolve()
    if not (rs_dir / "inference_resshift.py").is_file():
        raise SystemExit(f"FATAL: {rs_dir}/inference_resshift.py not found (run the setup first).")
    results = Path(args.results)
    limits = parse_limits(args.limits)
    raw_log = Path(args.rs_log) if args.rs_log else results / "resshift_console.log"

    steps_of = {}
    for st in args.strengths:
        k = round(st * NFE)
        if st == 0.0:
            continue
        if not 1 <= k <= NFE or abs(k / NFE - st) > 1e-6:
            raise SystemExit(f"FATAL: strength {st} is not one of 0.25, 0.5, 0.75, 1.0")
        steps_of[st] = k

    from src.metrics.perceptual import LPIPS
    lpips_fn = LPIPS(net="alex", device=args.device)

    commit = "unknown"
    if (rs_dir / "RESSHIFT_COMMIT").is_file():
        commit = (rs_dir / "RESSHIFT_COMMIT").read_text().strip()[:7]
    else:
        try:
            commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=rs_dir, capture_output=True,
                                    text=True, timeout=10).stdout.strip() or "unknown"
        except Exception:
            pass
    gpu = "cpu"
    try:
        import torch
        if args.rs_device == "cuda" and torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    prov = {"model": MODEL_TAG, "resshift_commit": commit, "resshift_device": args.rs_device, "gpu": gpu,
            "seeds": args.seeds, "FSR_CROP": os.environ.get("FSR_CROP", ""),
            "FSR_LR_DEG": os.environ.get("FSR_LR_DEG", ""),
            "strength_def": "s=k/4: last k of 4 steps, entered at x_{k-1} = z_y + kappa*sqrt(eta_{k-1})*eps",
            "bp_def": "per step: decode z0_hat, x0 <- x0 - H^+(H x0 - y) (our BicubicOperator), re-encode, redo the "
                      "step with the same noise; plus one pixel projection of the decoded output",
            "seconds_note": "GPU-synchronised sampling seconds per image, model loading excluded",
            "note": "LR made with our degradation; output scored with our metrics"}

    plan = []
    for dsname in args.datasets:
        ds = SRDataset(args.data_root, dsname, scale=4, limit=limits.get(dsname))
        samples = [ds[i] for i in range(len(ds))]
        groups = []
        for arm in args.arms:
            for st in sorted(steps_of):
                todo = [s for s in samples
                        if not (results / arm / dsname / f"{s.name}__s{st:.2f}.json").exists()]
                groups.append((arm, st, todo))
        log(f"== {dsname}: {len(samples)} images (FSR_CROP={os.environ.get('FSR_CROP', '')!r}, "
            f"FSR_LR_DEG={os.environ.get('FSR_LR_DEG', '')!r}); to do: "
            + ", ".join(f"{a}/s{st:.2f}:{len(t)}" for a, st, t in groups))
        plan.append((dsname, samples, groups))

    total = sum(len(t) * len(args.seeds) for _, _, g in plan for _, _, t in g)
    bar = tqdm(total=max(total, 1), desc="ResShift", unit="img", ncols=100, mininterval=1.0,
               bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} images [{elapsed} elapsed, ~{remaining} left]")

    for dsname, samples, groups in plan:
        # s = 0: bicubic, deterministic, no network; the same file in both arms
        for arm in args.arms:
            for s in samples:
                if (results / arm / dsname / f"{s.name}__s0.00.json").exists():
                    continue
                row = {"seed": int(args.seeds[0]), "psnr": psnr(s.up, s.hr), "ssim": ssim(s.up, s.hr),
                       "lr_consistency": lr_consistency(s.up, s.lr, 4), "seconds": 0.0,
                       "lpips": float(lpips_fn(s.up, s.hr))}
                write_row(results, arm, dsname, s.name, 0.0, [row], [s.up], s.hr.shape, prov, 0)

        for arm, st, todo in groups:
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
                    bar.set_description_str(f"ResShift {dsname} {arm} s={st:.2f} seed {seed}")
                    out_dir = tmp / f"out_seed{seed}"
                    wall, per_img_s = call_resshift(rs_dir, lr_dir, out_dir, seed, k, arm == "bp",
                                                    args.chop_size, args.python, args.rs_device, raw_log, bar)
                    bar.write(f"  {dsname} {arm} s={st:.2f} (nfe {k}) seed {seed}: wall {wall:.0f} s, "
                              f"sampling {per_img_s:.3f} s/image")
                    for s in todo:
                        out = np.array(Image.open(find_output(out_dir, s.name)).convert("RGB"))
                        if out.shape != s.hr.shape:
                            raise SystemExit(f"FATAL: {s.name}: output {out.shape} != HR {s.hr.shape}")
                        per_image[s.name].append({
                            "seed": int(seed), "psnr": psnr(out, s.hr), "ssim": ssim(out, s.hr),
                            "lr_consistency": lr_consistency(out, s.lr, 4), "seconds": per_img_s,
                            "lpips": float(lpips_fn(out, s.hr))})
                        imgs[s.name].append(out)
                keep = {s.name for s in samples[:args.save_images]}
                for s in todo:
                    write_row(results, arm, dsname, s.name, st, per_image[s.name], imgs[s.name],
                              s.hr.shape, prov, k)
                    if s.name in keep:
                        d = results / "images" / arm / dsname
                        d.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(imgs[s.name][0]).save(d / f"{s.name}__s{st:.2f}__seed{args.seeds[0]}.png")
            bar.write(f"  wrote {len(todo)} images: {arm} s={st:.2f} under {results}/{arm}/{dsname}")
    bar.close()
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
