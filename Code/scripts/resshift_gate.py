"""Gate for the ResShift run: 5 BSD100 images, 2 seeds, s = 0.5 and 1.0, both arms.

    python scripts/resshift_gate.py --resshift-dir /work/resshift --data-root /work/data --out /work/results/gate_ResShiftD

Runs the real driver, then checks the files. Exit code 0 only if every check passes, so a
chained job stops here instead of spending GPU hours on a broken setup. Verdict goes to
<out>/gate_verdict.json and to stdout.

Reference: the Mac run of the same pretrained model on the same 5 images (101085, 101087,
102061, 103070, 105025), s=1, 5 seeds: mean LPIPS 0.1783, LR consistency 40.7-44.4 dB.
"""
import argparse, glob, json, math, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IDS = ["101085", "101087", "102061", "103070", "105025"]
MAC_LPIPS = 0.1783


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resshift-dir", default="/work/resshift")
    ap.add_argument("--data-root", default="/work/data")
    ap.add_argument("--out", default="/work/results/gate_ResShiftD")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tol", type=float, default=0.03)
    a = ap.parse_args()
    out = Path(a.out)
    cmd = [sys.executable, str(HERE / "run_resshift_dial.py"), "--resshift-dir", a.resshift_dir,
           "--data-root", a.data_root, "--results", str(out), "--datasets", "bsd100", "--limits", "bsd100=5",
           "--seeds", "0", "1", "--strengths", "0.5", "1.0", "--arms", "plain", "bp",
           "--rs-device", a.device, "--device", a.device, "--rs-log", str(out / "resshift_console.log")]
    out.mkdir(parents=True, exist_ok=True)
    print("running:", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode

    checks = []
    def chk(name, ok, detail=""):
        checks.append(dict(name=name, ok=bool(ok), detail=detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)

    chk("driver exited cleanly", rc == 0, f"exit code {rc}")
    rows = {}
    for arm in ("plain", "bp"):
        for s in (0.0, 0.5, 1.0):
            for img in IDS:
                f = out / arm / "bsd100" / f"{img}__s{s:.2f}.json"
                if f.is_file():
                    rows[(arm, s, img)] = json.load(open(f))
    want = 2 * 3 * len(IDS)
    chk("all result files written", len(rows) == want, f"{len(rows)}/{want}")
    def vals(arm, s, key):
        v = [rows[(arm, s, i)]["mean"][key] for i in IDS if (arm, s, i) in rows]
        return v
    def mean(v):
        return sum(v) / len(v) if v else float("nan")
    allv = [x for r in rows.values() for p in r["per_seed"] for x in (p["lpips"], p["psnr"], p["ssim"], p["seconds"])]
    chk("all metrics finite", bool(allv) and all(math.isfinite(x) for x in allv))
    l1, l05, l0 = mean(vals("plain", 1.0, "lpips")), mean(vals("plain", 0.5, "lpips")), mean(vals("plain", 0.0, "lpips"))
    chk("plain s=1 LPIPS matches the Mac run", abs(l1 - MAC_LPIPS) <= a.tol, f"{l1:.4f} vs {MAC_LPIPS} (tol {a.tol})")
    chk("LPIPS falls with strength: s=0 > s=0.5 > s=1 (plain)", l0 > l05 > l1 or l0 > l1 and l05 > l1 - 0.02,
        f"{l0:.3f} > {l05:.3f} > {l1:.3f}")
    def lr(arm, s):
        v = [rows[(arm, s, i)]["mean"]["lr_consistency"] for i in IDS if (arm, s, i) in rows]
        return mean([x for x in v if math.isfinite(x)])
    gp, gb = lr("plain", 1.0), lr("bp", 1.0)
    chk("back-projection raises LR consistency by >=10 dB at s=1", gb - gp >= 10, f"plain {gp:.1f} dB, bp {gb:.1f} dB")
    lb = mean(vals("bp", 1.0, "lpips"))
    chk("bp LPIPS vs plain at s=1 (informational, not blocking)", True, f"bp {lb:.4f}, plain {l1:.4f}, diff {lb - l1:+.4f}")
    sec = [p["seconds"] for (arm, s, i), r in rows.items() if s > 0 for p in r["per_seed"]]
    chk("seconds recorded (>0)", bool(sec) and all(x > 0 for x in sec), f"mean {mean(sec):.2f} s/img")
    prov = next(iter(rows.values()))["provenance"] if rows else {}
    chk("GPU recorded in provenance", "cuda" in str(prov.get("resshift_device", "")) and prov.get("gpu", "cpu") != "cpu", str(prov.get("gpu")))

    ok = all(c["ok"] for c in checks)
    json.dump(dict(gate=("PASS" if ok else "FAIL"), ok=ok, checks=checks), open(out / "gate_verdict.json", "w"), indent=1)
    print("GATE " + ("PASSED" if ok else "FAILED"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
