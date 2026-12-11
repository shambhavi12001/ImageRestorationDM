"""Download the pretrained reference weights (SwinIR, ESRGAN) into the weights folder.

    python scripts/fetch_baselines.py /work/weights

References only: these models are compared against, never trained or fine-tuned here.
Resumable (a finished file is skipped). Exits non-zero and says what to do if a download
fails, because the cluster may not be able to reach every host.

Override a source for testing or for a mirror:
    python scripts/fetch_baselines.py DIR --source swinir_x4.pth=file:///path/to/file.pth
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")

# file name on the volume -> where it comes from, and a minimum plausible size in bytes.
SOURCES = {
    # SwinIR-M, classical SR x4, trained on DF2K with bicubic degradation (Liang et al., 2021).
    "swinir_x4.pth": (
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
        "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth", 5_000_000),
    # ESRGAN x4, official weights trained on DF2K + OST with bicubic degradation (Wang et al., 2018).
    "esrgan_x4.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/"
        "ESRGAN_SRx4_DF2KOST_official-ff704c30.pth", 5_000_000),
}


def fetch(url: str, dest: str, min_bytes: int) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    tmp = dest + ".part"
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    size = os.path.getsize(tmp)
    if size < min_bytes:
        os.remove(tmp)
        raise RuntimeError(f"only {size} bytes downloaded (expected at least {min_bytes})")
    os.replace(tmp, dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights_dir")
    ap.add_argument("--source", action="append", default=[], metavar="NAME=URL")
    args = ap.parse_args()
    os.makedirs(args.weights_dir, exist_ok=True)
    src = {k: list(v) for k, v in SOURCES.items()}
    for item in args.source:
        name, url = item.split("=", 1)
        src[name] = [url, 1]

    failed = []
    for name, (url, min_bytes) in src.items():
        dest = os.path.join(args.weights_dir, name)
        if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
            print(f"  [have] {name} ({os.path.getsize(dest)} bytes)")
            continue
        try:
            print(f"  [get ] {name} <- {url}", flush=True)
            fetch(url, dest, min_bytes)
            print(f"  [ok  ] {name} ({os.path.getsize(dest)} bytes)")
        except Exception as e:                      # noqa: BLE001  report every failure
            print(f"  [FAIL] {name}: {e}")
            failed.append((name, url))

    if failed:
        print("\nSome downloads failed. The cluster may not reach that host. Download the file in a "
              "browser and copy it to the volume:")
        for name, url in failed:
            print(f"    {url}\n    kubectl cp <local file> fsr-loader:{args.weights_dir}/{name}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
