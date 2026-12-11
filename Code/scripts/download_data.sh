#!/usr/bin/env bash
# Fetch the HR datasets and the EDSR weights, robustly.
#
#   bash scripts/download_data.sh [DATA_ROOT] [WEIGHTS_DIR]
#   bash scripts/download_data.sh /work/data /work/checkpoints
#
# Safe to re-run: finished downloads are skipped, interrupted ones resume.
#
# What went wrong with the first version of this script, and the fix:
#   * DIV2K train (3.5 GB) stalled mid-transfer (curl exit 28). Every download
#     now aborts when the speed drops below 20 kB/s for 60 s, and is retried
#     with `-C -` so it resumes instead of starting over.
#   * The benchmark archive is a .tar, not a .zip. It is extracted with tar.
#   * The EDSR weights server resets connections from clients that do not look
#     like a browser. A browser User-Agent and a Referer header fix it.
#
# Only HR images are used. The LR images bundled in some archives were produced
# by a different resizer and are ignored by src/data/datasets.py -- we make LR
# ourselves so train and test share one degradation operator.

set -uo pipefail

ROOT="${1:-data}"
WEIGHTS_DIR="${2:-checkpoints}"
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"

mkdir -p "$ROOT" "$WEIGHTS_DIR"
ROOT="$(cd "$ROOT" && pwd)"
WEIGHTS_DIR="$(cd "$WEIGHTS_DIR" && pwd)"
cd "$ROOT"

# download <url> <outfile> <referer>   -- up to 40 attempts, resumable
download() {
  local url="$1" out="$2" ref="$3" rc=0
  for attempt in $(seq 1 40); do
    curl -L --fail -C - \
         --connect-timeout 30 --speed-limit 20000 --speed-time 60 \
         -A "$UA" -e "$ref" -o "$out" "$url"
    rc=$?
    if [ "$rc" -eq 0 ]; then return 0; fi
    # 33 = server does not support resuming: start this file again.
    if [ "$rc" -eq 33 ]; then rm -f "$out"; fi
    echo "  [retry] attempt $attempt failed (curl exit $rc); waiting 10 s"
    sleep 10
  done
  echo "  [FAIL] $url"
  return 1
}

count_png() { find "$1" -type f \( -iname '*.png' \) 2>/dev/null | wc -l; }

# fetch_zip <url> <zipname> <expected dir> <expected image count>
fetch_zip() {
  local url="$1" zip="$2" dir="$3" want="$4"
  if [ -d "$dir" ] && [ "$(count_png "$dir")" -ge "$want" ]; then
    echo "  [skip] $dir already has $(count_png "$dir") images"
    return 0
  fi
  echo "  [get ] $dir"
  # A complete zip left by an interrupted run needs no second download.
  if [ -f "$zip" ] && unzip -tq "$zip" >/dev/null 2>&1; then
    echo "  [have] $zip is complete"
  else
    download "$url" "$zip" "https://data.vision.ee.ethz.ch/cvl/DIV2K/" || return 1
  fi
  unzip -q -o "$zip" || { echo "  [FAIL] $zip is corrupt; deleting so the next run re-downloads"; rm -f "$zip"; return 1; }
  rm -f "$zip"
  echo "  [ok  ] $dir: $(count_png "$dir") images"
}

status=0

echo "== DIV2K (Agustsson & Timofte, CVPRW 2017): training and validation"
fetch_zip "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip" DIV2K_train_HR.zip DIV2K_train_HR 800 || status=1
fetch_zip "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip" DIV2K_valid_HR.zip DIV2K_valid_HR 100 || status=1

echo
echo "== Benchmarks (Set5, Set14, BSD100, Urban100)"
if [ -d Set5 ] && [ -d Set14 ] && [ -d BSD100 ] && [ -d Urban100 ] && \
   [ "$(count_png Urban100)" -ge 100 ] && [ "$(count_png BSD100)" -ge 100 ]; then
  echo "  [skip] benchmark sets already present"
else
  if [ ! -d benchmark ]; then
    if [ -f benchmark.tar ] && tar -tf benchmark.tar >/dev/null 2>&1; then
      echo "  [have] benchmark.tar is complete"
    else
      download "https://cv.snu.ac.kr/research/EDSR/benchmark.tar" benchmark.tar "https://cv.snu.ac.kr/research/EDSR/" || status=1
    fi
    if [ -f benchmark.tar ]; then
      tar -xf benchmark.tar || { echo "  [FAIL] benchmark.tar is corrupt; deleting"; rm -f benchmark.tar; status=1; }
    fi
  fi
  # Flatten into the directory names src/data/datasets.py expects (HR only).
  if [ -d benchmark ]; then
    for name in Set5 Set14 B100 Urban100; do
      src="benchmark/$name/HR"
      if [ ! -d "$src" ]; then echo "  [warn] $src not found"; status=1; continue; fi
      out="$name"; [ "$name" = "B100" ] && out="BSD100"
      mkdir -p "$out"
      cp -n "$src"/*.png "$out"/
    done
    rm -f benchmark.tar
  fi
  for d in Set5 Set14 BSD100 Urban100; do echo "  [ok  ] $d: $(count_png "$d") images"; done
fi

echo
echo "== EDSR x4 weights (Lim et al., CVPRW 2017)"
W="$WEIGHTS_DIR/edsr_x4.pt"
if [ -f "$W" ] && [ "$(stat -c %s "$W")" -gt 100000000 ]; then
  echo "  [skip] $W already present"
else
  rm -f "$W"
  download "https://cv.snu.ac.kr/research/EDSR/models/edsr_x4-4f62e9ef.pt" "$W" "https://cv.snu.ac.kr/research/EDSR/" || status=1
  [ -f "$W" ] && echo "  [ok  ] $W: $(stat -c %s "$W") bytes"
fi

echo
echo "== Summary"
printf '  DIV2K_train_HR  %s (want 800)\n' "$(count_png DIV2K_train_HR)"
printf '  DIV2K_valid_HR  %s (want 100)\n' "$(count_png DIV2K_valid_HR)"
printf '  Set5            %s (want 5)\n'   "$(count_png Set5)"
printf '  Set14           %s (want 14)\n'  "$(count_png Set14)"
printf '  BSD100          %s (want 100)\n' "$(count_png BSD100)"
printf '  Urban100        %s (want 100)\n' "$(count_png Urban100)"
printf '  edsr_x4.pt      %s bytes (want about 165,000,000)\n' "$( [ -f "$W" ] && stat -c %s "$W" || echo missing )"

if [ "$status" -ne 0 ]; then
  echo
  echo "Some downloads failed. Run the same command again; it resumes."
  exit 1
fi
echo
echo "Done."
