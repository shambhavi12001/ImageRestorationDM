#!/usr/bin/env bash
# Fetch ResShift (code + the bicubic x4 weights) and check that it can be imported.
#
#   bash scripts/resshift_setup.sh [DIR]          default DIR=/work/resshift
#
# Safe to re-run. Needs network access to github.com (clone + release assets) and
# the usual Python package index. It prints a summary at the end; read it.
#
# ResShift is somebody else's code (NTU S-Lab License 1.0, research use). It is
# cloned, not copied into this repo.

set -uo pipefail
DIR="${1:-/work/resshift}"
REPO_URL="https://github.com/zsyOAOA/ResShift.git"
REL="https://github.com/zsyOAOA/ResShift/releases/download/v2.0"
FILES=(resshift_bicsrx4_s4.pth autoencoder_vq_f4.pth)
status=0

echo "== tools"
if ! command -v git >/dev/null || ! command -v curl >/dev/null; then
  apt-get update -qq && apt-get install -y -qq git curl ca-certificates
fi
git --version; curl --version | head -1

echo "== code"
if [ -d "$DIR/.git" ] || [ -f "$DIR/inference_resshift.py" ]; then
  echo "  [skip] $DIR already cloned"
else
  git clone --depth 1 "$REPO_URL" "$DIR" || { echo "  [FAIL] clone failed (no access to github.com from this cluster?)"; status=1; }
fi
[ -d "$DIR" ] && echo "  commit: $(git -C "$DIR" rev-parse --short HEAD 2>/dev/null)"

echo "== python packages"
# ResShift's requirements.txt pins torch==2.1.1 and xformers: installing it would replace the
# torch of this image and break everything else. So install only what its inference code
# imports, and refuse to continue if torch changed.
TV_BEFORE="$(python -c 'import torch;print(torch.__version__)' 2>/dev/null)"
echo "  torch before: $TV_BEFORE"
python -m pip install -q --no-cache-dir omegaconf einops loguru loralib timm lmdb opencv-python-headless \
    addict future pyyaml requests scikit-image scipy tqdm yapf lpips albumentations 2>&1 | tail -n 3
python -m pip install -q --no-cache-dir --no-deps basicsr 2>&1 | tail -n 3
TV_AFTER="$(python -c 'import torch;print(torch.__version__)' 2>/dev/null)"
echo "  torch after:  $TV_AFTER"
if [ "$TV_BEFORE" != "$TV_AFTER" ]; then echo "  [FAIL] torch was changed by a package install"; status=1; fi

# basicsr imports a torchvision module that newer torchvision removed. Patch it if needed.
DEG="$(python - <<'PY' 2>/dev/null
import importlib.util, os
s = importlib.util.find_spec("basicsr")
print(os.path.join(os.path.dirname(s.origin), "data", "degradations.py") if s else "")
PY
)"
if [ -n "$DEG" ] && grep -q "torchvision.transforms.functional_tensor" "$DEG" 2>/dev/null; then
  sed -i 's/torchvision.transforms.functional_tensor/torchvision.transforms.functional/' "$DEG"
  echo "  patched basicsr for the current torchvision: $DEG"
fi

echo "== weights"
mkdir -p "$DIR/weights"
for f in "${FILES[@]}"; do
  if [ -s "$DIR/weights/$f" ] && [ "$(stat -c %s "$DIR/weights/$f")" -gt 1000000 ]; then
    echo "  [skip] $f present"
  else
    curl -L --fail -C - --retry 5 --retry-delay 10 --connect-timeout 30 \
         -o "$DIR/weights/$f" "$REL/$f" || { echo "  [FAIL] $f"; rm -f "$DIR/weights/$f"; status=1; }
  fi
done

echo "== summary"
for f in "${FILES[@]}"; do
  printf '  %-28s %s bytes\n' "$f" "$( [ -f "$DIR/weights/$f" ] && stat -c %s "$DIR/weights/$f" || echo MISSING )"
done
( cd "$DIR" 2>/dev/null && python - <<'PY'
import importlib
for m in ("torch", "omegaconf", "einops", "basicsr", "cv2"):
    try:
        mod = importlib.import_module(m)
        print(f"  import {m:10s} ok  {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"  import {m:10s} FAILED: {type(e).__name__}: {e}")
import os
print("  inference_resshift.py present:", os.path.isfile("inference_resshift.py"))
print("  config present:", os.path.isfile("configs/bicx4_swinunet_lpips.yaml"))
PY
)
if [ "$status" -ne 0 ]; then
  echo; echo "Something failed above. Send the whole log to the team; do not work around it."; exit 1
fi
echo; echo "Setup done."
