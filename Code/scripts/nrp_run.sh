#!/usr/bin/env bash
# One entry point for every job on NRP.
#
#   bash scripts/nrp_run.sh <task>        run a task in the foreground
#   bash scripts/nrp_run.sh bg <task>     run it detached (survives kubectl exec ending)
#
# Tasks:
#   download   fetch DIV2K, the benchmarks and the EDSR weights (CPU, resumable)
#   selftest   Gate 0: the 36 offline self-checks (CPU)
#   gate1      Gate 1: bicubic reproduces published numbers (CPU)
#   gate2      Gate 2: EDSR reproduces published numbers (GPU)
#   gate3      Gate 3: overfit ten images, then check them (GPU, ~1 h)
#   train      the long run, resumes by itself after an eviction (GPU)
#   gate4      Gate 4: s=1 equals full-chain sampling (GPU, needs a checkpoint)
#   pilot      Gate 4 + both pilot sweeps + analysis on a copy of latest.pt (GPU)
#   sweep      one shard of a full sweep (GPU); one log per shard
#   edsr-final EDSR on the final-sweep images (GPU)
#   analyze    tables and figures from a results folder (CPU)
#   pack       tar the results so one file can be copied out (CPU)
#   resshift-setup   clone ResShift, fetch its weights, check the imports (CPU)
#   resshift-gate    5 images, both arms, checks the numbers; exits nonzero if wrong (GPU)
#   resshift-run     ResShift dial + back-projection on DATASETS; resumable (GPU)
#   resshift-robust  same on 50 BSD100 images under blur1.0, noise10, jpeg30 (GPU)
#   resshift-pack    tar everything ResShift produced into out/ResShiftD_bundle.tgz (CPU)
#
# Everything lives under $WORK (/work), which is the persistent volume.
# Settings come from environment variables, set in the Job manifests:
#   RUN=A|B  SEED  STEPS  BATCH_SIZE  PATCH  KEEP_LAST  AMP (bf16|off)
#   GATE3_STEPS GATE3_BATCH GATE3_AMP  (lower batch + AMP=off lets Gate 3 run on a small card)
#   PILOT_LIMIT_BSD PILOT_LIMIT_URBAN PILOT_SEEDS PILOT_STRENGTHS
#   ARM=plain|bp  CHECKPOINT  RESULTS  NUM_SHARDS  DATASETS  LIMIT

set -euo pipefail

if [ "${1:-}" = "bg" ]; then
  shift
  mkdir -p "${WORK:-/work}/logs"
  nohup bash "$0" "$@" > /dev/null 2>&1 &
  echo "started '$*' in the background (pid $!). Log: ${WORK:-/work}/logs/"
  exit 0
fi

TASK="${1:?usage: nrp_run.sh <task>}"
WORK="${WORK:-/work}"
RUN="${RUN:-X}"
REPO="$WORK/faithful-sr"
cd "$REPO"

mkdir -p "$WORK"/{logs,results,analysis,out,data,weights,torch_home}
LOGNAME="${TASK}_${RUN}"
# Sharded final sweep: every pod gets its own log, so parallel pods do not interleave one file.
[ "$TASK" = "sweep" ] && LOGNAME="${TASK}_${RUN}_${ARM:-plain}_${JOB_COMPLETION_INDEX:-0}"
case "$TASK" in resshift-run|resshift-robust) LOGNAME="${TASK}_${RS_TAG:-all}";; esac
LOG="$WORK/logs/${LOGNAME}.log"
exec > >(tee -a "$LOG") 2>&1
# Give tee a moment to write the last lines before the container exits; without
# this the end of the log (including the verdict) can be lost.
trap 'sleep 3' EXIT

export PYTHONUNBUFFERED=1
export TORCH_HOME="$WORK/torch_home"      # LPIPS downloads AlexNet weights here once

echo "=============================================================="
echo " task $TASK  run $RUN  $(date -u +%Y-%m-%dT%H:%M:%SZ)  host $(hostname)"
echo "=============================================================="

# The config says data.root: data. Point that at the volume.
if [ -e data ] && [ ! -L data ]; then
  echo "FATAL: $REPO/data exists and is a real directory. Remove it: rm -rf $REPO/data"; exit 1
fi
ln -sfn "$WORK/data" data

need_deps() {
  python - <<'PY' 2>/dev/null && return 0
import numpy, PIL, yaml, skimage, lpips, pandas, scipy, matplotlib, tqdm
PY
  echo "  installing python packages (no pip cache on the volume; this repeats per container)"
  python -m pip install -q --no-cache-dir -r requirements-nrp.txt
}

gpu_check() {
  # SKIP_GPU_CHECK=1 exists only so the runner can be tested on a CPU-only machine.
  [ -n "${SKIP_GPU_CHECK:-}" ] && { echo "  (GPU check skipped)"; return 0; }
  python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("FATAL: no CUDA device visible. Check the GPU request in the manifest.")
name = torch.cuda.get_device_name(0); cap = torch.cuda.get_device_capability(0)
print(f"  GPU        {name} (sm_{cap[0]}{cap[1]})")
print(f"  torch      {torch.__version__}  built for CUDA {torch.version.cuda}")
try:
    a = torch.randn(512, 512, device="cuda"); (a @ a).sum().item(); torch.cuda.synchronize()
except Exception as e:
    sys.exit(f"FATAL: this torch build cannot run on {name}: {e}")
print("  matmul     ok")
PY
}

need_data() {
  for d in DIV2K_train_HR DIV2K_valid_HR Set5 Set14 BSD100 Urban100; do
    n=$(find "$WORK/data/$d" -name '*.png' 2>/dev/null | wc -l)
    echo "  $d: $n images"
    if [ "$n" -eq 0 ]; then echo "FATAL: $d missing. Run the download task first."; exit 1; fi
  done
}

need_rs_data() {
  bash scripts/resshift_setup.sh "$WORK/resshift" > "$WORK/logs/resshift_setup_${RS_TAG:-gate}.log" 2>&1 || { echo "FATAL: ResShift setup failed, see $WORK/logs/resshift_setup_${RS_TAG:-gate}.log"; exit 1; }
  for d in DIV2K_valid_HR Set5 Set14 BSD100 Urban100; do
    n=$(find "$WORK/data/$d" -name '*.png' 2>/dev/null | wc -l)
    echo "  $d: $n images"
    if [ "$n" -eq 0 ]; then echo "FATAL: $d missing under $WORK/data"; exit 1; fi
  done
}

OUT="$WORK/ckpt_${RUN}"

case "$TASK" in

  download)
    if ! command -v curl >/dev/null || ! command -v unzip >/dev/null; then
      apt-get update -qq && apt-get install -y -qq curl unzip ca-certificates
    fi
    bash scripts/download_data.sh "$WORK/data" "$WORK/weights"
    ;;

  selftest)
    need_deps
    python scripts/selftest.py
    python scripts/selftest_sampling.py
    python scripts/selftest_vpred.py
    ;;

  gate1)
    need_deps; need_data
    python scripts/check_data.py
    ;;

  gate2)
    need_deps; need_data; gpu_check
    python scripts/check_edsr.py "$WORK/weights/edsr_x4.pt" --out "$WORK/out/edsr_baseline_${RUN}.json"
    ;;

  gate3)
    need_deps; need_data; gpu_check
    G3="$WORK/ckpt_overfit_${RUN}"
    rm -rf "$G3"
    python scripts/train.py --overfit 10 --steps "${GATE3_STEPS:-3000}" --ema-decay 0.99 --ckpt-every 1000 \
      --batch-size "${GATE3_BATCH:-16}" --amp "${GATE3_AMP:-bf16}" \
      --seed "${SEED:-0}" --out "$G3"
    python scripts/check_overfit.py "$G3/latest.pt" --out "$WORK/out/gate3_${RUN}.json"
    ;;

  train)
    need_deps; need_data; gpu_check
    mkdir -p "$OUT"
    RESUME=()
    if [ -f "$OUT/latest.pt" ]; then
      RESUME=(--resume "$OUT/latest.pt"); echo "  resuming from $OUT/latest.pt"
    else
      echo "  starting fresh: no checkpoint in $OUT"
    fi
    EXTRA=()
    [ -n "${PRED:-}" ] && EXTRA+=(--pred "$PRED")
    [ -n "${WARMUP:-}" ] && EXTRA+=(--warmup "$WARMUP")
    [ -n "${INIT_FROM:-}" ] && EXTRA+=(--init-from "$INIT_FROM")
    python scripts/train.py \
      --steps "${STEPS:-300000}" --batch-size "${BATCH_SIZE:-16}" --patch "${PATCH:-128}" \
      --amp "${AMP:-bf16}" --seed "${SEED:-0}" --out "$OUT" --keep-last "${KEEP_LAST:-5}" \
      "${EXTRA[@]}" "${RESUME[@]}"
    ;;

  gate4)
    need_deps; need_data; gpu_check
    python scripts/check_gate4.py "${CHECKPOINT:-$OUT/latest.pt}"
    ;;

  pilot)
    # Runs next to the training process, on a COPY of the newest checkpoint so
    # that rotation of old checkpoints cannot pull the file out from under it
    # and so that the provenance in every result names a file that still exists.
    need_deps; need_data
    SRC="$OUT/latest.pt"
    [ -f "$SRC" ] || { echo "FATAL: no $SRC yet. Train at least ${CKPT_EVERY:-5000} steps."; exit 1; }
    STEP=$(python -c "import torch,sys;print(torch.load('$SRC',map_location='cpu',weights_only=False)['step']+1)")
    CK="$WORK/out/pilot_ckpt_${RUN}_step${STEP}.pt"
    cp "$SRC" "$CK"
    echo "  pilot checkpoint: $CK (step $STEP)"
    P="$WORK/results/pilot_${RUN}_step${STEP}"
    SEEDS="${PILOT_SEEDS:-0 1 2}"
    STR="${PILOT_STRENGTHS:-0 0.2 0.4 0.6 0.8 1.0}"
    python scripts/check_gate4.py "$CK" || echo "  [warn] Gate 4 did not pass; read the numbers above"
    for BP in "" "--back-projection"; do
      python scripts/run_sweep.py --checkpoint "$CK" --results "$P" --datasets bsd100 \
        --limit "${PILOT_LIMIT_BSD:-10}" --seeds $SEEDS --strengths $STR --save-images 12 $BP
      python scripts/run_sweep.py --checkpoint "$CK" --results "$P" --datasets urban100 \
        --limit "${PILOT_LIMIT_URBAN:-5}" --seeds $SEEDS --strengths $STR --save-images 12 $BP
    done
    A="$WORK/analysis/pilot_${RUN}_step${STEP}"
    python scripts/analyze.py --results "$P" --out "$A" --title "pilot, model $RUN, step $STEP"
    python scripts/make_strip.py --results "$P" --out "$A/strips" --data-root "$WORK/data" || true
    echo "  pilot done: $P and $A"
    ;;

  sweep)
    need_deps; need_data; gpu_check
    CK="${CHECKPOINT:?set CHECKPOINT to a checkpoint path}"
    SH="${JOB_COMPLETION_INDEX:-0}"
    BPF=""; [ "${ARM:-plain}" = "bp" ] && BPF="--back-projection"
    LIM=""; [ -n "${LIMIT:-}" ] && LIM="--limit $LIMIT"
    STR=""; [ -n "${STRENGTHS:-}" ] && STR="--strengths $STRENGTHS"
    SDS=""; [ -n "${SEEDS:-}" ] && SDS="--seeds $SEEDS"
    python scripts/run_sweep.py --checkpoint "$CK" --results "${RESULTS:?set RESULTS}" \
      --datasets ${DATASETS:-bsd100 urban100} --shard-index "$SH" --num-shards "${NUM_SHARDS:-1}" \
      --save-images "${SAVE_IMAGES:-12}" $LIM $STR $SDS $BPF
    ;;

  edsr-final)
    need_deps; need_data; gpu_check
    LIM=""; [ -n "${LIMIT:-}" ] && LIM="--limit $LIMIT"
    SIM=""; [ -n "${SAVE_IMAGES:-}" ] && SIM="--save-images $SAVE_IMAGES"
    python scripts/run_edsr_final.py "$WORK/weights/edsr_x4.pt" --results "${RESULTS:-$WORK/results/final_${RUN}}" \
      --datasets ${DATASETS:-bsd100 urban100} $LIM $SIM
    ;;

  fetch-baselines)
    python scripts/fetch_baselines.py "$WORK/weights"
    ;;

  baseline)
    need_deps; need_data; gpu_check
    python -c "import spandrel" 2>/dev/null || python -m pip install -q --no-cache-dir spandrel
    LIM=""; [ -n "${LIMIT:-}" ] && LIM="--limit $LIMIT"
    SIM=""; [ -n "${SAVE_IMAGES:-}" ] && SIM="--save-images $SAVE_IMAGES"
    python scripts/run_baselines.py "${MODEL:?set MODEL}" "$WORK/weights/${WEIGHTS:?set WEIGHTS}" \
      --results "${RESULTS:-$WORK/results/final_${MODEL}}" \
      --datasets ${DATASETS:-bsd100 urban100 set5 set14} $LIM $SIM
    ;;

  refs)
    need_deps; need_data
    python scripts/save_reference_images.py --results "${RESULTS:?set RESULTS}" \
      --datasets ${DATASETS:-bsd100 urban100} --limit "${LIMIT:-4}"
    ;;

  resshift-setup)
    need_deps
    bash scripts/resshift_setup.sh "$WORK/resshift"
    ;;

  resshift-gate)
    need_deps; need_rs_data; gpu_check
    [ -f "$WORK/resshift/inference_resshift.py" ] || { echo "FATAL: run resshift-setup first"; exit 1; }
    rm -rf "$WORK/results/gate_ResShiftD"
    python scripts/resshift_gate.py --resshift-dir "$WORK/resshift" --data-root "$WORK/data" \
      --out "$WORK/results/gate_ResShiftD" --device cuda
    ;;

  resshift-run)
    # env: DATASETS ARMS STRENGTHS SEEDS LIMITS RESULTS RS_TAG; FSR_CROP / FSR_LR_DEG are read by the data code
    need_deps; need_rs_data; gpu_check
    [ -f "$WORK/resshift/inference_resshift.py" ] || { echo "FATAL: run resshift-setup first"; exit 1; }
    [ -f "$WORK/results/gate_ResShiftD/gate_verdict.json" ] && grep -q '"gate": "PASS"' "$WORK/results/gate_ResShiftD/gate_verdict.json" \
      || { echo "FATAL: the gate has not passed (results/gate_ResShiftD/gate_verdict.json)"; exit 1; }
    RES="${RESULTS:-$WORK/results/final_ResShiftD}"
    python scripts/run_resshift_dial.py --resshift-dir "$WORK/resshift" --data-root "$WORK/data" \
      --results "$RES" --datasets ${DATASETS:-bsd100 urban100 set5 set14} \
      --limits ${LIMITS:-bsd100=100 urban100=100} --seeds ${SEEDS:-0 1 2 3 4} \
      --strengths ${STRENGTHS:-0.25 0.5 0.75 1.0} --arms ${ARMS:-plain bp} \
      --rs-device cuda --device cuda --save-images "${SAVE_IMAGES:-0}" \
      --rs-log "$WORK/logs/resshift_console_${RS_TAG:-all}.log"
    ;;

  resshift-robust)
    need_deps; need_rs_data; gpu_check
    [ -f "$WORK/results/gate_ResShiftD/gate_verdict.json" ] && grep -q '"gate": "PASS"' "$WORK/results/gate_ResShiftD/gate_verdict.json" \
      || { echo "FATAL: the gate has not passed"; exit 1; }
    for COND in blur1.0 noise10 jpeg30; do
      echo "== robustness: $COND"
      FSR_LR_DEG="$COND" python scripts/run_resshift_dial.py --resshift-dir "$WORK/resshift" --data-root "$WORK/data" \
        --results "$WORK/results/robust_ResShiftD_${COND}" --datasets bsd100 --limits bsd100=50 --seeds 0 1 2 \
        --strengths 0.5 1.0 --arms plain bp --rs-device cuda --device cuda \
        --rs-log "$WORK/logs/resshift_console_robust_${COND}.log"
    done
    ;;

  resshift-pack)
    cd "$WORK"
    shopt -s nullglob
    FILES=( results/final_ResShiftD results/robust_ResShiftD_* results/gate_ResShiftD logs/resshift-*.log logs/resshift_console_*.log )
    shopt -u nullglob
    printf '    %s\n' "${FILES[@]}"
    tar czf "out/ResShiftD_bundle.tgz" --exclude='*/images' "${FILES[@]}"
    ls -la "out/ResShiftD_bundle.tgz"
    ;;

  analyze)
    need_deps
    python scripts/analyze.py --results "${RESULTS:?set RESULTS}" --out "${ANALYSIS:?set ANALYSIS}"
    ;;

  pack)
    # Only this run's files: results/analysis of its pilots, its logs and its json.
    # (A and Av are separate runs; "A" never matches "Av" because the next
    # character must be "_" or the end of the name.)
    cd "$WORK"
    shopt -s nullglob
    FILES=( results/pilot_${RUN}_step* analysis/pilot_${RUN}_step*
            results/final_${RUN} results/robust_${RUN}_* results/fig_${RUN} analysis/final_${RUN} logs/sweep_${RUN}_*.log
            out/*${RUN}.json out/*${RUN}_[0-9]*.json out/*${RUN}_ema_*.json
            logs/*${RUN}.log logs/*${RUN}_ema.log
            ckpt_overfit_${RUN}/train_log.json[l] ckpt_${RUN}/train_log.json[l] )
    shopt -u nullglob
    echo "  packing ${#FILES[@]} paths for run ${RUN}:"; printf '    %s\n' "${FILES[@]}"
    tar czf "out/${RUN}_bundle.tgz" "${FILES[@]}"
    ls -la "out/${RUN}_bundle.tgz"
    ;;

  *)
    echo "unknown task '$TASK'"; exit 2 ;;
esac

echo "task $TASK finished OK  $(date -u +%H:%M:%S)"
