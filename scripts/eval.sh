#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Evaluate a trained MANTA checkpoint on MRQA, in both operating modes:
#
#   1. fixed-k sweep   — Matryoshka-token ladder, k in {1,2,4,8,16,32}
#   2. adaptive sweep  — Elastic Allocator across the tolerance grid
#   3. token-F1 / EM aggregation (SQuAD-normalized, IID/OOD macro-average)
#
# Every step is skipped if its output already exists, so the script can be
# rerun after an interruption. Generations are written per rank and rescored
# on CPU, so the metric can be recomputed without re-running the model.
#
# Usage
#   EXP_DIR=experiment/manta_1b_stage2 \
#   EVAL_PT=train/output/mrqa_eval_Llama-3.2-1B_320000samples_instruction.pt \
#   EVAL_META=train/output/mrqa_eval_Llama-3.2-1B_meta.json \
#   bash scripts/eval.sh
#
# Environment knobs
#   MANTA_ROOT   repository root override                         [<auto-detected>]
#   EXP_DIR      work_dir holding output/instruction_adapter.pt   (required)
#   EVAL_PT      tokenized MRQA eval set                          (required)
#   EVAL_META    eval metadata JSON with reference answers        (required)
#   TAG          label used in output file names                  [basename of EXP_DIR]
#   KS           fixed-k grid                                     [1,2,4,8,16,32]
#   EPS_LIST     tolerance grid for adaptive allocation           [0.01,0.05,0.1,0.2,0.3]
#   NUM_SAMPLES  0 = the whole eval set                           [0]
#   ADAPTER      checkpoint file name inside EXP_DIR/output       [instruction_adapter.pt]
#   REPORT_DIR   where the metric JSONs are written               [<repo>/reports]
# ---------------------------------------------------------------------------
set -uo pipefail

REPO="${MANTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${EXP_DIR:?set EXP_DIR to the work_dir of the checkpoint}"
: "${EVAL_PT:?set EVAL_PT to the tokenized eval set}"
: "${EVAL_META:?set EVAL_META to the eval metadata JSON}"

abspath() {
  python -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"
}

# Resolve caller-supplied paths before changing working directory to $REPO.
EXP_DIR="$(abspath "$EXP_DIR")"
EVAL_PT="$(abspath "$EVAL_PT")"
EVAL_META="$(abspath "$EVAL_META")"
REPORT_DIR="$(abspath "${REPORT_DIR:-$REPO/reports}")"
LOG_DIR="$(abspath "${LOG_DIR:-$REPO/logs}")"

# The tag names every output file. It defaults to the experiment directory so two
# checkpoints never collide on the same report path.
TAG="${TAG:-$(basename "${EXP_DIR%/}")}"
KS="${KS:-1,2,4,8,16,32}"
EPS_LIST="${EPS_LIST:-0.01,0.05,0.1,0.2,0.3}"
NUM_SAMPLES="${NUM_SAMPLES:-0}"
ADAPTER="${ADAPTER:-instruction_adapter.pt}"

for p in "$EXP_DIR/output/$ADAPTER" "$EXP_DIR/output/config.json" \
         "$EVAL_PT" "$EVAL_META"; do
  [ -f "$p" ] || { echo "[eval] missing: $p"; exit 1; }
done
mkdir -p "$REPORT_DIR" "$LOG_DIR"

export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export RANK_RESUME=${RANK_RESUME:-1}
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}')
else
  NGPU=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
  [ "$NGPU" -ge 1 ] || { echo "[eval] no GPU visible"; exit 1; }
  export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NGPU - 1)))
fi

KSWEEP="ksweep_${TAG}"
PARETO="pareto_${TAG}"
cd "$REPO"

# Outputs are reused only when they were produced by the same settings.
MANIFEST="$EXP_DIR/output/${TAG}_eval_manifest.txt"
SETTINGS="adapter=$ADAPTER
eval_pt=$EVAL_PT
eval_meta=$EVAL_META
num_samples=$NUM_SAMPLES
ks=$KS
eps_list=$EPS_LIST
ngpu=$NGPU"
if [ -f "$MANIFEST" ] && [ "$(cat "$MANIFEST")" != "$SETTINGS" ]; then
  echo "[eval] tag '$TAG' already has outputs from different settings:"
  (diff "$MANIFEST" <(printf '%s\n' "$SETTINGS") || true) | sed 's/^/[eval]   /'
  echo "[eval] use a different TAG, or delete $EXP_DIR/output/*_${TAG}_* first."
  exit 1
fi
printf '%s\n' "$SETTINGS" > "$MANIFEST"

echo "[eval] checkpoint : $EXP_DIR/output/$ADAPTER"
echo "[eval] eval set   : $EVAL_PT (num_samples=$NUM_SAMPLES)"
echo "[eval] gpus       : $CUDA_VISIBLE_DEVICES (n=$NGPU)"

# ---- 1. fixed-k sweep (Matryoshka-token ladder) ----
if [ ! -f "$EXP_DIR/output/${KSWEEP}_summary.json" ]; then
  echo "[eval] 1/3 fixed-k sweep k in {$KS}"
  python scripts/eval_k_sweep.py --work_dir "$EXP_DIR" \
    --eval_data_path "$EVAL_PT" --eval_meta_path "$EVAL_META" \
    --num_samples "$NUM_SAMPLES" --ks "$KS" --adapter_name "$ADAPTER" \
    --output_name "$KSWEEP" 2>&1 | tee "$LOG_DIR/${TAG}_ksweep.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[eval] fixed-k sweep failed"; exit 1; }
else
  echo "[eval] 1/3 fixed-k sweep: skip (summary exists)"
fi

# ---- 2. adaptive sweep (Elastic Allocator across tolerances) ----
if [ ! -f "$EXP_DIR/output/${PARETO}_summary.json" ]; then
  echo "[eval] 2/3 adaptive sweep eps in {$EPS_LIST}"
  python scripts/eval_adaptive.py --work_dir "$EXP_DIR" \
    --eval_data_path "$EVAL_PT" --eval_meta_path "$EVAL_META" \
    --num_samples "$NUM_SAMPLES" --eps_list "$EPS_LIST" \
    --adapter_name "$ADAPTER" --output_name "$PARETO" \
    2>&1 | tee "$LOG_DIR/${TAG}_adaptive.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[eval] adaptive sweep failed"; exit 1; }
else
  echo "[eval] 2/3 adaptive sweep: skip (summary exists)"
fi

# ---- 3. token-F1 / EM aggregation ----
echo "[eval] 3/3 token-F1 / EM"
for kind in ksweep adaptive; do
  case $kind in
    ksweep)   pattern="$EXP_DIR/output/${KSWEEP}_rank*.json" ;;
    adaptive) pattern="$EXP_DIR/output/${PARETO}_rank*.json" ;;
  esac
  out="$REPORT_DIR/tokenf1_${TAG}_${kind}.json"
  if [ ! -f "$out" ]; then
    python scripts/aggregate_tokenf1.py \
      --sources "${TAG}_${kind}=${pattern}" --out "$out" \
      2>&1 | tee -a "$LOG_DIR/${TAG}_tokenf1.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[eval] $kind scoring failed"; exit 1; }
  else
    echo "[eval]   $kind: skip ($out exists)"
  fi
  if [ ! -s "$out" ] || ! grep -q '"n"' "$out"; then
    echo "[eval] $kind report is empty — no rank files matched $pattern"; exit 1
  fi
done

echo "[eval] done"
echo "[eval]   fixed-k : $REPORT_DIR/tokenf1_${TAG}_ksweep.json"
echo "[eval]   adaptive: $REPORT_DIR/tokenf1_${TAG}_adaptive.json"
