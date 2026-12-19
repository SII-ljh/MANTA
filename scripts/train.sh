#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Two-stage MANTA training: Stage 1 (raw long text) -> Stage 2 (MRQA SFT).
#
# Main two-stage recipe: LoRA-adapted encoder, frozen decoder, all-k
# Matryoshka objective and tolerance-conditioned allocation.
#
# Usage
#   bash scripts/train.sh                        # full run, all visible GPUs
#   DRYRUN=1 bash scripts/train.sh               # 50+50 step smoke test
#   MODEL_ID=meta-llama/Llama-3.2-3B EXP_TAG=manta_3b bash scripts/train.sh
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/train.sh
#
# Environment knobs
#   MANTA_ROOT    repository root override            [<auto-detected>]
#   MODEL_ID      backbone (HF id or local path)      [meta-llama/Llama-3.2-1B]
#   EXP_TAG       experiment name prefix              [manta_1b]
#   EXP_ROOT      where experiment dirs are created   [<repo>/experiment]
#   STEPS         steps per stage                     [20000]
#   SAVE_STEP     step-tagged checkpoint interval     [2000]
#   S1_CONFIG/S2_CONFIG   config templates            [configs/manta_1b_stage{1,2}.json]
#   S1_EXTRA/S2_EXTRA     extra render_config.py args (e.g. --set ...); shell
#                         quoting is honoured, e.g.
#                         --set matryoshka_training_config.eps_grid='[0.01, 0.05]'
#   PORT_BASE     torch.distributed rendezvous port   [15200]
#   S1_LR/S2_LR   optional LR overrides               [<from config template>]
#   WANDB_MODE    online|offline|disabled             [offline]
#
# Each stage is idempotent: it is skipped once done, and a stage interrupted
# mid-run resumes from its newest step-tagged checkpoint (weights only).
# ---------------------------------------------------------------------------
set -uo pipefail

REPO="${MANTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODEL_ID="${MODEL_ID:-meta-llama/Llama-3.2-1B}"
EXP_ROOT="${EXP_ROOT:-$REPO/experiment}"
LOG_DIR="${LOG_DIR:-$REPO/logs}"
S1_CONFIG="${S1_CONFIG:-$REPO/configs/manta_1b_stage1.json}"
S2_CONFIG="${S2_CONFIG:-$REPO/configs/manta_1b_stage2.json}"
S1_EXTRA="${S1_EXTRA:-}"
S2_EXTRA="${S2_EXTRA:-}"
PORT_BASE="${PORT_BASE:-15200}"
WANDB_MODE="${WANDB_MODE:-offline}"
S1_LR="${S1_LR:-}"
S2_LR="${S2_LR:-}"
DRYRUN="${DRYRUN:-0}"

if [ "$DRYRUN" = "1" ]; then
  EXP_TAG="${EXP_TAG:-manta_1b}_dryrun"
  STEPS="${STEPS:-50}"; SAVE_STEP="${SAVE_STEP:-50}"; WANDB_MODE=disabled
else
  EXP_TAG="${EXP_TAG:-manta_1b}"
  STEPS="${STEPS:-20000}"; SAVE_STEP="${SAVE_STEP:-2000}"
fi

# S1_DIR/S2_DIR can be set explicitly to reproduce the directory names the
# evaluation scripts and reports expect.
S1_DIR="${S1_DIR:-$EXP_ROOT/${EXP_TAG}_stage1}"
S2_DIR="${S2_DIR:-$EXP_ROOT/${EXP_TAG}_stage2}"
mkdir -p "$LOG_DIR" "$S1_DIR/output" "$S2_DIR/output"
ulimit -n 65536 2>/dev/null || true
export PYTHONUNBUFFERED=1
export WANDB_MODE="$WANDB_MODE"

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}')
else
  NGPU=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
  [ "$NGPU" -ge 1 ] || { echo "[train] no GPU visible"; exit 1; }
  export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NGPU - 1)))
fi

echo "[train] repo=$REPO"
echo "[train] backbone=$MODEL_ID tag=$EXP_TAG gpus=$CUDA_VISIBLE_DEVICES (n=$NGPU)"
echo "[train] steps/stage=$STEPS save_step=$SAVE_STEP dryrun=$DRYRUN"

newest_step() {  # highest step-tagged checkpoint in a work_dir, or empty
  ls "$1"/output/instruction_adapter_step*.pt 2>/dev/null \
    | sed -E 's/.*_step([0-9]+)\.pt/\1/' | sort -n | tail -1
}

split_shell_args() {  # safely tokenize shell-quoted string into NUL-delimited args
  python -c '
import shlex, sys
for tok in shlex.split(sys.argv[1]):
    sys.stdout.write(tok + "\0")
' "$1"
}

run_stage() {  # name dir template init mode port log lr [extra args...]
  local name=$1 dir=$2 template=$3 init_default=$4 mode=$5 port=$6 log=$7 lr=$8
  shift 8
  local extra=("$@")

  if [ -f "$dir/.STAGE_DONE" ]; then
    echo "[train] skip $name (already done)"; return 0
  fi

  local done_steps init offset remaining
  done_steps=$(newest_step "$dir"); done_steps=${done_steps:-0}
  # Target already reached but never marked (e.g. killed right after the last save).
  if [ "$done_steps" -ge "$STEPS" ] && [ -f "$dir/output/instruction_adapter.pt" ]; then
    touch "$dir/.STAGE_DONE"
    echo "[train] skip $name (already at step $done_steps)"; return 0
  fi
  if [ "$done_steps" -gt 0 ] && [ "$done_steps" -lt "$STEPS" ]; then
    init="$dir/output/instruction_adapter_step${done_steps}.pt"
    offset=$done_steps
    remaining=$((STEPS - done_steps))
    echo "[train] $name resuming at step $done_steps ($remaining to go)"
  else
    init="$init_default"; offset=0; remaining=$STEPS
    echo "[train] $name starting fresh (init=$init)"
  fi

  local lr_args=()
  [ -n "$lr" ] && lr_args=(--lr "$lr")

  python "$REPO/scripts/render_config.py" \
    --template "$template" --work_dir "$dir" \
    --model_id "$MODEL_ID" --device_count "$NGPU" \
    --total_steps "$remaining" --init "$init" \
    --save_step "$SAVE_STEP" --ckpt_step_offset "$offset" \
    ${lr_args[@]+"${lr_args[@]}"} \
    ${extra[@]+"${extra[@]}"} \
    || { echo "[train] $name: config rendering failed"; exit 1; }

  python "$REPO/train/matryoshka_trainer.py" \
    --work_dir "$dir" --data_mode "$mode" --port "$port" \
    --wandb_mode "$WANDB_MODE" --wandb_project manta \
    --wandb_run_name "${EXP_TAG}_${name}_${NGPU}gpu" 2>&1 | tee -a "$log"
  local rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || {
    echo "[train] $name failed (rc=$rc); rerun this script to resume"; exit 1; }

  # Completion is decided by the step count reached, not by the mere existence of
  # a final checkpoint: the trainer caps at min(len(data), total_steps).
  local final; final=$(newest_step "$dir"); final=${final:-0}
  if [ "$final" -ge "$STEPS" ]; then
    touch "$dir/.STAGE_DONE"
    echo "[train] $name done (step $final)"
  elif [ -f "$dir/output/instruction_adapter.pt" ]; then
    echo "[train] $name stopped at step $final of $STEPS — the prepared data ran"
    echo "[train]   out before the step target (trainer caps at min(len(data),"
    echo "[train]   total_steps)). Prepare more data, or lower STEPS. Not marking"
    echo "[train]   this stage done; the checkpoint is at $dir/output."
    exit 1
  else
    echo "[train] $name ended without a checkpoint"; exit 1
  fi
}

declare -a S1_ARGS=() S2_ARGS=()
# In dryrun mode, shrink allocator warmup/ramp so smoke tests exercise all phases.
if [ "$DRYRUN" = "1" ]; then
  S1_ARGS+=(
    --set matryoshka_training_config.allocator_warmup_skip=2
    --set matryoshka_training_config.allocator_ramp_steps=10
  )
  S2_ARGS+=(
    --set matryoshka_training_config.allocator_ramp_steps=10
  )
fi
if [ -n "$S1_EXTRA" ]; then
  while IFS= read -r -d '' tok; do S1_ARGS+=("$tok"); done < <(split_shell_args "$S1_EXTRA")
fi
if [ -n "$S2_EXTRA" ]; then
  while IFS= read -r -d '' tok; do S2_ARGS+=("$tok"); done < <(split_shell_args "$S2_EXTRA")
fi

run_stage stage1 "$S1_DIR" "$S1_CONFIG" SCRATCH pretrain \
  "$PORT_BASE" "$LOG_DIR/${EXP_TAG}_stage1.log" "$S1_LR" ${S1_ARGS[@]+"${S1_ARGS[@]}"}

S1_CKPT="$S1_DIR/output/instruction_adapter.pt"
[ -f "$S1_CKPT" ] || { echo "[train] missing Stage-1 checkpoint $S1_CKPT"; exit 1; }

run_stage stage2 "$S2_DIR" "$S2_CONFIG" "$S1_CKPT" sft \
  "$((PORT_BASE + 1))" "$LOG_DIR/${EXP_TAG}_stage2.log" "$S2_LR" ${S2_ARGS[@]+"${S2_ARGS[@]}"}

echo "[train] all done"
echo "[train]   stage 1: $S1_CKPT"
echo "[train]   stage 2: $S2_DIR/output/instruction_adapter.pt   <- evaluate this"
