#!/bin/bash
#SBATCH --job-name=fv2cphonoq
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --array=0-35%12
#SBATCH --output=outputs/logs/contour_phonoq_%A_%a.out
#SBATCH --error=outputs/logs/contour_phonoq_%A_%a.err

set -eo pipefail

# activate your Python environment here (torch, pandas, scikit-learn, ...)
set -u

cd "${SLURM_SUBMIT_DIR:-.}"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

PROTOCOLS=(
  "unseen_speech"
  "unseen_speaker"
)

TARGETS=(
  "phonemes"
  "phone_manner"
  "phone_cons_place"
  "phone_cons_voice"
  "vowel_height"
  "vowel_backness"
)

SEEDS=(
  "1234"
  "2345"
  "3456"
)

N_PROTOCOLS=${#PROTOCOLS[@]}
N_TARGETS=${#TARGETS[@]}
N_SEEDS=${#SEEDS[@]}
N_TOTAL=$((N_PROTOCOLS * N_TARGETS * N_SEEDS))

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

if [ "$TASK_ID" -ge "$N_TOTAL" ]; then
  echo "Invalid TASK_ID=$TASK_ID for N_TOTAL=$N_TOTAL"
  exit 1
fi

i=$TASK_ID
PROTOCOL_IDX=$((i % N_PROTOCOLS)); i=$((i / N_PROTOCOLS))
TARGET_IDX=$((i % N_TARGETS)); i=$((i / N_TARGETS))
SEED_IDX=$((i % N_SEEDS))

PROTOCOL="${PROTOCOLS[$PROTOCOL_IDX]}"
TARGET="${TARGETS[$TARGET_IDX]}"
SEED="${SEEDS[$SEED_IDX]}"

SYSTEM="phonoq"
OUT_ROOT="outputs/runs_contour_phonoq"

PARAM_TAG="oldstyle_gated_cwnone_cproj380_aproj512_hid256_lr0.001"
RUN_DIR="${OUT_ROOT}/${PARAM_TAG}/${PROTOCOL}_${TARGET}_oldstyle_gated_phonoq_seed${SEED}"

echo "============================================================"
echo "Camera-ready Contour+PhonoQ"
echo "Task ID:      $TASK_ID / $N_TOTAL"
echo "Protocol:     $PROTOCOL"
echo "Target:       $TARGET"
echo "System:       $SYSTEM"
echo "Seed:         $SEED"
echo "Training:     epochs=50, patience=8"
echo "Run dir:      $RUN_DIR"
echo "Node:         $(hostname)"
echo "Date:         $(date)"
echo "============================================================"

if [ "${FORCE_RERUN:-0}" != "1" ] && [ -s "${RUN_DIR}/metrics.json" ]; then
  echo "Run already complete. Skipping."
  exit 0
fi

python scripts/camera_ready/train_contour_phonoq.py \
  --protocol "$PROTOCOL" \
  --target "$TARGET" \
  --system "$SYSTEM" \
  --seed "$SEED" \
  --out_root "$OUT_ROOT" \
  --fusion gated \
  --epochs 50 \
  --patience 8 \
  --batch_size 256 \
  --eval_batch_size 512 \
  --contour_proj 380 \
  --audio_proj 512 \
  --hidden_dim 256 \
  --num_layers 2 \
  --dropout 0.1 \
  --lr 1e-3 \
  --weight_decay 1e-4 \
  --class_weight none \
  --num_workers 4

echo "Done."
date
