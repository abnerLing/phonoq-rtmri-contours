#!/bin/bash
#SBATCH --job-name=fv2audioCR
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --array=0-107%12
#SBATCH --output=outputs/logs/audio_only_%A_%a.out
#SBATCH --error=outputs/logs/audio_only_%A_%a.err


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

SYSTEMS=(
  "audio_hubert"
  "audio_phonoq"
  "audio_wavlm"
)

SEEDS=(
  "1234"
  "2345"
  "3456"
)

N_PROTOCOLS=${#PROTOCOLS[@]}
N_TARGETS=${#TARGETS[@]}
N_SYSTEMS=${#SYSTEMS[@]}
N_SEEDS=${#SEEDS[@]}
N_TOTAL=$((N_PROTOCOLS * N_TARGETS * N_SYSTEMS * N_SEEDS))

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

if [ "$TASK_ID" -ge "$N_TOTAL" ]; then
  echo "Invalid TASK_ID=$TASK_ID for N_TOTAL=$N_TOTAL"
  exit 1
fi

i=$TASK_ID
PROTOCOL_IDX=$((i % N_PROTOCOLS)); i=$((i / N_PROTOCOLS))
TARGET_IDX=$((i % N_TARGETS)); i=$((i / N_TARGETS))
SYSTEM_IDX=$((i % N_SYSTEMS)); i=$((i / N_SYSTEMS))
SEED_IDX=$((i % N_SEEDS))

PROTOCOL="${PROTOCOLS[$PROTOCOL_IDX]}"
TARGET="${TARGETS[$TARGET_IDX]}"
SYSTEM="${SYSTEMS[$SYSTEM_IDX]}"
SEED="${SEEDS[$SEED_IDX]}"

OUT_ROOT="outputs/runs_audio_only"
PARAM_TAG="modality_baseline_cwnone_cproj380_aproj512_hid256_lr0.001"
RUN_DIR="${OUT_ROOT}/${PARAM_TAG}/${PROTOCOL}_${TARGET}_${SYSTEM}_seed${SEED}"

echo "============================================================"
echo "Camera-ready audio-only baseline"
echo "Task ID:      $TASK_ID / $N_TOTAL"
echo "Protocol:     $PROTOCOL"
echo "Target:       $TARGET"
echo "System:       $SYSTEM"
echo "Seed:         $SEED"
echo "Training:     epochs=50, patience=8"
echo "Config:       cw=none, aproj=512, hidden=256, lr=1e-3"
echo "Run dir:      $RUN_DIR"
echo "Node:         $(hostname)"
echo "Date:         $(date)"
echo "============================================================"

if [ "${FORCE_RERUN:-0}" != "1" ] && [ -s "${RUN_DIR}/metrics.json" ]; then
  echo "Run already complete according to metrics.json. Skipping."
  exit 0
fi

python scripts/camera_ready/train_audio_only.py \
  --protocol "$PROTOCOL" \
  --target "$TARGET" \
  --system "$SYSTEM" \
  --seed "$SEED" \
  --out_root "$OUT_ROOT" \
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
