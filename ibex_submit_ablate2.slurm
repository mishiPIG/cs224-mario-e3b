#!/bin/bash
#SBATCH --job-name=cs224_e3b_abl2
#SBATCH --gres=gpu:1
#SBATCH --constraint="v100|a100"
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-26
#SBATCH --output=runs_1m/slurm_logs/abl2_%a_%j.out
#SBATCH --error=runs_1m/slurm_logs/abl2_%a_%j.err

set -euo pipefail
cd /ibex/user/xieh0a/cs224_e3b
mkdir -p runs_1m/slurm_logs

export SDL_VIDEODRIVER=dummy
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# 5 Diagnostic Ablations (3 Reward + 1 Gamma + 1 Replay), matched DDQN vs E3B controls:
#  1. Reward 1 (Sparse 1000px milestones): r1_sparse_ddqn vs r1_sparse_e3b
#  2. Reward 2 (Scaled/clipped r/10):      r2_clip_ddqn   vs r2_clip_e3b
#  3. Reward 3 (High death pen + clear):   r3_death_ddqn  vs r3_death_e3b
#  4. Gamma    (gamma=0.97 vs 0.90):       g97_ddqn       vs g97_e3b
#  5. Replay   (Recency-weighted r_int):   rep_fresh_e3b  (vs existing ddqn & e3b_l2_anneal)
METHODS=(
  r1_sparse_ddqn r1_sparse_e3b
  r2_clip_ddqn   r2_clip_e3b
  r3_death_ddqn  r3_death_e3b
  g97_ddqn       g97_e3b
  rep_fresh_e3b
)
SEEDS=(2 3 5)

M_IDX=$((SLURM_ARRAY_TASK_ID / 3))
S_IDX=$((SLURM_ARRAY_TASK_ID % 3))
METHOD="${METHODS[$M_IDX]}"
SEED="${SEEDS[$S_IDX]}"

echo "=== Host: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1) ==="
echo "=== Abl2 Task ${SLURM_ARRAY_TASK_ID}: method=${METHOD} seed=${SEED} ==="

COMMON=(
  --seed "${SEED}"
  --num-envs 16
  --total-steps 1000000
  --eval-every 50000
  --snapshot-every 250000
  --batch-size 256
  --buffer-capacity 50000
  --min-buffer-size 5000
  --updates-per-tick 2
  --sync-every 250
  --lr 5e-4
  --eps-start 1.0
  --eps-end 0.05
  --eps-decay 0.999985
  --out-dir runs_1m
  --device cuda:0
)

# Winning E3B base recipe (e3b_l2_anneal) so every ablation isolates one single variable
E3B_L2_BASE=(
  --method e3b
  --e3b-mode e3b
  --ridge 0.01
  --bonus-clip 5.0
  --l2-normalize-embed
  --seed-init-state
  --idm-update-every 2
  --beta-warmup-steps 50000
)

case "${METHOD}" in
  r1_sparse_ddqn)
    EXTRA=(--method ddqn --gamma 0.90 --reward-mode sparse --sparse-milestone-px 1000 --run-name r1_sparse_ddqn)
    ;;
  r1_sparse_e3b)
    EXTRA=("${E3B_L2_BASE[@]}" --gamma 0.90 --beta 0.4 --beta-end 0.05 --reward-mode sparse --sparse-milestone-px 1000 --run-name r1_sparse_e3b)
    ;;
  r2_clip_ddqn)
    EXTRA=(--method ddqn --gamma 0.90 --reward-mode clip --run-name r2_clip_ddqn)
    ;;
  r2_clip_e3b)
    EXTRA=("${E3B_L2_BASE[@]}" --gamma 0.90 --beta 0.15 --beta-end 0.01 --reward-mode clip --run-name r2_clip_e3b)
    ;;
  r3_death_ddqn)
    EXTRA=(--method ddqn --gamma 0.90 --reward-mode death_pen --run-name r3_death_ddqn)
    ;;
  r3_death_e3b)
    EXTRA=("${E3B_L2_BASE[@]}" --gamma 0.90 --beta 0.4 --beta-end 0.05 --reward-mode death_pen --run-name r3_death_e3b)
    ;;
  g97_ddqn)
    EXTRA=(--method ddqn --gamma 0.97 --run-name g97_ddqn)
    ;;
  g97_e3b)
    EXTRA=("${E3B_L2_BASE[@]}" --gamma 0.97 --beta 0.4 --beta-end 0.05 --run-name g97_e3b)
    ;;
  rep_fresh_e3b)
    EXTRA=("${E3B_L2_BASE[@]}" --gamma 0.90 --beta 0.4 --beta-end 0.05 --replay-int-tau 8000 --run-name rep_fresh_e3b)
    ;;
  *)
    echo "Unknown method: ${METHOD}"
    exit 1
    ;;
esac

.venv/bin/python vec_experiment.py "${EXTRA[@]}" "${COMMON[@]}"
echo "=== DONE abl2 task ${SLURM_ARRAY_TASK_ID}: ${METHOD} seed=${SEED} ==="
