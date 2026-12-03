#!/bin/bash
#SBATCH --job-name=cs224_e3b_1m
#SBATCH --gres=gpu:1
#SBATCH --constraint="v100|a100"
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-17
#SBATCH --output=runs_1m/slurm_logs/task_%a_%j.out
#SBATCH --error=runs_1m/slurm_logs/task_%a_%j.err

set -euo pipefail
cd /ibex/user/xieh0a/cs224_e3b
mkdir -p runs_1m/slurm_logs

export SDL_VIDEODRIVER=dummy
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

METHODS=(ddqn e3b e3b_l2 e3b_random e3b_nonepisodic e3b_q_encoder)
SEEDS=(2 3 5)

M_IDX=$((SLURM_ARRAY_TASK_ID / 3))
S_IDX=$((SLURM_ARRAY_TASK_ID % 3))
METHOD="${METHODS[$M_IDX]}"
SEED="${SEEDS[$S_IDX]}"

echo "=== Host: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1) ==="
echo "=== Task ${SLURM_ARRAY_TASK_ID}: method=${METHOD} seed=${SEED} ==="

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
  --gamma 0.90
  --lr 5e-4
  --eps-start 1.0
  --eps-end 0.05
  --eps-decay 0.999985
  --out-dir runs_1m
  --device cuda:0
)

case "${METHOD}" in
  ddqn)
    EXTRA=(--method ddqn --run-name ddqn)
    ;;
  e3b)
    EXTRA=(--method e3b --e3b-mode e3b --beta 1.5 --ridge 0.1 --idm-update-every 2 --run-name e3b)
    ;;
  e3b_l2)
    EXTRA=(--method e3b --e3b-mode e3b --beta 1.5 --ridge 0.01 --bonus-clip 5.0 --l2-normalize-embed --seed-init-state --idm-update-every 2 --run-name e3b_l2)
    ;;
  e3b_random)
    EXTRA=(--method e3b --e3b-mode random --beta 1.5 --ridge 0.1 --run-name e3b_random)
    ;;
  e3b_nonepisodic)
    EXTRA=(--method e3b --e3b-mode nonepisodic --beta 1.5 --ridge 0.1 --idm-update-every 2 --run-name e3b_nonepisodic)
    ;;
  e3b_q_encoder)
    EXTRA=(--method e3b --e3b-mode q_encoder --beta 1.5 --ridge 0.1 --run-name e3b_q_encoder)
    ;;
  *)
    echo "Unknown method: ${METHOD}"
    exit 1
    ;;
esac

.venv/bin/python vec_experiment.py "${EXTRA[@]}" "${COMMON[@]}"
echo "=== DONE task ${SLURM_ARRAY_TASK_ID}: ${METHOD} seed=${SEED} ==="
