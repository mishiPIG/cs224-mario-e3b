#!/bin/bash
#SBATCH --job-name=cs224_e3b_opt
#SBATCH --gres=gpu:1
#SBATCH --constraint="v100|a100"
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-8
#SBATCH --output=runs_1m/slurm_logs/opt_%a_%j.out
#SBATCH --error=runs_1m/slurm_logs/opt_%a_%j.err

set -euo pipefail
cd /ibex/user/xieh0a/cs224_e3b
mkdir -p runs_1m/slurm_logs

export SDL_VIDEODRIVER=dummy
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

METHODS=(e3b_l2_anneal e3b_decoupled_b1 e3b_decoupled_b25)
SEEDS=(2 3 5)

M_IDX=$((SLURM_ARRAY_TASK_ID / 3))
S_IDX=$((SLURM_ARRAY_TASK_ID % 3))
METHOD="${METHODS[$M_IDX]}"
SEED="${SEEDS[$S_IDX]}"

echo "=== Host: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1) ==="
echo "=== Opt Task ${SLURM_ARRAY_TASK_ID}: method=${METHOD} seed=${SEED} ==="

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

E3B_L2_BASE=(
  --method e3b
  --e3b-mode e3b
  --ridge 0.01
  --bonus-clip 5.0
  --l2-normalize-embed
  --seed-init-state
  --idm-update-every 2
)

case "${METHOD}" in
  e3b_l2_anneal)
    EXTRA=("${E3B_L2_BASE[@]}" --beta 0.4 --beta-warmup-steps 50000 --beta-end 0.05 --run-name e3b_l2_anneal)
    ;;
  e3b_decoupled_b1)
    EXTRA=("${E3B_L2_BASE[@]}" --decoupled-q --beta 1.0 --beta-warmup-steps 50000 --run-name e3b_decoupled_b1)
    ;;
  e3b_decoupled_b25)
    EXTRA=("${E3B_L2_BASE[@]}" --decoupled-q --beta 2.5 --beta-warmup-steps 50000 --beta-end 1.0 --run-name e3b_decoupled_b25)
    ;;
  *)
    echo "Unknown method: ${METHOD}"
    exit 1
    ;;
esac

.venv/bin/python vec_experiment.py "${EXTRA[@]}" "${COMMON[@]}"
echo "=== DONE opt task ${SLURM_ARRAY_TASK_ID}: ${METHOD} seed=${SEED} ==="
