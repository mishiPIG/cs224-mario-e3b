#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs_pilot/logs

PY=.venv/bin/python
COMMON="--seed 2 --total-steps 100000 --eval-every 20000 --snapshot-every 0 --out-dir runs_pilot --device cuda:0 --eps-decay 0.99995"

CUDA_VISIBLE_DEVICES=1 $PY experiment.py --method ddqn --learn-every 2 --sync-every 2000 --run-name pilot_ddqn_le2 $COMMON > runs_pilot/logs/pilot_ddqn_le2.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 $PY experiment.py --method ddqn --learn-every 4 --sync-every 1000 --run-name pilot_ddqn_le4 $COMMON > runs_pilot/logs/pilot_ddqn_le4.log 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=1 $PY experiment.py --method e3b --e3b-mode e3b --beta 0.2 --learn-every 2 --sync-every 2000 --idm-update-every 2 --run-name pilot_e3b_b02 $COMMON > runs_pilot/logs/pilot_e3b_b02.log 2>&1 &
P3=$!
CUDA_VISIBLE_DEVICES=1 $PY experiment.py --method e3b --e3b-mode e3b --beta 0.5 --learn-every 2 --sync-every 2000 --idm-update-every 2 --run-name pilot_e3b_b05 $COMMON > runs_pilot/logs/pilot_e3b_b05.log 2>&1 &
P4=$!
CUDA_VISIBLE_DEVICES=1 $PY experiment.py --method e3b --e3b-mode e3b --beta 2.0 --learn-every 2 --sync-every 2000 --idm-update-every 2 --run-name pilot_e3b_b20 $COMMON > runs_pilot/logs/pilot_e3b_b20.log 2>&1 &
P5=$!
CUDA_VISIBLE_DEVICES=1 $PY experiment.py --method e3b --e3b-mode e3b --beta 1.0 --l2-normalize-embed --seed-init-state --learn-every 2 --sync-every 2000 --idm-update-every 2 --run-name pilot_e3b_l2_b10 $COMMON > runs_pilot/logs/pilot_e3b_l2_b10.log 2>&1 &
P6=$!

echo "Launched 6 pilot jobs: $P1 $P2 $P3 $P4 $P5 $P6"
wait $P1 $P2 $P3 $P4 $P5 $P6
echo "ALL_PILOTS_DONE"
