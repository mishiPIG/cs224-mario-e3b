# CS224 Final Project: Lightweight E3B on Super Mario Bros

**Paper:** Mikael Henaff, Roberta Raileanu, Minqi Jiang, Tim Rocktäschel. **Exploration via Elliptical Episodic Bonuses (E3B)**. NeurIPS 2022 (`arXiv:2210.05805`).

We implement the paper's core contribution—a separate lightweight Inverse Dynamics Model (IDM) feature encoder $\phi(s) \in \mathbb{R}^{128}$ paired with an episodic elliptical novelty bonus $b(s_{t+1}) = \phi(s_{t+1})^\top C_t^{-1} \phi(s_{t+1})$ updated in $O(d^2)$ time via the Sherman–Morrison rank-1 formula—on top of the CS224 starter Double DQN (`ddqn.py`). All experiments run under the exact same **1,000,000 environment step** budget across **3 seeds `{2, 3, 5}`** from scratch (`INIT = None`), evaluated on full-game `verify.py` (`play_game`), held-out stage `1-3`, and strictly unseen overworld stage `2-1`.

## Files

| File | Role |
|---|---|
| `e3b.py` | Lightweight E3B (`LightweightEncoder`, `InverseDynamicsModel`, `EllipticalBonusTracker`, `VecE3BModule`, `E3BDDQNAgent`) + all 3 Fig. 6 ablations + unit tests (`python e3b.py`). |
| `vec_experiment.py` | GPU-accelerated 16-env CPU-GPU pipelined trainer (`GPUVecReplayBuffer`, zero-sync GPU `VecE3BModule`, TF32/fused Adam), saving checkpoints 100% compatible with unmodified `agent.py` and `verify.py`. |
| `experiment.py` | Single-env reference trainer (unmodified `DDQNAgent` / `E3BDDQNAgent`). |
| `ibex_submit_1m.slurm` | Slurm job array (`--array=0-17`) reproducing baseline + raw E3B + L2 var + all 3 Fig. 6 ablations × 3 seeds @ 1M steps. |
| `ibex_submit_opt.slurm` | Slurm job array (`--array=0-8`) reproducing optimized E3B variations (`e3b_l2_anneal`, `e3b_decoupled_b1`, `e3b_decoupled_b25`) × 3 seeds @ 1M steps. |
| `analyze_1m.py` | Computes 3-seed aggregate metrics across all 27 runs and generates `figures_1m/*.png` and `figures_1m/summary_1m.md`. |
| `ddqn.py`, `agent.py`, `mario_env.py`, `verify.py`, `train.py` | Unmodified CS224 v1.1 starter-kit files. |
| `submission/final.pt` | Best verified E3B (`e3b_l2_anneal`, seed 2) checkpoint (`verify.py`: `STAGES CLEARED: 2, GAME SCORE: 42000`). |

## Setup & Sanity Checks

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install --find-links wheels "nes-py==9.0.1+cs224f26.4" "gym-super-mario-bros==9.1.0" "gymnasium==1.4.0" "numpy==2.3.5" pillow matplotlib
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126

python mario_env.py
python ddqn.py
python e3b.py                  # Verifies Sherman-Morrison (<1e-11 err), tabular 1/(N+λ), all 4 modes & VecE3B speed
python verify.py pretrained.pt # Baseline reference: STAGES CLEARED: 2, GAME SCORE: 38650
```

## Reproduce All 1M-Step Experiments (6 Methods × 3 Seeds)

On KAUST Ibex (runs all 18 jobs in parallel in ~30 min):
```sh
mkdir -p runs_1m/slurm_logs
sbatch ibex_submit_1m.slurm
```

Or run any single method locally on GPU (`--seed` in `{2, 3, 5}`):
```sh
COMMON="--seed 2 --num-envs 16 --total-steps 1000000 --eval-every 50000 --batch-size 256 --buffer-capacity 50000 --updates-per-tick 2 --sync-every 250 --lr 5e-4 --eps-decay 0.999985 --out-dir runs_1m"

# 1. Baseline: Double DQN
python vec_experiment.py --method ddqn --run-name ddqn $COMMON

# 2. Main Paper Method: Full Lightweight E3B (IDM encoder + episodic elliptical bonus)
python vec_experiment.py --method e3b --e3b-mode e3b --beta 1.5 --ridge 0.1 --idm-update-every 2 --run-name e3b $COMMON

# 3. Design Variation: L2-normalized phi + rescaled ridge (0.01) + s0-seeding + bonus clip (5.0)
python vec_experiment.py --method e3b --e3b-mode e3b --beta 1.5 --ridge 0.01 --bonus-clip 5.0 --l2-normalize-embed --seed-init-state --idm-update-every 2 --run-name e3b_l2 $COMMON

# 4. Ablation 1 (Paper Fig. 6): Frozen random encoder (no IDM)
python vec_experiment.py --method e3b --e3b-mode random --beta 1.5 --ridge 0.1 --run-name e3b_random $COMMON

# 5. Ablation 2 (Paper Fig. 6): Non-episodic lifetime covariance C^{-1}
python vec_experiment.py --method e3b --e3b-mode nonepisodic --beta 1.5 --ridge 0.1 --idm-update-every 2 --run-name e3b_nonepisodic $COMMON

# 6. Ablation 3 (Paper Fig. 6): Q-network penultimate encoder (no separate IDM)
python vec_experiment.py --method e3b --e3b-mode q_encoder --beta 1.5 --ridge 0.1 --run-name e3b_q_encoder $COMMON
```

Generate plots & summary tables and verify checkpoints:
```sh
python analyze_1m.py
python verify.py submission/final.pt
```
