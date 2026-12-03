# CS224 Final Project: Lightweight E3B on Super Mario Bros

**Paper:** Mikael Henaff, Roberta Raileanu, Minqi Jiang, Tim Rocktäschel. **Exploration via Elliptical Episodic Bonuses (E3B)**. NeurIPS 2022 (`arXiv:2210.05805`).

We implement E3B's core contribution—a separate lightweight Inverse Dynamics Model (IDM) feature encoder $\phi(s) \in \mathbb{R}^{128}$ paired with an episodic elliptical novelty bonus $b(s_{t+1}) = \phi(s_{t+1})^\top C_t^{-1} \phi(s_{t+1})$ (Eq. 1, no square root) updated in $O(d^2)$ time via the Sherman–Morrison rank-1 formula—on top of the CS224 starter Double DQN (`ddqn.py`). All **39 runs (13 methods × 3 seeds `{2, 3, 5}`)** are trained from scratch (`INIT = None`) under the exact same **1,000,000 environment step** budget on KAUST Ibex GPUs and evaluated on full-game `verify.py` (`play_game`), held-out stages `1-3` and strictly unseen `2-1`, plus a 6-stage held-out suite (`1-3, 1-4, 2-1, 3-1, 4-1, 5-1`).

## Headline Results (1M Steps, 3 Seeds `{2, 3, 5}`)

| Method | 1-2 Cleared | Peak Stages | Final Stages | Best Score (`verify.py`) | Late 2-1 X | Unseen-6 `final.pt` X | Late ExtRet | Final Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pretrained.pt` (ref) | 1/1 | 2.00 | 2.00 | 38,650 | 462 | 541.7 | — | — |
| **DDQN Baseline** | 2/3 | 1.67 ± 0.58 | 1.00 ± 0.00 | 33,850 ± 9,097 | **700 ± 135** | 577.6 | 5,633 ± 351 | 1.85 ± 0.17 |
| E3B (Raw Paper Eq. 1) | 0/3 | 1.00 ± 0.00 | 0.67 ± 0.58 | 23,183 ± 293 | 559 ± 108 | **582.3** | 5,399 ± 170 | 2.48 ± 0.13 |
| E3B + L2-Norm & $s_0$-Seed | 2/3 | 1.67 ± 0.58 | 1.00 ± 0.00 | 33,850 ± 7,824 | 547 ± 53 | 545.2 | 5,539 ± 6 | 2.18 ± 0.05 |
| **E3B + L2 + Warmup/Anneal ($\beta: 0.4 \to 0.05$)** | **3/3** | **2.00 ± 0.00** | **1.33 ± 0.58** | **39,450 ± 2,215** | 579 ± 135 | 481.6 | **5,685 ± 42** | **1.78 ± 0.03** |
| E3B + L2 Pareto ($\beta: 0.5 \to 0.20$) | 0/3 | 1.00 ± 0.00 | 1.00 ± 0.00 | 24,500 ± 1,153 | 594 ± 172 | 496.9 | 5,536 ± 190 | 1.83 ± 0.10 |
| Hybrid E3B ($\beta_{\text{rew}}: 0.3 \to 0.05$ + $Q_{\text{int}}$) | 1/3 | 1.33 ± 0.58 | 1.00 ± 0.00 | 28,617 ± 8,800 | 606 ± 73 | 513.9 | 5,489 ± 243 | 1.90 ± 0.09 |
| Decoupled E3B ($Q_{\text{int}}$, $\beta=1.0$) | 0/3 | 1.00 ± 0.00 | 1.00 ± 0.00 | 23,167 ± 1,595 | 595 ± 50 | 579.6 | 5,603 ± 58 | 1.82 ± 0.13 |
| Decoupled E3B ($Q_{\text{int}}$, $\beta: 2.5 \to 1.0$) | 1/3 | 1.33 ± 0.58 | 1.00 ± 0.00 | 28,300 ± 9,443 | 612 ± 81 | 524.4 | 5,639 ± 217 | 1.83 ± 0.12 |
| Ablation: Random Encoder (Fig. 6) | 0/3 | 1.00 ± 0.00 | 0.33 ± 0.58 | 24,317 ± 1,068 | 459 ± 114 | 346.9 | 5,361 ± 54 | 2.21 ± 0.08 |
| Ablation: Non-Episodic (Fig. 6) | 2/3 | 1.67 ± 0.58 | 1.33 ± 0.58 | 34,367 ± 8,719 | 346 ± 264 | 320.3 | 5,461 ± 271 | 1.78 ± 0.01 |
| Ablation: Q-Net Encoder (Fig. 6) | 1/3 | 1.33 ± 0.58 | 1.00 ± 0.00 | 29,367 ± 8,343 | 494 ± 42 | 378.8 | 5,349 ± 89 | 1.94 ± 0.02 |

- **CMDP Multi-Stage Control (`{1-1, 1-2, 4-1, 5-1}` $\to$ strictly unseen `1-3, 1-4, 2-1, 3-1`)**:
  - On `best.pt`, `CMDP E3B` beats `CMDP DDQN` on the strictly unseen 4-stage mean (`596.3` vs `555.2`) and clears Stage `5-1` (seed 3, `flag=1`).
  - On `final.pt`, `CMDP E3B` clears Stage `4-1` (seed 2, `flag=1`, mean `4-1` x `3,132` vs `CMDP DDQN`'s `1,577` with `0` flags), while `CMDP DDQN` attains higher late-500k mean x on `2-1` (`760` vs `665`) and `3-1` (`590` vs `529`), isolating Mario's dense forward reward (`dx`) as the key contrast with E3B's sparse-reward CMDP setting.
- **Full tables & figures**: See `figures_1m/summary_1m.md` and `figures_1m/*.png`.
- **Submission checkpoint**: `submission/final.pt` (`e3b_l2_anneal`, seed 2) verified with unmodified `verify.py`: `STAGES CLEARED: 2 | GAME SCORE: 42000`.

## Files

| File | Role |
|---|---|
| `e3b.py` | Lightweight E3B (`LightweightEncoder`, `InverseDynamicsModel`, `EllipticalBonusTracker`, `VecE3BModule`, `LightweightQNet`, `E3BDDQNAgent`) + all 3 Fig. 6 ablations + unit tests (`python e3b.py`). |
| `vec_experiment.py` | GPU-accelerated 16-env CPU-GPU pipelined trainer (`ThreadedMarioVecEnv`, `GPUVecReplayBuffer`, zero-sync GPU `VecE3BModule`, decoupled `Q_int`, CMDP `--train-stages`), saving checkpoints 100% compatible with unmodified `agent.py` and `verify.py`. |
| `experiment.py` | Single-env reference trainer (unmodified `DDQNAgent` / `E3BDDQNAgent`). |
| `ibex_submit_1m.slurm` | Wave 1 Slurm array (`--array=0-17`): `ddqn`, `e3b`, `e3b_l2`, `e3b_random`, `e3b_nonepisodic`, `e3b_q_encoder` × 3 seeds @ 1M steps. |
| `ibex_submit_opt.slurm` | Wave 2 Slurm array (`--array=0-8`): `e3b_l2_anneal`, `e3b_decoupled_b1`, `e3b_decoupled_b25` × 3 seeds @ 1M steps. |
| `ibex_submit_opt2.slurm` | Wave 3 Slurm array (`--array=0-11`): `e3b_l2_pareto`, `e3b_hybrid`, `cmdp_ddqn`, `cmdp_e3b` × 3 seeds @ 1M steps. |
| `analyze_1m.py` | Computes 3-seed aggregate metrics across all 39 runs and generates `figures_1m/*.png` and `figures_1m/summary_1m.md`. |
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
python verify.py submission/final.pt # Best E3B: STAGES CLEARED: 2, GAME SCORE: 42000
```

## Reproduce All 39 Runs (13 Methods × 3 Seeds @ 1M Steps)

On KAUST Ibex (each wave finishes in ~20–30 min on V100/A100):
```sh
mkdir -p runs_1m/slurm_logs
sbatch ibex_submit_1m.slurm    # 18 runs: baseline + raw E3B + L2 + 3 Fig. 6 ablations
sbatch ibex_submit_opt.slurm   #  9 runs: L2+warmup/anneal + decoupled Q_int
sbatch ibex_submit_opt2.slurm  # 12 runs: Pareto anneal + hybrid + CMDP 4-stage control
```

Or run key methods locally on GPU (`--seed` in `{2, 3, 5}`):
```sh
COMMON="--seed 2 --num-envs 16 --total-steps 1000000 --eval-every 50000 --batch-size 256 --buffer-capacity 50000 --updates-per-tick 2 --sync-every 250 --gamma 0.90 --lr 5e-4 --eps-start 1.0 --eps-end 0.05 --eps-decay 0.999985 --out-dir runs_1m"

# 1. Baseline: Double DQN
python vec_experiment.py --method ddqn --run-name ddqn $COMMON

# 2. Main Paper Method: Raw Lightweight E3B (Eq. 1)
python vec_experiment.py --method e3b --e3b-mode e3b --beta 1.5 --ridge 0.1 --idm-update-every 2 --run-name e3b $COMMON

# 3. Winning Design Variation: E3B + L2-Norm + s0-Seed + 50k IDM Warmup + Beta Anneal (0.4 -> 0.05)
python vec_experiment.py --method e3b --e3b-mode e3b --beta 0.4 --beta-warmup-steps 50000 --beta-end 0.05 --ridge 0.01 --bonus-clip 5.0 --l2-normalize-embed --seed-init-state --idm-update-every 2 --run-name e3b_l2_anneal $COMMON

# 4. CMDP 4-Stage Control (DDQN vs E3B on {1-1, 1-2, 4-1, 5-1})
python vec_experiment.py --method ddqn --train-stages 1-1 1-2 4-1 5-1 --one-stage --run-name cmdp_ddqn $COMMON
python vec_experiment.py --method e3b --e3b-mode e3b --beta 0.5 --beta-warmup-steps 50000 --beta-end 0.20 --ridge 0.01 --bonus-clip 5.0 --l2-normalize-embed --seed-init-state --idm-update-every 2 --train-stages 1-1 1-2 4-1 5-1 --one-stage --run-name cmdp_e3b $COMMON
```

Generate plots & summary tables:
```sh
python analyze_1m.py
```
