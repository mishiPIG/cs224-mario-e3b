"""Unified trainer & evaluator for CS224 Super Mario Bros: DDQN Baseline vs Lightweight E3B & Ablations.

Examples:
    # DDQN baseline (from scratch)
    python experiment.py --method ddqn --seed 2 --total-steps 300000 --device cuda:0

    # Lightweight E3B (full: IDM encoder + episodic elliptical bonus)
    python experiment.py --method e3b --e3b-mode e3b --beta 0.5 --seed 2 --total-steps 300000 --device cuda:0

    # Ablation 1: E3B with frozen random encoder (no IDM)
    python experiment.py --method e3b --e3b-mode random --beta 0.5 --seed 2 --total-steps 300000 --device cuda:0

    # Ablation 2: Non-episodic E3B (lifetime C^{-1}, never reset)
    python experiment.py --method e3b --e3b-mode nonepisodic --beta 0.5 --seed 2 --total-steps 300000 --device cuda:0

    # Ablation 3: E3B with Q-network encoder (no separate IDM encoder)
    python experiment.py --method e3b --e3b-mode q_encoder --beta 0.5 --seed 2 --total-steps 300000 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch

from agent import ACTIONS, GreedyPolicy, load_agent, save_policy
from ddqn import AgentConfig, DDQNAgent
from e3b import E3BConfig, E3BDDQNAgent, VALID_E3B_MODES
from mario_env import DEVICE, StageTracker, current_life, make_env, play_game, seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DDQN vs Lightweight E3B experiments on Super Mario Bros")
    p.add_argument("--method", choices=("ddqn", "e3b"), required=True)
    p.add_argument("--e3b-mode", choices=VALID_E3B_MODES, default="e3b")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--device", default=None)
    p.add_argument("--total-steps", type=int, default=300_000)
    p.add_argument("--eval-every", type=int, default=25_000)
    p.add_argument("--snapshot-every", type=int, default=100_000)
    p.add_argument("--start", default="1-1")
    p.add_argument("--one-stage", action="store_true")
    p.add_argument("--init", default=None, help="Optional checkpoint path (e.g., pretrained.pt)")

    # DDQN hyperparameters (matching starter train.py / ddqn.py)
    p.add_argument("--gamma", type=float, default=0.90)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--buffer-capacity", type=int, default=30_000)
    p.add_argument("--min-buffer-size", type=int, default=5_000)
    p.add_argument("--learn-every", type=int, default=4)
    p.add_argument("--sync-every", type=int, default=2_000)
    p.add_argument("--eps-start", type=float, default=None)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay", type=float, default=0.99995)
    p.add_argument("--grad-clip", type=float, default=10.0)

    # E3B hyperparameters (Henaff et al., NeurIPS 2022)
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--ridge", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--idm-lr", type=float, default=3e-4)
    p.add_argument("--idm-hidden", type=int, default=256)
    p.add_argument("--idm-weight-decay", type=float, default=1e-4)
    p.add_argument("--idm-update-every", type=int, default=1)
    p.add_argument("--no-normalize-bonus", action="store_true")
    p.add_argument("--l2-normalize-embed", action="store_true")
    p.add_argument("--bonus-clip", type=float, default=None)
    p.add_argument("--no-reset-on-life-loss", action="store_true")
    p.add_argument("--seed-init-state", action="store_true")

    # Output
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", default="runs")
    return p.parse_args()


def resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.run_name:
        tag = args.run_name
    elif args.method == "ddqn":
        tag = "ddqn"
    else:
        tag = "e3b" if args.e3b_mode == "e3b" else f"e3b_{args.e3b_mode}"
    path = Path(args.out_dir) / tag / f"seed{args.seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


@torch.no_grad()
def evaluate_stage(policy, actions, stage: str, one_stage: bool = True, max_steps: int = 3000) -> dict:
    env = make_env(start=stage, one_stage=one_stage, actions=actions, shaped=False)
    try:
        obs, info = env.reset()
        policy.reset()
        tracker = StageTracker(info)
        steps, done = 0, False
        while not done and not tracker.finished and steps < max_steps:
            action = int(policy.act(np.asarray(obs)))
            obs, _reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            tracker.update(info)
            steps += 1
        return {
            "x_pos": int(tracker.max_x),
            "flag_get": int(tracker.cleared > 0 or bool(info.get("flag_get", False))),
            "stages_cleared": int(tracker.cleared),
            "last_stage": tracker.stage_name(),
            "steps": int(steps),
            "game_score": int(info.get("score", 0)),
        }
    finally:
        env.close()


@torch.no_grad()
def run_all_evals(agent: DDQNAgent, actions: list) -> dict:
    was_training = agent.net.training
    agent.net.eval()
    try:
        policy = GreedyPolicy(agent, actions)
        full = play_game(policy, actions)
        s13 = evaluate_stage(policy, actions, "1-3", one_stage=True)
        s21 = evaluate_stage(policy, actions, "2-1", one_stage=True)
        s11 = evaluate_stage(policy, actions, "1-1", one_stage=True)
    finally:
        if was_training:
            agent.net.train()
    return {
        "stages_cleared": int(full["stages_cleared"]),
        "game_score": int(full["game_score"]),
        "last_stage": full["last_stage"],
        "max_x": int(full["max_x"]),
        "full_steps": int(full["steps"]),
        "heldout_1_3_x": int(s13["x_pos"]),
        "heldout_1_3_flag": int(s13["flag_get"]),
        "heldout_2_1_x": int(s21["x_pos"]),
        "heldout_2_1_flag": int(s21["flag_get"]),
        "stage_1_1_x": int(s11["x_pos"]),
        "stage_1_1_flag": int(s11["flag_get"]),
    }


def _safe_mean(vals: list[float]) -> float | None:
    return float(np.mean(vals)) if vals else None


def main() -> None:
    args = parse_args()
    device = args.device or DEVICE
    seed_everything(args.seed)
    run_dir = resolve_run_dir(args)

    eps_start = args.eps_start
    if eps_start is None:
        eps_start = 0.1 if args.init else 1.0

    ddqn_cfg = AgentConfig(
        gamma=args.gamma,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_capacity=args.buffer_capacity,
        min_buffer_size=args.min_buffer_size,
        learn_every=args.learn_every,
        sync_every=args.sync_every,
        eps_start=eps_start,
        eps_end=args.eps_end,
        eps_decay=args.eps_decay,
        grad_clip=args.grad_clip,
        device=device,
    )

    e3b_cfg = None
    if args.method == "e3b":
        e3b_cfg = E3BConfig(
            mode=args.e3b_mode,
            embed_dim=args.embed_dim,
            ridge=args.ridge,
            beta=args.beta,
            idm_lr=args.idm_lr,
            idm_hidden=args.idm_hidden,
            idm_weight_decay=args.idm_weight_decay,
            idm_update_every=args.idm_update_every,
            normalize_bonus=not args.no_normalize_bonus,
            l2_normalize_embed=args.l2_normalize_embed,
            bonus_clip=args.bonus_clip,
            reset_on_life_loss=not args.no_reset_on_life_loss,
            seed_initial_state=args.seed_init_state,
            device=device,
        )

    if args.init:
        base_agent, actions = load_agent(args.init, ddqn_cfg, device=device)
        if args.method == "ddqn":
            agent = base_agent
        else:
            agent = E3BDDQNAgent((4, 64, 84), len(actions), ddqn_cfg, e3b_cfg)
            agent.net.online.load_state_dict(base_agent.net.online.state_dict())
            agent.sync_target()
    else:
        actions = ACTIONS
        if args.method == "ddqn":
            agent = DDQNAgent((4, 64, 84), len(actions), ddqn_cfg)
        else:
            agent = E3BDDQNAgent((4, 64, 84), len(actions), ddqn_cfg, e3b_cfg)

    config_payload = {
        "args": vars(args),
        "ddqn_cfg": vars(ddqn_cfg),
        "e3b_cfg": vars(e3b_cfg) if e3b_cfg is not None else None,
        "device": device,
    }
    (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2))

    env = make_env(start=args.start, one_stage=args.one_stage, actions=actions)
    obs, info = env.reset()
    state, prev_action = np.asarray(obs), 0
    if isinstance(agent, E3BDDQNAgent):
        agent.reset_e3b(initial_state=state)

    # Track per-life / per-episode training stats
    ep_tracker = StageTracker(info)
    ep_ext_ret, ep_int_ret, ep_len = 0.0, 0.0, 0

    win_ep_max_x: list[int] = []
    win_ep_stages: list[int] = []
    win_ep_ext_ret: list[float] = []
    win_ep_int_ret: list[float] = []
    win_ep_len: list[int] = []
    win_losses: list[float] = []
    win_q_means: list[float] = []
    win_idm_losses: list[float] = []
    win_idm_accs: list[float] = []
    win_raw_bonuses: list[float] = []
    win_scaled_bonuses: list[float] = []
    win_phi_norms: list[float] = []
    last_bonus_std: float | None = None

    metrics_path = run_dir / "metrics.jsonl"
    best_score = (-1, -1, -1, -1)

    with metrics_path.open("w") as fp:
        # Step 0 baseline eval
        ev0 = run_all_evals(agent, actions)
        row0 = {"env_steps": 0, **ev0, "eps": agent.epsilon(0), "fps": 0.0}
        fp.write(json.dumps(row0) + "\n")
        fp.flush()
        print(
            f"[{run_dir.parent.name}/s{args.seed} step {0:>7}] "
            f"stages={ev0['stages_cleared']} last={ev0['last_stage']} max_x={ev0['max_x']} "
            f"1-3_x={ev0['heldout_1_3_x']} 2-1_x={ev0['heldout_2_1_x']}",
            flush=True,
        )

        t_win = time.perf_counter()
        last_eval_step = 0

        for step in range(1, args.total_steps + 1):
            action = agent.select_action(state, prev_action, step=step)
            life_before = current_life(env)
            obs, ext_reward, terminated, truncated, info = env.step(action)
            next_state = np.asarray(obs)
            life_after = current_life(env)
            life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
            done_for_td = bool(terminated or life_lost)

            int_reward = 0.0
            if isinstance(agent, E3BDDQNAgent):
                binfo = agent.compute_intrinsic_bonus(next_state, action=action)
                int_reward = binfo["scaled_bonus"]
                win_raw_bonuses.append(binfo["raw_bonus"])
                win_scaled_bonuses.append(int_reward)
                win_phi_norms.append(binfo["phi_norm"])
                last_bonus_std = binfo["bonus_std"]

            total_reward = float(ext_reward) + int_reward
            agent.store(state, prev_action, action, total_reward, next_state, done_for_td)

            ep_tracker.update(info)
            ep_ext_ret += float(ext_reward)
            ep_int_ret += int_reward
            ep_len += 1

            state, prev_action = next_state, action

            if step % ddqn_cfg.learn_every == 0:
                m = agent.learn()
                if m is not None:
                    win_losses.append(m["loss"])
                    win_q_means.append(m["q_mean"])
                    if "idm_loss" in m:
                        win_idm_losses.append(m["idm_loss"])
                        win_idm_accs.append(m["idm_acc"])

            if terminated or truncated:
                win_ep_max_x.append(int(ep_tracker.max_x))
                win_ep_stages.append(int(ep_tracker.cleared))
                win_ep_ext_ret.append(ep_ext_ret)
                win_ep_int_ret.append(ep_int_ret)
                win_ep_len.append(ep_len)

                obs, info = env.reset()
                state, prev_action = np.asarray(obs), 0
                ep_tracker = StageTracker(info)
                ep_ext_ret, ep_int_ret, ep_len = 0.0, 0.0, 0
                if isinstance(agent, E3BDDQNAgent):
                    agent.reset_e3b(initial_state=state)
            elif life_lost and isinstance(agent, E3BDDQNAgent) and agent.e3b_cfg.reset_on_life_loss:
                agent.reset_e3b(initial_state=state)

            if step % args.eval_every == 0 or step == args.total_steps:
                dt = max(time.perf_counter() - t_win, 1e-6)
                fps = (step - last_eval_step) / dt
                ev = run_all_evals(agent, actions)

                row = {
                    "env_steps": step,
                    **ev,
                    "eps": round(agent.epsilon(step), 5),
                    "fps": round(fps, 1),
                    "loss": _safe_mean(win_losses),
                    "q_mean": _safe_mean(win_q_means),
                    "idm_loss": _safe_mean(win_idm_losses),
                    "idm_acc": _safe_mean(win_idm_accs),
                    "raw_bonus_mean": _safe_mean(win_raw_bonuses),
                    "raw_bonus_p95": float(np.percentile(win_raw_bonuses, 95)) if win_raw_bonuses else None,
                    "raw_bonus_max": float(np.max(win_raw_bonuses)) if win_raw_bonuses else None,
                    "scaled_bonus_mean": _safe_mean(win_scaled_bonuses),
                    "bonus_std": last_bonus_std,
                    "phi_norm": _safe_mean(win_phi_norms),
                    "train_ep_max_x_mean": _safe_mean([float(v) for v in win_ep_max_x]),
                    "train_ep_max_x_max": int(max(win_ep_max_x)) if win_ep_max_x else None,
                    "train_ep_stages_max": int(max(win_ep_stages)) if win_ep_stages else None,
                    "train_ep_ext_ret": _safe_mean(win_ep_ext_ret),
                    "train_ep_int_ret": _safe_mean(win_ep_int_ret),
                    "train_ep_len": _safe_mean([float(v) for v in win_ep_len]),
                }
                fp.write(json.dumps(row) + "\n")
                fp.flush()

                idm_str = (
                    f" idm_acc={row['idm_acc']:.2f} b_sc={row['scaled_bonus_mean']:.2f}"
                    if row["idm_acc"] is not None
                    else (f" b_sc={row['scaled_bonus_mean']:.2f}" if row["scaled_bonus_mean"] is not None else "")
                )
                print(
                    f"[{run_dir.parent.name}/s{args.seed} step {step:>7}] "
                    f"stages={ev['stages_cleared']} last={ev['last_stage']} max_x={ev['max_x']:>4} "
                    f"1-3_x={ev['heldout_1_3_x']:>4} 2-1_x={ev['heldout_2_1_x']:>4} "
                    f"tr_x={row['train_ep_max_x_mean'] or 0:>6.0f} "
                    f"q={row['q_mean'] or 0:>5.1f}{idm_str} fps={fps:>5.1f}",
                    flush=True,
                )

                score_tuple = (
                    ev["stages_cleared"],
                    ev["heldout_1_3_x"] + ev["heldout_2_1_x"],
                    ev["max_x"],
                    ev["game_score"],
                )
                if score_tuple > best_score:
                    best_score = score_tuple
                    save_policy(agent, run_dir / "best.pt", actions)

                win_ep_max_x.clear()
                win_ep_stages.clear()
                win_ep_ext_ret.clear()
                win_ep_int_ret.clear()
                win_ep_len.clear()
                win_losses.clear()
                win_q_means.clear()
                win_idm_losses.clear()
                win_idm_accs.clear()
                win_raw_bonuses.clear()
                win_scaled_bonuses.clear()
                win_phi_norms.clear()
                t_win = time.perf_counter()
                last_eval_step = step

            if args.snapshot_every > 0 and step % args.snapshot_every == 0:
                save_policy(agent, run_dir / f"step_{step:07d}.pt", actions)

    save_policy(agent, run_dir / "final.pt", actions)
    env.close()
    print(f"Done! Saved checkpoints to {run_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
