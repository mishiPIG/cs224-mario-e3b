"""Parallel GPU-accelerated experiment launcher for CS224 Super Mario Bros E3B study."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def build_jobs(
    seeds: list[int],
    total_steps: int,
    eval_every: int,
    num_envs: int,
    batch_size: int,
    buffer_capacity: int,
    updates_per_tick: int,
    sync_every: int,
    idm_update_every: int,
    beta: float,
    ridge: float,
    eps_decay: float,
    out_dir: str,
    init: str | None,
    methods: list[str],
    extra_var_beta: float | None = None,
    var_ridge: float = 0.01,
    var_bonus_clip: float = 5.0,
) -> list[tuple[str, list[str]]]:
    py = str(Path(".venv/bin/python"))
    common = [
        "--num-envs", str(num_envs),
        "--total-steps", str(total_steps),
        "--eval-every", str(eval_every),
        "--batch-size", str(batch_size),
        "--buffer-capacity", str(buffer_capacity),
        "--updates-per-tick", str(updates_per_tick),
        "--sync-every", str(sync_every),
        "--eps-decay", str(eps_decay),
        "--out-dir", out_dir,
        "--device", "cuda:0",
    ]
    if init:
        common += ["--init", init]

    # Order method-major so all 3 seeds of each method finish together in one 3-worker wave
    jobs: list[tuple[str, list[str]]] = []
    for m in methods:
        for seed in seeds:
            s_args = ["--seed", str(seed)]
            if m == "ddqn":
                jobs.append((
                    f"ddqn_s{seed}",
                    [py, "vec_experiment.py", "--method", "ddqn", "--run-name", "ddqn", *s_args, *common],
                ))
            elif m == "e3b":
                jobs.append((
                    f"e3b_s{seed}",
                    [
                        py, "vec_experiment.py", "--method", "e3b", "--e3b-mode", "e3b",
                        "--beta", str(beta), "--ridge", str(ridge),
                        "--idm-update-every", str(idm_update_every),
                        "--run-name", "e3b", *s_args, *common,
                    ],
                ))
            elif m == "e3b_random":
                jobs.append((
                    f"e3b_random_s{seed}",
                    [
                        py, "vec_experiment.py", "--method", "e3b", "--e3b-mode", "random",
                        "--beta", str(beta), "--ridge", str(ridge),
                        "--run-name", "e3b_random", *s_args, *common,
                    ],
                ))
            elif m == "e3b_nonepisodic":
                jobs.append((
                    f"e3b_nonepisodic_s{seed}",
                    [
                        py, "vec_experiment.py", "--method", "e3b", "--e3b-mode", "nonepisodic",
                        "--beta", str(beta), "--ridge", str(ridge),
                        "--idm-update-every", str(idm_update_every),
                        "--run-name", "e3b_nonepisodic", *s_args, *common,
                    ],
                ))
            elif m == "e3b_q_encoder":
                jobs.append((
                    f"e3b_q_encoder_s{seed}",
                    [
                        py, "vec_experiment.py", "--method", "e3b", "--e3b-mode", "q_encoder",
                        "--beta", str(beta), "--ridge", str(ridge),
                        "--run-name", "e3b_q_encoder", *s_args, *common,
                    ],
                ))
            elif m == "e3b_l2":
                vb = extra_var_beta if extra_var_beta is not None else beta
                jobs.append((
                    f"e3b_l2_s{seed}",
                    [
                        py, "vec_experiment.py", "--method", "e3b", "--e3b-mode", "e3b",
                        "--beta", str(vb), "--ridge", str(var_ridge),
                        "--bonus-clip", str(var_bonus_clip),
                        "--idm-update-every", str(idm_update_every),
                        "--l2-normalize-embed", "--seed-init-state",
                        "--run-name", "e3b_l2", *s_args, *common,
                    ],
                ))
            else:
                raise ValueError(f"Unknown method key: {m}")
    return jobs


def run_job(name: str, cmd: list[str], log_dir: Path, gpu_id: str) -> tuple[str, int, float]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env["SDL_VIDEODRIVER"] = "dummy"
    env["MPLBACKEND"] = "Agg"
    log_path = log_dir / f"{name}.log"
    t0 = time.perf_counter()
    with log_path.open("w") as fp:
        proc = subprocess.run(cmd, env=env, stdout=fp, stderr=subprocess.STDOUT)
    dt = time.perf_counter() - t0
    return name, proc.returncode, dt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 5])
    p.add_argument(
        "--methods",
        nargs="+",
        default=["ddqn", "e3b", "e3b_random", "e3b_nonepisodic", "e3b_q_encoder", "e3b_l2"],
    )
    p.add_argument("--total-steps", type=int, default=500_000)
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-capacity", type=int, default=30_000)
    p.add_argument("--updates-per-tick", type=int, default=1)
    p.add_argument("--sync-every", type=int, default=250)
    p.add_argument("--idm-update-every", type=int, default=1)
    p.add_argument("--beta", type=float, default=1.5)
    p.add_argument("--var-beta", type=float, default=None)
    p.add_argument("--ridge", type=float, default=0.1)
    p.add_argument("--var-ridge", type=float, default=0.01)
    p.add_argument("--var-bonus-clip", type=float, default=5.0)
    p.add_argument("--eps-decay", type=float, default=0.99996)
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--init", default=None)
    p.add_argument("--gpu", default="1")
    p.add_argument("--max-workers", type=int, default=3)
    args = p.parse_args()

    log_dir = Path(args.out_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(
        seeds=args.seeds,
        total_steps=args.total_steps,
        eval_every=args.eval_every,
        num_envs=args.num_envs,
        batch_size=args.batch_size,
        buffer_capacity=args.buffer_capacity,
        updates_per_tick=args.updates_per_tick,
        sync_every=args.sync_every,
        idm_update_every=args.idm_update_every,
        beta=args.beta,
        ridge=args.ridge,
        eps_decay=args.eps_decay,
        out_dir=args.out_dir,
        init=args.init,
        methods=args.methods,
        extra_var_beta=args.var_beta,
        var_ridge=args.var_ridge,
        var_bonus_clip=args.var_bonus_clip,
    )
    print(f"Launching {len(jobs)} vectorized GPU jobs (max_workers={args.max_workers}, gpu={args.gpu})...", flush=True)
    t_all = time.perf_counter()
    failed = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = {pool.submit(run_job, name, cmd, log_dir, args.gpu): name for name, cmd in jobs}
        for fut in as_completed(futs):
            name, rc, dt = fut.result()
            status = "OK" if rc == 0 else f"FAIL({rc})"
            print(f"  [{status}] {name} finished in {dt/60:.1f} min", flush=True)
            if rc != 0:
                failed.append(name)
    print(f"Suite finished in {(time.perf_counter()-t_all)/60:.1f} min. Failed: {failed}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
