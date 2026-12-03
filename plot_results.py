"""Plot learning curves, E3B internal diagnostics, and summary tables from runs/<method>/seed*/metrics.jsonl."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STYLE_MAP = {
    "ddqn": ("DDQN Baseline", "#4C566A", "--", 2.2),
    "e3b": ("E3B (Full: IDM + Episodic)", "#D9480F", "-", 2.6),
    "e3b_l2": ("E3B + L2-Norm & s0-Seed (Var.)", "#2B8A3E", "-", 2.6),
    "e3b_random": ("Ablation: Random Encoder", "#1C7ED6", "-.", 2.0),
    "e3b_nonepisodic": ("Ablation: Non-Episodic", "#9C36B5", ":", 2.2),
    "e3b_q_encoder": ("Ablation: Q-Net Encoder", "#E67700", "-.", 1.9),
}


def load_runs(root: Path, methods: list[str] | None = None, min_steps: int = 0) -> dict[str, list[list[dict]]]:
    out: dict[str, list[list[dict]]] = {}
    if not root.exists():
        return out
    for method_dir in sorted(root.iterdir()):
        if not method_dir.is_dir():
            continue
        name = method_dir.name
        if methods is not None and name not in methods:
            continue
        seed_runs = []
        for seed_dir in sorted(method_dir.glob("seed*")):
            mpath = seed_dir / "metrics.jsonl"
            if not mpath.exists():
                continue
            rows = [json.loads(line) for line in mpath.read_text().splitlines() if line.strip()]
            if not rows:
                continue
            if rows[-1].get("env_steps", 0) < min_steps:
                continue
            seed_runs.append(rows)
        if seed_runs:
            out[name] = seed_runs
    return out


def align_metric(seed_runs: list[list[dict]], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    step_sets = [{r["env_steps"] for r in rows if r.get(key) is not None} for rows in seed_runs]
    common_steps = sorted(set.intersection(*step_sets)) if step_sets else []
    if not common_steps:
        return np.array([]), np.array([]), np.array([])
    vals = []
    for rows in seed_runs:
        by_step = {r["env_steps"]: float(r[key]) for r in rows if r.get(key) is not None}
        vals.append([by_step[s] for s in common_steps])
    arr = np.asarray(vals, dtype=np.float64)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
    return np.asarray(common_steps, dtype=np.float64), mean, std


def get_style(name: str, idx: int) -> tuple[str, str, str, float]:
    if name in STYLE_MAP:
        return STYLE_MAP[name]
    palette = ["#0B7285", "#C2255C", "#5C940D", "#5F3DC4", "#364FC7"]
    return (name, palette[idx % len(palette)], "-", 2.0)


def plot_main_curves(runs: dict[str, list[list[dict]]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), dpi=160)
    panels = [
        ("stage_1_1_x", "Greedy Stage 1-1 Max X (px)", "Stage 1-1 Progress"),
        ("stages_cleared", "Full-Game Stages Cleared (play_game)", "Full-Game Progression (verify.py)"),
        ("heldout_1_3_x", "Held-Out Stage 1-3 Max X (px)", "Held-Out Generalization: Stage 1-3"),
        ("heldout_2_1_x", "Held-Out Stage 2-1 Max X (px)", "Strictly Unseen Held-Out: Stage 2-1"),
    ]
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        for idx, (name, seed_runs) in enumerate(runs.items()):
            steps, mean, std = align_metric(seed_runs, key)
            if len(steps) == 0:
                continue
            label, color, ls, lw = get_style(name, idx)
            xs = steps / 1e3
            ax.plot(xs, mean, label=f"{label} (n={len(seed_runs)})", color=color, linestyle=ls, linewidth=lw)
            if len(seed_runs) > 1:
                ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.14)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Environment Steps (thousands)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.28)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(3, len(handles)), frameon=True, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics(runs: dict[str, list[list[dict]]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
    panels = [
        ("train_ep_max_x_mean", "Training Ep. Max X (px)", "Online Training Exploration Reach"),
        ("idm_acc", "IDM Action Accuracy", "Inverse Dynamics Model Accuracy"),
        ("raw_bonus_mean", "Mean Raw Elliptical Bonus b(s)", "Raw Elliptical Bonus Over Training"),
        ("q_mean", "Mean Online Q-Value", "Q-Value Scale Stability"),
    ]
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        for idx, (name, seed_runs) in enumerate(runs.items()):
            steps, mean, std = align_metric(seed_runs, key)
            if len(steps) == 0:
                continue
            label, color, ls, lw = get_style(name, idx)
            xs = steps / 1e3
            ax.plot(xs, mean, label=label, color=color, linestyle=ls, linewidth=lw)
            if len(seed_runs) > 1:
                ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.14)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Environment Steps (thousands)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.28)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(3, len(handles)), frameon=True, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def summarize(runs: dict[str, list[list[dict]]]) -> str:
    lines = [
        "| Method | Seeds | Final Stages | Best Stages | Final 1-1 X | Best 1-1 X | Final 1-3 X (Held-out) | Best 1-3 X | Final 2-1 X (Held-out) | Best 2-1 X | Game Score (Final) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(vals: list[float], dec: int = 1) -> str:
        arr = np.asarray(vals, dtype=np.float64)
        if len(arr) == 1:
            return f"{arr[0]:.{dec}f}"
        return f"{arr.mean():.{dec}f} ± {arr.std(ddof=1):.{dec}f}"

    for idx, (name, seed_runs) in enumerate(runs.items()):
        label = get_style(name, idx)[0]
        f_st = [r[-1]["stages_cleared"] for r in seed_runs]
        b_st = [max(x["stages_cleared"] for x in r) for r in seed_runs]
        f_11 = [r[-1]["stage_1_1_x"] for r in seed_runs]
        b_11 = [max(x["stage_1_1_x"] for x in r) for r in seed_runs]
        f_13 = [r[-1]["heldout_1_3_x"] for r in seed_runs]
        b_13 = [max(x["heldout_1_3_x"] for x in r) for r in seed_runs]
        f_21 = [r[-1]["heldout_2_1_x"] for r in seed_runs]
        b_21 = [max(x["heldout_2_1_x"] for x in r) for r in seed_runs]
        f_sc = [r[-1]["game_score"] for r in seed_runs]
        lines.append(
            f"| {label} | {len(seed_runs)} | {fmt(f_st, 2)} | {fmt(b_st, 2)} | "
            f"{fmt(f_11, 0)} | {fmt(b_11, 0)} | {fmt(f_13, 0)} | {fmt(b_13, 0)} | "
            f"{fmt(f_21, 0)} | {fmt(b_21, 0)} | {fmt(f_sc, 0)} |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs")
    p.add_argument("--out-dir", default="figures")
    p.add_argument("--methods", nargs="*", default=None)
    p.add_argument("--min-steps", type=int, default=0)
    args = p.parse_args()

    runs = load_runs(Path(args.root), methods=args.methods, min_steps=args.min_steps)
    if not runs:
        print(f"No runs found in {args.root}")
        return
    out_dir = Path(args.out_dir)
    plot_main_curves(runs, out_dir / "curves_main.png")
    plot_diagnostics(runs, out_dir / "e3b_diagnostics.png")
    table = summarize(runs)
    (out_dir / "summary.md").write_text(table + "\n")
    print(table)
    print(f"\nSaved plots to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
