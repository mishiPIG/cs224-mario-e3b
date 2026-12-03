"""Comprehensive quantitative analysis & publication plots for the 1M-step 3-seed E3B study (27 runs)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("runs_1m")
OUT_DIR = Path("figures_1m")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ORDER = [
    "ddqn",
    "e3b",
    "e3b_l2",
    "e3b_l2_anneal",
    "e3b_decoupled_b1",
    "e3b_decoupled_b25",
    "e3b_random",
    "e3b_nonepisodic",
    "e3b_q_encoder",
]
META = {
    "ddqn": ("DDQN Baseline", "#4C566A", "--", 2.3),
    "e3b": ("E3B (Raw Paper Eq. 1)", "#D9480F", ":", 2.1),
    "e3b_l2": ("E3B + L2-Norm & s0-Seed", "#2B8A3E", "-.", 2.2),
    "e3b_l2_anneal": ("E3B + L2 + Warmup/Anneal", "#0B7285", "-", 2.3),
    "e3b_decoupled_b1": ("Decoupled E3B (Q_int, b=1.0)", "#C92A2A", "-", 2.6),
    "e3b_decoupled_b25": ("Decoupled E3B (Q_int, b=2.5->1)", "#5F3DC4", "-", 2.6),
    "e3b_random": ("Ablation: Random Encoder", "#1C7ED6", "-.", 2.0),
    "e3b_nonepisodic": ("Ablation: Non-Episodic", "#9C36B5", ":", 2.2),
    "e3b_q_encoder": ("Ablation: Q-Net Encoder", "#E67700", "-.", 2.0),
}
SEEDS = [2, 3, 5]


def load_all() -> dict[str, dict[int, list[dict]]]:
    data: dict[str, dict[int, list[dict]]] = {}
    for m in ORDER:
        data[m] = {}
        for s in SEEDS:
            p = ROOT / m / f"seed{s}" / "metrics.jsonl"
            if p.exists():
                rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
                if rows:
                    data[m][s] = rows
    return data


def fmt_ms(vals: list[float], dec: int = 1) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return "-"
    if len(arr) == 1:
        return f"{arr[0]:.{dec}f}"
    return f"{arr.mean():.{dec}f} ± {arr.std(ddof=1):.{dec}f}"


def first_step_ge(rows: list[dict], key: str, thresh: float) -> float | None:
    for r in rows:
        if r.get(key) is not None and r[key] >= thresh:
            return float(r["env_steps"])
    return None


def mean_over_range(rows: list[dict], key: str, lo: int = 0, hi: int = 1_000_000) -> float:
    vals = [float(r[key]) for r in rows if lo <= r["env_steps"] <= hi and r.get(key) is not None]
    return float(np.mean(vals)) if vals else float("nan")


def plot_curves_subset(data: dict, methods: list[str], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=170)
    panels = [
        ("stages_cleared", "Full-Game Stages Cleared (play_game)", "Full-Game Progression (verify.py Protocol)"),
        ("train_ep_ext_ret", "Online Training Ep. Extrinsic Return", "Training Extrinsic Return (Sample Efficiency)"),
        ("heldout_1_3_x", "Held-Out Stage 1-3 Max X (px)", "Held-Out Evaluation: Stage 1-3"),
        ("heldout_2_1_x", "Strictly Unseen Stage 2-1 Max X (px)", "Strictly Unseen Held-Out: Stage 2-1"),
    ]
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        for m in methods:
            seed_rows = [data[m][s] for s in SEEDS if s in data[m]]
            if not seed_rows:
                continue
            step_sets = [{r["env_steps"] for r in rows if r.get(key) is not None} for rows in seed_rows]
            steps = sorted(set.intersection(*step_sets))
            if not steps:
                continue
            arr = np.array([[{r["env_steps"]: float(r[key]) for r in rows if r.get(key) is not None}[st] for st in steps] for rows in seed_rows])
            mean = arr.mean(axis=0)
            std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
            label, color, ls, lw = META[m]
            xs = np.array(steps) / 1e3
            ax.plot(xs, mean, label=label, color=color, linestyle=ls, linewidth=lw)
            ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.11)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Environment Steps (thousands)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=9.2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = load_all()

    print("\n================ PER-SEED DETAIL (1M STEPS, ALL 9 METHODS) ================")
    for m in ORDER:
        label = META[m][0]
        print(f"\n### {label} ({m})")
        for s in SEEDS:
            rows = data[m].get(s, [])
            if not rows:
                print(f"  seed {s}: MISSING")
                continue
            last = rows[-1]
            s1 = first_step_ge(rows, "stages_cleared", 1)
            s2 = first_step_ge(rows, "stages_cleared", 2)
            best_stg = max(r["stages_cleared"] for r in rows)
            mean_stg_late = mean_over_range(rows, "stages_cleared", 500_000, 1_000_000)
            best_sc = max(r["game_score"] for r in rows)
            best_13 = max(r["heldout_1_3_x"] for r in rows)
            best_21 = max(r["heldout_2_1_x"] for r in rows)
            mean_13_late = mean_over_range(rows, "heldout_1_3_x", 500_000, 1_000_000)
            mean_21_late = mean_over_range(rows, "heldout_2_1_x", 500_000, 1_000_000)
            pct_clear_11 = 100.0 * np.mean([r["stages_cleared"] >= 1 for r in rows if r["env_steps"] >= 500_000])
            print(
                f"  s{s}: steps={last['env_steps']:>7} | 1st_1-1={f'{s1/1e3:.0f}k' if s1 else 'never':>5} "
                f"1st_1-2={f'{s2/1e3:.0f}k' if s2 else 'never':>5} | "
                f"fin_stg={last['stages_cleared']} best_stg={best_stg} lateStg={mean_stg_late:.2f} (>=1:{pct_clear_11:5.1f}%) | "
                f"best_sc={best_sc:>5} | "
                f"1-3: fin={last['heldout_1_3_x']:>4} best={best_13:>4} late={mean_13_late:>4.0f} | "
                f"2-1: fin={last['heldout_2_1_x']:>4} best={best_21:>4} late={mean_21_late:>4.0f}"
            )

    print("\n================ AGGREGATE SUMMARY TABLE (3 SEEDS, 1M STEPS) ================")
    header = (
        "| Method | 1st Clear 1-1 (k) | Cleared 1-2 | Best Stages | Late-500k Mean Stages | "
        "Final Stages | 500k-1M >=1 (%) | Best Score | Best 1-3 X | Late 1-3 X | "
        "Best 2-1 X | Late 2-1 X | Late ExtRet | Final Q | Final Loss |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    md_lines = [header, sep]

    for m in ORDER:
        seed_rows = [data[m][s] for s in SEEDS if s in data[m]]
        label = META[m][0]
        s1_vals = [first_step_ge(r, "stages_cleared", 1) / 1e3 for r in seed_rows if first_step_ge(r, "stages_cleared", 1) is not None]
        s2_cnt = sum(1 for r in seed_rows if first_step_ge(r, "stages_cleared", 2) is not None)
        best_stg = [max(x["stages_cleared"] for x in r) for r in seed_rows]
        late_stg = [mean_over_range(r, "stages_cleared", 500_000, 1_000_000) for r in seed_rows]
        fin_stg = [r[-1]["stages_cleared"] for r in seed_rows]
        stab_11 = [100.0 * np.mean([x["stages_cleared"] >= 1 for x in r if x["env_steps"] >= 500_000]) for r in seed_rows]
        best_sc = [max(x["game_score"] for x in r) for r in seed_rows]
        best_13 = [max(x["heldout_1_3_x"] for x in r) for r in seed_rows]
        late_13 = [mean_over_range(r, "heldout_1_3_x", 500_000, 1_000_000) for r in seed_rows]
        best_21 = [max(x["heldout_2_1_x"] for x in r) for r in seed_rows]
        late_21 = [mean_over_range(r, "heldout_2_1_x", 500_000, 1_000_000) for r in seed_rows]
        late_ext = [mean_over_range(r, "train_ep_ext_ret", 500_000, 1_000_000) for r in seed_rows]
        fin_q = [r[-1]["q_mean"] for r in seed_rows if r[-1].get("q_mean") is not None]
        fin_loss = [r[-1]["loss"] for r in seed_rows if r[-1].get("loss") is not None]

        line = (
            f"| {label} | {fmt_ms(s1_vals, 0)} | {s2_cnt}/3 | {fmt_ms(best_stg, 2)} | {fmt_ms(late_stg, 2)} | "
            f"{fmt_ms(fin_stg, 2)} | {fmt_ms(stab_11, 1)} | {fmt_ms(best_sc, 0)} | "
            f"{fmt_ms(best_13, 0)} | {fmt_ms(late_13, 0)} | {fmt_ms(best_21, 0)} | {fmt_ms(late_21, 0)} | "
            f"{fmt_ms(late_ext, 0)} | {fmt_ms(fin_q, 1)} | {fmt_ms(fin_loss, 2)} |"
        )
        md_lines.append(line)

    md_text = "\n".join(md_lines)
    print(md_text)
    (OUT_DIR / "summary_1m.md").write_text(md_text + "\n")

    # Figure 1: Evolution from Raw E3B -> L2 -> Anneal -> Decoupled E3B vs DDQN Baseline
    plot_curves_subset(
        data,
        ["ddqn", "e3b", "e3b_l2", "e3b_l2_anneal", "e3b_decoupled_b1", "e3b_decoupled_b25"],
        OUT_DIR / "curves_1m_evolution.png",
    )

    # Figure 2: Core Ablations (Paper Fig. 6) vs Baseline & Winning E3B Variant
    plot_curves_subset(
        data,
        ["ddqn", "e3b_l2_anneal", "e3b", "e3b_random", "e3b_nonepisodic", "e3b_q_encoder"],
        OUT_DIR / "curves_1m_ablations.png",
    )

    # Figure 4: Final Comparison Bars across all 9 methods (1x3)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=170)
    short = [
        "DDQN\nBase", "Raw\nE3B", "E3B\n+L2", "E3B+L2\n+Anneal",
        "Decoup\nb=1.0", "Decoup\nb=2.5->1", "Abl:\nRandom", "Abl:\nNon-Ep", "Abl:\nQ-Enc",
    ]
    colors = [META[m][1] for m in ORDER]
    x = np.arange(len(ORDER))

    # Bar 1: Peak Stages Cleared
    m1 = [np.mean([max(r["stages_cleared"] for r in data[m][s]) for s in SEEDS]) for m in ORDER]
    s1 = [np.std([max(r["stages_cleared"] for r in data[m][s]) for s in SEEDS], ddof=1) for m in ORDER]
    axes[0].bar(x, m1, yerr=s1, capsize=3.5, color=colors, alpha=0.9)
    axes[0].axhline(m1[0], color="#4C566A", linestyle="--", linewidth=1.2, alpha=0.8)
    axes[0].set_title("Peak Stages Cleared (3 Seeds)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Stages Cleared")
    axes[0].set_ylim(0, 2.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(short, fontsize=7.8)
    axes[0].grid(axis="y", alpha=0.25)

    # Bar 2: Best Full-Game Score (verify.py)
    m2 = [np.mean([max(r["game_score"] for r in data[m][s]) for s in SEEDS]) / 1e3 for m in ORDER]
    s2 = [np.std([max(r["game_score"] for r in data[m][s]) for s in SEEDS], ddof=1) / 1e3 for m in ORDER]
    axes[1].bar(x, m2, yerr=s2, capsize=3.5, color=colors, alpha=0.9)
    axes[1].axhline(38.65, color="black", linestyle=":", linewidth=1.3, label="pretrained.pt (38.65k)")
    axes[1].axhline(m2[0], color="#4C566A", linestyle="--", linewidth=1.2, alpha=0.8, label="DDQN Base (33.85k)")
    axes[1].set_title("Best Full-Game Score (k)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Game Score (thousands)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(short, fontsize=7.8)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Bar 3: Late-500k Unseen 2-1 X Distance
    m3 = [np.mean([mean_over_range(data[m][s], "heldout_2_1_x", 500_000, 1_000_000) for s in SEEDS]) for m in ORDER]
    s3 = [np.std([mean_over_range(data[m][s], "heldout_2_1_x", 500_000, 1_000_000) for s in SEEDS], ddof=1) for m in ORDER]
    axes[2].bar(x, m3, yerr=s3, capsize=3.5, color=colors, alpha=0.9)
    axes[2].axhline(462, color="black", linestyle=":", linewidth=1.3, label="pretrained.pt (462)")
    axes[2].set_title("Late-500k Strictly Unseen 2-1 X", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Mean Max X Distance (px)")
    axes[2].set_xticks(x); axes[2].set_xticklabels(short, fontsize=7.8)
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_1m_bars.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: E3B Internal Diagnostics (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=170)
    diag_methods = ["ddqn", "e3b", "e3b_l2", "e3b_l2_anneal", "e3b_decoupled_b1", "e3b_decoupled_b25", "e3b_nonepisodic", "e3b_random"]
    diag_panels = [
        ("idm_acc", "IDM Action Accuracy", "Inverse Dynamics Model Accuracy"),
        ("phi_norm", r"Mean Embedding Norm $\|\phi(s)\|_2$", "Representation Norm Drift (Raw vs L2-Norm)"),
        ("loss", "DDQN Smooth-L1 TD Loss", "TD Loss: Decoupled Q_ext Eliminates Contamination"),
        ("q_mean", "Mean Online Q_ext Value", "Q-Value Scale Stability"),
    ]
    for ax, (key, ylabel, title) in zip(axes.flat, diag_panels):
        for m in diag_methods:
            seed_rows = [data[m][s] for s in SEEDS if s in data[m]]
            step_sets = [{r["env_steps"] for r in rows if r.get(key) is not None} for rows in seed_rows]
            if not step_sets or not all(step_sets):
                continue
            steps = sorted(set.intersection(*step_sets))
            if not steps:
                continue
            arr = np.array([[{r["env_steps"]: float(r[key]) for r in rows if r.get(key) is not None}[st] for st in steps] for rows in seed_rows])
            mean = arr.mean(axis=0)
            std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
            label, color, ls, lw = META[m]
            xs = np.array(steps) / 1e3
            ax.plot(xs, mean, label=label, color=color, linestyle=ls, linewidth=lw)
            ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Environment Steps (thousands)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
    handles, labels = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, fontsize=8.8)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(OUT_DIR / "e3b_1m_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved all updated 27-run figures & summary to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
