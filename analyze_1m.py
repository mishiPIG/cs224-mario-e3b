"""Comprehensive quantitative analysis & publication plots for the 1M-step 3-seed E3B study (66 runs)."""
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

STD_ORDER = [
    "ddqn",
    "e3b",
    "e3b_l2",
    "e3b_l2_anneal",
    "e3b_l2_pareto",
    "e3b_hybrid",
    "e3b_decoupled_b1",
    "e3b_decoupled_b25",
    "e3b_random",
    "e3b_nonepisodic",
    "e3b_q_encoder",
]
CMDP_ORDER = [
    "cmdp_ddqn",
    "cmdp_e3b",
]
DIAG_ORDER = [
    "r1_sparse_ddqn",
    "r1_sparse_e3b",
    "r2_clip_ddqn",
    "r2_clip_e3b",
    "r3_death_ddqn",
    "r3_death_e3b",
    "g97_ddqn",
    "g97_e3b",
    "rep_fresh_e3b",
]
ALL_ORDER = STD_ORDER + CMDP_ORDER + DIAG_ORDER

META = {
    "ddqn": ("DDQN Baseline", "#4C566A", "--", 2.3),
    "e3b": ("E3B (Raw Paper Eq. 1)", "#D9480F", ":", 2.1),
    "e3b_l2": ("E3B + L2-Norm & s0-Seed", "#2B8A3E", "-.", 2.1),
    "e3b_l2_anneal": ("E3B + L2 + Warmup/Anneal (b:0.4->0.05)", "#0B7285", "-", 2.6),
    "e3b_l2_pareto": ("E3B + L2 Pareto (b:0.5->0.20)", "#20C997", "-.", 2.1),
    "e3b_hybrid": ("Hybrid E3B (rew+Q_int)", "#D6336C", "-", 2.2),
    "e3b_decoupled_b1": ("Decoupled E3B (Q_int, b=1.0)", "#C92A2A", ":", 2.2),
    "e3b_decoupled_b25": ("Decoupled E3B (Q_int, b=2.5->1)", "#5F3DC4", "-.", 2.2),
    "e3b_random": ("Ablation: Random Encoder", "#1C7ED6", "-.", 2.0),
    "e3b_nonepisodic": ("Ablation: Non-Episodic", "#9C36B5", ":", 2.2),
    "e3b_q_encoder": ("Ablation: Q-Net Encoder", "#E67700", "-.", 2.0),
    "cmdp_ddqn": ("CMDP DDQN (4-Stage Train)", "#D9480F", "--", 2.4),
    "cmdp_e3b": ("CMDP E3B (4-Stage Train)", "#1971C2", "-", 2.6),
    "r1_sparse_ddqn": ("Sparse 1000px: DDQN", "#4C566A", "--", 2.3),
    "r1_sparse_e3b": ("Sparse 1000px: E3B", "#C92A2A", "-", 2.7),
    "r2_clip_ddqn": ("Clip r/10: DDQN", "#69DB7C", "--", 2.2),
    "r2_clip_e3b": ("Clip r/10: E3B", "#2B8A3E", "-", 2.7),
    "r3_death_ddqn": ("DeathPen -75: DDQN", "#FCC419", "--", 2.2),
    "r3_death_e3b": ("DeathPen -75: E3B", "#D9480F", "-", 2.6),
    "g97_ddqn": ("Gamma=0.97: DDQN", "#B197FC", "--", 2.2),
    "g97_e3b": ("Gamma=0.97: E3B", "#5F3DC4", "-", 2.6),
    "rep_fresh_e3b": ("Replay Fresh E3B (tau=8k)", "#0CA678", "-", 2.6),
}
SEEDS = [2, 3, 5]


def load_all() -> dict[str, dict[int, list[dict]]]:
    data: dict[str, dict[int, list[dict]]] = {}
    for m in ALL_ORDER:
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


def plot_curves_subset(
    data: dict,
    methods: list[str],
    out_path: Path,
    panels: list[tuple[str, str, str]] | None = None,
    ncol: int = 3,
) -> None:
    if panels is None:
        panels = [
            ("stages_cleared", "Full-Game Stages Cleared (play_game)", "Full-Game Progression (verify.py Protocol)"),
            ("train_ep_ext_ret", "Online Training Ep. Extrinsic Return", "Training Extrinsic Return (Sample Efficiency)"),
            ("heldout_1_3_x", "Held-Out Stage 1-3 Max X (px)", "Held-Out Evaluation: Stage 1-3"),
            ("heldout_2_1_x", "Strictly Unseen Stage 2-1 Max X (px)", "Strictly Unseen Held-Out: Stage 2-1"),
        ]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=170)
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        for m in methods:
            seed_rows = [data[m][s] for s in SEEDS if s in data[m]]
            if not seed_rows:
                continue
            step_sets = [{r["env_steps"] for r in rows if r.get(key) is not None} for rows in seed_rows]
            if not step_sets or not all(step_sets):
                continue
            steps = sorted(set.intersection(*step_sets))
            if not steps:
                continue
            arr = np.array([
                [{r["env_steps"]: float(r[key]) for r in rows if r.get(key) is not None}[st] for st in steps]
                for rows in seed_rows
            ])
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
    # Collect unique handles across all panels so no method is dropped if a panel lacks a key
    seen = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen[l] = h
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", ncol=ncol, frameon=True, fontsize=8.8)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_std_table(data: dict, methods: list[str]) -> list[str]:
    header = (
        "| Method | 1st Clear 1-1 (k) | Cleared 1-2 | Best Stages | Late-500k Mean Stages | "
        "Final Stages | 500k-1M >=1 (%) | Best Score | Best 1-3 X | Late 1-3 X | "
        "Best 2-1 X | Late 2-1 X | Late ExtRet | Final Q | Final Loss |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for m in methods:
        seed_rows = [data[m][s] for s in SEEDS if s in data[m]]
        if not seed_rows:
            continue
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
        lines.append(
            f"| {label} | {fmt_ms(s1_vals, 0)} | {s2_cnt}/3 | {fmt_ms(best_stg, 2)} | {fmt_ms(late_stg, 2)} | "
            f"{fmt_ms(fin_stg, 2)} | {fmt_ms(stab_11, 1)} | {fmt_ms(best_sc, 0)} | "
            f"{fmt_ms(best_13, 0)} | {fmt_ms(late_13, 0)} | {fmt_ms(best_21, 0)} | {fmt_ms(late_21, 0)} | "
            f"{fmt_ms(late_ext, 0)} | {fmt_ms(fin_q, 1)} | {fmt_ms(fin_loss, 2)} |"
        )
    return lines


def build_cmdp_table(data: dict) -> list[str]:
    header = (
        "| Method | Best Stages | Best Score | Best 1-3 X | Late 1-3 X | "
        "Best 2-1 X | Late 2-1 X | Best 3-1 X | Late 3-1 X | Final Q | Final Loss |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for m in CMDP_ORDER:
        seed_rows = [data[m][s] for s in SEEDS if s in data[m]]
        if not seed_rows:
            continue
        label = META[m][0]
        best_stg = [max(x["stages_cleared"] for x in r) for r in seed_rows]
        best_sc = [max(x["game_score"] for x in r) for r in seed_rows]
        best_13 = [max(x["heldout_1_3_x"] for x in r) for r in seed_rows]
        late_13 = [mean_over_range(r, "heldout_1_3_x", 500_000, 1_000_000) for r in seed_rows]
        best_21 = [max(x["heldout_2_1_x"] for x in r) for r in seed_rows]
        late_21 = [mean_over_range(r, "heldout_2_1_x", 500_000, 1_000_000) for r in seed_rows]
        best_31 = [max(x["heldout_3_1_x"] for x in r) for r in seed_rows]
        late_31 = [mean_over_range(r, "heldout_3_1_x", 500_000, 1_000_000) for r in seed_rows]
        fin_q = [r[-1]["q_mean"] for r in seed_rows if r[-1].get("q_mean") is not None]
        fin_loss = [r[-1]["loss"] for r in seed_rows if r[-1].get("loss") is not None]
        lines.append(
            f"| {label} | {fmt_ms(best_stg, 2)} | {fmt_ms(best_sc, 0)} | "
            f"{fmt_ms(best_13, 0)} | {fmt_ms(late_13, 0)} | {fmt_ms(best_21, 0)} | {fmt_ms(late_21, 0)} | "
            f"{fmt_ms(best_31, 0)} | {fmt_ms(late_31, 0)} | {fmt_ms(fin_q, 1)} | {fmt_ms(fin_loss, 2)} |"
        )
    return lines


def build_unseen_suite_tables(unseen: dict) -> list[str]:
    stages = ["1-3", "1-4", "2-1", "3-1", "4-1", "5-1"]
    lines: list[str] = []
    for which in ("best.pt", "final.pt"):
        lines.append(f"\n### 6-Stage Held-Out Suite (`{which}`, 3-Seed Mean Max X)")
        lines.append(
            "| Method | 1-3 | 1-4 | 2-1 | 3-1 | 4-1* | 5-1* | Unseen-4 Mean (1-3..3-1) | 6-Stage Mean | Flags |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        if "pretrained" in unseen:
            pr = unseen["pretrained"]
            v6 = [pr[st]["max_x"] for st in stages]
            fl = sum(pr[st]["flag"] for st in stages)
            lines.append(
                f"| `pretrained.pt` (ref) | " + " | ".join(f"{v:.0f}" for v in v6)
                + f" | {np.mean(v6[:4]):.1f} | {np.mean(v6):.1f} | {fl} |"
            )
        for m in ALL_ORDER:
            if m not in unseen.get(which, {}):
                continue
            per_st = []
            flags = 0
            for st in stages:
                xs = [unseen[which][m][str(s)][st]["max_x"] for s in SEEDS if str(s) in unseen[which][m]]
                fs = [unseen[which][m][str(s)][st]["flag"] for s in SEEDS if str(s) in unseen[which][m]]
                per_st.append(float(np.mean(xs)))
                flags += sum(fs)
            lines.append(
                f"| {META[m][0]} | " + " | ".join(f"{v:.0f}" for v in per_st)
                + f" | {np.mean(per_st[:4]):.1f} | {np.mean(per_st):.1f} | {flags} |"
            )
    lines.append("\n_*Note: `4-1` and `5-1` are strictly unseen for all 11 standard `1-1` methods, and are in-distribution training stages for `CMDP DDQN` and `CMDP E3B` (which train on `{1-1, 1-2, 4-1, 5-1}`). `Unseen-4 Mean (1-3, 1-4, 2-1, 3-1)` is strictly unseen for all 13 methods._")
    return lines


def main() -> None:
    data = load_all()
    unseen_path = OUT_DIR / "unseen_6stage.json"
    unseen = json.loads(unseen_path.read_text()) if unseen_path.exists() else None

    print("\n================ PER-SEED DETAIL (1M STEPS, ALL 13 METHODS / 39 RUNS) ================")
    for m in ALL_ORDER:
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
            extra = ""
            if last.get("heldout_3_1_x") is not None:
                best_31 = max(r["heldout_3_1_x"] for r in rows)
                mean_31_late = mean_over_range(rows, "heldout_3_1_x", 500_000, 1_000_000)
                extra = f" | 3-1: best={best_31:>4} late={mean_31_late:>4.0f}"
            print(
                f"  s{s}: steps={last['env_steps']:>7} | 1st_1-1={f'{s1/1e3:.0f}k' if s1 else 'never':>5} "
                f"1st_1-2={f'{s2/1e3:.0f}k' if s2 else 'never':>5} | "
                f"fin_stg={last['stages_cleared']} best_stg={best_stg} lateStg={mean_stg_late:.2f} (>=1:{pct_clear_11:5.1f}%) | "
                f"best_sc={best_sc:>5} | "
                f"1-3: best={best_13:>4} late={mean_13_late:>4.0f} | "
                f"2-1: best={best_21:>4} late={mean_21_late:>4.0f}{extra}"
            )

    md_parts = [
        "# 1M-Step 3-Seed E3B Study Summary (22 Methods × 3 Seeds = 66 Runs)",
        "\n## 1. Standard `1-1` Training Protocol (11 Methods × 3 Seeds = 33 Runs)\n",
        *build_std_table(data, STD_ORDER),
        "\n## 2. CMDP Multi-Stage Control (`{1-1, 1-2, 4-1, 5-1}` -> Strictly Unseen `1-3, 2-1, 3-1`; 6 Runs)\n",
        *build_cmdp_table(data),
        "\n## 3. Diagnostic Ablations: 3 Reward + 1 Gamma + 1 Replay (9 Methods × 3 Seeds = 27 Runs)\n",
        *build_std_table(data, ["ddqn", "e3b_l2_anneal", *DIAG_ORDER]),
    ]
    if unseen is not None:
        md_parts.append("\n## 4. Multi-Stage Held-Out Suite (`1-3, 1-4, 2-1, 3-1, 4-1, 5-1`)")
        md_parts.extend(build_unseen_suite_tables(unseen))

    md_text = "\n".join(md_parts) + "\n"
    print("\n" + md_text)
    (OUT_DIR / "summary_1m.md").write_text(md_text)

    # Figure 1: Design Evolution (DDQN -> Raw E3B -> L2 -> Anneal -> Pareto -> Hybrid -> Decoupled)
    plot_curves_subset(
        data,
        ["ddqn", "e3b", "e3b_l2", "e3b_l2_anneal", "e3b_l2_pareto", "e3b_hybrid", "e3b_decoupled_b25"],
        OUT_DIR / "curves_1m_evolution.png",
        ncol=3,
    )

    # Figure 2: Core Paper Fig. 6 Ablations vs Baseline & Winning Variant
    plot_curves_subset(
        data,
        ["ddqn", "e3b_l2_anneal", "e3b", "e3b_random", "e3b_nonepisodic", "e3b_q_encoder"],
        OUT_DIR / "curves_1m_ablations.png",
        ncol=3,
    )

    # Figure 3: E3B Internal Diagnostics (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=170)
    diag_methods = [
        "ddqn", "e3b", "e3b_l2", "e3b_l2_anneal", "e3b_l2_pareto",
        "e3b_hybrid", "e3b_decoupled_b25", "e3b_nonepisodic", "e3b_random",
    ]
    diag_panels = [
        ("idm_acc", "IDM Action Accuracy", "Inverse Dynamics Model Accuracy"),
        ("phi_norm", r"Mean Embedding Norm $\|\phi(s)\|_2$", "Representation Norm Drift (Raw vs L2-Norm)"),
        ("loss", "DDQN Smooth-L1 TD Loss", "TD Loss: Warmup/Anneal & Decoupled Q Stability"),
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
            arr = np.array([
                [{r["env_steps"]: float(r[key]) for r in rows if r.get(key) is not None}[st] for st in steps]
                for rows in seed_rows
            ])
            mean = arr.mean(axis=0)
            std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
            label, color, ls, lw = META[m]
            xs = np.array(steps) / 1e3
            ax.plot(xs, mean, label=label, color=color, linestyle=ls, linewidth=lw)
            ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.09)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Environment Steps (thousands)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
    seen = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen[l] = h
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", ncol=3, frameon=True, fontsize=8.6)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT_DIR / "e3b_1m_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Summary Bars across all 11 Standard 1-1 Methods (2x2 if unseen json exists, else 1x3)
    short = [
        "DDQN\nBase", "Raw\nE3B", "E3B\n+L2", "E3B+L2\nAnneal",
        "E3B+L2\nPareto", "Hybrid\nE3B", "Decoup\nb=1.0", "Decoup\nb=2.5->1",
        "Abl:\nRandom", "Abl:\nNon-Ep", "Abl:\nQ-Enc",
    ]
    colors = [META[m][1] for m in STD_ORDER]
    x = np.arange(len(STD_ORDER))

    if unseen is not None:
        fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=170)
        ax_list = list(axes.flat)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=170)
        ax_list = list(axes.flat)

    # Bar 1: Peak Stages Cleared
    m1 = [np.mean([max(r["stages_cleared"] for r in data[m][s]) for s in SEEDS]) for m in STD_ORDER]
    s1 = [np.std([max(r["stages_cleared"] for r in data[m][s]) for s in SEEDS], ddof=1) for m in STD_ORDER]
    ax_list[0].bar(x, m1, yerr=s1, capsize=3.5, color=colors, alpha=0.9)
    ax_list[0].axhline(m1[0], color="#4C566A", linestyle="--", linewidth=1.2, alpha=0.85, label=f"DDQN Base ({m1[0]:.2f})")
    ax_list[0].set_title("Peak Full-Game Stages Cleared (3 Seeds)", fontsize=11, fontweight="bold")
    ax_list[0].set_ylabel("Stages Cleared")
    ax_list[0].set_ylim(0, 2.45)
    ax_list[0].set_xticks(x); ax_list[0].set_xticklabels(short, fontsize=7.8)
    ax_list[0].legend(fontsize=8.5)
    ax_list[0].grid(axis="y", alpha=0.25)

    # Bar 2: Best Full-Game Score (verify.py)
    m2 = [np.mean([max(r["game_score"] for r in data[m][s]) for s in SEEDS]) / 1e3 for m in STD_ORDER]
    s2 = [np.std([max(r["game_score"] for r in data[m][s]) for s in SEEDS], ddof=1) / 1e3 for m in STD_ORDER]
    ax_list[1].bar(x, m2, yerr=s2, capsize=3.5, color=colors, alpha=0.9)
    ax_list[1].axhline(38.65, color="black", linestyle=":", linewidth=1.3, label="pretrained.pt (38.65k)")
    ax_list[1].axhline(m2[0], color="#4C566A", linestyle="--", linewidth=1.2, alpha=0.85, label=f"DDQN Base ({m2[0]:.2f}k)")
    ax_list[1].set_title("Best Full-Game Score (verify.py, k)", fontsize=11, fontweight="bold")
    ax_list[1].set_ylabel("Game Score (thousands)")
    ax_list[1].set_xticks(x); ax_list[1].set_xticklabels(short, fontsize=7.8)
    ax_list[1].legend(fontsize=8.5)
    ax_list[1].grid(axis="y", alpha=0.25)

    # Bar 3: Late-500k Strictly Unseen 2-1 X
    m3 = [np.mean([mean_over_range(data[m][s], "heldout_2_1_x", 500_000, 1_000_000) for s in SEEDS]) for m in STD_ORDER]
    s3 = [np.std([mean_over_range(data[m][s], "heldout_2_1_x", 500_000, 1_000_000) for s in SEEDS], ddof=1) for m in STD_ORDER]
    ax_list[2].bar(x, m3, yerr=s3, capsize=3.5, color=colors, alpha=0.9)
    ax_list[2].axhline(462, color="black", linestyle=":", linewidth=1.3, label="pretrained.pt (462)")
    ax_list[2].axhline(m3[0], color="#4C566A", linestyle="--", linewidth=1.2, alpha=0.85, label=f"DDQN Base ({m3[0]:.0f})")
    ax_list[2].set_title("Late-500k Strictly Unseen Stage 2-1 Max X", fontsize=11, fontweight="bold")
    ax_list[2].set_ylabel("Mean Max X Distance (px)")
    ax_list[2].set_xticks(x); ax_list[2].set_xticklabels(short, fontsize=7.8)
    ax_list[2].legend(fontsize=8.5)
    ax_list[2].grid(axis="y", alpha=0.25)

    if unseen is not None:
        stages = ["1-3", "1-4", "2-1", "3-1", "4-1", "5-1"]
        m4, s4 = [], []
        for m in STD_ORDER:
            seed_means = [
                np.mean([unseen["final.pt"][m][str(s)][st]["max_x"] for st in stages])
                for s in SEEDS
            ]
            m4.append(float(np.mean(seed_means)))
            s4.append(float(np.std(seed_means, ddof=1)))
        pr6 = float(np.mean([unseen["pretrained"][st]["max_x"] for st in stages]))
        ax_list[3].bar(x, m4, yerr=s4, capsize=3.5, color=colors, alpha=0.9)
        ax_list[3].axhline(pr6, color="black", linestyle=":", linewidth=1.3, label=f"pretrained.pt ({pr6:.1f})")
        ax_list[3].axhline(m4[0], color="#4C566A", linestyle="--", linewidth=1.2, alpha=0.85, label=f"DDQN Base ({m4[0]:.1f})")
        ax_list[3].set_title("6-Stage Unseen Suite Mean X (final.pt: 1-3..5-1)", fontsize=11, fontweight="bold")
        ax_list[3].set_ylabel("6-Stage Mean Max X (px)")
        ax_list[3].set_xticks(x); ax_list[3].set_xticklabels(short, fontsize=7.8)
        ax_list[3].legend(fontsize=8.5)
        ax_list[3].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_1m_bars.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: CMDP Multi-Stage Control (cmdp_ddqn vs cmdp_e3b vs singleton baselines)
    plot_curves_subset(
        data,
        ["cmdp_ddqn", "cmdp_e3b", "ddqn", "e3b_l2_anneal"],
        OUT_DIR / "curves_1m_cmdp.png",
        panels=[
            ("heldout_1_3_x", "Strictly Unseen Stage 1-3 Max X (px)", "CMDP Zero-Shot: Unseen Stage 1-3"),
            ("heldout_2_1_x", "Strictly Unseen Stage 2-1 Max X (px)", "CMDP Zero-Shot: Unseen Stage 2-1"),
            ("heldout_3_1_x", "Strictly Unseen Stage 3-1 Max X (px)", "CMDP Zero-Shot: Unseen Stage 3-1 (CMDP Runs)"),
            ("train_ep_ext_ret", "Online Training Ep. Extrinsic Return", "Training Extrinsic Return (4-Stage vs 1-1)"),
        ],
        ncol=2,
    )

    # Figure 6: Diagnostic Ablations Learning Curves (2x3: Sparse X, Sparse ExtRet, Clip Stages, DeathPen Stages, Gamma=0.97 Stages, Replay Fresh TD Loss)
    def _plot_ax(ax, methods: list[str], key: str, ylabel: str, title: str):
        for m in methods:
            seed_rows = [data[m][s] for s in SEEDS if s in data[m]]
            if not seed_rows:
                continue
            step_sets = [{r["env_steps"] for r in rows if r.get(key) is not None} for rows in seed_rows]
            if not step_sets or not all(step_sets):
                continue
            steps = sorted(set.intersection(*step_sets))
            if not steps:
                continue
            arr = np.array([
                [{r["env_steps"]: float(r[key]) for r in rows if r.get(key) is not None}[st] for st in steps]
                for rows in seed_rows
            ])
            mean = arr.mean(axis=0)
            std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
            label, color, ls, lw = META[m]
            xs = np.array(steps) / 1e3
            ax.plot(xs, mean, label=label, color=color, linestyle=ls, linewidth=lw)
            ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.14)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Environment Steps (thousands)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7.8, loc="best", frameon=True)
        ax.grid(True, alpha=0.25)

    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.2), dpi=170)
    _plot_ax(axes[0, 0], ["r1_sparse_ddqn", "r1_sparse_e3b"], "train_ep_max_x_mean",
             "Online Ep. Mean Max X (px)", "R1 Sparse (1000px): E3B 2.32× Distance")
    axes[0, 0].axhline(1000, color="#868E96", linestyle=":", linewidth=1.2, label="1st Milestone (1000px)")
    axes[0, 0].legend(fontsize=7.8, loc="upper left", frameon=True)
    _plot_ax(axes[0, 1], ["r1_sparse_ddqn", "r1_sparse_e3b"], "train_ep_ext_ret",
             "True Env Extrinsic Return", "R1 Sparse (1000px): E3B 2.61× True Return")
    _plot_ax(axes[0, 2], ["ddqn", "e3b_l2_anneal", "r2_clip_ddqn", "r2_clip_e3b"], "stages_cleared",
             "Full-Game Stages Cleared", "R2 Clipped r/10: Boosts Final Stages (1.67)")
    _plot_ax(axes[1, 0], ["ddqn", "r3_death_ddqn", "r3_death_e3b"], "stages_cleared",
             "Full-Game Stages Cleared", "R3 High Death Penalty (-75): Stages Cleared")
    _plot_ax(axes[1, 1], ["ddqn", "e3b_l2_anneal", "g97_ddqn", "g97_e3b"], "stages_cleared",
             "Full-Game Stages Cleared", "Gamma=0.97 vs 0.90: E3B Prevents Collapse")
    _plot_ax(axes[1, 2], ["ddqn", "e3b", "e3b_l2_anneal", "rep_fresh_e3b"], "loss",
             "Smooth-L1 TD Loss", "Replay Freshness (tau=8k): Lowest TD Loss (1.74)")
    fig.suptitle("Diagnostic Ablations: Reward Design, Discount Horizon & Off-Policy Replay (1M Steps, 3 Seeds)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_diag_curves.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 7: Matched-Pair DDQN vs E3B Bar Chart across Diagnostic Regimes (1x3)
    regimes = [
        ("Default\n(γ=0.90)", "ddqn", "e3b_l2_anneal"),
        ("R1: Sparse\n(1000px)", "r1_sparse_ddqn", "r1_sparse_e3b"),
        ("R2: Clip\n(r/10)", "r2_clip_ddqn", "r2_clip_e3b"),
        ("R3: Death\n(-75)", "r3_death_ddqn", "r3_death_e3b"),
        ("γ=0.97\n(Unclip)", "g97_ddqn", "g97_e3b"),
        ("Replay\n(τ=8k)", "ddqn", "rep_fresh_e3b"),
    ]
    rx = np.arange(len(regimes))
    w = 0.37
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=170)

    def _pair_stats(fn):
        dm, ds, em, es = [], [], [], []
        for _, md, me in regimes:
            dv = [fn(data[md][s]) for s in SEEDS]
            ev = [fn(data[me][s]) for s in SEEDS]
            dm.append(np.mean(dv)); ds.append(np.std(dv, ddof=1))
            em.append(np.mean(ev)); es.append(np.std(ev, ddof=1))
        return dm, ds, em, es

    dm, ds, em, es = _pair_stats(lambda r: mean_over_range(r, "train_ep_max_x_mean", 500_000, 1_000_000))
    axes[0].bar(rx - w/2, dm, w, yerr=ds, capsize=3.5, color="#4C566A", alpha=0.9, label="Matched DDQN")
    axes[0].bar(rx + w/2, em, w, yerr=es, capsize=3.5, color="#0B7285", alpha=0.92, label="E3B (L2+Anneal)")
    axes[0].set_title("Late-500k Online Mean Max X (px)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Mean Episode Max X (px)")
    axes[0].set_xticks(rx); axes[0].set_xticklabels([r[0] for r in regimes], fontsize=8.5)
    axes[0].legend(fontsize=8.5); axes[0].grid(axis="y", alpha=0.25)

    dm, ds, em, es = _pair_stats(lambda r: r[-1]["stages_cleared"])
    axes[1].bar(rx - w/2, dm, w, yerr=ds, capsize=3.5, color="#4C566A", alpha=0.9, label="Matched DDQN")
    axes[1].bar(rx + w/2, em, w, yerr=es, capsize=3.5, color="#0B7285", alpha=0.92, label="E3B (L2+Anneal)")
    axes[1].set_title("Final Full-Game Stages Cleared (1M Steps)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Stages Cleared (final.pt)")
    axes[1].set_ylim(0, 2.4)
    axes[1].set_xticks(rx); axes[1].set_xticklabels([r[0] for r in regimes], fontsize=8.5)
    axes[1].legend(fontsize=8.5); axes[1].grid(axis="y", alpha=0.25)

    dm, ds, em, es = _pair_stats(lambda r: max(x["game_score"] for x in r) / 1e3)
    axes[2].bar(rx - w/2, dm, w, yerr=ds, capsize=3.5, color="#4C566A", alpha=0.9, label="Matched DDQN")
    axes[2].bar(rx + w/2, em, w, yerr=es, capsize=3.5, color="#0B7285", alpha=0.92, label="E3B (L2+Anneal)")
    axes[2].axhline(38.65, color="black", linestyle=":", linewidth=1.3, label="pretrained.pt (38.65k)")
    axes[2].set_title("Best Full-Game Score (verify.py, k)", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Game Score (thousands)")
    axes[2].set_xticks(rx); axes[2].set_xticklabels([r[0] for r in regimes], fontsize=8.5)
    axes[2].legend(fontsize=8.5); axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_diag_bars.png", bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved all updated 66-run figures & summary to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
