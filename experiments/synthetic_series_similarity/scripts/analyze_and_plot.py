"""Aggregate 5-seed clean runs, verify integrity, emit summary tables, and render house-style figures."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
FIG_DIR = EXP_ROOT / "figures"
RES_DIR = EXP_ROOT / "results"

sys.path.insert(0, "/home/dw/.gemini/skills/scientific-experiments/scripts")
sys.path.insert(0, "/home/dw/.gemini/skills/scientific-plotting/scripts")

from exp_utils import check_variance_decomposition  # noqa: E402
from plot_style import (  # noqa: E402
    DOUBLE_COL,
    SINGLE_COL,
    legend_above,
    plot_prediction,
    save_figure,
    setup,
)

REGIMES = ("periodic_shape", "dynamical_response")
ARMS = (
    "no_id",
    "online_diag",
    "posthoc_full",
    "em_full",
    "em_eb",
    "em_gmm",
    "em_eb_ms",
    "em_gmm_ms",
    "cycle_pca_ref",
)
ARM_LABELS = {
    "no_id": r"No ID",
    "online_diag": r"Online diag",
    "posthoc_full": r"Post-hoc full",
    "em_full": r"EM full",
    "em_eb": r"EM + EB",
    "em_gmm": r"EM + GMM",
    "em_eb_ms": r"EM + EB (MS)",
    "em_gmm_ms": r"EM + GMM (MS)",
    "cycle_pca_ref": r"Cycle PCA",
}
# Fixed tab10 color per method across all figures
METHOD_COLORS = {
    "no_id": "tab:gray",
    "online_diag": "tab:blue",
    "posthoc_full": "tab:cyan",
    "em_full": "tab:orange",
    "em_eb": "tab:green",
    "em_gmm": "tab:red",
    "em_eb_ms": "tab:purple",
    "em_gmm_ms": "tab:brown",
    "cycle_pca_ref": "tab:pink",
}
CLUSTER_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]


def load_clean_runs() -> tuple[dict[str, list[dict]], dict[str, list[Path]]]:
    """Load clean (non-dirty, non-toy) runs grouped by config_name, verifying single commit."""
    metrics_by_cfg: dict[str, list[dict]] = {}
    dirs_by_cfg: dict[str, list[Path]] = {}
    commits_by_cfg: dict[str, set[str]] = {}

    for run_dir in sorted(RES_DIR.iterdir()):
        cfg_f = run_dir / "config.json"
        met_f = run_dir / "metrics.json"
        if not (cfg_f.exists() and met_f.exists()):
            continue
        cfg = json.loads(cfg_f.read_text())
        name = cfg["config_name"]
        if name.startswith("toy") or name.startswith("debug"):
            continue
        git_info = cfg.get("git", {})
        if git_info.get("dirty", False):
            continue
        metrics_by_cfg.setdefault(name, []).append(json.loads(met_f.read_text()))
        dirs_by_cfg.setdefault(name, []).append(run_dir)
        commits_by_cfg.setdefault(name, set()).add(git_info.get("commit", "unknown"))

    for name, commits in commits_by_cfg.items():
        if len(commits) > 1:
            raise RuntimeError(f"Config '{name}' mixes runs from multiple commits: {commits}")
    return metrics_by_cfg, dirs_by_cfg


def summarize(metrics_by_cfg: dict[str, list[dict]]) -> dict[str, dict[str, tuple[float, float, int]]]:
    summary: dict[str, dict[str, tuple[float, float, int]]] = {}
    for cfg_name, runs in metrics_by_cfg.items():
        keys = sorted(set().union(*runs))
        summary[cfg_name] = {}
        for k in keys:
            vals = np.array([r[k] for r in runs if k in r], dtype=float)
            std = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
            summary[cfg_name][k] = (float(vals.mean()), std, len(vals))
    return summary


def fmt(stats: dict, key: str, digits: int = 3) -> str:
    if key not in stats:
        return "---"
    m, s, _ = stats[key]
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def write_markdown_tables(summary: dict) -> Path:
    lines = ["# Synthetic Series Similarity — 5-Seed Summary\n"]
    for regime in REGIMES:
        lines.append(f"## Regime: `{regime}`\n")
        lines.append("### Similarity & Representation Recovery (mean ± SD, 5 seeds)\n")
        lines.append(
            "| Method | Seen Sim $\\rho$ | Unseen Sim $\\rho$ | Unseen Top-5 | "
            "Seen 1-NN | Unseen 1-NN | Unseen Subspace $R^2$ | Eff. Rank | Unseen Donor Gain (%) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ARMS:
            cfg = f"{regime}__{arm}"
            if cfg not in summary:
                continue
            st = summary[cfg]
            lines.append(
                f"| {arm} | {fmt(st, 'seen_sim_spearman')} | {fmt(st, 'unseen_sim_spearman')} | "
                f"{fmt(st, 'unseen_top5_overlap')} | {fmt(st, 'seen_cluster_1nn')} | "
                f"{fmt(st, 'unseen_cluster_1nn')} | {fmt(st, 'unseen_subspace_r2')} | "
                f"{fmt(st, 'seen_eff_rank', 2)} | {fmt(st, 'unseen_donor_gain_pct', 1)} |"
            )
        lines.append("\n### Probabilistic Forecasting & Uncertainty (1-step standardized scale, mean ± SD, 5 seeds)\n")
        lines.append(
            "| Method | Seen RMSE | Seen LL | Seen CRPS | Unseen RMSE | Unseen MAE | "
            "Unseen LL | Unseen CRPS | Unseen 68% Cov | Unseen 95% Cov |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ARMS:
            cfg = f"{regime}__{arm}"
            if cfg not in summary:
                continue
            st = summary[cfg]
            lines.append(
                f"| {arm} | {fmt(st, 'seen_rmse1')} | {fmt(st, 'seen_ll1')} | {fmt(st, 'seen_crps1')} | "
                f"{fmt(st, 'unseen_rmse1')} | {fmt(st, 'unseen_mae1')} | {fmt(st, 'unseen_ll1')} | "
                f"{fmt(st, 'unseen_crps1')} | {fmt(st, 'unseen_cov68')} | {fmt(st, 'unseen_cov95')} |"
            )
        lines.append("")

    out_md = RES_DIR / "summary_tables.md"
    out_md.write_text("\n".join(lines))
    return out_md


def plot_similarity_bars(summary: dict) -> None:
    id_arms = [a for a in ARMS if a != "no_id"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL[0], 2.9), sharey=True)
    x = np.arange(len(id_arms))
    w = 0.36
    regime_labels = {
        "periodic_shape": r"Periodic shape",
        "dynamical_response": r"Dynamical response",
    }

    for ax, regime in zip(axes, REGIMES):
        seen_m, seen_s, unseen_m, unseen_s = [], [], [], []
        for arm in id_arms:
            st = summary[f"{regime}__{arm}"]
            seen_m.append(st["seen_sim_spearman"][0])
            seen_s.append(st["seen_sim_spearman"][1])
            unseen_m.append(st["unseen_sim_spearman"][0])
            unseen_s.append(st["unseen_sim_spearman"][1])
        ax.bar(
            x - w / 2, seen_m, w, yerr=seen_s, capsize=2,
            color="tab:blue", alpha=0.85, label=r"Seen series",
        )
        ax.bar(
            x + w / 2, unseen_m, w, yerr=unseen_s, capsize=2,
            color="tab:orange", alpha=0.85, label=r"Unseen series",
        )
        ax.set_xticks(x)
        ax.set_xticklabels([ARM_LABELS[a] for a in id_arms], rotation=35, ha="right", fontsize=7.5)
        ax.set_xlabel(regime_labels[regime])
        ax.axhline(0.0, color="black", linewidth=0.5)
        ax.set_ylim(-0.1, 1.02)

    axes[0].set_ylabel(r"Pairwise similarity Spearman $\rho$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=False)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "similarity_comparison")
    plt.close(fig)


def plot_forecast_pareto(summary: dict) -> None:
    neural_arms = [a for a in ARMS if a != "cycle_pca_ref"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL[0], 2.8))
    regime_labels = {
        "periodic_shape": r"Periodic shape — Unseen RMSE",
        "dynamical_response": r"Dynamical response — Unseen RMSE",
    }
    for ax, regime in zip(axes, REGIMES):
        for arm in neural_arms:
            st = summary[f"{regime}__{arm}"]
            xm, xs, _ = st["unseen_rmse1"]
            ym, ys, _ = st["unseen_ll1"]
            ax.errorbar(
                xm, ym, xerr=xs, yerr=ys, fmt="o", markersize=4.5, capsize=2,
                color=METHOD_COLORS[arm], label=ARM_LABELS[arm],
            )
        ax.set_xlabel(regime_labels[regime])
    axes[0].set_ylabel(r"Unseen Gaussian log-likelihood")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "forecast_calibration")
    plt.close(fig)


def _pca2(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ vt[:2].T


def plot_embedding_geometry(summary: dict, dirs_by_cfg: dict[str, list[Path]]) -> None:
    # Choose best neural arm on dynamical_response unseen_sim_spearman
    cand_arms = [a for a in ARMS if a not in ("no_id", "cycle_pca_ref")]
    best_arm = max(cand_arms, key=lambda a: summary[f"dynamical_response__{a}"]["unseen_sim_spearman"][0])

    # Use first seed (seed 11) saved embeddings
    base_dir = dirs_by_cfg["dynamical_response__online_diag"][0]
    best_dir = dirs_by_cfg[f"dynamical_response__{best_arm}"][0]
    d_base = np.load(base_dir / "embeddings.npz")
    d_best = np.load(best_dir / "embeddings.npz")

    z_all = np.vstack([d_best["z_seen"], d_best["z_unseen"]])
    c_all = np.concatenate([d_best["c_seen"], d_best["c_unseen"]])
    n_seen = len(d_best["z_seen"])

    panels = [
        (_pca2(z_all), r"True latent $\check{\boldsymbol{z}}$ (PC1)"),
        (_pca2(np.vstack([d_base["seen_mu"], d_base["unseen_mu"]])), r"Online diag (PC1)"),
        (_pca2(np.vstack([d_best["seen_mu"], d_best["unseen_mu"]])), rf"{ARM_LABELS[best_arm]} (PC1)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL[0], 2.35))
    for ax, (coords, xlabel) in zip(axes, panels):
        for cl in range(4):
            m_seen = (c_all[:n_seen] == cl)
            m_unseen = (c_all[n_seen:] == cl)
            ax.scatter(
                coords[:n_seen][m_seen, 0], coords[:n_seen][m_seen, 1],
                s=14, alpha=0.7, color=CLUSTER_COLORS[cl], marker="o",
                label=rf"Cluster {cl + 1}" if ax is axes[0] else None,
            )
            ax.scatter(
                coords[n_seen:][m_unseen, 0], coords[n_seen:][m_unseen, 1],
                s=22, alpha=0.95, color=CLUSTER_COLORS[cl], marker="^", edgecolors="black", linewidths=0.4,
            )
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel(r"PC2")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "embedding_geometry_dynamical")
    plt.close(fig)


def plot_uncertainty_example(summary: dict, dirs_by_cfg: dict[str, list[Path]]) -> None:
    cand_arms = [a for a in ARMS if a not in ("no_id", "cycle_pca_ref")]
    best_arm = max(cand_arms, key=lambda a: summary[f"dynamical_response__{a}"]["unseen_ll1"][0])
    run_dir = dirs_by_cfg[f"dynamical_response__{best_arm}"][0]
    p = np.load(run_dir / "predictions.npz")
    check_variance_decomposition(p["unseen_var_total"], p["unseen_var_epi"], p["unseen_var_ale"], rtol=1e-5, atol=1e-7)

    # First unseen series test trajectory
    mask = p["unseen_ids"] == 0
    t = p["unseen_origins"][mask] + 1
    y = p["unseen_y"][mask, 0]
    mu = p["unseen_mu"][mask, 0]
    s_tot = np.sqrt(p["unseen_var_total"][mask, 0])
    s_epi = np.sqrt(p["unseen_var_epi"][mask, 0])

    fig, ax = plt.subplots(figsize=SINGLE_COL)
    plot_prediction(ax, t, mu, s_tot, sigma_epi=s_epi, x_obs=t, y_obs=y,
                    pred_label=ARM_LABELS[best_arm], obs_label=r"Observed $y$")
    ax.set_xlabel(r"Time step $t$")
    ax.set_ylabel(r"Standardized value")
    legend_above(ax, ncol=2)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "unseen_forecast_uncertainty")
    plt.close(fig)


def main() -> None:
    setup()
    metrics_by_cfg, dirs_by_cfg = load_clean_runs()
    if not metrics_by_cfg:
        raise RuntimeError("No clean non-toy runs found in results/.")
    summary = summarize(metrics_by_cfg)
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    out_md = write_markdown_tables(summary)
    print(out_md.read_text())

    plot_similarity_bars(summary)
    plot_forecast_pareto(summary)
    plot_embedding_geometry(summary, dirs_by_cfg)
    plot_uncertainty_example(summary, dirs_by_cfg)
    print(f"Saved figures (.pgf + .pdf) to {FIG_DIR}")


if __name__ == "__main__":
    main()
