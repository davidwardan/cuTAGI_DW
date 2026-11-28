"""Aggregate all 13 arms (5 seeds each), render data cluster setup plots and publication figures."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
FIG_DIR = EXP_ROOT / "figures"
RES_DIR = EXP_ROOT / "results"

sys.path.insert(0, str(SCRIPT_DIR))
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
from synthetic_data import generate_panel  # noqa: E402

REGIMES = ("periodic_shape", "dynamical_response")
ARMS = (
    "no_id",
    "online_diag",
    "posthoc_full",
    "em_full",
    "em_eb",
    "em_gmm",
    "em_eb_seq",
    "em_gmm_seq",
    "em_eb_ms",
    "em_gmm_ms",
    "em_eb_ms_2stage",
    "em_gmm_ms_2stage",
    "hbl_posthoc",
    "hbl_l2",
    "hbl_factor",
    "cycle_pca_ref",
)
ARM_LABELS = {
    "no_id": r"No ID",
    "online_diag": r"Online diag",
    "posthoc_full": r"Post-hoc full",
    "em_full": r"EM full",
    "em_eb": r"EM+EB",
    "em_gmm": r"EM+GMM",
    "em_eb_seq": r"EM+EB (EKF)",
    "em_gmm_seq": r"EM+GMM (EKF)",
    "em_eb_ms": r"EM+EB (MS)",
    "em_gmm_ms": r"EM+GMM (MS)",
    "em_eb_ms_2stage": r"2-Stage EB",
    "em_gmm_ms_2stage": r"2-Stage GMM",
    "hbl_posthoc": r"HBL post-hoc",
    "hbl_l2": r"HBL-TAGI ($L_2$)",
    "hbl_factor": r"HBL-TAGI (Factor)",
    "cycle_pca_ref": r"Cycle PCA",
}
METHOD_STYLE = {
    "no_id": ("tab:gray", "s"),
    "online_diag": ("tab:blue", "o"),
    "posthoc_full": ("tab:cyan", "v"),
    "em_full": ("tab:orange", "o"),
    "em_eb": ("tab:green", "o"),
    "em_gmm": ("tab:red", "o"),
    "em_eb_seq": ("tab:green", "D"),
    "em_gmm_seq": ("tab:red", "D"),
    "em_eb_ms": ("tab:purple", "^"),
    "em_gmm_ms": ("tab:brown", "^"),
    "em_eb_ms_2stage": ("tab:purple", "*"),
    "em_gmm_ms_2stage": ("tab:brown", "*"),
    "hbl_posthoc": ("tab:olive", "s"),
    "hbl_l2": ("tab:red", "*"),
    "hbl_factor": ("tab:blue", "*"),
    "cycle_pca_ref": ("tab:pink", "P"),
}
CLUSTER_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]


def load_clean_runs() -> tuple[dict[str, list[dict]], dict[str, list[Path]]]:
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
    lines = ["# Synthetic Series Similarity — Full 16-Arm 5-Seed Summary\n"]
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


def _pca2(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ vt[:2].T


def plot_data_setup_periodic() -> None:
    """Data setup figure 1: 4 latent clusters in 2D PCA + periodic seasonal curves by cluster."""
    panel = generate_panel("periodic_shape", seed=11)
    z_all = np.vstack([panel.z_seen, panel.z_unseen])
    c_all = np.concatenate([panel.c_seen, panel.c_unseen])
    coords = _pca2(z_all)
    n_seen = panel.n_seen

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL[0], 2.55))
    # Left: latent clusters (seen circles, unseen black-edged triangles)
    ax = axes[0]
    for cl in range(4):
        ms = c_all[:n_seen] == cl
        mu = c_all[n_seen:] == cl
        ax.scatter(
            coords[:n_seen][ms, 0], coords[:n_seen][ms, 1],
            s=16, alpha=0.75, color=CLUSTER_COLORS[cl], marker="o",
            label=rf"Cluster {cl + 1}",
        )
        ax.scatter(
            coords[n_seen:][mu, 0], coords[n_seen:][mu, 1],
            s=24, alpha=0.95, color=CLUSTER_COLORS[cl], marker="^",
            edgecolors="black", linewidths=0.45,
        )
    ax.set_xlabel(r"Latent $\check{\boldsymbol{z}}$ (PC1)")
    ax.set_ylabel(r"Latent $\check{\boldsymbol{z}}$ (PC2)")

    # Right: standardized 24-step seasonal profiles per cluster (mean + individual members)
    ax = axes[1]
    t_cyc = np.arange(panel.period)
    shapes = panel.true_shape_seen
    # Standardize each shape curve to match unit-variance scale
    shapes_std = (shapes - shapes.mean(axis=1, keepdims=True)) / np.maximum(shapes.std(axis=1, keepdims=True), 1e-6)
    for cl in range(4):
        idx = np.flatnonzero(panel.c_seen == cl)
        for i in idx[:5]:
            ax.plot(t_cyc, shapes_std[i], color=CLUSTER_COLORS[cl], alpha=0.22, linewidth=0.7)
        mean_curve = shapes_std[idx].mean(axis=0)
        ax.plot(t_cyc, mean_curve, color=CLUSTER_COLORS[cl], linewidth=1.6)
    ax.set_xlabel(r"Cycle phase $t \bmod 24$")
    ax.set_ylabel(r"Standardized curve $s_i(t)$")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "data_setup_periodic")
    plt.close(fig)


def plot_data_setup_dynamical() -> None:
    """Data setup figure 2: raw unaligned trajectories + cluster impulse-response signatures."""
    panel = generate_panel("dynamical_response", seed=11)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL[0], 2.55))

    # Left: one observed trajectory per cluster over a 48-step window (raw series are unaligned)
    ax = axes[0]
    t_win = np.arange(48)
    for cl in range(4):
        idx = int(np.flatnonzero(panel.c_seen == cl)[0])
        ax.plot(t_win, panel.raw_seen[idx, :48], color=CLUSTER_COLORS[cl], linewidth=1.0,
                label=rf"Cluster {cl + 1}")
    ax.set_xlabel(r"Time step $t$")
    ax.set_ylabel(r"Observed $x_{i,t}$")

    # Right: noiseless unit-impulse response at t=0 for each seen series, grouped by cluster
    ax = axes[1]
    horizon = 20
    t_ir = np.arange(horizon)
    z = panel.z_seen
    r = 0.72 + 0.16 * expit(z[:, 0])
    omega = 0.45 + 0.35 * expit(z[:, 1])
    cos_w, sin_w = np.cos(omega), np.sin(omega)
    beta = 0.75 * z[:, 2]
    gamma = 0.45 * z[:, 0]
    b_gain = 0.35 * z[:, 1]

    ir = np.zeros((len(z), horizon), dtype=np.float64)
    a_s = np.zeros(len(z), dtype=np.float64)
    b_s = np.zeros(len(z), dtype=np.float64)
    for k in range(horizon):
        u_prev = 1.0 if k == 1 else 0.0
        a_n = r * (cos_w * a_s - sin_w * b_s) + beta * u_prev + gamma * np.tanh(u_prev)
        b_n = r * (sin_w * a_s + cos_w * b_s) + b_gain * u_prev
        a_s, b_s = a_n, b_n
        ir[:, k] = a_s

    for cl in range(4):
        idx = np.flatnonzero(panel.c_seen == cl)
        m = ir[idx].mean(axis=0)
        s = ir[idx].std(axis=0)
        ax.fill_between(t_ir, m - s, m + s, color=CLUSTER_COLORS[cl], alpha=0.22, linewidth=0)
        ax.plot(t_ir, m, color=CLUSTER_COLORS[cl], linewidth=1.5)
    ax.axhline(0.0, color="black", linewidth=0.5, linestyle="--")
    ax.set_xlabel(r"Lag after unit shock in $u_{i,0}$")
    ax.set_ylabel(r"Impulse response $a_{i,t}$")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "data_setup_dynamical")
    plt.close(fig)


def plot_similarity_bars(summary: dict) -> None:
    id_arms = [a for a in ARMS if a != "no_id"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL[0], 3.1), sharey=True)
    x = np.arange(len(id_arms))
    w = 0.38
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
        ax.bar(x - w / 2, seen_m, w, yerr=seen_s, capsize=1.5, color="tab:blue", alpha=0.85, label=r"Seen series")
        ax.bar(x + w / 2, unseen_m, w, yerr=unseen_s, capsize=1.5, color="tab:orange", alpha=0.85, label=r"Unseen series")
        ax.set_xticks(x)
        ax.set_xticklabels([ARM_LABELS[a] for a in id_arms], rotation=42, ha="right", fontsize=7)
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
    show_arms = [
        "no_id", "online_diag", "em_full", "em_eb_seq",
        "em_eb_ms_2stage", "em_gmm_ms_2stage", "hbl_posthoc", "hbl_l2",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL[0], 3.0))
    regime_labels = {
        "periodic_shape": r"Periodic shape — Unseen RMSE",
        "dynamical_response": r"Dynamical response — Unseen RMSE",
    }
    for ax, regime in zip(axes, REGIMES):
        for arm in show_arms:
            st = summary[f"{regime}__{arm}"]
            xm, xs, _ = st["unseen_rmse1"]
            ym, ys, _ = st["unseen_ll1"]
            color, marker = METHOD_STYLE[arm]
            ms = 7.0 if marker == "*" else 4.5
            ax.errorbar(
                xm, ym, xerr=xs, yerr=ys, fmt=marker, markersize=ms, capsize=2,
                color=color, label=ARM_LABELS[arm],
            )
        ax.set_xlabel(regime_labels[regime])
    axes[0].set_ylabel(r"Unseen Gaussian log-likelihood")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "forecast_calibration")
    plt.close(fig)


def plot_embedding_geometry(summary: dict, dirs_by_cfg: dict[str, list[Path]], regime: str = "dynamical_response") -> None:
    cand_arms = [a for a in ARMS if a not in ("no_id", "cycle_pca_ref")]
    best_arm = max(cand_arms, key=lambda a: summary[f"{regime}__{a}"]["unseen_sim_spearman"][0])

    base_dir = dirs_by_cfg[f"{regime}__online_diag"][0]
    best_dir = dirs_by_cfg[f"{regime}__{best_arm}"][0]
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
            m_seen = c_all[:n_seen] == cl
            m_unseen = c_all[n_seen:] == cl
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
    suffix = "periodic" if regime == "periodic_shape" else "dynamical"
    save_figure(fig, FIG_DIR / f"embedding_geometry_{suffix}")
    plt.close(fig)


def plot_uncertainty_example(summary: dict, dirs_by_cfg: dict[str, list[Path]]) -> None:
    cand_arms = [a for a in ARMS if a not in ("no_id", "cycle_pca_ref")]
    best_arm = max(cand_arms, key=lambda a: summary[f"dynamical_response__{a}"]["unseen_ll1"][0])
    run_dir = dirs_by_cfg[f"dynamical_response__{best_arm}"][0]
    p = np.load(run_dir / "predictions.npz")
    check_variance_decomposition(p["unseen_var_total"], p["unseen_var_epi"], p["unseen_var_ale"], rtol=1e-5, atol=1e-7)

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

    plot_data_setup_periodic()
    plot_data_setup_dynamical()
    plot_similarity_bars(summary)
    plot_forecast_pareto(summary)
    plot_embedding_geometry(summary, dirs_by_cfg, "periodic_shape")
    plot_embedding_geometry(summary, dirs_by_cfg, "dynamical_response")
    plot_uncertainty_example(summary, dirs_by_cfg)
    print(f"Saved all 7 figures (.pgf + .pdf) to {FIG_DIR}")


if __name__ == "__main__":
    main()
