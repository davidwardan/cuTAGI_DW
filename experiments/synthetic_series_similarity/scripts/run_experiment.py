"""Run toy checks or full 5-seed CUDA synthetic series similarity experiments."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import numpy as np

# Ensure experiment scripts and scientific-experiments helpers are importable
SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, "/home/dw/.gemini/skills/scientific-experiments/scripts")

# Import project code BEFORE calling start_run so check_imports verifies worktree isolation
import pytagi  # noqa: E402
from bayesian_id import analytical_hbl_toy_test, analytical_toy_tests, similarity_metrics  # noqa: E402
from models import (  # noqa: E402
    EMB_DIM,
    N_EM_ROUNDS,
    fit_arm,
    verify_hbl_tagi_cuda_equivalence,
)
from synthetic_data import SyntheticPanel, generate_panel  # noqa: E402

from exp_utils import (  # noqa: E402
    check_variance_decomposition,
    gaussian_crps,
    gaussian_ll,
    set_seeds,
    start_run,
)

ALL_REGIMES = ("periodic_shape", "dynamical_response")
ALL_ARMS = (
    "no_id",
    "online_diag",
    "posthoc_full",
    "em_full",
    "em_eb",
    "em_gmm",
    "em_eb_ms",
    "em_gmm_ms",
    "em_eb_seq",
    "em_gmm_seq",
    "em_eb_ms_2stage",
    "em_gmm_ms_2stage",
    "cycle_pca_ref",
    "hbl_posthoc",
    "hbl_l2",
    "hbl_factor",
)
DEFAULT_SEEDS = (11, 22, 33, 44, 55)


def score_predictions(y: np.ndarray, pred: dict[str, np.ndarray], prefix: str) -> dict[str, float]:
    """Score 1-step (and optional multi-step) predictions with strict variance decomposition checks."""
    mu = pred["mu"]
    v_epi = pred["var_epi"]
    v_ale = pred["var_ale"]
    v_tot = pred["var_total"]
    check_variance_decomposition(v_tot, v_epi, v_ale, rtol=1e-5, atol=1e-7)

    # Step-1 metrics (directly comparable across every arm)
    y1 = y[:, 0] if y.ndim == 2 else y
    m1, v1 = mu[:, 0], v_tot[:, 0]
    s1 = np.sqrt(v1)
    err1 = y1 - m1
    metrics = {
        f"{prefix}_rmse1": float(np.sqrt(np.mean(err1 ** 2))),
        f"{prefix}_mae1": float(np.mean(np.abs(err1))),
        f"{prefix}_ll1": float(np.mean(gaussian_ll(y1, m1, v1))),
        f"{prefix}_crps1": float(np.mean(gaussian_crps(y1, m1, v1))),
        f"{prefix}_cov68": float(np.mean(np.abs(err1) <= s1)),
        f"{prefix}_cov95": float(np.mean(np.abs(err1) <= 1.959963984540054 * s1)),
        f"{prefix}_epi_frac": float(np.mean(v_epi[:, 0] / v1)),
    }
    if mu.shape[1] > 1 and y.ndim == 2:
        err_h = y[:, : mu.shape[1]] - mu
        metrics[f"{prefix}_rmseH"] = float(np.sqrt(np.mean(err_h ** 2)))
        metrics[f"{prefix}_llH"] = float(np.mean(gaussian_ll(y[:, : mu.shape[1]], mu, v_tot)))
        metrics[f"{prefix}_crpsH"] = float(np.mean(gaussian_crps(y[:, : mu.shape[1]], mu, v_tot)))
    return metrics


def run_single(
    regime: str,
    arm: str,
    seed: int,
    allow_dirty: bool = False,
    config_prefix: str = "",
    panel_kwargs: dict | None = None,
    emb_dim: int = EMB_DIM,
    n_em_rounds: int = N_EM_ROUNDS,
) -> dict[str, float]:
    cfg_name = f"{config_prefix}{regime}__{arm}"
    run = start_run(
        EXP_ROOT,
        config_name=cfg_name,
        seed=seed,
        config={
            "regime": regime,
            "arm": arm,
            "emb_dim": emb_dim,
            "n_em_rounds": n_em_rounds,
            "cuda": bool(pytagi.cuda.is_available()),
            **(panel_kwargs or {}),
        },
        allow_dirty=allow_dirty,
    )
    set_seeds(seed)
    t0 = time.perf_counter()
    panel: SyntheticPanel = generate_panel(regime=regime, seed=seed, **(panel_kwargs or {}))
    res = fit_arm(arm, panel, seed=seed, emb_dim=emb_dim, n_em_rounds=n_em_rounds)
    elapsed = time.perf_counter() - t0

    y_seen = panel.seen_blocks["test"].yh if res["output_size"] > 1 else panel.seen_blocks["test"].y1[:, None]
    y_unseen = panel.unseen_blocks["test"].yh if res["output_size"] > 1 else panel.unseen_blocks["test"].y1[:, None]

    metrics: dict[str, float] = {"runtime_sec": float(elapsed)}
    metrics.update(score_predictions(y_seen, res["pred_seen"], "seen"))
    metrics.update(score_predictions(y_unseen, res["pred_unseen"], "unseen"))

    if res["active_ids"]:
        sim = similarity_metrics(
            res["seen_mu"], panel.z_seen, panel.c_seen,
            res["unseen_mu"], panel.z_unseen, panel.c_unseen,
        )
        metrics.update(sim)
        if "donor_seen" in res:
            for k, v in res["donor_seen"].items():
                metrics[f"seen_{k}"] = v
            for k, v in res["donor_unseen"].items():
                metrics[f"unseen_{k}"] = v

    run.save_json("metrics.json", metrics)
    run.save_json("extra.json", res.get("extra", {}))

    save_preds = {
        "seen_y": y_seen,
        "seen_mu": res["pred_seen"]["mu"],
        "seen_var_epi": res["pred_seen"]["var_epi"],
        "seen_var_ale": res["pred_seen"]["var_ale"],
        "seen_var_total": res["pred_seen"]["var_total"],
        "seen_ids": panel.seen_blocks["test"].ids,
        "seen_origins": panel.seen_blocks["test"].origins,
        "unseen_y": y_unseen,
        "unseen_mu": res["pred_unseen"]["mu"],
        "unseen_var_epi": res["pred_unseen"]["var_epi"],
        "unseen_var_ale": res["pred_unseen"]["var_ale"],
        "unseen_var_total": res["pred_unseen"]["var_total"],
        "unseen_ids": panel.unseen_blocks["test"].ids,
        "unseen_origins": panel.unseen_blocks["test"].origins,
    }
    run.save_npz("predictions.npz", **save_preds)

    if res["active_ids"]:
        emb_arrays = {
            "seen_mu": res["seen_mu"],
            "seen_cov": res["seen_cov"],
            "unseen_mu": res["unseen_mu"],
            "unseen_cov": res["unseen_cov"],
            "z_seen": panel.z_seen,
            "z_unseen": panel.z_unseen,
            "c_seen": panel.c_seen,
            "c_unseen": panel.c_unseen,
        }
        if res.get("unseen_resp") is not None:
            emb_arrays["unseen_resp"] = res["unseen_resp"]
        run.save_npz("embeddings.npz", **emb_arrays)

    run.log.info(
        "%s seed=%d (%.1fs) | seen rmse1=%.4f ll1=%.3f sim=%.3f 1nn=%.2f | "
        "unseen rmse1=%.4f ll1=%.3f sim=%.3f 1nn=%.2f",
        cfg_name,
        seed,
        elapsed,
        metrics["seen_rmse1"],
        metrics["seen_ll1"],
        metrics.get("seen_sim_spearman", float("nan")),
        metrics.get("seen_cluster_1nn", float("nan")),
        metrics["unseen_rmse1"],
        metrics["unseen_ll1"],
        metrics.get("unseen_sim_spearman", float("nan")),
        metrics.get("unseen_cluster_1nn", float("nan")),
    )
    return metrics


def run_toy_check(arms: tuple[str, ...] = ALL_ARMS) -> None:
    print("[Toy 1] Analytical Gaussian, GMM, and HBL-EB/Factor checks...")
    print("  OK:", analytical_toy_tests())
    print("  OK:", analytical_hbl_toy_test())
    print("  OK:", verify_hbl_tagi_cuda_equivalence())

    print("[Toy 2] Mini CUDA cuTAGI pipeline check (32 seen / 16 unseen, 4 clusters, both regimes)...")
    toy_kwargs = {"n_seen": 32, "n_unseen": 16, "n_clusters": 4, "total_len": 160}
    for regime in ALL_REGIMES:
        for arm in arms:
            m = run_single(
                regime=regime,
                arm=arm,
                seed=7,
                allow_dirty=True,
                config_prefix="toy4_",
                panel_kwargs=toy_kwargs,
                emb_dim=6,
                n_em_rounds=2,
            )
            assert np.isfinite(m["seen_rmse1"]) and np.isfinite(m["unseen_ll1"])
    print("Toy checks completed successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("toy", "full"), default="toy")
    parser.add_argument("--regimes", nargs="+", default=list(ALL_REGIMES), choices=ALL_REGIMES)
    parser.add_argument("--arms", nargs="+", default=list(ALL_ARMS), choices=ALL_ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    args = parser.parse_args()

    if args.mode == "toy":
        run_toy_check(tuple(args.arms))
        return

    for regime in args.regimes:
        for seed in args.seeds:
            for arm in args.arms:
                run_single(regime=regime, arm=arm, seed=seed, allow_dirty=False)


if __name__ == "__main__":
    main()
