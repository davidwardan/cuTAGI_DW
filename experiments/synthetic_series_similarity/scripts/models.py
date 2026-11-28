"""CUDA cuTAGI LSTM training, alternating EM / EB / GMM embedding inference, and evaluation."""
from __future__ import annotations

from copy import deepcopy
import numpy as np
from scipy.optimize import minimize_scalar

from experiments.embedding_loader import EmbeddingLayer
from experiments.utils import (
    build_model,
    forecast_with_embeddings,
    tied_embedding_deltas,
    update_output_messages,
)
from pytagi import manual_seed
from pytagi.nn import LSTM as TagLSTM, Linear as TagLinear, OutputUpdater, Sequential as TagSeq

from bayesian_id import (
    GMMPrior,
    GaussianPrior,
    accumulate_sufficient_stats,
    calibrate_noise,
    fit_eb_hierarchical_weights,
    fit_gmm_prior_em,
    hbl_factor_embeddings,
    hbl_functional_embeddings,
    infer_gaussian_posterior,
    infer_gmm_posterior,
    infer_hierarchical_weights,
    init_gmm_prior,
    similarity_metrics,
    update_eb_prior,
)
from synthetic_data import SyntheticPanel, WindowBlock

HIDDEN = [24]
EMB_DIM = 8
BATCH = 64
INIT_PRIOR_VAR = 0.1
INIT_NOISE_VAR = 0.25
N_EM_ROUNDS = 4


def _pad_indices(ix: np.ndarray, batch_size: int) -> np.ndarray:
    if len(ix) == batch_size:
        return ix
    return np.pad(ix, (0, batch_size - len(ix)), mode="edge")


def _forward_batch(
    net,
    x_batch: np.ndarray,
    id_mean: np.ndarray,
    id_var: np.ndarray | None,
    emb_dim: int,
    output_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    batch, lookback, _ = x_batch.shape
    code = np.broadcast_to(id_mean[:, None, :].astype(np.float32), (batch, lookback, emb_dim))
    inputs = np.concatenate([x_batch, code], axis=-1).astype(np.float32, copy=False)
    variances = np.zeros_like(inputs, dtype=np.float32)
    variances[:, :, :-emb_dim] = 1e-6
    if id_var is None:
        m, v = net(inputs, variances)
        cross = None
    else:
        variances[:, :, -emb_dim:] = np.broadcast_to(
            id_var[:, None, :].astype(np.float32), (batch, lookback, emb_dim)
        )
        m, v, cross = forecast_with_embeddings(net, inputs, variances, emb_dim)
    m = np.asarray(m, dtype=np.float64).reshape(batch, output_size).copy()
    v = np.maximum(np.asarray(v, dtype=np.float64).reshape(batch, output_size).copy(), 1e-8)
    if not (np.isfinite(m).all() and np.isfinite(v).all()):
        raise FloatingPointError("Non-finite predictive moments in CUDA forward pass.")
    return m, v, cross


def forward_block(
    net,
    block: WindowBlock,
    id_means: np.ndarray,
    emb_dim: int,
    output_size: int,
    need_jac: bool = True,
    donor_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Run conditional forward pass (id_var=0) over a full block, optionally collecting tied Jacobians."""
    n_win = len(block.y1)
    lookback = block.x.shape[1]
    f_all = np.empty((n_win, output_size), dtype=np.float64)
    v_all = np.empty((n_win, output_size), dtype=np.float64)
    jac_all = np.empty((n_win, output_size, emb_dim), dtype=np.float64) if need_jac else None

    if need_jac:
        net.train()
    else:
        net.eval()

    ids = block.ids if donor_map is None else donor_map[block.ids]
    feat_dim = block.x.shape[2] + emb_dim
    for start in range(0, n_win, BATCH):
        stop = min(start + BATCH, n_win)
        k = stop - start
        ix = _pad_indices(np.arange(start, stop), BATCH)
        m, v, _ = _forward_batch(net, block.x[ix], id_means[ids[ix]], None, emb_dim, output_size)
        f_all[start:stop] = m[:k]
        v_all[start:stop] = v[:k]
        if need_jac:
            for h in range(output_size):
                g_step = np.asarray(net.input_sensitivity(h), dtype=np.float64).reshape(BATCH, lookback, feat_dim)
                jac_all[start:stop, h, :] = g_step[:k, :, -emb_dim:].sum(axis=1)
        net.reset_lstm_states()
    return f_all, v_all, jac_all


def _target_matrix(block: WindowBlock, output_size: int) -> np.ndarray:
    if output_size == 1:
        return block.y1[:, None].astype(np.float64)
    return block.yh[:, :output_size].astype(np.float64)


def train_epoch(
    net,
    updater,
    block: WindowBlock,
    id_means: np.ndarray,
    id_vars: np.ndarray | None,
    emb_dim: int,
    output_size: int,
    noise_var: np.ndarray,
    rng: np.random.Generator,
    online_table: EmbeddingLayer | None = None,
    learn_weights: bool = True,
) -> None:
    """One epoch of cuTAGI LSTM weight updates (and optional online diagonal EmbeddingLayer updates)."""
    net.train()
    n_win = len(block.y1)
    y_mat = _target_matrix(block, output_size).astype(np.float32)
    nv_tile = np.tile(np.asarray(noise_var, dtype=np.float32), BATCH)
    perm = rng.permutation(n_win)

    for start in range(0, n_win, BATCH):
        ix = perm[start:start + BATCH]
        k = len(ix)
        pad = _pad_indices(ix, BATCH)
        rows = block.ids[pad]
        mu_in = online_table.mu[rows] if online_table is not None else id_means[rows]
        var_in = (
            online_table.var[rows]
            if online_table is not None
            else (None if id_vars is None else id_vars[rows])
        )
        _, _, cross = _forward_batch(net, block.x[pad], mu_in, var_in, emb_dim, output_size)
        target = y_mat[pad].copy()
        if k < BATCH:
            target[k:, :] = np.nan
        update_output_messages(net, updater, target.reshape(-1), False, nv_tile)
        if online_table is not None:
            dm, dv = tied_embedding_deltas(cross, *net.get_output_deltas())
            online_table.update(rows[:k], dm[:k], dv[:k])
        if learn_weights:
            net.backward()
            net.step()
        net.reset_lstm_states()


def infer_online_diag_prefix(
    net,
    updater,
    block: WindowBlock,
    n_series: int,
    emb_dim: int,
    output_size: int,
    noise_var: np.ndarray,
    prior_var: float = INIT_PRIOR_VAR,
) -> tuple[np.ndarray, np.ndarray]:
    """Chronological online diagonal Bayesian inference for unseen series (matches baseline protocol)."""
    table = EmbeddingLayer(n_series, emb_dim)
    table.mu.fill(0.0)
    table.var.fill(prior_var)
    net.train()
    y_mat = _target_matrix(block, output_size).astype(np.float32)
    nv_tile = np.tile(np.asarray(noise_var, dtype=np.float32), BATCH)

    # Group chronologically by origin timestep so each series is updated sequentially
    for t in np.unique(block.origins):
        grp = np.flatnonzero(block.origins == t)
        for start in range(0, len(grp), BATCH):
            ix = grp[start:start + BATCH]
            k = len(ix)
            pad = _pad_indices(ix, BATCH)
            rows = block.ids[pad]
            _, _, cross = _forward_batch(
                net, block.x[pad], table.mu[rows], table.var[rows], emb_dim, output_size
            )
            target = y_mat[pad].copy()
            if k < BATCH:
                target[k:, :] = np.nan
            update_output_messages(net, updater, target.reshape(-1), False, nv_tile)
            dm, dv = tied_embedding_deltas(cross, *net.get_output_deltas())
            table.update(rows[:k], dm[:k], dv[:k])
            net.reset_lstm_states()
    covs = np.stack([np.diag(v.astype(np.float64)) for v in table.var])
    return table.mu.astype(np.float64), covs


def e_step_gaussian(
    net,
    block: WindowBlock,
    n_series: int,
    init_means: np.ndarray,
    prior: GaussianPrior,
    emb_dim: int,
    output_size: int,
    noise_var: np.ndarray,
    n_passes: int = 2,
    damping: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    """Damped Gauss-Newton full-covariance Gaussian E-step from a shared prior."""
    means = init_means.astype(np.float64).copy()
    y_mat = _target_matrix(block, output_size)
    covs = np.repeat(prior.cov[None, :, :], n_series, axis=0)
    for p in range(n_passes):
        f, v_net, jac = forward_block(net, block, means, emb_dim, output_size, need_jac=True)
        stats = accumulate_sufficient_stats(n_series, block.ids, y_mat, f, v_net, jac, means, noise_var)
        new_means, covs = infer_gaussian_posterior(stats, prior, full_cov=True)
        if p < n_passes - 1:
            means = (1.0 - damping) * means + damping * new_means
        else:
            means = new_means
    return means, covs


def e_step_gmm(
    net,
    block: WindowBlock,
    n_series: int,
    init_means: np.ndarray,
    prior: GMMPrior,
    emb_dim: int,
    output_size: int,
    noise_var: np.ndarray,
    n_passes: int = 2,
    damping: float = 0.7,
    update_prior: bool = False,
    target_trace: float | None = None,
) -> tuple[np.ndarray, np.ndarray, GMMPrior, np.ndarray]:
    """Damped Gauss-Newton E-step under a hierarchical K-component GMM prior."""
    means = init_means.astype(np.float64).copy()
    y_mat = _target_matrix(block, output_size)
    cur_prior = prior
    covs = None
    resp = None
    for p in range(n_passes):
        f, v_net, jac = forward_block(net, block, means, emb_dim, output_size, need_jac=True)
        stats = accumulate_sufficient_stats(n_series, block.ids, y_mat, f, v_net, jac, means, noise_var)
        if update_prior:
            cur_prior, new_means, covs, resp, _ = fit_gmm_prior_em(
                stats, cur_prior, n_iters=12, target_trace=target_trace
            )
        else:
            new_means, covs, resp, _, _, _ = infer_gmm_posterior(stats, cur_prior)
        if p < n_passes - 1:
            means = (1.0 - damping) * means + damping * new_means
        else:
            means = new_means
    return means, covs, cur_prior, resp


def _slice_block(block: WindowBlock, mask: np.ndarray) -> WindowBlock:
    return WindowBlock(
        x=block.x[mask],
        y1=block.y1[mask],
        yh=block.yh[mask],
        ids=block.ids[mask],
        origins=block.origins[mask],
    )


def infer_prefix_ekf_laplace(
    net,
    block: WindowBlock,
    n_series: int,
    prior: GaussianPrior | GMMPrior,
    emb_dim: int,
    output_size: int,
    noise_var: np.ndarray,
    chunk_size: int = 10,
    n_refine: int = 4,
    damping: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Sequential full-covariance EKF warm-start followed by iterated damped Gauss-Newton Laplace refinement.

    Phase A marches chronologically across the prefix in small chunks, re-linearizing
    at the running posterior mean to enter the correct nonlinear LSTM basin without
    overshooting. Phase B re-linearizes the full prefix from the frozen prior to yield
    an order-invariant full-covariance (or exact GMM moment-matched) Laplace posterior.
    """
    from bayesian_id import _spd_inv_and_logdet

    if isinstance(prior, GMMPrior):
        m0 = np.sum(prior.weights[:, None] * prior.means, axis=0)
        diff = prior.means - m0[None, :]
        cov0 = np.einsum("k,kde->de", prior.weights, prior.covs) + np.einsum("k,kd,ke->de", prior.weights, diff, diff)
        cov0 = 0.5 * (cov0 + cov0.T) + 1e-4 * np.eye(emb_dim, dtype=np.float64)
    else:
        m0 = prior.mean.astype(np.float64)
        cov0 = prior.cov.astype(np.float64)

    p0_inv, _ = _spd_inv_and_logdet(cov0)
    means = np.broadcast_to(m0[None, :], (n_series, emb_dim)).copy()
    running_prec = np.repeat(p0_inv[None, :, :], n_series, axis=0)
    running_info = np.repeat((p0_inv @ m0)[None, :], n_series, axis=0)

    # Phase A: chronological full-covariance EKF walk
    uniq_t = np.unique(block.origins)
    for start in range(0, len(uniq_t), chunk_size):
        t_chunk = uniq_t[start:start + chunk_size]
        mask = np.isin(block.origins, t_chunk)
        if not np.any(mask):
            continue
        sub = _slice_block(block, mask)
        y_sub = _target_matrix(sub, output_size)
        f_sub, v_sub, jac_sub = forward_block(net, sub, means, emb_dim, output_size, need_jac=True)
        delta_stats = accumulate_sufficient_stats(
            n_series, sub.ids, y_sub, f_sub, v_sub, jac_sub, means, noise_var
        )
        running_prec = 0.5 * (
            running_prec + delta_stats.precision
            + (running_prec + delta_stats.precision).transpose(0, 2, 1)
        )
        running_info = running_info + delta_stats.info
        for i in range(n_series):
            if delta_stats.counts[i] > 0:
                post_cov, _ = _spd_inv_and_logdet(running_prec[i])
                step_m = post_cov @ running_info[i]
                means[i] = 0.25 * means[i] + 0.75 * step_m

    # Phase B: order-invariant iterated damped Gauss-Newton Laplace refinement from frozen prior
    if isinstance(prior, GMMPrior):
        means, covs, _, resp = e_step_gmm(
            net, block, n_series, means, prior, emb_dim, output_size, noise_var,
            n_passes=n_refine, damping=damping, update_prior=False,
        )
        return means, covs, resp
    means, covs = e_step_gaussian(
        net, block, n_series, means, prior, emb_dim, output_size, noise_var,
        n_passes=n_refine, damping=damping,
    )
    return means, covs, None


def predict_with_decomposition(
    net,
    block: WindowBlock,
    id_means: np.ndarray,
    id_covs: np.ndarray | None,
    emb_dim: int,
    output_size: int,
    noise_var: np.ndarray,
    active_ids: bool = True,
) -> dict[str, np.ndarray]:
    """Compute predictive mean and exact epistemic / aleatoric / total variance decomposition."""
    f, v_net, jac = forward_block(net, block, id_means, emb_dim, output_size, need_jac=active_ids)
    if active_ids and id_covs is not None and jac is not None:
        v_id = np.einsum("mhd,mde,mhe->mh", jac, id_covs[block.ids], jac)
        v_id = np.maximum(v_id, 0.0)
    else:
        v_id = np.zeros_like(v_net)
    var_epi = v_net + v_id
    var_ale = np.broadcast_to(np.asarray(noise_var, dtype=np.float64)[None, :], v_net.shape).copy()
    var_total = var_epi + var_ale
    return {
        "mu": f,
        "var_epi": var_epi,
        "var_ale": var_ale,
        "var_total": var_total,
        "var_net": v_net,
        "var_id": v_id,
    }


def donor_swap_metrics(
    net,
    block: WindowBlock,
    id_means: np.ndarray,
    emb_dim: int,
    output_size: int,
    seed: int,
) -> dict[str, float]:
    """Measure functional similarity: nearest learned cosine neighbor donor vs 5 random donors."""
    n = len(id_means)
    centered = id_means - id_means.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    unit = np.divide(centered, np.maximum(norms, 1e-12))
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    nearest = np.argmax(sim, axis=1)

    y1 = block.y1.astype(np.float64)
    f_near, _, _ = forward_block(net, block, id_means, emb_dim, output_size, need_jac=False, donor_map=nearest)
    near_rmse = float(np.sqrt(np.mean((y1 - f_near[:, 0]) ** 2)))

    rng = np.random.default_rng(seed + 999)
    rand_rmses = []
    for _ in range(5):
        donors = np.array([rng.choice(np.delete(np.arange(n), i)) for i in range(n)], dtype=np.int64)
        f_r, _, _ = forward_block(net, block, id_means, emb_dim, output_size, need_jac=False, donor_map=donors)
        rand_rmses.append(float(np.sqrt(np.mean((y1 - f_r[:, 0]) ** 2))))
    rand_rmse = float(np.mean(rand_rmses))
    gain_pct = 100.0 * (rand_rmse - near_rmse) / max(rand_rmse, 1e-12)
    return {
        "nearest_donor_rmse": near_rmse,
        "random_donor_rmse": rand_rmse,
        "donor_gain_pct": gain_pct,
    }


def _build_cuda_lstm(in_features: int, emb_dim: int, lookback: int, output_size: int, seed: int):
    manual_seed(seed)
    net, updater = build_model(
        in_features + emb_dim,
        use_AGVI=False,
        seed=seed,
        device="cuda",
        hidden_sizes=HIDDEN,
        input_seq_len=lookback,
        sequential_model=True,
        output_size=output_size,
    )
    assert str(net.device).startswith("cuda"), f"Expected CUDA device, got {net.device}"
    net.input_state_update = True
    return net, updater


def _eval_val_rmse(net, val_block: WindowBlock, id_means: np.ndarray, emb_dim: int, output_size: int) -> float:
    f, _, _ = forward_block(net, val_block, id_means, emb_dim, output_size, need_jac=False)
    y = _target_matrix(val_block, output_size)
    return float(np.sqrt(np.mean((y - f) ** 2)))


def _eval_val_nll(net, val_block: WindowBlock, id_means: np.ndarray, id_covs: np.ndarray,
                  emb_dim: int, output_size: int, noise_var: np.ndarray) -> float:
    pred = predict_with_decomposition(net, val_block, id_means, id_covs, emb_dim, output_size, noise_var, True)
    y = _target_matrix(val_block, output_size)
    var = pred["var_total"]
    return float(0.5 * np.mean(np.log(2.0 * np.pi * var) + ((y - pred["mu"]) ** 2) / var))


def _fit_and_calibrate_noise(net, cal_block: WindowBlock, id_means: np.ndarray,
                             id_covs: np.ndarray | None, emb_dim: int,
                             output_size: int, active_ids: bool) -> np.ndarray:
    f, v_net, jac = forward_block(net, cal_block, id_means, emb_dim, output_size, need_jac=active_ids)
    y = _target_matrix(cal_block, output_size)
    return calibrate_noise(y, f, v_net, jac if active_ids else None, cal_block.ids, id_covs if active_ids else None)


def fit_arm(
    arm: str,
    panel: SyntheticPanel,
    seed: int,
    emb_dim: int = EMB_DIM,
    n_em_rounds: int = N_EM_ROUNDS,
) -> dict:
    """Train one arm on CUDA and return trained artifacts, embeddings, and test predictions."""
    if arm == "cycle_pca_ref":
        return _fit_cycle_pca_ref(panel)
    if arm in ("hbl_posthoc", "hbl_l2", "hbl_factor"):
        return _fit_hbl_tagi(arm, panel, seed=seed, emb_dim=emb_dim, n_epochs=1 + n_em_rounds)

    rng = np.random.default_rng(seed + 1000)
    in_features = panel.seen_blocks["fit"].x.shape[2]
    is_ms = arm in ("em_eb_ms", "em_gmm_ms", "em_eb_ms_2stage", "em_gmm_ms_2stage")
    is_two_stage = arm in ("em_eb_ms_2stage", "em_gmm_ms_2stage")
    use_ekf_laplace = arm in ("em_eb_seq", "em_gmm_seq", "em_eb_ms_2stage", "em_gmm_ms_2stage")
    output_size = panel.horizon if is_ms else 1
    net, updater = _build_cuda_lstm(in_features, emb_dim, panel.lookback, output_size, seed)

    fit_b = panel.seen_blocks["fit"]
    cal_b = panel.seen_blocks["cal"]
    val_b = panel.seen_blocks["val"]
    test_seen_b = panel.seen_blocks["test"]
    prefix_u_b = panel.unseen_blocks["prefix"]
    test_u_b = panel.unseen_blocks["test"]

    n_seen = panel.n_seen
    n_unseen = panel.n_unseen
    iso_prior = GaussianPrior(
        mean=np.zeros(emb_dim, dtype=np.float64),
        cov=INIT_PRIOR_VAR * np.eye(emb_dim, dtype=np.float64),
    )
    init_noise = np.full(output_size, INIT_NOISE_VAR, dtype=np.float64)
    total_epochs = 1 + n_em_rounds  # Fair compute budget across all arms

    if arm == "no_id":
        zeros_s = np.zeros((n_seen, emb_dim), dtype=np.float64)
        zeros_u = np.zeros((n_unseen, emb_dim), dtype=np.float64)
        best_val, best_state = np.inf, None
        for _ in range(total_epochs):
            train_epoch(net, updater, fit_b, zeros_s, None, emb_dim, output_size, init_noise, rng)
            v_rmse = _eval_val_rmse(net, val_b, zeros_s, emb_dim, output_size)
            if v_rmse < best_val:
                best_val = v_rmse
                best_state = deepcopy(net.state_dict())
        net.load_state_dict(best_state)
        net.params_to_device()
        noise = _fit_and_calibrate_noise(net, cal_b, zeros_s, None, emb_dim, output_size, active_ids=False)
        pred_seen = predict_with_decomposition(net, test_seen_b, zeros_s, None, emb_dim, output_size, noise, False)
        pred_unseen = predict_with_decomposition(net, test_u_b, zeros_u, None, emb_dim, output_size, noise, False)
        return {
            "arm": arm,
            "output_size": output_size,
            "noise_var": noise,
            "active_ids": False,
            "pred_seen": pred_seen,
            "pred_unseen": pred_unseen,
            "extra": {"val_rmse": best_val},
        }

    if arm in ("online_diag", "posthoc_full"):
        table = EmbeddingLayer(n_seen, emb_dim)
        table.mu.fill(0.0)
        table.var.fill(INIT_PRIOR_VAR)
        best_val, best_state, best_mu, best_var = np.inf, None, None, None
        for _ in range(total_epochs):
            train_epoch(net, updater, fit_b, table.mu, table.var, emb_dim, output_size, init_noise, rng,
                        online_table=table, learn_weights=True)
            v_rmse = _eval_val_rmse(net, val_b, table.mu, emb_dim, output_size)
            if v_rmse < best_val:
                best_val = v_rmse
                best_state = deepcopy(net.state_dict())
                best_mu = table.mu.copy()
                best_var = table.var.copy()
        net.load_state_dict(best_state)
        net.params_to_device()

        if arm == "online_diag":
            seen_mu = best_mu.astype(np.float64)
            seen_cov = np.stack([np.diag(v.astype(np.float64)) for v in best_var])
            noise = _fit_and_calibrate_noise(net, cal_b, seen_mu, seen_cov, emb_dim, output_size, active_ids=True)
            unseen_mu, unseen_cov = infer_online_diag_prefix(
                net, updater, prefix_u_b, n_unseen, emb_dim, output_size, noise, INIT_PRIOR_VAR
            )
        else:
            # posthoc_full: calibrate noise then single-pass full-covariance re-conditioning from shared prior
            init_cov = np.stack([np.diag(v.astype(np.float64)) for v in best_var])
            noise = _fit_and_calibrate_noise(
                net, cal_b, best_mu.astype(np.float64), init_cov, emb_dim, output_size, active_ids=True
            )
            seen_mu, seen_cov = e_step_gaussian(
                net, fit_b, n_seen, best_mu.astype(np.float64), iso_prior, emb_dim, output_size, noise, n_passes=1
            )
            unseen_mu, unseen_cov = e_step_gaussian(
                net, prefix_u_b, n_unseen, np.zeros((n_unseen, emb_dim)), iso_prior, emb_dim, output_size, noise, n_passes=1
            )

        pred_seen = predict_with_decomposition(net, test_seen_b, seen_mu, seen_cov, emb_dim, output_size, noise, True)
        pred_unseen = predict_with_decomposition(net, test_u_b, unseen_mu, unseen_cov, emb_dim, output_size, noise, True)
        donor_seen = donor_swap_metrics(net, test_seen_b, seen_mu, emb_dim, output_size, seed)
        donor_unseen = donor_swap_metrics(net, test_u_b, unseen_mu, emb_dim, output_size, seed + 17)
        return {
            "arm": arm,
            "output_size": output_size,
            "noise_var": noise,
            "active_ids": True,
            "seen_mu": seen_mu,
            "seen_cov": seen_cov,
            "unseen_mu": unseen_mu,
            "unseen_cov": unseen_cov,
            "pred_seen": pred_seen,
            "pred_unseen": pred_unseen,
            "donor_seen": donor_seen,
            "donor_unseen": donor_unseen,
            "extra": {"val_rmse": best_val},
        }

    # Alternating EM arms: em_full, em_eb, em_eb_ms, em_gmm_ms
    # Warm-start: 1 epoch of online diagonal joint training to break symmetry in
    # LSTM embedding weights, then immediately erase coordinate drift via E-step 0
    # from the shared prior.
    warm_table = EmbeddingLayer(n_seen, emb_dim)
    warm_table.mu.fill(0.0)
    warm_table.var.fill(INIT_PRIOR_VAR)
    train_epoch(net, updater, fit_b, warm_table.mu, warm_table.var, emb_dim, output_size,
                init_noise, rng, online_table=warm_table, learn_weights=True)
    warm_cov = np.stack([np.diag(v.astype(np.float64)) for v in warm_table.var])
    noise = _fit_and_calibrate_noise(
        net, cal_b, warm_table.mu.astype(np.float64), warm_cov, emb_dim, output_size, active_ids=True
    )
    target_trace = float(emb_dim * INIT_PRIOR_VAR)
    prior_g = iso_prior
    seen_passes = 4 if use_ekf_laplace else 2
    seen_mu, seen_cov = e_step_gaussian(
        net, fit_b, n_seen, warm_table.mu.astype(np.float64), prior_g, emb_dim, output_size, noise,
        n_passes=seen_passes, damping=0.6 if use_ekf_laplace else 0.7,
    )
    use_gmm = arm in ("em_gmm", "em_gmm_ms", "em_gmm_seq", "em_gmm_ms_2stage")
    use_eb = arm in ("em_eb", "em_eb_ms", "em_gmm", "em_gmm_ms",
                     "em_eb_seq", "em_gmm_seq", "em_eb_ms_2stage", "em_gmm_ms_2stage")
    if use_eb:
        prior_g = update_eb_prior(seen_mu, seen_cov, floor=1e-4, zero_mean=True, target_trace=target_trace)

    prior_gmm: GMMPrior | None = None
    selected_k = None
    best_val = np.inf
    best_pack = None

    for r in range(1, n_em_rounds + 1):
        # M-step: anchor step-1 cuTAGI training noise at INIT_NOISE_VAR and scale
        # longer horizons proportionally to their calibrated aleatoric noise.
        id_diag_var = np.clip(np.diagonal(seen_cov, axis1=1, axis2=2), 1e-6, 1.0)
        rel_noise = np.clip(noise / max(float(noise[0]), 1e-4), 1.0, 10.0)
        m_step_noise = INIT_NOISE_VAR * rel_noise
        train_epoch(net, updater, fit_b, seen_mu, id_diag_var, emb_dim, output_size, m_step_noise, rng)
        noise = _fit_and_calibrate_noise(net, cal_b, seen_mu, seen_cov, emb_dim, output_size, active_ids=True)

        # E-step + Prior M-step
        if use_gmm:
            if prior_gmm is None:
                # Select K in {2, 4, 6} strictly by validation NLL (zero label or test leakage)
                f_fit, v_fit, jac_fit = forward_block(net, fit_b, seen_mu, emb_dim, output_size, need_jac=True)
                y_fit = _target_matrix(fit_b, output_size)
                stats_fit = accumulate_sufficient_stats(
                    n_seen, fit_b.ids, y_fit, f_fit, v_fit, jac_fit, seen_mu, noise
                )
                best_k_nll = np.inf
                for k_cand in (2, 4, 6):
                    init_p = init_gmm_prior(seen_mu, seen_cov, k_cand, seed=seed + 31 * k_cand)
                    cand_p, cand_m, cand_c, cand_r, _ = fit_gmm_prior_em(
                        stats_fit, init_p, n_iters=15, target_trace=target_trace
                    )
                    k_nll = _eval_val_nll(net, val_b, cand_m, cand_c, emb_dim, output_size, noise)
                    if k_nll < best_k_nll:
                        best_k_nll = k_nll
                        prior_gmm = cand_p
                        selected_k = k_cand
            seen_mu, seen_cov, prior_gmm, _ = e_step_gmm(
                net, fit_b, n_seen, seen_mu, prior_gmm, emb_dim, output_size, noise,
                n_passes=seen_passes, damping=0.6 if use_ekf_laplace else 0.7,
                update_prior=True, target_trace=target_trace,
            )
        else:
            seen_mu, seen_cov = e_step_gaussian(
                net, fit_b, n_seen, seen_mu, prior_g, emb_dim, output_size, noise,
                n_passes=seen_passes, damping=0.6 if use_ekf_laplace else 0.7,
            )
            if use_eb:
                prior_g = update_eb_prior(seen_mu, seen_cov, floor=1e-4, zero_mean=True, target_trace=target_trace)

        # Re-calibrate noise with updated posterior and score validation
        noise = _fit_and_calibrate_noise(net, cal_b, seen_mu, seen_cov, emb_dim, output_size, active_ids=True)
        v_rmse = _eval_val_rmse(net, val_b, seen_mu, emb_dim, output_size)
        if v_rmse < best_val:
            best_val = v_rmse
            best_pack = (
                deepcopy(net.state_dict()),
                seen_mu.copy(),
                seen_cov.copy(),
                noise.copy(),
                deepcopy(prior_gmm if use_gmm else prior_g),
                r,
            )

    best_state, seen_mu, seen_cov, noise, best_prior, best_round = best_pack
    net.load_state_dict(best_state)
    net.params_to_device()

    # Infer unseen test series strictly from their prefix using the frozen LSTM and frozen prior
    if use_ekf_laplace:
        unseen_mu, unseen_cov, unseen_resp = infer_prefix_ekf_laplace(
            net, prefix_u_b, n_unseen, best_prior, emb_dim, output_size, noise,
            chunk_size=10, n_refine=4, damping=0.6,
        )
    elif use_gmm:
        gmm_mean0 = np.sum(best_prior.weights[:, None] * best_prior.means, axis=0)
        init_u = np.broadcast_to(gmm_mean0[None, :], (n_unseen, emb_dim)).copy()
        unseen_mu, unseen_cov, _, unseen_resp = e_step_gmm(
            net, prefix_u_b, n_unseen, init_u, best_prior, emb_dim, output_size, noise,
            n_passes=2, update_prior=False
        )
    else:
        init_u = np.broadcast_to(best_prior.mean[None, :], (n_unseen, emb_dim)).copy()
        unseen_mu, unseen_cov = e_step_gaussian(
            net, prefix_u_b, n_unseen, init_u, best_prior, emb_dim, output_size, noise, n_passes=2
        )
        unseen_resp = None

    # Stage 2 (two-stage decoupled 1-step forecaster conditioned on frozen Stage-1 embeddings)
    eval_net = net
    eval_output_size = output_size
    eval_noise = noise
    stage2_val_rmse = None
    if is_two_stage:
        net_s2, upd_s2 = _build_cuda_lstm(in_features, emb_dim, panel.lookback, 1, seed + 77)
        s2_rng = np.random.default_rng(seed + 2077)
        s2_init_noise = np.array([INIT_NOISE_VAR], dtype=np.float64)
        s2_id_var = np.clip(np.diagonal(seen_cov, axis1=1, axis2=2), 1e-6, 1.0)
        best_s2_val, best_s2_state = np.inf, None
        for _ in range(total_epochs):
            train_epoch(net_s2, upd_s2, fit_b, seen_mu, s2_id_var, emb_dim, 1, s2_init_noise, s2_rng)
            v_s2 = _eval_val_rmse(net_s2, val_b, seen_mu, emb_dim, 1)
            if v_s2 < best_s2_val:
                best_s2_val = v_s2
                best_s2_state = deepcopy(net_s2.state_dict())
        net_s2.load_state_dict(best_s2_state)
        net_s2.params_to_device()
        eval_noise = _fit_and_calibrate_noise(net_s2, cal_b, seen_mu, seen_cov, emb_dim, 1, active_ids=True)
        eval_net = net_s2
        eval_output_size = 1
        stage2_val_rmse = best_s2_val

    pred_seen = predict_with_decomposition(
        eval_net, test_seen_b, seen_mu, seen_cov, emb_dim, eval_output_size, eval_noise, True
    )
    pred_unseen = predict_with_decomposition(
        eval_net, test_u_b, unseen_mu, unseen_cov, emb_dim, eval_output_size, eval_noise, True
    )
    donor_seen = donor_swap_metrics(eval_net, test_seen_b, seen_mu, emb_dim, eval_output_size, seed)
    donor_unseen = donor_swap_metrics(eval_net, test_u_b, unseen_mu, emb_dim, eval_output_size, seed + 17)

    extra = {"val_rmse": best_val, "best_round": best_round}
    if stage2_val_rmse is not None:
        extra["stage2_val_rmse"] = stage2_val_rmse
    if selected_k is not None:
        extra["selected_k"] = selected_k
    if isinstance(best_prior, GaussianPrior):
        eigs = np.sort(np.linalg.eigvalsh(best_prior.cov))[::-1]
        extra["prior_eigvals"] = eigs.tolist()
    elif isinstance(best_prior, GMMPrior):
        extra["gmm_weights"] = best_prior.weights.tolist()

    return {
        "arm": arm,
        "output_size": eval_output_size,
        "noise_var": eval_noise,
        "active_ids": True,
        "seen_mu": seen_mu,
        "seen_cov": seen_cov,
        "unseen_mu": unseen_mu,
        "unseen_cov": unseen_cov,
        "pred_seen": pred_seen,
        "pred_unseen": pred_unseen,
        "donor_seen": donor_seen,
        "donor_unseen": donor_unseen,
        "unseen_resp": unseen_resp,
        "extra": extra,
    }


def _fit_cycle_pca_ref(panel: SyntheticPanel, dim: int = 4) -> dict:
    """Self-contained repeated-cycle whitened-PCA empirical-Bayes reference (period P)."""
    p = panel.period
    fit_end = panel.split_edges["fit"][1]
    cal_end = panel.split_edges["cal"][1]
    n_cyc = fit_end // p
    # Use complete cycles in [0, n_cyc * p) of seen series
    cycles = panel.raw_seen[:, : n_cyc * p].reshape(panel.n_seen, n_cyc, p)
    means_i = cycles.mean(axis=1)  # (N_seen, P)
    mu = means_i.mean(axis=0)      # (P,)
    resid = (cycles - means_i[:, None, :]).reshape(-1, p)
    df = max(panel.n_seen * (n_cyc - 1), 1)
    r_emp = (resid.T @ resid) / df
    # Ledoit-style shrinkage toward diagonal variance for stability
    r_diag = np.diag(np.diag(r_emp))
    r_cov = 0.85 * r_emp + 0.15 * r_diag + 1e-4 * np.eye(p)
    l_mat = np.linalg.cholesky(r_cov)
    l_inv = np.linalg.inv(l_mat)

    whitened = (means_i - mu[None, :]) @ l_inv.T
    _, s_vals, vt = np.linalg.svd(whitened, full_matrices=False)
    eigvals = (s_vals**2) / max(panel.n_seen - 1, 1)
    prior_var = np.maximum(eigvals[:dim] - 1.0 / n_cyc, 1e-3)
    basis = l_mat @ vt[:dim].T  # (P, dim)

    r_inv = np.linalg.inv(r_cov)
    bt_rinv = basis.T @ r_inv
    bt_rinv_b = bt_rinv @ basis
    lam_inv = np.diag(1.0 / prior_var)

    def encode_series(raw: np.ndarray, end_idx: int) -> tuple[np.ndarray, np.ndarray]:
        k_cyc = end_idx // p
        cycs = raw[:, : k_cyc * p].reshape(len(raw), k_cyc, p) - mu[None, None, :]
        post_prec = lam_inv + k_cyc * bt_rinv_b
        post_cov = np.linalg.inv(post_prec)
        rhs = np.einsum("dp,ncp->nd", bt_rinv, cycs)
        post_mean = rhs @ post_cov.T
        return post_mean, np.repeat(post_cov[None, :, :], len(raw), axis=0)

    seen_mu, seen_cov = encode_series(panel.raw_seen, fit_end)
    unseen_mu, unseen_cov = encode_series(panel.raw_unseen, cal_end)

    def predict_block(block: WindowBlock, z_mu: np.ndarray, z_cov: np.ndarray, noise_val: float):
        target_t = block.origins + 1
        phases = target_t % p
        b_rows = basis[phases]  # (M, dim)
        pred_mu = mu[phases] + np.einsum("md,md->m", b_rows, z_mu[block.ids])
        var_epi = np.maximum(np.einsum("md,mde,me->m", b_rows, z_cov[block.ids], b_rows), 0.0)
        var_ale = np.full_like(var_epi, noise_val)
        return {
            "mu": pred_mu[:, None],
            "var_epi": var_epi[:, None],
            "var_ale": var_ale[:, None],
            "var_total": (var_epi + var_ale)[:, None],
        }

    # Calibrate scalar aleatoric variance on cal split
    cal_b = panel.seen_blocks["cal"]
    cal_pred = predict_block(cal_b, seen_mu, seen_cov, 0.0)
    noise = calibrate_noise(cal_b.y1, cal_pred["mu"][:, 0], cal_pred["var_epi"][:, 0], None, cal_b.ids, None)

    pred_seen = predict_block(panel.seen_blocks["test"], seen_mu, seen_cov, float(noise[0]))
    pred_unseen = predict_block(panel.unseen_blocks["test"], unseen_mu, unseen_cov, float(noise[0]))
    return {
        "arm": "cycle_pca_ref",
        "output_size": 1,
        "noise_var": noise,
        "active_ids": True,
        "seen_mu": seen_mu,
        "seen_cov": seen_cov,
        "unseen_mu": unseen_mu,
        "unseen_cov": unseen_cov,
        "pred_seen": pred_seen,
        "pred_unseen": pred_unseen,
        "extra": {"prior_var": prior_var.tolist()},
    }


def _apply_linear_tagi_delta(
    h_net,
    upd,
    mh: np.ndarray,
    vh: np.ndarray,
    y: np.ndarray,
    mu_y: np.ndarray,
    var_y: np.ndarray,
    w_h_mu: np.ndarray,
    noise_var: float,
    active_k: int,
) -> None:
    """Inject exact Linear TAGI backward deltas into a 1-layer CUDA LSTM via OutputUpdater.update."""
    s_tot = np.maximum(var_y + noise_var, 1e-8)
    valid_w = np.abs(w_h_mu) > 1e-7
    safe_w = np.where(valid_w, w_h_mu, 1.0)
    v_pseudo = np.maximum(s_tot[:, None] / (safe_w ** 2) - vh, 1e-8)
    y_pseudo = mh + (y - mu_y)[:, None] / safe_w
    y_pseudo = np.where(valid_w, y_pseudo, np.nan)
    if active_k < len(y):
        y_pseudo[active_k:, :] = np.nan
    upd.update(
        output_states=h_net.output_z_buffer,
        mu_obs=y_pseudo.astype(np.float32).reshape(-1),
        var_obs=v_pseudo.astype(np.float32).reshape(-1),
        delta_states=h_net.input_delta_z_buffer,
    )


def verify_hbl_tagi_cuda_equivalence() -> str:
    """Verify exact CUDA equivalence between Sequential(LSTM, Linear) and LSTM + _apply_linear_tagi_delta."""
    in_f, h_dim, seq_len, seed = 3, HIDDEN[0], 16, 11
    rng = np.random.default_rng(0)
    x = rng.normal(size=(BATCH, seq_len, in_f)).astype(np.float32)
    vx = np.full_like(x, 1e-6)
    y = rng.normal(size=(BATCH,)).astype(np.float32)
    nv = np.full(BATCH, INIT_NOISE_VAR, dtype=np.float32)

    manual_seed(seed)
    ref = TagSeq(TagLSTM(in_f, h_dim, seq_len=seq_len, last_timestep=True), TagLinear(h_dim, 1))
    ref.to_device("cuda")
    ref.train()
    upd_ref = OutputUpdater("cuda")
    m_ref, v_ref = ref(x, vx)
    ref.params_to_host()
    sd_ref = deepcopy(ref.state_dict())
    lstm_k = next(k for k in sd_ref if "lstm" in k.lower())
    lin_k = next(k for k in sd_ref if "linear" in k.lower())
    w_mu = np.asarray(sd_ref[lin_k][0], dtype=np.float64)
    w_var = np.asarray(sd_ref[lin_k][1], dtype=np.float64)
    b_mu = float(sd_ref[lin_k][2][0])
    b_var = float(sd_ref[lin_k][3][0])

    upd_ref.update(ref.output_z_buffer, y, nv, ref.input_delta_z_buffer)
    ref.backward()
    ref.step()
    ref.params_to_host()
    sd_ref_after = ref.state_dict()

    manual_seed(seed)
    h_net = TagSeq(TagLSTM(in_f, h_dim, seq_len=seq_len, last_timestep=True))
    h_net.to_device("cuda")
    h_net.train()
    h_net(x, vx)
    h_net.params_to_host()
    h_k = next(iter(h_net.state_dict().keys()))
    h_net.load_state_dict({h_k: sd_ref[lstm_k]})
    h_net.params_to_device()
    h_net.reset_lstm_states()

    mh, vh = h_net(x, vx)
    mh = np.asarray(mh, dtype=np.float64).reshape(BATCH, h_dim)
    vh = np.asarray(vh, dtype=np.float64).reshape(BATCH, h_dim)
    mu_y = mh @ w_mu + b_mu
    var_y = (vh @ (w_mu ** 2 + w_var)) + ((mh ** 2) @ w_var) + b_var
    np.testing.assert_allclose(mu_y, np.asarray(m_ref, dtype=np.float64), atol=1e-5)
    np.testing.assert_allclose(var_y, np.asarray(v_ref, dtype=np.float64), rtol=1e-4, atol=1e-5)

    upd_h = OutputUpdater("cuda")
    w_b = np.broadcast_to(w_mu[None, :], (BATCH, h_dim))
    _apply_linear_tagi_delta(h_net, upd_h, mh, vh, y.astype(np.float64), mu_y, var_y, w_b, INIT_NOISE_VAR, BATCH)
    h_net.backward()
    h_net.step()
    h_net.params_to_host()
    sd_h_after = h_net.state_dict()

    err_w = float(np.max(np.abs(np.asarray(sd_h_after[h_k][0]) - np.asarray(sd_ref_after[lstm_k][0]))))
    err_v = float(np.max(np.abs(np.asarray(sd_h_after[h_k][1]) - np.asarray(sd_ref_after[lstm_k][1]))))
    assert err_w < 1e-5 and err_v < 1e-5, f"CUDA HBL-TAGI mismatch: err_w={err_w}, err_v={err_v}"
    return f"CUDA HBL-TAGI backward equivalence passed (max|d_mu_w|={err_w:.2e}, max|d_var_w|={err_v:.2e})."


def _extract_lstm_hidden(h_net, block: WindowBlock) -> tuple[np.ndarray, np.ndarray]:
    """Extract last-step LSTM hidden moments (augmented with bias column 1) on CUDA."""
    n_win = len(block.y1)
    h_dim = HIDDEN[0]
    h_mu = np.empty((n_win, h_dim), dtype=np.float64)
    h_var = np.empty((n_win, h_dim), dtype=np.float64)
    h_net.eval()
    for start in range(0, n_win, BATCH):
        stop = min(start + BATCH, n_win)
        k = stop - start
        ix = _pad_indices(np.arange(start, stop), BATCH)
        x_b = block.x[ix].astype(np.float32, copy=False)
        mh, vh = h_net(x_b, np.full_like(x_b, 1e-6, dtype=np.float32))
        h_mu[start:stop] = np.asarray(mh, dtype=np.float64).reshape(BATCH, h_dim)[:k]
        h_var[start:stop] = np.maximum(np.asarray(vh, dtype=np.float64).reshape(BATCH, h_dim)[:k], 0.0)
        h_net.reset_lstm_states()
    phi = np.column_stack([h_mu, np.ones(n_win, dtype=np.float64)])
    return phi, h_var


def _predict_hbl(
    phi: np.ndarray,
    h_var: np.ndarray,
    ids: np.ndarray,
    w_mu: np.ndarray,
    w_cov: np.ndarray,
    noise_var: float,
) -> dict[str, np.ndarray]:
    """Exact TAGI predictive moments and variance decomposition for HBL-TAGI."""
    h_dim = h_var.shape[1]
    wi_mu = w_mu[ids]
    wi_cov = w_cov[ids]
    mu = np.einsum("md,md->m", phi, wi_mu)
    w_h_mu = wi_mu[:, :h_dim]
    w_h_diag = np.diagonal(wi_cov[:, :h_dim, :h_dim], axis1=1, axis2=2)
    v_net = np.maximum(np.einsum("mk,mk->m", w_h_mu ** 2 + w_h_diag, h_var), 1e-8)
    v_id = np.maximum(np.einsum("md,mde,me->m", phi, wi_cov, phi), 0.0)
    v_epi = v_net + v_id
    v_ale = np.full_like(v_epi, noise_var)
    return {
        "mu": mu[:, None],
        "var_epi": v_epi[:, None],
        "var_ale": v_ale[:, None],
        "var_total": (v_epi + v_ale)[:, None],
        "var_net": v_net[:, None],
        "var_id": v_id[:, None],
    }


def _calibrate_hbl_noise(
    y: np.ndarray,
    phi: np.ndarray,
    h_var: np.ndarray,
    ids: np.ndarray,
    w_mu: np.ndarray,
    w_cov: np.ndarray,
) -> float:
    pred = _predict_hbl(phi, h_var, ids, w_mu, w_cov, 0.0)
    err2 = (y - pred["mu"][:, 0]) ** 2
    v_epi = pred["var_epi"][:, 0]

    def nll(log_s2):
        s2 = v_epi + np.exp(log_s2)
        return 0.5 * float(np.mean(np.log(2.0 * np.pi * s2) + err2 / s2))

    res = minimize_scalar(nll, method="bounded", bounds=(-10.0, 2.0))
    return float(np.exp(res.x))


def _hbl_donor_swap_metrics(
    phi: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    emb_mu: np.ndarray,
    w_mu: np.ndarray,
    seed: int,
) -> dict[str, float]:
    """Measure functional donor swap: nearest cosine neighbor in emb_mu borrows w_mu[neighbor]."""
    n = len(emb_mu)
    centered = emb_mu - emb_mu.mean(axis=0, keepdims=True)
    unit = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    nearest = np.argmax(sim, axis=1)

    pred_near = np.einsum("md,md->m", phi, w_mu[nearest[ids]])
    near_rmse = float(np.sqrt(np.mean((y - pred_near) ** 2)))

    rng = np.random.default_rng(seed + 999)
    rand_rmses = []
    for _ in range(5):
        donors = np.array([rng.choice(np.delete(np.arange(n), i)) for i in range(n)], dtype=np.int64)
        pred_r = np.einsum("md,md->m", phi, w_mu[donors[ids]])
        rand_rmses.append(float(np.sqrt(np.mean((y - pred_r) ** 2))))
    rand_rmse = float(np.mean(rand_rmses))
    gain_pct = 100.0 * (rand_rmse - near_rmse) / max(rand_rmse, 1e-12)
    return {
        "nearest_donor_rmse": near_rmse,
        "random_donor_rmse": rand_rmse,
        "donor_gain_pct": gain_pct,
    }


def _fit_hbl_tagi(
    arm: str,
    panel: SyntheticPanel,
    seed: int,
    emb_dim: int = EMB_DIM,
    n_epochs: int = 1 + N_EM_ROUNDS,
) -> dict:
    """Zero-new-hyperparameter Hierarchical Bayesian Last-Layer TAGI 1-step CUDA LSTM."""
    coupled = arm in ("hbl_l2", "hbl_factor")
    fit_b, cal_b, val_b = panel.seen_blocks["fit"], panel.seen_blocks["cal"], panel.seen_blocks["val"]
    test_s, pre_u, test_u = panel.seen_blocks["test"], panel.unseen_blocks["prefix"], panel.unseen_blocks["test"]
    in_f = fit_b.x.shape[2]
    h_dim = HIDDEN[0]
    n_seen, n_unseen = panel.n_seen, panel.n_unseen

    manual_seed(seed)
    ref_seq = TagSeq(TagLinear(h_dim, 1))
    ref_seq.preinit_layer()
    lin_sd = next(iter(ref_seq.state_dict().values()))
    h_net = TagSeq(TagLSTM(in_f, h_dim, seq_len=panel.lookback, last_timestep=True))
    h_net.to_device("cuda")
    assert str(h_net.device).startswith("cuda"), f"Expected CUDA device, got {h_net.device}"
    upd = OutputUpdater("cuda")
    rng = np.random.default_rng(seed + 1000)

    init_w_mu = np.concatenate([np.asarray(lin_sd[0], dtype=np.float64), np.asarray(lin_sd[2], dtype=np.float64)])
    init_w_var = np.concatenate([np.asarray(lin_sd[1], dtype=np.float64), np.asarray(lin_sd[3], dtype=np.float64)])
    mu0 = init_w_mu.copy()
    sigma0 = np.diag(init_w_var)
    shared_mu = init_w_mu.copy()
    shared_cov = np.diag(init_w_var)
    w_mu = np.repeat(mu0[None, :], n_seen, axis=0)
    w_cov = np.repeat(sigma0[None, :, :], n_seen, axis=0)

    best_val, best_pack = np.inf, None
    n_win = len(fit_b.y1)
    cal_noise = INIT_NOISE_VAR

    for ep in range(1, n_epochs + 1):
        h_net.train()
        perm = rng.permutation(n_win)
        use_personal = coupled and ep > 1
        for start in range(0, n_win, BATCH):
            ix = perm[start:start + BATCH]
            k = len(ix)
            pad = _pad_indices(ix, BATCH)
            x_b = fit_b.x[pad].astype(np.float32, copy=False)
            mh, vh = h_net(x_b, np.full_like(x_b, 1e-6, dtype=np.float32))
            mh = np.asarray(mh, dtype=np.float64).reshape(BATCH, h_dim)
            vh = np.maximum(np.asarray(vh, dtype=np.float64).reshape(BATCH, h_dim), 0.0)
            phi_b = np.column_stack([mh, np.ones(BATCH, dtype=np.float64)])
            rows = fit_b.ids[pad]

            if use_personal:
                wi_mu = w_mu[rows]
                wi_cov = w_cov[rows]
            else:
                wi_mu = np.broadcast_to(shared_mu[None, :], (BATCH, h_dim + 1))
                wi_cov = np.broadcast_to(shared_cov[None, :, :], (BATCH, h_dim + 1, h_dim + 1))

            mu_y = np.einsum("bd,bd->b", phi_b, wi_mu)
            w_h_mu = wi_mu[:, :h_dim]
            w_h_diag = np.diagonal(wi_cov[:, :h_dim, :h_dim], axis1=1, axis2=2)
            var_y = (
                np.einsum("bk,bk->b", w_h_mu ** 2 + w_h_diag, vh)
                + np.maximum(np.einsum("bd,bde,be->b", phi_b, wi_cov, phi_b), 0.0)
            )
            y_b = fit_b.y1[pad].astype(np.float64)
            _apply_linear_tagi_delta(h_net, upd, mh, vh, y_b, mu_y, var_y, w_h_mu, INIT_NOISE_VAR, k)
            h_net.backward()
            h_net.step()
            h_net.reset_lstm_states()

            if not use_personal:
                inv_tot = 1.0 / np.maximum(var_y[:k] + INIT_NOISE_VAR, 1e-8)
                d_mu_y = (y_b[:k] - mu_y[:k]) * inv_tot
                d_var_y = -inv_tot
                w_var_d = np.diag(shared_cov)
                cw = phi_b[:k] * w_var_d[None, :]
                shared_mu = shared_mu + (cw * d_mu_y[:, None]).sum(axis=0)
                shared_cov = np.diag(np.maximum(w_var_d + ((cw ** 2) * d_var_y[:, None]).sum(axis=0), 1e-6))

        # Exact closed-form Type-II ML Empirical Bayes E-step + Prior M-step on fit
        phi_fit, hv_fit = _extract_lstm_hidden(h_net, fit_b)
        phi_cal, hv_cal = _extract_lstm_hidden(h_net, cal_b)
        if not use_personal:
            mu0 = shared_mu.copy()
            sigma0 = INIT_PRIOR_VAR * np.eye(h_dim + 1, dtype=np.float64)
            init_n = _calibrate_hbl_noise(
                cal_b.y1.astype(np.float64),
                phi_cal,
                hv_cal,
                cal_b.ids,
                np.repeat(mu0[None, :], n_seen, axis=0),
                np.repeat(shared_cov[None, :, :], n_seen, axis=0),
            )
        else:
            init_n = cal_noise

        mu0, sigma0, w_mu, w_cov = fit_eb_hierarchical_weights(
            phi_fit, hv_fit, fit_b.y1.astype(np.float64), fit_b.ids, n_seen, init_n,
            init_prior_var=INIT_PRIOR_VAR, init_mu0=mu0, init_sigma0=sigma0,
        )
        cal_noise = _calibrate_hbl_noise(cal_b.y1.astype(np.float64), phi_cal, hv_cal, cal_b.ids, w_mu, w_cov)
        mu0, sigma0, w_mu, w_cov = fit_eb_hierarchical_weights(
            phi_fit, hv_fit, fit_b.y1.astype(np.float64), fit_b.ids, n_seen, cal_noise,
            init_prior_var=INIT_PRIOR_VAR, init_mu0=mu0, init_sigma0=sigma0,
        )

        phi_val, hv_val = _extract_lstm_hidden(h_net, val_b)
        val_pred = _predict_hbl(phi_val, hv_val, val_b.ids, w_mu, w_cov, cal_noise)
        v_rmse = float(np.sqrt(np.mean((val_b.y1 - val_pred["mu"][:, 0]) ** 2)))
        if v_rmse < best_val:
            best_val = v_rmse
            h_net.params_to_host()
            best_pack = (
                deepcopy(h_net.state_dict()),
                mu0.copy(),
                sigma0.copy(),
                w_mu.copy(),
                w_cov.copy(),
                cal_noise,
                ep,
            )

    best_state, mu0, sigma0, seen_w, seen_w_cov, noise_val, best_ep = best_pack
    h_net.load_state_dict(best_state)
    h_net.params_to_device()

    phi_fit, hv_fit = _extract_lstm_hidden(h_net, fit_b)
    phi_pre, hv_pre = _extract_lstm_hidden(h_net, pre_u)
    unseen_w, unseen_w_cov = infer_hierarchical_weights(
        phi_pre, hv_pre, pre_u.y1.astype(np.float64), pre_u.ids, n_unseen, mu0, sigma0, noise_val
    )

    if arm == "hbl_factor":
        seen_mu, seen_cov = hbl_factor_embeddings(
            phi_fit, hv_fit, fit_b.y1.astype(np.float64), fit_b.ids, n_seen,
            mu0, sigma0, noise_val, seen_w, seen_w_cov, emb_dim,
        )
        unseen_mu, unseen_cov = hbl_factor_embeddings(
            phi_pre, hv_pre, pre_u.y1.astype(np.float64), pre_u.ids, n_unseen,
            mu0, sigma0, noise_val, unseen_w, unseen_w_cov, emb_dim,
        )
        _, _, _, _, l2_eigs = hbl_functional_embeddings(
            phi_fit, mu0, sigma0, seen_w, seen_w_cov, unseen_w, unseen_w_cov, emb_dim
        )
    else:
        seen_mu, seen_cov, unseen_mu, unseen_cov, l2_eigs = hbl_functional_embeddings(
            phi_fit, mu0, sigma0, seen_w, seen_w_cov, unseen_w, unseen_w_cov, emb_dim
        )

    phi_ts, hv_ts = _extract_lstm_hidden(h_net, test_s)
    phi_tu, hv_tu = _extract_lstm_hidden(h_net, test_u)
    pred_seen = _predict_hbl(phi_ts, hv_ts, test_s.ids, seen_w, seen_w_cov, noise_val)
    pred_unseen = _predict_hbl(phi_tu, hv_tu, test_u.ids, unseen_w, unseen_w_cov, noise_val)
    donor_seen = _hbl_donor_swap_metrics(phi_ts, test_s.y1.astype(np.float64), test_s.ids, seen_mu, seen_w, seed)
    donor_unseen = _hbl_donor_swap_metrics(
        phi_tu, test_u.y1.astype(np.float64), test_u.ids, unseen_mu, unseen_w, seed + 17
    )

    return {
        "arm": arm,
        "output_size": 1,
        "noise_var": np.array([noise_val], dtype=np.float64),
        "active_ids": True,
        "seen_mu": seen_mu,
        "seen_cov": seen_cov,
        "unseen_mu": unseen_mu,
        "unseen_cov": unseen_cov,
        "pred_seen": pred_seen,
        "pred_unseen": pred_unseen,
        "donor_seen": donor_seen,
        "donor_unseen": donor_unseen,
        "extra": {
            "val_rmse": best_val,
            "best_epoch": best_ep,
            "l2_prior_eigvals": l2_eigs[:8].tolist(),
        },
    }
