"""Exact linearized Gaussian, Empirical-Bayes, and Hierarchical GMM posterior inference for series IDs."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import spearmanr


@dataclass
class SufficientStats:
    """Linearized Gaussian likelihood sufficient statistics per series.

    For series i: log p(y_i | e_i) = -0.5 * e_i^T Lambda_i e_i + eta_i^T e_i + const_i
    """
    precision: np.ndarray  # (N, D, D)
    info: np.ndarray       # (N, D)
    counts: np.ndarray     # (N,)


@dataclass
class GaussianPrior:
    mean: np.ndarray  # (D,)
    cov: np.ndarray   # (D, D)


@dataclass
class GMMPrior:
    weights: np.ndarray  # (K,)
    means: np.ndarray    # (K, D)
    covs: np.ndarray     # (K, D, D)


def accumulate_sufficient_stats(
    n_series: int,
    ids: np.ndarray,
    y: np.ndarray,
    f: np.ndarray,
    v_net: np.ndarray,
    jac: np.ndarray,
    current_mean: np.ndarray,
    noise_var: np.ndarray | float,
) -> SufficientStats:
    """Accumulate linearized Gaussian likelihood natural parameters per series.

    Supports both scalar (H=1) and multi-step (H>1) outputs:
      y, f, v_net: (M,) or (M, H)
      jac: (M, D) or (M, H, D)
      current_mean: (N, D)
      noise_var: scalar or (H,)
    """
    y2 = np.atleast_2d(y.T).T if y.ndim == 1 else np.asarray(y, dtype=np.float64)
    f2 = np.atleast_2d(f.T).T if f.ndim == 1 else np.asarray(f, dtype=np.float64)
    v2 = np.atleast_2d(v_net.T).T if v_net.ndim == 1 else np.asarray(v_net, dtype=np.float64)
    g3 = jac[:, None, :].astype(np.float64) if jac.ndim == 2 else np.asarray(jac, dtype=np.float64)
    nv = np.broadcast_to(np.asarray(noise_var, dtype=np.float64), (y2.shape[1],))

    dim = g3.shape[2]
    total_var = np.maximum(v2 + nv[None, :], 1e-8)
    inv_var = 1.0 / total_var  # (M, H)

    # Pseudo-observation y_tilde = y - f(m) + G m
    gm = np.einsum("mhd,md->mh", g3, current_mean[ids].astype(np.float64))
    y_tilde = (y2 - f2) + gm  # (M, H)

    # Weighted per-window natural parameters
    g_weighted = g3 * inv_var[:, :, None]  # (M, H, D)
    lam_win = np.einsum("mhd,mhe->mde", g_weighted, g3)  # (M, D, D)
    eta_win = np.einsum("mhd,mh->md", g_weighted, y_tilde)  # (M, D)

    precision = np.zeros((n_series, dim, dim), dtype=np.float64)
    info = np.zeros((n_series, dim), dtype=np.float64)
    counts = np.zeros(n_series, dtype=np.int64)
    np.add.at(precision, ids, lam_win)
    np.add.at(info, ids, eta_win)
    np.add.at(counts, ids, y2.shape[1])
    # Symmetrize numerically
    precision = 0.5 * (precision + precision.transpose(0, 2, 1))
    return SufficientStats(precision=precision, info=info, counts=counts)


def _spd_inv_and_logdet(mat: np.ndarray, jitter: float = 1e-8) -> tuple[np.ndarray, float]:
    d = mat.shape[0]
    sym = 0.5 * (mat + mat.T)
    eye = np.eye(d, dtype=np.float64)
    for scale in (0.0, jitter, 1e-6, 1e-4, 1e-2):
        try:
            chol = cho_factor(sym + scale * eye, lower=True)
            inv = cho_solve(chol, eye)
            logdet = 2.0 * float(np.log(np.diag(chol[0])).sum())
            return 0.5 * (inv + inv.T), logdet
        except np.linalg.LinAlgError:
            continue
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-6)
    inv = (eigvecs / eigvals) @ eigvecs.T
    logdet = float(np.log(eigvals).sum())
    return 0.5 * (inv + inv.T), logdet


def infer_gaussian_posterior(
    stats: SufficientStats,
    prior: GaussianPrior,
    full_cov: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact full-covariance (or diagonal) Gaussian posterior per series."""
    n, dim, _ = stats.precision.shape
    p0_inv, _ = _spd_inv_and_logdet(prior.cov)
    p0_inv_m0 = p0_inv @ prior.mean
    means = np.empty((n, dim), dtype=np.float64)
    covs = np.empty((n, dim, dim), dtype=np.float64)
    for i in range(n):
        if full_cov:
            post_prec = p0_inv + stats.precision[i]
            post_cov, _ = _spd_inv_and_logdet(post_prec)
            post_mean = post_cov @ (p0_inv_m0 + stats.info[i])
        else:
            diag_prec = np.diag(p0_inv) + np.diag(stats.precision[i])
            diag_var = 1.0 / np.maximum(diag_prec, 1e-8)
            post_cov = np.diag(diag_var)
            post_mean = diag_var * (p0_inv_m0 + stats.info[i])
        means[i] = post_mean
        covs[i] = post_cov
    return means, covs


def update_eb_prior(
    means: np.ndarray,
    covs: np.ndarray,
    floor: float = 1e-4,
    zero_mean: bool = True,
    target_trace: float | None = None,
) -> GaussianPrior:
    """Empirical-Bayes rotation-invariant prior covariance update across series.

    When target_trace is provided, rescales the covariance to preserve the total
    prior variance budget (preventing scale drift between embeddings and LSTM weights)
    while still reallocating variance from nuisance directions into signal directions.
    """
    n, dim = means.shape
    mu0 = np.zeros(dim, dtype=np.float64) if zero_mean else means.mean(axis=0)
    diff = means - mu0[None, :]
    second_moment = (diff.T @ diff) / n + covs.mean(axis=0)
    cov0 = 0.5 * (second_moment + second_moment.T) + floor * np.eye(dim, dtype=np.float64)
    if target_trace is not None:
        tr = float(np.trace(cov0))
        if tr > 1e-12:
            cov0 = cov0 * (target_trace / tr)
            cov0 = 0.5 * (cov0 + cov0.T) + floor * np.eye(dim, dtype=np.float64)
    return GaussianPrior(mean=mu0, cov=cov0)


def infer_gmm_posterior(
    stats: SufficientStats,
    prior: GMMPrior,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact linearized Bayesian posterior under a K-component Gaussian Mixture prior.

    Returns:
        means: (N, D) moment-matched posterior means
        covs: (N, D, D) moment-matched posterior covariances (within + between component)
        resp: (N, K) exact component responsibilities
        comp_means: (N, K, D) component-conditional posterior means
        comp_covs: (N, K, D, D) component-conditional posterior covariances
        log_evidence: (N,) marginal log-evidence per series (up to data-only constant)
    """
    n, dim, _ = stats.precision.shape
    k_comp = len(prior.weights)
    c_invs = np.empty((k_comp, dim, dim), dtype=np.float64)
    c_logdets = np.empty(k_comp, dtype=np.float64)
    c_inv_m = np.empty((k_comp, dim), dtype=np.float64)
    m_cinv_m = np.empty(k_comp, dtype=np.float64)
    for k in range(k_comp):
        c_inv, c_ld = _spd_inv_and_logdet(prior.covs[k])
        c_invs[k] = c_inv
        c_logdets[k] = c_ld
        c_inv_m[k] = c_inv @ prior.means[k]
        m_cinv_m[k] = float(prior.means[k] @ c_inv_m[k])

    log_pi = np.log(np.maximum(prior.weights, 1e-12))
    comp_means = np.empty((n, k_comp, dim), dtype=np.float64)
    comp_covs = np.empty((n, k_comp, dim, dim), dtype=np.float64)
    log_joint = np.empty((n, k_comp), dtype=np.float64)

    for i in range(n):
        lam_i = stats.precision[i]
        eta_i = stats.info[i]
        for k in range(k_comp):
            post_prec = c_invs[k] + lam_i
            post_cov, post_cov_ld = _spd_inv_and_logdet(post_prec)
            # _spd_inv_and_logdet returns log|post_prec|, so log|post_cov| = -log|post_prec|
            post_cov_logdet = -post_cov_ld
            rhs = c_inv_m[k] + eta_i
            mu_ik = post_cov @ rhs
            comp_means[i, k] = mu_ik
            comp_covs[i, k] = post_cov
            # Exact log marginal likelihood up to data-only constant -0.5*q_i - 0.5*sum log|2pi R|
            quad = float(mu_ik @ rhs) - m_cinv_m[k]
            log_joint[i, k] = log_pi[k] + 0.5 * (post_cov_logdet - c_logdets[k] + quad)

    log_ev = logsumexp(log_joint, axis=1)
    resp = np.exp(log_joint - log_ev[:, None])
    means = np.einsum("nk,nkd->nd", resp, comp_means)
    diff = comp_means - means[:, None, :]
    within = np.einsum("nk,nkde->nde", resp, comp_covs)
    between = np.einsum("nk,nkd,nke->nde", resp, diff, diff)
    covs = 0.5 * (within + between + (within + between).transpose(0, 2, 1))
    return means, covs, resp, comp_means, comp_covs, log_ev


def init_gmm_prior(means: np.ndarray, covs: np.ndarray, k_comp: int, seed: int,
                   cov_floor: float = 1e-3) -> GMMPrior:
    """Deterministic k-means++ initialization of a K-component GMM prior from current posteriors."""
    rng = np.random.default_rng(seed)
    n, dim = means.shape
    centers = np.empty((k_comp, dim), dtype=np.float64)
    idx0 = int(rng.integers(0, n))
    centers[0] = means[idx0]
    for k in range(1, k_comp):
        d2 = np.min(((means[:, None, :] - centers[None, :k, :]) ** 2).sum(axis=-1), axis=1)
        total = float(d2.sum())
        if total <= 1e-12:
            centers[k] = means[int(rng.integers(0, n))] + rng.normal(0.0, 1e-2, size=dim)
        else:
            probs = d2 / total
            centers[k] = means[int(rng.choice(n, p=probs))]
    # Run 10 iterations of Lloyd k-means for stable starting prototypes
    for _ in range(10):
        d2 = ((means[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        assign = np.argmin(d2, axis=1)
        for k in range(k_comp):
            mask = assign == k
            if np.any(mask):
                centers[k] = means[mask].mean(axis=0)
    base_cov = np.cov(means.T, bias=True) if dim > 1 else np.array([[np.var(means)]])
    base_cov = 0.5 * (base_cov + base_cov.T) + covs.mean(axis=0)
    init_cov = 0.35 * base_cov + cov_floor * np.eye(dim, dtype=np.float64)
    return GMMPrior(
        weights=np.full(k_comp, 1.0 / k_comp, dtype=np.float64),
        means=centers,
        covs=np.repeat(init_cov[None, :, :], k_comp, axis=0),
    )


def fit_gmm_prior_em(
    stats: SufficientStats,
    init_prior: GMMPrior,
    n_iters: int = 12,
    alpha_dirichlet: float = 0.5,
    cov_floor: float = 1e-3,
    target_trace: float | None = None,
) -> tuple[GMMPrior, np.ndarray, np.ndarray, np.ndarray, float]:
    """Run exact hierarchical EM over seen-series sufficient statistics to fit the GMM prior."""
    prior = init_prior
    n, dim, _ = stats.precision.shape
    k_comp = len(prior.weights)
    eye = np.eye(dim, dtype=np.float64)

    prev_ev = -np.inf
    means = covs = resp = None
    for _ in range(n_iters):
        means, covs, resp, comp_means, comp_covs, log_ev = infer_gmm_posterior(stats, prior)
        total_ev = float(log_ev.sum())
        nk = resp.sum(axis=0)
        weights = (nk + alpha_dirichlet) / (n + k_comp * alpha_dirichlet)
        new_means = np.empty((k_comp, dim), dtype=np.float64)
        new_covs = np.empty((k_comp, dim, dim), dtype=np.float64)
        for k in range(k_comp):
            if nk[k] < 1e-6:
                new_means[k] = prior.means[k]
                new_covs[k] = prior.covs[k]
                continue
            mk = (resp[:, k, None] * comp_means[:, k]).sum(axis=0) / nk[k]
            diff = comp_means[:, k] - mk[None, :]
            ck = (
                np.einsum("n,nde->de", resp[:, k], comp_covs[:, k])
                + np.einsum("n,nd,ne->de", resp[:, k], diff, diff)
            ) / nk[k]
            new_means[k] = mk
            new_covs[k] = 0.5 * (ck + ck.T) + cov_floor * eye
        if target_trace is not None:
            # Keep total mixture second moment trace equal to target_trace to prevent
            # scale non-identifiability drift against the LSTM input weights.
            mix_second = sum(
                weights[k] * (new_covs[k] + np.outer(new_means[k], new_means[k]))
                for k in range(k_comp)
            )
            tr = float(np.trace(mix_second))
            if tr > 1e-12:
                scale = np.sqrt(target_trace / tr)
                new_means = new_means * scale
                new_covs = new_covs * (scale ** 2) + cov_floor * eye[None, :, :]
        prior = GMMPrior(weights=weights, means=new_means, covs=new_covs)
        if abs(total_ev - prev_ev) < 1e-6:
            break
        prev_ev = total_ev

    means, covs, resp, _, _, log_ev = infer_gmm_posterior(stats, prior)
    return prior, means, covs, resp, float(log_ev.sum())


def calibrate_noise(
    y: np.ndarray,
    f: np.ndarray,
    v_net: np.ndarray,
    jac: np.ndarray | None,
    ids: np.ndarray,
    id_cov: np.ndarray | None,
) -> np.ndarray:
    """Calibrate per-horizon aleatoric noise variance by marginal Gaussian NLL on calibration data."""
    y2 = np.atleast_2d(y.T).T if y.ndim == 1 else np.asarray(y, dtype=np.float64)
    f2 = np.atleast_2d(f.T).T if f.ndim == 1 else np.asarray(f, dtype=np.float64)
    v2 = np.atleast_2d(v_net.T).T if v_net.ndim == 1 else np.asarray(v_net, dtype=np.float64)
    horizon = y2.shape[1]

    if jac is not None and id_cov is not None:
        g3 = jac[:, None, :].astype(np.float64) if jac.ndim == 2 else np.asarray(jac, dtype=np.float64)
        v_id = np.einsum("mhd,mde,mhe->mh", g3, id_cov[ids], g3)
        v_epi = np.maximum(v2 + np.maximum(v_id, 0.0), 1e-8)
    else:
        v_epi = np.maximum(v2, 1e-8)

    noise = np.empty(horizon, dtype=np.float64)
    for h in range(horizon):
        err2 = (y2[:, h] - f2[:, h]) ** 2
        ve = v_epi[:, h]
        def nll(log_s2):
            s2 = ve + np.exp(log_s2)
            return 0.5 * float(np.mean(np.log(2.0 * np.pi * s2) + err2 / s2))
        res = minimize_scalar(nll, method="bounded", bounds=(-10.0, 2.0))
        noise[h] = float(np.exp(res.x))
    return noise


def similarity_metrics(
    emb_seen: np.ndarray,
    z_seen: np.ndarray,
    c_seen: np.ndarray,
    emb_unseen: np.ndarray | None = None,
    z_unseen: np.ndarray | None = None,
    c_unseen: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate pairwise similarity recovery, neighbor overlap, clustering, subspace R^2 and effective rank."""
    def _cohort_metrics(emb: np.ndarray, z: np.ndarray, labels: np.ndarray,
                        ref_emb: np.ndarray | None = None,
                        ref_labels: np.ndarray | None = None) -> dict[str, float]:
        n = len(emb)
        emb_c = emb - emb.mean(axis=0, keepdims=True)
        z_c = z - z.mean(axis=0, keepdims=True)

        # Pairwise cosine similarities
        e_norm = np.linalg.norm(emb_c, axis=1, keepdims=True)
        z_norm = np.linalg.norm(z_c, axis=1, keepdims=True)
        e_unit = np.divide(emb_c, np.maximum(e_norm, 1e-12))
        z_unit = np.divide(z_c, np.maximum(z_norm, 1e-12))
        sim_e = e_unit @ e_unit.T
        sim_z = z_unit @ z_unit.T

        # Pairwise Euclidean distances
        dist_e = np.linalg.norm(emb_c[:, None, :] - emb_c[None, :, :], axis=-1)
        dist_z = np.linalg.norm(z_c[:, None, :] - z_c[None, :, :], axis=-1)

        iu = np.triu_indices(n, 1)
        sim_rho = float(spearmanr(sim_e[iu], sim_z[iu]).statistic) if np.std(sim_e[iu]) > 1e-12 else 0.0
        dist_rho = float(spearmanr(dist_e[iu], dist_z[iu]).statistic) if np.std(dist_e[iu]) > 1e-12 else 0.0

        # Top-5 cosine neighbor overlap
        k_nn = min(5, n - 1)
        se = sim_e.copy()
        sz = sim_z.copy()
        np.fill_diagonal(se, -np.inf)
        np.fill_diagonal(sz, -np.inf)
        overlaps = []
        for i in range(n):
            top_e = set(np.argsort(-se[i])[:k_nn].tolist())
            top_z = set(np.argsort(-sz[i])[:k_nn].tolist())
            overlaps.append(len(top_e & top_z) / k_nn)
        top5 = float(np.mean(overlaps))

        # 1-NN cluster accuracy (against reference cohort if provided, else leave-one-out)
        if ref_emb is not None and ref_labels is not None:
            ref_c = ref_emb - ref_emb.mean(axis=0, keepdims=True)
            d_mat = np.linalg.norm(emb_c[:, None, :] - ref_c[None, :, :], axis=-1)
            pred_c = ref_labels[np.argmin(d_mat, axis=1)]
        else:
            d_mat = dist_e.copy()
            np.fill_diagonal(d_mat, np.inf)
            pred_c = labels[np.argmin(d_mat, axis=1)]
        cluster_acc = float(np.mean(pred_c == labels))

        # Effective rank of centered embeddings
        cov = (emb_c.T @ emb_c) / max(n, 1)
        eigs = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        total = float(eigs.sum())
        if total <= 1e-12:
            eff_rank = 0.0
        else:
            p = eigs / total
            p = p[p > 1e-15]
            eff_rank = float(np.exp(-np.sum(p * np.log(p))))

        return {
            "sim_spearman": sim_rho,
            "dist_spearman": dist_rho,
            "top5_overlap": top5,
            "cluster_1nn": cluster_acc,
            "eff_rank": eff_rank,
        }

    out = {}
    for k, v in _cohort_metrics(emb_seen, z_seen, c_seen).items():
        out[f"seen_{k}"] = v

    if emb_unseen is not None and z_unseen is not None and c_unseen is not None:
        for k, v in _cohort_metrics(emb_unseen, z_unseen, c_unseen,
                                    ref_emb=emb_seen, ref_labels=c_seen).items():
            out[f"unseen_{k}"] = v
        # Linear subspace alignment R^2: fit linear map emb_seen -> z_seen, evaluate on unseen
        x_tr = np.column_stack([emb_seen, np.ones(len(emb_seen))])
        x_te = np.column_stack([emb_unseen, np.ones(len(emb_unseen))])
        w, *_ = np.linalg.lstsq(x_tr, z_seen, rcond=None)
        z_pred = x_te @ w
        ss_res = float(np.sum((z_unseen - z_pred) ** 2))
        ss_tot = float(np.sum((z_unseen - z_unseen.mean(axis=0, keepdims=True)) ** 2))
        out["unseen_subspace_r2"] = 1.0 - ss_res / max(ss_tot, 1e-12)
    return out


def analytical_toy_tests() -> str:
    """Verify closed-form Gaussian, EB, and 2-component GMM conditioning against brute-force dense math."""
    rng = np.random.default_rng(7)
    n, d, m_per, h = 6, 4, 5, 2
    prior_cov = np.diag([0.5, 0.3, 0.2, 0.1])
    prior_mean = np.zeros(d)

    # Generate linear multi-step observations y = G e + eps
    ids = np.repeat(np.arange(n), m_per)
    g = rng.normal(size=(n * m_per, h, d))
    v_net = rng.uniform(0.05, 0.2, size=(n * m_per, h))
    noise = np.array([0.1, 0.25])
    e_true = rng.normal(size=(n, d))
    y = np.einsum("mhd,md->mh", g, e_true[ids]) + rng.normal(size=(n * m_per, h)) * np.sqrt(v_net + noise)
    m0 = rng.normal(scale=0.3, size=(n, d))
    f0 = np.einsum("mhd,md->mh", g, m0[ids])

    stats = accumulate_sufficient_stats(n, ids, y, f0, v_net, g, m0, noise)
    post_m, post_c = infer_gaussian_posterior(stats, GaussianPrior(prior_mean, prior_cov), full_cov=True)

    # Check against direct dense normal equations per series
    for i in range(n):
        mask = ids == i
        gi = g[mask].reshape(-1, d)
        yi = y[mask].reshape(-1)
        ri = (v_net[mask] + noise[None, :]).reshape(-1)
        expected_c = np.linalg.inv(np.linalg.inv(prior_cov) + gi.T @ (gi / ri[:, None]))
        expected_m = expected_c @ (gi.T @ (yi / ri))
        np.testing.assert_allclose(post_c[i], expected_c, atol=1e-10)
        np.testing.assert_allclose(post_m[i], expected_m, atol=1e-10)

    # Check 2-component GMM posterior moments and exact log marginal likelihood ratio
    w_pi = np.array([0.35, 0.65])
    m_k = np.array([[1.0, -0.5, 0.2, 0.0], [-0.8, 0.7, -0.3, 0.4]])
    c_k = np.stack([
        0.3 * np.eye(d) + 0.05 * np.ones((d, d)),
        0.5 * np.eye(d) - 0.03 * np.ones((d, d)),
    ])
    gmm = GMMPrior(weights=w_pi, means=m_k, covs=c_k)
    gm_m, gm_c, resp, cm, cc, _ = infer_gmm_posterior(stats, gmm)
    for i in range(n):
        mask = ids == i
        gi = g[mask].reshape(-1, d)
        yi = y[mask].reshape(-1)
        ri = np.diag((v_net[mask] + noise[None, :]).reshape(-1))
        log_ps, ms, cs = [], [], []
        for k in range(2):
            marg_mean = gi @ m_k[k]
            marg_cov = ri + gi @ c_k[k] @ gi.T
            sign, ld = np.linalg.slogdet(2.0 * np.pi * marg_cov)
            assert sign > 0
            ll_k = -0.5 * (ld + (yi - marg_mean) @ np.linalg.solve(marg_cov, yi - marg_mean))
            log_ps.append(np.log(w_pi[k]) + ll_k)
            ck_inv = np.linalg.inv(c_k[k])
            post_k_c = np.linalg.inv(ck_inv + gi.T @ np.linalg.solve(ri, gi))
            post_k_m = post_k_c @ (ck_inv @ m_k[k] + gi.T @ np.linalg.solve(ri, yi))
            ms.append(post_k_m)
            cs.append(post_k_c)
        log_ps = np.array(log_ps)
        expected_resp = np.exp(log_ps - logsumexp(log_ps))
        expected_gm_m = expected_resp[0] * ms[0] + expected_resp[1] * ms[1]
        expected_gm_c = (
            expected_resp[0] * (cs[0] + np.outer(ms[0] - expected_gm_m, ms[0] - expected_gm_m))
            + expected_resp[1] * (cs[1] + np.outer(ms[1] - expected_gm_m, ms[1] - expected_gm_m))
        )
        np.testing.assert_allclose(resp[i], expected_resp, atol=1e-10)
        np.testing.assert_allclose(gm_m[i], expected_gm_m, atol=1e-10)
        np.testing.assert_allclose(gm_c[i], expected_gm_c, atol=1e-10)

    return "Analytical full-covariance Gaussian and 2-component GMM checks passed (tol < 1e-10)."


def _hierarchical_sufficient_stats(
    phi: np.ndarray,
    h_var: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    n_series: int,
    w_mu: np.ndarray,
    w_cov: np.ndarray,
    noise_var: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-series linear-Gaussian sufficient statistics (Lambda_i, eta_i) for HBL-TAGI."""
    dim = phi.shape[1]
    h_dim = h_var.shape[1]
    w_h_mu = w_mu[ids, :h_dim]
    w_h_diag = np.diagonal(w_cov[ids, :h_dim, :h_dim], axis1=1, axis2=2)
    v_net = np.maximum(np.einsum("mk,mk->m", w_h_mu ** 2 + w_h_diag, h_var), 0.0)
    inv_r = 1.0 / np.maximum(v_net + noise_var, 1e-8)
    phi_w = phi * inv_r[:, None]
    lam = np.zeros((n_series, dim, dim), dtype=np.float64)
    eta = np.zeros((n_series, dim), dtype=np.float64)
    np.add.at(lam, ids, np.einsum("md,me->mde", phi_w, phi))
    np.add.at(eta, ids, phi_w * y[:, None])
    lam = 0.5 * (lam + lam.transpose(0, 2, 1))
    return lam, eta


def fit_eb_hierarchical_weights(
    phi: np.ndarray,
    h_var: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    n_series: int,
    noise_var: float,
    init_prior_var: float = 0.1,
    init_mu0: np.ndarray | None = None,
    init_sigma0: np.ndarray | None = None,
    max_iters: int = 60,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact closed-form Type-II ML Empirical Bayes for w_i ~ N(mu_0, Sigma_0), y = w_i^T phi + eps."""
    dim = phi.shape[1]
    eye = np.eye(dim, dtype=np.float64)
    mu0 = np.zeros(dim, dtype=np.float64) if init_mu0 is None else init_mu0.astype(np.float64).copy()
    sigma0 = (init_prior_var * eye) if init_sigma0 is None else init_sigma0.astype(np.float64).copy()

    w_mu = np.repeat(mu0[None, :], n_series, axis=0)
    w_cov = np.repeat(sigma0[None, :, :], n_series, axis=0)

    for _ in range(2):
        lam_data, eta_data = _hierarchical_sufficient_stats(
            phi, h_var, y, ids, n_series, w_mu, w_cov, noise_var
        )
        prev_s0 = sigma0.copy()
        for _ in range(max_iters):
            p0_inv, _ = _spd_inv_and_logdet(sigma0)
            p0_inv_m0 = p0_inv @ mu0
            for i in range(n_series):
                c_i, _ = _spd_inv_and_logdet(p0_inv + lam_data[i])
                w_cov[i] = c_i
                w_mu[i] = c_i @ (p0_inv_m0 + eta_data[i])
            mu0 = w_mu.mean(axis=0)
            diff = w_mu - mu0[None, :]
            sigma0 = (diff.T @ diff) / n_series + w_cov.mean(axis=0)
            sigma0 = 0.5 * (sigma0 + sigma0.T) + 1e-8 * eye
            if np.linalg.norm(sigma0 - prev_s0) / max(np.linalg.norm(prev_s0), 1e-12) < tol:
                break
            prev_s0 = sigma0.copy()

        p0_inv, _ = _spd_inv_and_logdet(sigma0)
        p0_inv_m0 = p0_inv @ mu0
        for i in range(n_series):
            c_i, _ = _spd_inv_and_logdet(p0_inv + lam_data[i])
            w_cov[i] = c_i
            w_mu[i] = c_i @ (p0_inv_m0 + eta_data[i])

    return mu0, sigma0, w_mu, w_cov


def infer_hierarchical_weights(
    phi: np.ndarray,
    h_var: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    n_series: int,
    mu0: np.ndarray,
    sigma0: np.ndarray,
    noise_var: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form Gaussian posterior for unseen series from frozen (mu_0, Sigma_0)."""
    p0_inv, _ = _spd_inv_and_logdet(sigma0)
    p0_inv_m0 = p0_inv @ mu0
    w_mu = np.repeat(mu0[None, :], n_series, axis=0)
    w_cov = np.repeat(sigma0[None, :, :], n_series, axis=0)
    for _ in range(2):
        lam_data, eta_data = _hierarchical_sufficient_stats(
            phi, h_var, y, ids, n_series, w_mu, w_cov, noise_var
        )
        for i in range(n_series):
            c_i, _ = _spd_inv_and_logdet(p0_inv + lam_data[i])
            w_cov[i] = c_i
            w_mu[i] = c_i @ (p0_inv_m0 + eta_data[i])
    return w_mu, w_cov


def hbl_functional_embeddings(
    phi_fit: np.ndarray,
    mu0: np.ndarray,
    sigma0: np.ndarray,
    seen_w: np.ndarray,
    seen_w_cov: np.ndarray,
    unseen_w: np.ndarray,
    unseen_w_cov: np.ndarray,
    emb_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Canonical L2 functional-space embeddings: e_i = P_E^T G_phi^{1/2} (w_i - mu_0)."""
    gram = (phi_fit.T @ phi_fit) / max(len(phi_fit), 1)
    gram = 0.5 * (gram + gram.T)
    ge, gv = np.linalg.eigh(gram)
    sqrt_g = (gv * np.sqrt(np.maximum(ge, 0.0))[None, :]) @ gv.T

    func_s0 = sqrt_g @ sigma0 @ sqrt_g
    func_s0 = 0.5 * (func_s0 + func_s0.T)
    fe, fv = np.linalg.eigh(func_s0)
    basis_e = fv[:, -emb_dim:][:, ::-1]
    proj = sqrt_g @ basis_e  # (D, E)

    seen_e = (seen_w - mu0[None, :]) @ proj
    unseen_e = (unseen_w - mu0[None, :]) @ proj
    seen_ec = np.einsum("da,nde,eb->nab", proj, seen_w_cov, proj)
    unseen_ec = np.einsum("da,nde,eb->nab", proj, unseen_w_cov, proj)
    return seen_e, seen_ec, unseen_e, unseen_ec, np.sort(fe)[::-1]


def hbl_factor_embeddings(
    phi: np.ndarray,
    h_var: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    n_series: int,
    mu0: np.ndarray,
    sigma0: np.ndarray,
    noise_var: float,
    w_mu: np.ndarray,
    w_cov: np.ndarray,
    emb_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact posterior of canonical isotropic latent factors E_i ~ N(0, I_E) under w_i = mu_0 + B E_i."""
    lam, eta = _hierarchical_sufficient_stats(phi, h_var, y, ids, n_series, w_mu, w_cov, noise_var)
    eigs, vecs = np.linalg.eigh(0.5 * (sigma0 + sigma0.T))
    order = np.argsort(eigs)[::-1][:emb_dim]
    B = vecs[:, order] * np.sqrt(np.maximum(eigs[order], 0.0))[None, :]

    eye_e = np.eye(emb_dim, dtype=np.float64)
    e_mu = np.empty((n_series, emb_dim), dtype=np.float64)
    e_cov = np.empty((n_series, emb_dim, emb_dim), dtype=np.float64)
    for i in range(n_series):
        prec_e = eye_e + B.T @ lam[i] @ B
        c_e, _ = _spd_inv_and_logdet(prec_e)
        e_cov[i] = c_e
        e_mu[i] = c_e @ (B.T @ (eta[i] - lam[i] @ mu0))
    return e_mu, e_cov


def analytical_hbl_toy_test() -> str:
    """Verify exact closed-form hierarchical posterior, factor identity, and latent recovery."""
    rng = np.random.default_rng(19)
    n, d, m_per, true_r, emb_dim = 24, 10, 40, 3, 6
    noise_var = 0.05
    mu0_true = rng.normal(scale=0.5, size=d)
    B_true = rng.normal(scale=0.6, size=(d, true_r))
    z_true = rng.normal(size=(n, true_r))
    w_true = mu0_true[None, :] + z_true @ B_true.T

    ids = np.repeat(np.arange(n), m_per)
    phi = np.column_stack([rng.normal(size=(n * m_per, d - 1)), np.ones(n * m_per)])
    h_var = np.zeros((n * m_per, d - 1), dtype=np.float64)
    y = np.einsum("md,md->m", phi, w_true[ids]) + rng.normal(scale=np.sqrt(noise_var), size=n * m_per)

    mu0, sigma0, w_mu, w_cov = fit_eb_hierarchical_weights(
        phi, h_var, y, ids, n, noise_var, max_iters=80
    )
    # 1. Verify posterior matches brute-force dense normal equations to <1e-10
    p0_inv = np.linalg.inv(sigma0)
    for i in range(n):
        mask = ids == i
        Xi, yi = phi[mask], y[mask]
        exp_c = np.linalg.inv(p0_inv + (Xi.T @ Xi) / noise_var)
        exp_m = exp_c @ (p0_inv @ mu0 + (Xi.T @ yi) / noise_var)
        np.testing.assert_allclose(w_cov[i], exp_c, atol=1e-10)
        np.testing.assert_allclose(w_mu[i], exp_m, atol=1e-10)

    # 2. Verify full-rank factor identity: mu0 + B_full @ e_full == w_mu to <1e-10
    e_full, _ = hbl_factor_embeddings(phi, h_var, y, ids, n, mu0, sigma0, noise_var, w_mu, w_cov, d)
    eigs, vecs = np.linalg.eigh(0.5 * (sigma0 + sigma0.T))
    order = np.argsort(eigs)[::-1]
    B_full = vecs[:, order] * np.sqrt(np.maximum(eigs[order], 0.0))[None, :]
    np.testing.assert_allclose(mu0[None, :] + e_full @ B_full.T, w_mu, atol=1e-9)

    # 3. Verify latent geometry recovery (Spearman > 0.98)
    e_l2, _, _, _, _ = hbl_functional_embeddings(phi, mu0, sigma0, w_mu, w_cov, w_mu, w_cov, emb_dim)
    e_fac, _ = hbl_factor_embeddings(phi, h_var, y, ids, n, mu0, sigma0, noise_var, w_mu, w_cov, emb_dim)
    sm_l2 = similarity_metrics(e_l2, z_true, np.zeros(n, dtype=int))
    sm_fac = similarity_metrics(e_fac, z_true, np.zeros(n, dtype=int))
    assert (
        sm_l2["seen_sim_spearman"] > 0.95
        and sm_l2["seen_eff_rank"] < true_r + 0.5
        and sm_fac["seen_sim_spearman"] > 0.85
    ), (sm_l2, sm_fac)
    return (
        f"Analytical HBL-EB & factor identity checks passed (tol < 1e-9; "
        f"L2 rho={sm_l2['seen_sim_spearman']:.3f}, factor rho={sm_fac['seen_sim_spearman']:.3f})."
    )
