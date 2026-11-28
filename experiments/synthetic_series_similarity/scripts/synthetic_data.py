"""Two-regime synthetic time-series panels with known latent similarity structure."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import expit


@dataclass
class WindowBlock:
    x: np.ndarray        # (N_win, W, F) float32
    y1: np.ndarray       # (N_win,) float32 — 1-step-ahead standardized target
    yh: np.ndarray       # (N_win, H) float32 — H-step-ahead standardized targets
    ids: np.ndarray      # (N_win,) int64 — local series index within cohort
    origins: np.ndarray  # (N_win,) int64 — origin timestep t (last input index)


@dataclass
class SyntheticPanel:
    regime: str
    seed: int
    lookback: int
    horizon: int
    period: int
    n_seen: int
    n_unseen: int
    z_seen: np.ndarray          # (n_seen, 3) true latent vectors
    z_unseen: np.ndarray        # (n_unseen, 3)
    c_seen: np.ndarray          # (n_seen,) int true cluster labels
    c_unseen: np.ndarray        # (n_unseen,) int
    raw_seen: np.ndarray        # (n_seen, T) standardized using fit only
    raw_unseen: np.ndarray      # (n_unseen, T) standardized using prefix only
    true_shape_seen: np.ndarray | None    # (n_seen, period) for periodic_shape
    true_shape_unseen: np.ndarray | None  # (n_unseen, period)
    seen_blocks: dict[str, WindowBlock]    # fit, cal, val, test
    unseen_blocks: dict[str, WindowBlock]  # prefix, test
    split_edges: dict[str, tuple[int, int]]


def _tetrahedron_centers(radius: float = 1.2) -> np.ndarray:
    pts = np.array([
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ], dtype=np.float64)
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return radius * pts


def _sample_latents(rng: np.random.Generator, n_per_cluster: int,
                    n_clusters: int = 4, radius: float = 1.2,
                    cluster_sd: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    if n_clusters == 4:
        centers = _tetrahedron_centers(radius)
    elif n_clusters == 2:
        centers = np.array([[radius, 0.0, 0.0], [-radius, 0.0, 0.0]])
    else:
        raise ValueError(f"Unsupported n_clusters={n_clusters}")
    labels = np.repeat(np.arange(n_clusters, dtype=np.int64), n_per_cluster)
    z = centers[labels] + rng.normal(0.0, cluster_sd, size=(len(labels), 3))
    perm = rng.permutation(len(labels))
    return z[perm], labels[perm]


def _periodic_curve(z: np.ndarray, t: np.ndarray, period: int) -> np.ndarray:
    phi = 2.0 * np.pi * (t[None, :] % period) / period
    z1, z2, z3 = z[:, 0:1], z[:, 1:2], z[:, 2:3]
    return (
        z1 * np.sin(phi)
        + z2 * np.cos(phi)
        + 0.65 * z3 * np.sin(2.0 * phi + 0.7 * z1)
        + 0.40 * np.tanh(z2 * np.cos(2.0 * phi) - z3 * np.sin(3.0 * phi))
    )


def _simulate_periodic(rng: np.random.Generator, z: np.ndarray,
                       total_len: int, period: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(z)
    t = np.arange(total_len, dtype=np.float64)
    signal = _periodic_curve(z, t, period)
    eta = np.zeros((n, total_len), dtype=np.float64)
    eps = rng.normal(0.0, 0.25, size=(n, total_len))
    for k in range(total_len):
        eta[:, k] = (0.55 * eta[:, k - 1] if k > 0 else 0.0) + eps[:, k]
    y = signal + eta
    phi = 2.0 * np.pi * (t % period) / period
    cov = np.stack([np.sin(phi), np.cos(phi)], axis=-1)  # (T, 2)
    shapes = _periodic_curve(z, np.arange(period, dtype=np.float64), period)
    return y, cov, shapes


def _simulate_dynamical(rng: np.random.Generator, z: np.ndarray,
                        total_len: int) -> tuple[np.ndarray, np.ndarray, None]:
    """Per-series independent causal exogenous forcing so static calendar/profile matching fails."""
    n = len(z)
    burn = 40
    steps = total_len + burn
    u = np.zeros((n, steps), dtype=np.float64)
    nu = rng.normal(0.0, np.sqrt(1.0 - 0.85**2), size=(n, steps))
    for k in range(steps):
        u[:, k] = (0.85 * u[:, k - 1] if k > 0 else 0.0) + nu[:, k]

    r = 0.72 + 0.16 * expit(z[:, 0])
    omega = 0.45 + 0.35 * expit(z[:, 1])
    cos_w, sin_w = np.cos(omega), np.sin(omega)
    beta = 0.75 * z[:, 2]
    gamma = 0.45 * z[:, 0]
    b_gain = 0.35 * z[:, 1]

    a_state = np.zeros(n, dtype=np.float64)
    b_state = np.zeros(n, dtype=np.float64)
    a_hist = np.empty((n, steps), dtype=np.float64)
    proc = rng.normal(0.0, 0.10, size=(n, steps, 2))
    obs_noise = rng.normal(0.0, 0.20, size=(n, steps))
    for k in range(steps):
        u_prev = u[:, k - 1] if k > 0 else 0.0
        a_next = r * (cos_w * a_state - sin_w * b_state) + beta * u_prev + gamma * np.tanh(u_prev) + proc[:, k, 0]
        b_next = r * (sin_w * a_state + cos_w * b_state) + b_gain * u_prev + proc[:, k, 1]
        a_state, b_state = a_next, b_next
        a_hist[:, k] = a_state

    y = a_hist[:, burn:] + obs_noise[:, burn:]
    u_obs = u[:, burn:]
    u_diff = np.diff(u_obs, axis=1, prepend=u[:, burn - 1 : burn])
    cov = np.stack([u_obs, u_diff], axis=-1)  # (N, T, 2), strictly causal per series
    return y, cov, None


def _build_windows(series: np.ndarray, cov: np.ndarray, start_target: int,
                   end_target: int, lookback: int, horizon: int) -> WindowBlock:
    """Build causal windows whose 1-step target lies in [start_target, end_target - horizon + 1)."""
    n, total_len = series.shape
    last_t1 = min(end_target, total_len) - horizon + 1
    first_t1 = max(start_target, lookback)
    if last_t1 <= first_t1:
        raise ValueError(f"Empty window block: first_t1={first_t1}, last_t1={last_t1}")

    xs, y1s, yhs, ids, origins = [], [], [], [], []
    per_series_cov = cov.ndim == 3
    for i in range(n):
        cov_i = cov[i] if per_series_cov else cov
        for t1 in range(first_t1, last_t1):
            t0 = t1 - lookback
            val_win = series[i, t0:t1, None]
            cov_win = cov_i[t0:t1]
            xs.append(np.concatenate([val_win, cov_win], axis=-1))
            y1s.append(series[i, t1])
            yhs.append(series[i, t1:t1 + horizon])
            ids.append(i)
            origins.append(t1 - 1)
    return WindowBlock(
        x=np.asarray(xs, dtype=np.float32),
        y1=np.asarray(y1s, dtype=np.float32),
        yh=np.asarray(yhs, dtype=np.float32),
        ids=np.asarray(ids, dtype=np.int64),
        origins=np.asarray(origins, dtype=np.int64),
    )


def generate_panel(
    regime: str,
    seed: int,
    n_seen: int = 64,
    n_unseen: int = 32,
    n_clusters: int = 4,
    total_len: int = 192,
    lookback: int = 16,
    horizon: int = 6,
    period: int = 24,
) -> SyntheticPanel:
    """Generate a leakage-free two-cohort synthetic panel."""
    if n_seen % n_clusters != 0 or n_unseen % n_clusters != 0:
        raise ValueError("n_seen and n_unseen must be divisible by n_clusters")

    rng = np.random.default_rng(seed)
    z_seen, c_seen = _sample_latents(rng, n_seen // n_clusters, n_clusters=n_clusters)
    z_unseen, c_unseen = _sample_latents(rng, n_unseen // n_clusters, n_clusters=n_clusters)
    z_all = np.vstack([z_seen, z_unseen])

    if regime == "periodic_shape":
        y_all, cov, shapes_all = _simulate_periodic(rng, z_all, total_len, period=period)
        shapes_seen = shapes_all[:n_seen]
        shapes_unseen = shapes_all[n_seen:]
    elif regime == "dynamical_response":
        y_all, cov, _ = _simulate_dynamical(rng, z_all, total_len)
        shapes_seen = None
        shapes_unseen = None
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Split edges (strictly disjoint chronological targets; no leakage across splits)
    fit_end = int(round(total_len * 0.5625))   # 108 for T=192
    cal_end = int(round(total_len * 0.6875))   # 132 for T=192
    val_end = int(round(total_len * 0.84375))  # 162 for T=192

    # Standardize strictly on pre-validation history per series
    y_seen = y_all[:n_seen].copy()
    mean_s = y_seen[:, :fit_end].mean(axis=1, keepdims=True)
    std_s = np.maximum(y_seen[:, :fit_end].std(axis=1, keepdims=True), 1e-4)
    y_seen = (y_seen - mean_s) / std_s

    y_unseen = y_all[n_seen:].copy()
    mean_u = y_unseen[:, :cal_end].mean(axis=1, keepdims=True)
    std_u = np.maximum(y_unseen[:, :cal_end].std(axis=1, keepdims=True), 1e-4)
    y_unseen = (y_unseen - mean_u) / std_u

    # Covariates standardized using pre-validation history only (per series when 3D)
    if cov.ndim == 3:
        cov_seen = cov[:n_seen].copy()
        cs_mean = cov_seen[:, :fit_end].mean(axis=1, keepdims=True)
        cs_std = np.maximum(cov_seen[:, :fit_end].std(axis=1, keepdims=True), 1e-4)
        cov_seen = (cov_seen - cs_mean) / cs_std

        cov_unseen = cov[n_seen:].copy()
        cu_mean = cov_unseen[:, :cal_end].mean(axis=1, keepdims=True)
        cu_std = np.maximum(cov_unseen[:, :cal_end].std(axis=1, keepdims=True), 1e-4)
        cov_unseen = (cov_unseen - cu_mean) / cu_std
    else:
        cov_seen = cov.copy()
        cov_unseen = cov.copy()

    # Ensure no target in fit leaks into cal, no target in cal leaks into val, etc.
    seen_blocks = {
        "fit": _build_windows(y_seen, cov_seen, lookback, fit_end, lookback, horizon),
        "cal": _build_windows(y_seen, cov_seen, fit_end, cal_end, lookback, horizon),
        "val": _build_windows(y_seen, cov_seen, cal_end, val_end, lookback, horizon),
        "test": _build_windows(y_seen, cov_seen, val_end, total_len, lookback, horizon),
    }
    unseen_blocks = {
        "prefix": _build_windows(y_unseen, cov_unseen, lookback, cal_end, lookback, horizon),
        "test": _build_windows(y_unseen, cov_unseen, val_end, total_len, lookback, horizon),
    }

    return SyntheticPanel(
        regime=regime,
        seed=seed,
        lookback=lookback,
        horizon=horizon,
        period=period,
        n_seen=n_seen,
        n_unseen=n_unseen,
        z_seen=z_seen,
        z_unseen=z_unseen,
        c_seen=c_seen,
        c_unseen=c_unseen,
        raw_seen=y_seen,
        raw_unseen=y_unseen,
        true_shape_seen=shapes_seen,
        true_shape_unseen=shapes_unseen,
        seen_blocks=seen_blocks,
        unseen_blocks=unseen_blocks,
        split_edges={
            "fit": (lookback, fit_end),
            "cal": (fit_end, cal_end),
            "val": (cal_end, val_end),
            "test": (val_end, total_len),
        },
    )
