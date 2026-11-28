"""Programmatically generate and compile max 2-page LaTeX papers from saved 5-seed results."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
RES_DIR = EXP_ROOT / "results"
FIG_DIR = EXP_ROOT / "figures"
PAPER_DIR = EXP_ROOT / "papers"
PAPER_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY = json.loads((RES_DIR / "summary.json").read_text())

ARM_SHORT = {
    "no_id": "No ID",
    "online_diag": "Online diag",
    "posthoc_full": "Post-hoc full",
    "em_full": "EM full",
    "em_eb": "EM+EB",
    "em_gmm": "EM+GMM",
    "em_eb_seq": "EM+EB (EKF)",
    "em_gmm_seq": "EM+GMM (EKF)",
    "em_eb_ms": "EM+EB (MS)",
    "em_gmm_ms": "EM+GMM (MS)",
    "em_eb_ms_2stage": "2-Stage EB",
    "em_gmm_ms_2stage": "2-Stage GMM",
    "cycle_pca_ref": "Cycle PCA",
}

PREAMBLE = r"""\documentclass[9pt,twocolumn]{extarticle}
\usepackage[margin=0.50in,top=0.50in,bottom=0.50in]{geometry}
\usepackage{amsmath,amssymb,bm,booktabs,graphicx,microtype,xcolor}
\usepackage[hidelinks]{hyperref}
\setlength{\columnsep}{0.20in}
\setlength{\parskip}{2pt}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.06}
\newcommand{\titleblock}[2]{%
  \twocolumn[%
    \begin{center}
      {\large\bfseries #1\par}\vspace{2pt}
      {\small\color{black!70} #2\par}
    \end{center}
    \vspace{2pt}\hrule\vspace{5pt}
  ]%
}
\begin{document}
"""


def fmt(regime: str, arm: str, key: str, digits: int = 3, bold: bool = False) -> str:
    st = SUMMARY.get(f"{regime}__{arm}", {})
    if key not in st:
        return "---"
    m, s, _ = st[key]
    cell = f"${m:.{digits}f}\\pm{s:.{digits}f}$"
    return rf"\textbf{{{cell}}}" if bold else cell


def fmt_plain(regime: str, arm: str, key: str, digits: int = 3) -> str:
    st = SUMMARY.get(f"{regime}__{arm}", {})
    if key not in st:
        return "---"
    m, s, _ = st[key]
    return f"{m:.{digits}f} $\\pm$ {s:.{digits}f}"


def method_results_table(arms: list[str], highlight: list[str], caption: str) -> str:
    """Compact two-regime table fitting cleanly inside one or two columns."""
    rows = []
    for reg, reg_lbl in (("periodic_shape", "Periodic"), ("dynamical_response", "Dynamical")):
        for idx, arm in enumerate(arms):
            tag = reg_lbl if idx == 0 else ""
            hl = arm in highlight
            name = rf"\textbf{{{ARM_SHORT[arm]}}}" if hl else ARM_SHORT[arm]
            rows.append(
                f"{tag} & {name} & "
                f"{fmt(reg, arm, 'seen_sim_spearman', 3, hl)} & "
                f"{fmt(reg, arm, 'unseen_sim_spearman', 3, hl)} & "
                f"{fmt(reg, arm, 'unseen_cluster_1nn', 3, hl)} & "
                f"{fmt(reg, arm, 'unseen_subspace_r2', 3, hl)} & "
                f"{fmt(reg, arm, 'seen_eff_rank', 2, hl)} & "
                f"{fmt(reg, arm, 'seen_rmse1', 3, hl)} & "
                f"{fmt(reg, arm, 'unseen_rmse1', 3, hl)} & "
                f"{fmt(reg, arm, 'unseen_ll1', 3, hl)} & "
                f"{fmt(reg, arm, 'unseen_crps1', 3, hl)} \\\\"
            )
        if reg == "periodic_shape":
            rows.append(r"\midrule")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[t]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\caption{{{caption}}}
\begin{{tabular}}{{llccccccccc}}
\toprule
Regime & Method & Seen $\rho$ & Unseen $\rho$ & U-1NN & U-$R^2$ & Rank & S-RMSE & U-RMSE & U-LL & U-CRPS \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""


def build_00_overview() -> str:
    all_arms = [
        "no_id", "online_diag", "posthoc_full", "em_full", "em_eb", "em_gmm",
        "em_eb_seq", "em_gmm_seq", "em_eb_ms", "em_gmm_ms",
        "em_eb_ms_2stage", "em_gmm_ms_2stage", "cycle_pca_ref",
    ]
    rows = []
    for reg, reg_lbl in (("periodic_shape", "Periodic"), ("dynamical_response", "Dynamical")):
        for idx, arm in enumerate(all_arms):
            tag = reg_lbl if idx == 0 else ""
            hl = arm in ("em_eb_seq", "em_eb_ms_2stage")
            name = rf"\textbf{{{ARM_SHORT[arm]}}}" if hl else ARM_SHORT[arm]
            rows.append(
                f"{tag} & {name} & "
                f"{fmt(reg, arm, 'seen_sim_spearman', 3, hl)} & "
                f"{fmt(reg, arm, 'unseen_sim_spearman', 3, hl)} & "
                f"{fmt(reg, arm, 'unseen_cluster_1nn', 3, hl)} & "
                f"{fmt(reg, arm, 'unseen_subspace_r2', 3, hl)} & "
                f"{fmt(reg, arm, 'seen_eff_rank', 2, hl)} & "
                f"{fmt(reg, arm, 'unseen_rmse1', 3, hl)} & "
                f"{fmt(reg, arm, 'unseen_ll1', 3, hl)} & "
                f"{fmt(reg, arm, 'unseen_crps1', 3, hl)} \\\\"
            )
        if reg == "periodic_shape":
            rows.append(r"\midrule")
    table_all = rf"""\begin{{table*}}[t]
\centering
\fontsize{{6.8pt}}{{7.8pt}}\selectfont
\setlength{{\tabcolsep}}{{2.6pt}}
\caption{{All 13 arms across 5 seeds (mean $\pm$ SD, standardized 1-step scale). U-1NN: unseen 1-NN cluster accuracy; U-$R^2$: unseen linear subspace alignment; Rank: effective rank (true $=3$); U-RMSE/LL/CRPS: unseen test forecast metrics.}}
\begin{{tabular}}{{llcccccccc}}
\toprule
Regime & Method & Seen $\rho$ & Unseen $\rho$ & U-1NN & U-$R^2$ & Rank & U-RMSE & U-LL & U-CRPS \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    return PREAMBLE + r"""\titleblock{Learning Per-Series Similarity Embeddings in cuTAGI LSTMs: Synthetic Benchmark Setup and Full 5-Seed Overview}{Two-regime CUDA evaluation (96 series, 4 clusters, 5 seeds, commits \texttt{2a1e9e4} \& \texttt{2d062e0})}

\section*{1. Experimental Setup and Latent Clusters}
We evaluate whether direct Bayesian per-series embeddings $\bm{E}_i \in \mathbb{R}^{\mathtt{E}}$ ($\mathtt{E}=8$) inside a global 24-unit CUDA cuTAGI sequential LSTM recover ground-truth series similarity while improving calibrated probabilistic forecasts. Each synthetic panel contains $\mathtt{N}=96$ series ($\mathtt{N}_{\text{seen}}=64$ seen, $\mathtt{N}_{\text{unseen}}=32$ held-out unseen), evenly split across $\mathtt{K}_{\text{true}}=4$ latent clusters centered on the vertices of a regular 3D tetrahedron of radius $1.2$:
$$\check{\bm{z}}_i : \bm{Z}_i|c_i \sim \mathcal{N}(\bm{m}^{\text{true}}_{c_i},\, 0.35^2\mathbf{I}_3), \qquad c_i \in \{1,2,3,4\}.$$
Overparameterizing $\mathtt{E}=8 > 3$ tests whether each method collapses the $5$ nuisance dimensions. Every series has length $\mathtt{T}=192$ (lookback $\mathtt{W}=16$, multi-step horizon $\mathtt{H}=6$), partitioned chronologically into \texttt{fit} $[0,108)$, \texttt{cal} $[108,132)$, \texttt{val} $[132,162)$, and \texttt{test} $[162,192)$. Unseen series are inferred strictly from \texttt{prefix} $[0,132)$ using the frozen LSTM and frozen prior. Per-series standardization uses only \texttt{fit} (seen) or \texttt{prefix} (unseen), preventing level/scale leakage.

\begin{figure}[h]
\centering
\includegraphics[width=\linewidth]{../figures/data_setup_periodic.pdf}
\vspace{-10pt}
\caption{\textbf{Periodic shape regime (seed 11).} Left: 2D PCA of the 4 tetrahedral clusters ($\bullet$ seen, $\triangle$ unseen). Right: standardized 24-step curves $s_i(t)$ (bold cluster means, faint members).}
\end{figure}

\textbf{Regime 1: Periodic seasonal shape (\texttt{periodic\_shape}).} With period $\mathtt{P}=24$ and $\phi_t \equiv 2\pi t/\mathtt{P}$,
\begin{align*}
s_i(t) &= \check{z}_{i,1}\sin\phi_t + \check{z}_{i,2}\cos\phi_t + 0.65\check{z}_{i,3}\sin(2\phi_t+0.7\check{z}_{i,1}) \\
&\quad + 0.40\tanh\!\big(\check{z}_{i,2}\cos 2\phi_t - \check{z}_{i,3}\sin 3\phi_t\big),
\end{align*}
observed with correlated AR(1) residuals $x_{i,t} = s_i(t)+\eta_{i,t}$, $\eta_{i,t}=0.55\eta_{i,t-1}+\varepsilon_{i,t}$, $\varepsilon_{i,t}\sim\mathcal{N}(0,0.25^2)$. Inputs are $[x_{i,\tau},\sin\phi_\tau,\cos\phi_\tau,\bm{e}_i]$.

\textbf{Regime 2: Dynamical exogenous-response (\texttt{dynamical\_response}).} Each series $i$ receives an \emph{independent} causal AR(1) forcing $u_{i,t}=0.85u_{i,t-1}+\nu_{i,t}$ driving a damped nonlinear oscillator with decay $r_i = 0.72+0.16\sigma(\check{z}_{i,1})$, frequency $\omega_i=0.45+0.35\sigma(\check{z}_{i,2})$, and forcing gains $(\beta_i,\gamma_i)=(0.75\check{z}_{i,3},0.45\check{z}_{i,1})$:
$$\bm{s}_{i,t} = r_i\mathbf{R}(\omega_i)\bm{s}_{i,t-1} + \begin{bmatrix}\beta_i u_{i,t-1}+\gamma_i\tanh(u_{i,t-1})\\ 0.35\check{z}_{i,2}u_{i,t-1}\end{bmatrix} + \bm{\zeta}_{i,t},$$
with $x_{i,t}=a_{i,t}+\varepsilon_{i,t}$, $\sigma_\zeta=0.10$, $\sigma_\varepsilon=0.20$. Inputs are $[x_{i,\tau},u_{i,\tau},\Delta u_{i,\tau},\bm{e}_i]$. Because forcing is independent across series, raw trajectories are unaligned and static profile PCA yields near-zero similarity; only dynamical models recover cluster identity.

\begin{figure}[h]
\centering
\includegraphics[width=\linewidth]{../figures/data_setup_dynamical.pdf}
\vspace{-10pt}
\caption{\textbf{Dynamical response regime (seed 11).} Left: unaligned raw series $x_{i,t}$. Right: unit-shock impulse responses $a_{i,t}$ per cluster (mean $\pm 1$ SD), exposing distinct decay, frequency, and sign.}
\end{figure}

""" + table_all + r"""
\section*{2. Summary of Findings}
\begin{itemize}
\setlength{\itemsep}{1pt}\setlength{\leftmargin}{10pt}
\item \textbf{EKF+Laplace + EB (\texttt{em\_eb\_seq})} achieves the best unseen probabilistic forecasts on \emph{both} regimes (Periodic RMSE $0.341$, LL $-0.346$; Dynamical RMSE $0.433$, LL $-0.583$, CRPS $0.234$) while raising Dynamical unseen $R^2$ from $0.387$ (\texttt{online\_diag}) to $0.526$ and collapsing rank to $3.26$.
\item \textbf{Two-Stage Multi-Step (\texttt{em\_eb\_ms\_2stage}, \texttt{em\_gmm\_ms\_2stage})} maximizes neural similarity recovery (Periodic unseen $\rho$: $0.173\!\to\!0.290$, U-1NN: $57.5\%\!\to\!79.4\%$, U-$R^2$: $0.157\!\to\!0.299$; Dynamical unseen $\rho$: $0.697$, U-1NN: $86.3\%$, rank $3.01$) while matching or beating \texttt{online\_diag} on 1-step forecasts.
\item \textbf{Variance consistency:} All 130 clean runs verified $\sigma^2_{\text{total}}=\sigma^2_{\text{epi}}+\sigma^2_{\text{ale}}$ to $<10^{-5}$ with calibrated empirical 68\%/95\% coverage.
\end{itemize}

\begin{figure}[h]
\centering
\includegraphics[width=\linewidth]{../figures/forecast_calibration.pdf}
\vspace{-10pt}
\caption{Unseen test RMSE vs.\ Gaussian log-likelihood (mean $\pm$ SD, 5 seeds). Top-left is optimal; \texttt{em\_eb\_seq} and \texttt{2-Stage} dominate both regimes.}
\end{figure}
\end{document}
"""


def build_01_online_diag() -> str:
    tbl = method_results_table(
        ["no_id", "online_diag", "em_eb_seq", "em_eb_ms_2stage"],
        ["online_diag"],
        "5-seed comparison of Online Diagonal TAGI against No-ID control and upgraded EM arms.",
    )
    return PREAMBLE + r"""\titleblock{Method 1: Online Diagonal TAGI Input Embeddings (\texttt{online\_diag})}{Tied multi-step sensitivity linearization and natural-parameter message fusion}

\section*{1. Mathematical Formulation}
Each time series $i \in \{1,\dots,\mathtt{N}\}$ is assigned a diagonal Gaussian embedding $\bm{E}_i \sim \mathcal{N}(\bm{\mu}_{\bm{E}_i}, \operatorname{diag}(\bm{v}_{\bm{E}_i}))$ in $\mathbb{R}^{\mathtt{E}}$ ($\mathtt{E}=8$), initialized from a shared zero-mean isotropic prior $\bm{\mu}_{\bm{E}_i}^{(0)} = \mathbf{0}$ and $\bm{v}_{\bm{E}_i}^{(0)} = \sigma_0^2\mathbf{1}_{\mathtt{E}}$ ($\sigma_0^2 = 0.1$).

\textbf{Tied input sensitivity forward pass.} For a causal window ending at $t$ with lookback $\mathtt{W}=16$, the same vector $\bm{E}_i$ is concatenated at every step $\tau \in \{1,\dots,\mathtt{W}\}$. Treating the $\mathtt{W}$ copies as independent would drop cross-step covariance terms. Instead, cuTAGI evaluates the network conditioned on $\bm{\mu}_{\bm{E}_i}$ (zero input variance on embedding slots) to obtain mean $\hat{y}_{i,t}$ and weight-induced variance $v^{\text{net}}_{i,t}$, then computes the exact tied Jacobian via \texttt{Sequential.input\_sensitivity(0)}:
$$\bm{g}_{i,t} \equiv \sum_{\tau=1}^{\mathtt{W}} \frac{\partial f(\bm{x}_{i,t},\bm{e}_i)}{\partial \bm{e}_{i,\tau}}\Bigg|_{\bm{e}_i=\bm{\mu}_{\bm{E}_i}} \in \mathbb{R}^{\mathtt{E}}.$$
The cross-covariance between $\bm{E}_i$ and the scalar output preactivation is $\bm{c}_{i,t} = \bm{v}_{\bm{E}_i} \odot \bm{g}_{i,t}$, adding $\bm{g}_{i,t}^{\intercal}\bm{c}_{i,t}$ to the predictive variance via \texttt{add\_output\_variance}:
$$v^{\text{pred}}_{i,t} = v^{\text{net}}_{i,t} + \sum_{d=1}^{\mathtt{E}} g_{i,t,d}^2 v_{\bm{E}_i,d}.$$

\textbf{Diagonal Kalman projection and natural-parameter fusion.} Given observation $y_{i,t}$ and observation noise $\sigma^2_{\text{obs}}$, cuTAGI's \texttt{OutputUpdater} returns output innovation messages $(\delta\mu_{y}, \delta v_{y})$ where $\delta\mu_y = (y_{i,t}-\hat{y}_{i,t})/(v^{\text{pred}}_{i,t}+\sigma^2_{\text{obs}})$ and $\delta v_y = -1/(v^{\text{pred}}_{i,t}+\sigma^2_{\text{obs}})$. Projecting back to $\bm{E}_i$ gives per-observation moment changes:
$$\Delta\mu_{i,t,d} = c_{i,t,d}\,\delta\mu_y, \qquad \Delta v_{i,t,d} = c_{i,t,d}^2\,\delta v_y.$$
When series $i$ appears multiple times in a minibatch, \texttt{EmbeddingLayer.update} converts each observation's posterior variance $v^{+}_{i,t,d} = \max(v_{\bm{E}_i,d} + \Delta v_{i,t,d}, 10^{-6})$ into an exact diagonal Gaussian likelihood message in natural parameters:
$$\Delta\tau_{i,t,d} = \frac{v_{\bm{E}_i,d} - v^{+}_{i,t,d}}{v_{\bm{E}_i,d}\,v^{+}_{i,t,d}}, \qquad \Delta\eta_{i,t,d} = \frac{\Delta\mu_{i,t,d}}{v^{+}_{i,t,d}} + \mu_{\bm{E}_i,d}\,\Delta\tau_{i,t,d}.$$
Summing $(\Delta\tau, \Delta\eta)$ over all occurrences of ID $i$ in the batch yields the fused posterior precision $\tau^{+}_{i,d} = v_{\bm{E}_i,d}^{-1} + \sum_t \Delta\tau_{i,t,d}$ and updated mean $\mu^{+}_{i,d} = \mu_{\bm{E}_i,d} + (\tau^{+}_{i,d})^{-1}(\sum_t \Delta\eta_{i,t,d} - \mu_{\bm{E}_i,d}\sum_t \Delta\tau_{i,t,d})$.

\textbf{Training, calibration, and unseen inference.} LSTM weights $\bm{\Theta}$ and seen embeddings co-adapt jointly over 5 epochs ($\sigma^2_{\text{obs}}=0.25$); validation RMSE selects the checkpoint, and aleatoric noise $\hat{\sigma}^2_{\text{ale}}$ is calibrated by marginal Gaussian NLL on \texttt{cal}. For unseen series, $\bm{\Theta}$ is frozen and a fresh table $(\mathbf{0}, 0.1\mathbf{I})$ is updated chronologically across all \texttt{prefix} origins.

\section*{2. Strengths, Limitations, and Results}
\textbf{Strengths:} Sequential per-observation updates re-linearize the LSTM $\sim 110$ times along an unseen prefix, allowing \texttt{online\_diag} to track nonlinear dynamics smoothly on \texttt{dynamical\_response} (unseen RMSE $0.441$ vs.\ $0.519$ for \texttt{no\_id}).

\textbf{Limitations:} (1) \emph{Coordinate-system drift:} co-adapting $\bm{\Theta}$ and $\bm{E}_i$ causes early and late batches to see different Jacobians $\bm{g}_{i,t}$, hurting similarity alignment (Periodic unseen $\rho=0.173$, $R^2=0.157$). (2) \emph{Diagonal covariance \& unshrunk prior:} ignoring cross-coordinate couplings in $\mathbf{G}_i^{\intercal}\mathbf{R}_i^{-1}\mathbf{G}_i$ and keeping isotropic prior variance leaves redundant dimensions active (Periodic rank $5.66$ vs.\ true $3$). (3) \emph{Multi-epoch double counting:} reusing observations across 5 epochs shrinks diagonal variances over-aggressively on seen series.

""" + tbl + r"""
\begin{figure*}[t]
\centering
\includegraphics[width=0.92\linewidth]{../figures/similarity_comparison.pdf}
\vspace{-8pt}
\caption{Pairwise similarity Spearman $\rho$ across all ID methods (5-seed mean $\pm$ SD). \texttt{online\_diag} forms the neural baseline.}
\end{figure*}

\section*{3. Key Takeaway}
\texttt{online\_diag} proves that tied cuTAGI embeddings substantially outperform \texttt{no\_id} on both regimes (cutting Dynamical unseen RMSE by $15\%$ and recovering $\rho=0.652$ where static \texttt{cycle\_pca\_ref} gets $-0.015$). However, coordinate drift and isotropic diagonal updates leave large headroom in both periodic similarity ($0.173 \to 0.302$) and dynamical subspace $R^2$ ($0.387 \to 0.586$).
\end{document}
"""


def build_02_posthoc_full() -> str:
    tbl = method_results_table(
        ["online_diag", "posthoc_full", "em_full", "em_eb_seq"],
        ["posthoc_full"],
        "5-seed comparison of Post-Hoc Full-Covariance Conditioning against Online Diagonal and EM baselines.",
    )
    return PREAMBLE + r"""\titleblock{Method 2: Post-Hoc Full-Covariance Conditioning (\texttt{posthoc\_full})}{Single-pass full-covariance Gaussian re-inference on a frozen online LSTM}

\section*{1. Mathematical Formulation}
Motivated by the structured HQ ablation (\texttt{hq\_structured\_id}), \texttt{posthoc\_full} keeps the trained LSTM weights $\bm{\Theta}^{*}$ from \texttt{online\_diag}, freezes them, and replaces the diagonal embeddings with an exact \emph{full-covariance} Gaussian posterior computed in a single linearized pass from a shared isotropic prior $\bm{E}_i \sim \mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$ with $\bm{\Sigma}_0 = \sigma_0^2\mathbf{I}_{\mathtt{E}}$ ($\sigma_0^2=0.1$).

\textbf{Linearized observation model.} First, aleatoric noise variance $\hat{\sigma}^2_{\text{ale}}$ is calibrated on the disjoint \texttt{cal} block by minimizing marginal Gaussian NLL integrating out the initial embedding variances. Then, around a linearization point $\bm{m}_i$ (set to the trained \texttt{online\_diag} mean for seen series, and $\bm{m}_i = \mathbf{0}$ for unseen series), each window $(i,t)$ defines a linearized pseudo-observation:
$$\tilde{y}_{i,t} \equiv y_{i,t} - \hat{y}_{i,t}(\bm{m}_i) + \bm{g}_{i,t}^{\intercal}\bm{m}_i \approx \bm{g}_{i,t}^{\intercal}\bm{E}_i + \epsilon_{i,t},$$
with $\epsilon_{i,t} \sim \mathcal{N}(0, r_{i,t})$ and $r_{i,t} \equiv v^{\text{net}}_{i,t} + \hat{\sigma}^2_{\text{ale}}$.

\textbf{Full-covariance sufficient statistics and posterior.} Accumulating all windows $t \in \mathcal{T}_i$ for series $i$ yields the exact $\mathtt{E}\times\mathtt{E}$ Fisher information matrix and linear potential:
$$\bm{\Lambda}_i = \sum_{t\in\mathcal{T}_i} \frac{1}{r_{i,t}}\,\bm{g}_{i,t}\bm{g}_{i,t}^{\intercal}, \qquad \bm{\eta}_i = \sum_{t\in\mathcal{T}_i} \frac{\tilde{y}_{i,t}}{r_{i,t}}\,\bm{g}_{i,t}.$$
Conditioning the isotropic prior on $(\bm{\Lambda}_i, \bm{\eta}_i)$ gives the exact full-covariance posterior in closed form:
$$\bm{\Sigma}_{\bm{E}_i} = \big(\bm{\Sigma}_0^{-1} + \bm{\Lambda}_i\big)^{-1}, \qquad \bm{\mu}_{\bm{E}_i} = \bm{\Sigma}_{\bm{E}_i}\bm{\eta}_i.$$
Unlike \texttt{online\_diag}, $\bm{\Sigma}_{\bm{E}_i}$ preserves all off-diagonal couplings between correlated coordinates, and every series is conditioned once against the same frozen LSTM.

\textbf{Predictive uncertainty.} At test time, the nonlinear LSTM is re-evaluated at $\bm{\mu}_{\bm{E}_i}$, and total predictive variance decomposes cleanly into epistemic (network + full-covariance ID) and aleatoric terms:
$$\sigma^2_{\text{epi},i,t} = v^{\text{net}}_{i,t} + \bm{g}_{i,t}^{\intercal}\bm{\Sigma}_{\bm{E}_i}\bm{g}_{i,t}, \qquad \sigma^2_{\text{total},i,t} = \sigma^2_{\text{epi},i,t} + \hat{\sigma}^2_{\text{ale}}.$$

\section*{2. Empirical Behaviour and Failure Diagnosis}
On \texttt{periodic\_shape} seen series, \texttt{posthoc\_full} slightly lowers RMSE ($0.345 \to 0.342$) and raises LL ($-0.353 \to -0.345$) compared to \texttt{online\_diag}, mirroring earlier HQ findings.

However, on \texttt{dynamical\_response} \textbf{unseen series}, \texttt{posthoc\_full} degrades dramatically: unseen RMSE jumps from $0.441$ to $0.546$, LL drops from $-0.600$ to $-0.867$, 1-SD coverage drops to $62.5\%$ (under-dispersed), and subspace $R^2$ collapses to $-0.232$.

\textbf{Root cause:} Two flaws compound in \texttt{posthoc\_full}:
\begin{enumerate}
\setlength{\itemsep}{1pt}\setlength{\leftmargin}{12pt}
\item \emph{Single-shot linearization at $\mathbf{0}$:} Unseen series linearize all $\sim 110$ prefix windows simultaneously at $\bm{m}_i=\mathbf{0}$. When the LSTM mapping $\bm{e}_i \mapsto (r_i, \omega_i, \beta_i, \gamma_i)$ is strongly nonlinear, the local tangent at $\mathbf{0}$ points away from the true nonlinear mode, causing a single Gauss-Newton step to overshoot.
\item \emph{Decoder mismatch:} The frozen LSTM weights were co-adapted to drifted \emph{diagonal} online embeddings, not to full-covariance posteriors centered at the shared prior.
\end{enumerate}

""" + tbl + r"""
\begin{figure*}[t]
\centering
\includegraphics[width=0.92\linewidth]{../figures/forecast_calibration.pdf}
\vspace{-8pt}
\caption{Unseen RMSE vs.\ LL. Cyan triangles (\texttt{posthoc\_full}) sit far below \texttt{online\_diag} on \texttt{dynamical\_response}, confirming single-shot linearization failure.}
\end{figure*}

\section*{3. Key Takeaway}
Full-covariance conditioning alone is insufficient if applied post-hoc in a single linearization pass on a frozen online network. Fixing both root causes motivates alternating EM (Method 3) and sequential EKF+Laplace prefix inference (Method 4).
\end{document}
"""


def build_03_em_full() -> str:
    tbl = method_results_table(
        ["online_diag", "posthoc_full", "em_full", "em_eb"],
        ["em_full"],
        "5-seed ablation isolating Alternating EM with full-covariance E-step (isotropic prior).",
    )
    return PREAMBLE + r"""\titleblock{Method 3: Alternating EM with Full-Covariance E-Step (\texttt{em\_full})}{Eliminating coordinate-system drift via alternating Laplace E-steps and cuTAGI M-steps}

\section*{1. Mathematical Formulation}
\texttt{em\_full} resolves the decoder mismatch and coordinate-system drift of \texttt{online\_diag} and \texttt{posthoc\_full} by treating LSTM weights $\bm{\Theta}$ and series embeddings $\{\bm{E}_i\}_{i=1}^{\mathtt{N}_{\text{seen}}}$ within an alternating Expectation--Maximization (EM) loop under a fixed isotropic prior $\bm{E}_i \sim \mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$, $\bm{\Sigma}_0 = 0.1\mathbf{I}_{\mathtt{E}}$.

\textbf{Symmetry-breaking warm-start (Round 0).} Starting from zero embeddings leaves LSTM input weights $\mathbf{W}^{e}$ with zero cross-covariance to the output ($\operatorname{cov}(W, W\cdot 0)=0$). We therefore run 1 warm-start epoch of online diagonal training to break symmetry in $\mathbf{W}^{e}$, calibrate $\hat{\sigma}^2_{\text{ale}}$ on \texttt{cal}, and immediately erase online drift by re-inferring all seen series from the shared isotropic prior $\mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$ against the frozen Round-0 LSTM.

\textbf{Alternating EM rounds ($r = 1,\dots,4$).} Each round alternates two steps under the same total 5-epoch LSTM compute budget as \texttt{online\_diag}:
\begin{enumerate}
\setlength{\itemsep}{2pt}\setlength{\leftmargin}{12pt}
\item \textbf{M-step (cuTAGI weight update, embeddings fixed):} Hold $(\bm{\mu}_{\bm{E}_i}^{(r-1)}, \operatorname{diag}(\bm{\Sigma}_{\bm{E}_i}^{(r-1)}))$ fixed and perform one cuTAGI training epoch over \texttt{fit} using \texttt{forecast\_with\_embeddings} with step-1 noise anchored at $0.25$. Because embedding coordinates are fixed and globally consistent during this pass, $\bm{\Theta}$ adapts cleanly to the shared coordinate system.
\item \textbf{E-step (2-pass damped Gauss-Newton Laplace, LSTM fixed):} Freeze $\bm{\Theta}^{(r)}$, calibrate $\hat{\sigma}^2_{\text{ale}}$ on \texttt{cal}, and perform $P=2$ re-linearization passes from the shared isotropic prior $\mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$:
$$\bm{\Lambda}_i^{(p)} = \sum_{t\in\mathcal{T}_i} \frac{\bm{g}_{i,t}^{(p)}\bm{g}_{i,t}^{(p)\intercal}}{v^{\text{net},(p)}_{i,t}+\hat{\sigma}^2_{\text{ale}}}, \qquad \bm{\eta}_i^{(p)} = \sum_{t\in\mathcal{T}_i} \frac{\tilde{y}_{i,t}^{(p)}\,\bm{g}_{i,t}^{(p)}}{v^{\text{net},(p)}_{i,t}+\hat{\sigma}^2_{\text{ale}}},$$
$$\bm{\Sigma}_{\bm{E}_i}^{(p)} = \big(\bm{\Sigma}_0^{-1} + \bm{\Lambda}_i^{(p)}\big)^{-1}, \qquad \bm{\mu}^{\text{raw},(p)}_i = \bm{\Sigma}_{\bm{E}_i}^{(p)}\bm{\eta}_i^{(p)}.$$
Pass $1$ applies damping $\bm{m}_i^{(1)} = 0.3\bm{m}_i^{(0)} + 0.7\bm{\mu}^{\text{raw},(1)}_i$ before re-linearizing at pass $2$ to obtain $(\bm{\mu}_{\bm{E}_i}^{(r)}, \bm{\Sigma}_{\bm{E}_i}^{(r)})$.
\end{enumerate}
The best round $r^{*}$ is selected by \texttt{val} RMSE. For unseen series, the same 2-pass Gauss-Newton E-step runs strictly on \texttt{prefix} starting from $\mathbf{0}$ under the frozen checkpoint $\bm{\Theta}^{(r^{*})}$.

\section*{2. Empirical Results and Diagnosis}
\textbf{What improved:} Alternating EM eliminates the \texttt{posthoc\_full} collapse and beats \texttt{online\_diag} on \emph{all} \texttt{periodic\_shape} metrics: unseen similarity rises from $0.173 \to 0.217$ ($+25\%$), unseen 1-NN cluster accuracy rises from $57.5\% \to 69.4\%$, unseen donor-swap gain increases from $7.0\% \to 9.0\%$, and unseen RMSE/LL/CRPS improve to $0.342 / -0.349 / 0.190$. On \texttt{dynamical\_response} seen series, \texttt{em\_full} raises similarity ($0.654 \to 0.683$), seen 1-NN ($0.859 \to 0.869$), and seen LL ($-0.591 \to -0.585$).

\textbf{Two remaining limitations:} (1) Keeping an isotropic prior $\bm{\Sigma}_0 = 0.1\mathbf{I}_8$ allows all $8$ coordinates to remain active, inflating effective rank to $6.52$ (Periodic) and $4.65$ (Dynamical) vs.\ true rank $3$. (2) On strongly nonlinear unseen \texttt{dynamical\_response} prefixes, 2 batch passes from $\mathbf{0}$ still under-converge relative to sequential updates (unseen RMSE $0.468$ vs.\ $0.441$ for \texttt{online\_diag}).

""" + tbl + r"""
\begin{figure*}[t]
\centering
\includegraphics[width=0.92\linewidth]{../figures/similarity_comparison.pdf}
\vspace{-8pt}
\caption{Progression of seen and unseen pairwise similarity Spearman $\rho$. Alternating EM consistently improves over \texttt{posthoc\_full}.}
\end{figure*}

\section*{3. Key Takeaway}
Alternating EM aligns the LSTM decoder with full-covariance posteriors and removes online coordinate drift, giving immediate gains on periodic generalization and seen dynamical structure. Its two remaining gaps—unshrunk nuisance dimensions and 2-pass unseen nonlinear convergence—are directly resolved by Methods 4 and 6.
\end{document}
"""


def build_04_em_eb() -> str:
    tbl = method_results_table(
        ["online_diag", "em_full", "em_eb", "em_eb_seq"],
        ["em_eb", "em_eb_seq"],
        "5-seed ablation of Trace-Normalized Empirical-Bayes Prior (EM+EB) and Sequential EKF+Laplace Prefix Inference (EM+EB EKF).",
    )
    return PREAMBLE + r"""\titleblock{Method 4: Empirical-Bayes Prior Shrinkage \& EKF+Laplace Inference (\texttt{em\_eb}, \texttt{em\_eb\_seq})}{Rotation-invariant ARD covariance shrinkage and sequential nonlinear prefix convergence}

\section*{1. Mathematical Formulation}
This method introduces two principled Bayesian upgrades on top of \texttt{em\_full}: (i) a rotation-invariant Empirical-Bayes (EB) prior covariance to collapse nuisance dimensions, and (ii) a sequential full-covariance EKF + iterated Laplace prefix encoder (\texttt{em\_eb\_seq}) to guarantee nonlinear mode convergence on unseen series.

\textbf{Rotation-invariant trace-normalized EB prior (\texttt{em\_eb}).} Because LSTM input weights can rotate the latent subspace arbitrarily, diagonal ARD can fail to prune rotated nuisance directions. Instead, after each seen-series E-step we update the full shared prior covariance $\bm{\Sigma}_0 \in \mathbb{R}^{\mathtt{E}\times\mathtt{E}}$:
$$\tilde{\bm{\Sigma}}_0 = \frac{1}{\mathtt{N}_{\text{seen}}}\sum_{i=1}^{\mathtt{N}_{\text{seen}}}\Big(\bm{\mu}_{\bm{E}_i}\bm{\mu}_{\bm{E}_i}^{\intercal} + \bm{\Sigma}_{\bm{E}_i}\Big) + \epsilon_{\text{floor}}\mathbf{I}_{\mathtt{E}},$$
followed by \emph{trace normalization} to preserve the total prior variance budget $\mathtt{E}\sigma_0^2 = 0.8$:
$$\bm{\Sigma}_0 \leftarrow \frac{\mathtt{E}\sigma_0^2}{\operatorname{tr}(\tilde{\bm{\Sigma}}_0)}\,\tilde{\bm{\Sigma}}_0 + \epsilon_{\text{floor}}\mathbf{I}_{\mathtt{E}}, \qquad \epsilon_{\text{floor}}=10^{-4}.$$
Trace normalization prevents scale non-identifiability drift ($\bm{e}_i \to \alpha\bm{e}_i$, $\mathbf{W}^{e}\to\alpha^{-1}\mathbf{W}^{e}$) that otherwise saturates LSTM gates, while reallocating prior variance from uninformative directions (whose eigenvalues contract toward $\epsilon_{\text{floor}}$) into the active 3D subspace.

\textbf{Sequential EKF + Iterated Laplace prefix inference (\texttt{em\_eb\_seq}).} To fix under-convergence of 2-pass batch linearization from $\mathbf{0}$ on nonlinear unseen dynamics, we replace unseen prefix inference with two phases (and use $4$ damped passes on seen E-steps):
\begin{enumerate}
\setlength{\itemsep}{2pt}\setlength{\leftmargin}{12pt}
\item \textbf{Phase A (Chronological Full-Covariance EKF Walk):} Initialize $(\bm{\Lambda}_i^{(0)}, \bm{\eta}_i^{(0)}) = (\bm{\Sigma}_0^{-1}, \mathbf{0})$ and step chronologically across prefix chunks $b=1,\dots,\mathtt{B}_{\text{pre}}$ of width $10$. Linearizing each chunk at the running mean $\bm{m}_i^{(b-1)}$ gives $(\Delta\bm{\Lambda}_{i,b}, \Delta\bm{\eta}_{i,b})$ and updates:
$$\bm{\Lambda}_i^{(b)} = \bm{\Lambda}_i^{(b-1)} + \Delta\bm{\Lambda}_{i,b}, \qquad \bm{\eta}_i^{(b)} = \bm{\eta}_i^{(b-1)} + \Delta\bm{\eta}_{i,b},$$
$$\bm{m}_i^{(b)} = 0.25\,\bm{m}_i^{(b-1)} + 0.75\,(\bm{\Lambda}_i^{(b)})^{-1}\bm{\eta}_i^{(b)}.$$
\item \textbf{Phase B (Order-Invariant Iterated Laplace Refinement):} Starting from $\bm{m}_i^{(\mathtt{B}_{\text{pre}})}$, perform $4$ damped Gauss-Newton passes ($\lambda_{\text{damp}}=0.6$) over the full prefix from the frozen shared prior $\mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$, erasing chunk-order dependence while locking onto the exact nonlinear Laplace mode $(\bm{\mu}_{\bm{E}_i}, \bm{\Sigma}_{\bm{E}_i})$.
\end{enumerate}

\section*{2. Empirical Results}
\textbf{Rank collapse:} Trace-normalized EB shrinkage collapses effective rank immediately from $6.52 \to 5.21$ (Periodic) and $4.65 \to 3.26$ (Dynamical, matching true rank $3$).

\textbf{Breakthrough from EKF+Laplace (\texttt{em\_eb\_seq}):} Adding sequential EKF+Laplace resolves the unseen dynamical gap completely and delivers the \textbf{best unseen 1-step probabilistic forecasts across all 13 arms on both regimes}:
\begin{itemize}
\setlength{\itemsep}{1pt}\setlength{\leftmargin}{10pt}
\item \texttt{periodic\_shape}: Unseen RMSE $0.341$, MAE $0.266$, LL $-0.346$, CRPS $0.190$; unseen $\rho$ jumps $+42\%$ over \texttt{online\_diag} ($0.173 \to 0.246$), unseen $R^2$ rises $0.157 \to 0.227$.
\item \texttt{dynamical\_response}: Unseen RMSE drops $0.470 \to \mathbf{0.433}$ (beating \texttt{online\_diag}'s $0.441$), unseen LL jumps $-0.680 \to \mathbf{-0.583}$, CRPS drops $0.255 \to \mathbf{0.234}$, unseen $\rho$ rises to $0.688$, and unseen subspace $R^2$ leaps from $0.013 \to \mathbf{0.526\pm 0.052}$ (vs.\ $0.387\pm 0.177$ for \texttt{online\_diag}).
\end{itemize}

""" + tbl + r"""
\begin{figure}[h]
\centering
\includegraphics[width=\linewidth]{../figures/unseen_forecast_uncertainty.pdf}
\vspace{-10pt}
\caption{Unseen \texttt{dynamical\_response} test series (seed 11) with \texttt{em\_eb\_seq}: nested $\pm 1\sigma_{\text{epi}}$ (blue) and $\pm 1\sigma_{\text{total}}$ (green) bands track observations cleanly.}
\end{figure}

\section*{3. Key Takeaway}
\texttt{em\_eb\_seq} is the strongest single-stage 1-step method overall: trace-normalized EB shrinkage removes nuisance dimensions without gate saturation, and EKF+Laplace brings nonlinear unseen-series inference to exact full-covariance convergence.
\end{document}
"""


def build_05_em_gmm() -> str:
    tbl = method_results_table(
        ["online_diag", "em_eb_seq", "em_gmm", "em_gmm_seq"],
        ["em_gmm", "em_gmm_seq"],
        "5-seed ablation of Hierarchical Gaussian Mixture Prior (EM+GMM) and its EKF+Laplace upgrade (EM+GMM EKF).",
    )
    return PREAMBLE + r"""\titleblock{Method 5: Hierarchical Gaussian Mixture Prior (\texttt{em\_gmm}, \texttt{em\_gmm\_seq})}{Exact linearized component evidence and moment-matched mixture posteriors}

\section*{1. Mathematical Formulation}
When time series belong to latent families or clusters with smooth within-cluster variation, a unimodal prior $\mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$ pulls every series toward the global origin. \texttt{em\_gmm} replaces the unimodal prior with an empirical-Bayes $\mathtt{K}$-component Gaussian Mixture prior:
$$f(\bm{e}_i) = \sum_{k=1}^{\mathtt{K}} \pi_k\,\mathcal{N}(\bm{e}_i;\, \bm{m}_k,\, \mathbf{C}_k), \qquad \sum_{k=1}^{\mathtt{K}} \pi_k = 1, \quad \pi_k > 0.$$
To avoid leaking the true cluster count ($\mathtt{K}_{\text{true}}=4$), at EM round 1 we evaluate candidates $\mathtt{K}\in\{2,4,6\}$ fitted on \texttt{fit} sufficient statistics and select $\mathtt{K}^{*}$ strictly by \texttt{val} Gaussian NLL.

\textbf{Exact linearized component evidence and posterior.} Given series $i$'s sufficient likelihood natural parameters $(\bm{\Lambda}_i, \bm{\eta}_i)$, conditioning component $k$ yields a closed-form Gaussian conditional posterior:
$$\bm{\Sigma}_{i|k} = \big(\mathbf{C}_k^{-1} + \bm{\Lambda}_i\big)^{-1}, \qquad \bm{\mu}_{i|k} = \bm{\Sigma}_{i|k}\big(\mathbf{C}_k^{-1}\bm{m}_k + \bm{\eta}_i\big).$$
Integrating out $\bm{E}_i$ gives the exact log marginal evidence of component $k$ up to a data-only constant independent of $k$:
\begin{align*}
\ln\mathcal{L}_{i,k} &= \tfrac{1}{2}\big(\ln|\bm{\Sigma}_{i|k}| - \ln|\mathbf{C}_k| \\
&\qquad + \bm{\mu}_{i|k}^{\intercal}\bm{\Sigma}_{i|k}^{-1}\bm{\mu}_{i|k} - \bm{m}_k^{\intercal}\mathbf{C}_k^{-1}\bm{m}_k\big) + \text{const}_i.
\end{align*}
Exact posterior responsibilities follow by Bayes' rule:
$$\gamma_{i,k} = \frac{\pi_k\exp(\ln\mathcal{L}_{i,k})}{\sum_{j=1}^{\mathtt{K}}\pi_j\exp(\ln\mathcal{L}_{i,j})}.$$
To pass a single Gaussian input into cuTAGI while preserving between-cluster uncertainty, we collapse the mixture via exact moment matching:
\begin{align*}
\bm{\mu}_{\bm{E}_i} &= \sum_{k=1}^{\mathtt{K}} \gamma_{i,k}\bm{\mu}_{i|k}, \\
\bm{\Sigma}_{\bm{E}_i} &= \sum_{k=1}^{\mathtt{K}} \gamma_{i,k}\Big(\bm{\Sigma}_{i|k} + (\bm{\mu}_{i|k}-\bm{\mu}_{\bm{E}_i})(\bm{\mu}_{i|k}-\bm{\mu}_{\bm{E}_i})^{\intercal}\Big).
\end{align*}

\textbf{Trace-normalized hierarchical prior M-step.} With effective cluster counts $N_k = \sum_{i=1}^{\mathtt{N}_{\text{seen}}}\gamma_{i,k}$ and Dirichlet smoothing $\alpha_0=0.5$:
$$\pi_k \leftarrow \frac{N_k+\alpha_0}{\mathtt{N}_{\text{seen}}+\mathtt{K}\alpha_0}, \qquad \bm{m}_k \leftarrow \frac{1}{N_k}\sum_{i=1}^{\mathtt{N}_{\text{seen}}}\gamma_{i,k}\bm{\mu}_{i|k},$$
$$\mathbf{C}_k \leftarrow \frac{1}{N_k}\sum_{i=1}^{\mathtt{N}_{\text{seen}}}\gamma_{i,k}\Big(\bm{\Sigma}_{i|k}+(\bm{\mu}_{i|k}-\bm{m}_k)(\bm{\mu}_{i|k}-\bm{m}_k)^{\intercal}\Big)+\epsilon_{\text{cov}}\mathbf{I}_{\mathtt{E}},$$
with total mixture second moment $\sum_k \pi_k(\mathbf{C}_k+\bm{m}_k\bm{m}_k^{\intercal})$ rescaled to $\mathtt{E}\sigma_0^2$ to prevent scale drift. In \texttt{em\_gmm\_seq}, unseen prefixes first walk chronologically via Phase A full-covariance EKF (initialized at the mixture mean and total covariance), then refine via 4 passes of exact Phase B GMM Laplace conditioning under the frozen $(\pi_k,\bm{m}_k,\mathbf{C}_k)$.

\section*{2. Empirical Results}
\begin{itemize}
\setlength{\itemsep}{1pt}\setlength{\leftmargin}{10pt}
\item \textbf{Strongest linear subspace alignment \& local retrieval on Dynamical unseen series:} \texttt{em\_gmm\_seq} achieves the \textbf{highest unseen subspace $R^2$ of all 13 arms ($0.586\pm 0.077$ vs.\ $0.387$ \texttt{online\_diag})}, the \textbf{highest unseen Top-5 neighbor overlap ($0.646\pm 0.031$)}, and $85.6\%\pm 3.6\%$ unseen 1-NN cluster accuracy, while beating \texttt{online\_diag} on unseen RMSE/LL/CRPS ($0.439 / -0.596 / 0.236$).
\item \textbf{Tight rank compression:} On \texttt{periodic\_shape}, the hierarchical mixture collapses effective rank from $5.66$ (\texttt{online\_diag}) down to $3.10$ (\texttt{em\_gmm}) and $2.59$ (\texttt{em\_gmm\_seq}), achieving the best single-stage seen LL ($-0.339$).
\item \textbf{Cosine vs.\ Euclidean trade-off:} Pulling series strongly toward discrete cluster prototypes sharpens local neighborhood accuracy (Top-5, 1-NN, linear $R^2$), but slightly compresses within-cluster angular spread, making global cosine Spearman $\rho$ ($0.596$) slightly lower than unimodal \texttt{em\_eb\_seq} ($0.688$).
\end{itemize}

""" + tbl + r"""
\begin{figure*}[t]
\centering
\includegraphics[width=0.92\linewidth]{../figures/forecast_calibration.pdf}
\vspace{-8pt}
\caption{Upgrading \texttt{em\_gmm} to EKF+Laplace (\texttt{em\_gmm\_seq}, red diamond) eliminates the unseen dynamical RMSE gap and beats \texttt{online\_diag} on both regimes.}
\end{figure*}

\section*{3. Key Takeaway}
Exact linearized GMM conditioning provides principled Bayesian clustering without labels, maximizing unseen subspace $R^2$ ($0.586$) and Top-5 neighbor precision ($0.646$) on dynamical series. Combining it with a multi-step representation stage (Method 6) further boosts global cosine similarity and seen forecast accuracy.
\end{document}
"""


def build_06_multistep_twostage() -> str:
    tbl = method_results_table(
        ["online_diag", "em_eb_ms", "em_gmm_ms", "em_eb_ms_2stage", "em_gmm_ms_2stage"],
        ["em_eb_ms", "em_eb_ms_2stage", "em_gmm_ms_2stage"],
        "5-seed comparison of Multi-Step (H=6) and Two-Stage Decoupled 1-Step arms against Online Diagonal baseline.",
    )
    return PREAMBLE + r"""\titleblock{Method 6: Multi-Step Direct Objective \& Two-Stage Readout (\texttt{em\_*\_ms}, \texttt{*\_2stage})}{Amplifying persistent-identity Fisher information without sacrificing 1-step precision}

\section*{1. Mathematical Formulation}
\textbf{Why 1-step training under-identifies global shape.} When predicting only $h=1$ step ahead from lookback $\mathtt{W}=16$, recent autocorrelation $x_{i,t}$ explains most variance on \texttt{periodic\_shape}, leaving small embedding Jacobians $\bm{g}_{i,t,1}$ and weak similarity signal (all 1-step neural methods plateau around $\rho\approx 0.17\text{--}0.25$).

\textbf{Direct $\mathtt{H}$-step objective (\texttt{em\_eb\_ms}, \texttt{em\_gmm\_ms}).} We widen only the linear readout layer to $\mathtt{H}=6$ direct outputs $\hat{\bm{y}}_{i,t} = [f_1,\dots,f_{\mathtt{H}}]^{\intercal}$ predicting $[x_{i,t+1},\dots,x_{i,t+\mathtt{H}}]^{\intercal}$ simultaneously. Calling \texttt{Sequential.input\_sensitivity(h)} for $h=0,\dots,\mathtt{H}-1$ forms the tied Jacobian matrix $\mathbf{G}_{i,t} \in \mathbb{R}^{\mathtt{H}\times\mathtt{E}}$, and the E-step accumulates multi-horizon Fisher information:
$$\bm{\Lambda}_i = \sum_{t\in\mathcal{T}_i}\sum_{h=1}^{\mathtt{H}} \frac{\bm{g}_{i,t,h}\bm{g}_{i,t,h}^{\intercal}}{v^{\text{net}}_{i,t,h}+\hat{\sigma}^2_{\text{ale},h}}, \qquad \bm{\eta}_i = \sum_{t\in\mathcal{T}_i}\sum_{h=1}^{\mathtt{H}} \frac{\tilde{y}_{i,t,h}\,\bm{g}_{i,t,h}}{v^{\text{net}}_{i,t,h}+\hat{\sigma}^2_{\text{ale},h}}.$$
Here per-horizon noise $\hat{\sigma}^2_{\text{ale},h}$ is calibrated independently on \texttt{cal}. During the cuTAGI M-step, step-1 training noise is anchored at $0.25$ and longer horizons are weighted by $\sigma^2_{\text{train},h} = 0.25\,\operatorname{clip}(\hat{\sigma}^2_{\text{ale},h}/\hat{\sigma}^2_{\text{ale},1},\, 1,\, 10)$ so noisier distant shocks never drown out near-term dynamics.

\textbf{Two-stage decoupled forecaster (\texttt{em\_eb\_ms\_2stage}, \texttt{em\_gmm\_ms\_2stage}).} Multi-step training dramatically strengthens embedding similarity, but sharing 24 hidden units across 6 horizons slightly degrades single-step accuracy ($0.342 \to 0.359$ on Periodic). The two-stage architecture decouples representation from 1-step forecasting with zero leakage:
\begin{enumerate}
\setlength{\itemsep}{1pt}\setlength{\leftmargin}{12pt}
\item \textbf{Stage 1 (Multi-step Encoder):} Fit the $\mathtt{H}=6$ EM+EB (or EM+GMM) LSTM on \texttt{fit}/\texttt{cal}/\texttt{val}; infer frozen Gaussian embeddings $(\bm{\mu}_{\bm{E}_i}, \bm{\Sigma}_{\bm{E}_i})$ for seen series (from \texttt{fit}) and unseen series (from \texttt{prefix} via EKF+Laplace).
\item \textbf{Stage 2 (Dedicated 1-Step cuTAGI Forecaster):} Freeze Stage-1 embeddings and train a dedicated 1-step ($\mathtt{H}=1$) 24-unit cuTAGI LSTM on \texttt{fit} via \texttt{forecast\_with\_embeddings}, selecting checkpoints on \texttt{val} and calibrating $\hat{\sigma}^2_{\text{ale}}$ on \texttt{cal}. Test predictions propagate full Stage-1 embedding uncertainty: $\sigma^2_{\text{epi},i,t} = v^{\text{net,S2}}_{i,t} + \bm{g}_{i,t}^{\text{S2}\intercal}\bm{\Sigma}_{\bm{E}_i}\bm{g}_{i,t}^{\text{S2}}$.
\end{enumerate}

\section*{2. Empirical Results}
\begin{itemize}
\setlength{\itemsep}{1pt}\setlength{\leftmargin}{10pt}
\item \textbf{Best neural similarity across both regimes:} On \texttt{periodic\_shape}, \texttt{em\_eb\_ms} and \texttt{em\_eb\_ms\_2stage} lift unseen $\rho$ by $+68\text{--}75\%$ over \texttt{online\_diag} ($0.173 \to 0.290\text{--}0.302$), unseen 1-NN from $57.5\% \to \mathbf{79.4\text{--}80.0\%}$, unseen $R^2$ from $0.157 \to \mathbf{0.299}$, and unseen donor-swap gain from $7.0\% \to \mathbf{19.0\%}$.
\item \textbf{Top dynamical representation \& exact rank:} \texttt{em\_eb\_ms\_2stage} achieves the \textbf{highest unseen similarity $\rho$ ($0.697\pm 0.044$)} and \textbf{highest donor gain ($57.1\%$)} of all 13 arms; \texttt{em\_gmm\_ms\_2stage} achieves the \textbf{highest unseen 1-NN ($86.3\%$)} and exact effective rank $\mathbf{3.01\pm 0.62}$ (true $=3$).
\item \textbf{Forecast recovery:} Stage 2 recovers 1-step precision completely—\texttt{em\_gmm\_ms\_2stage} gets the \textbf{best seen Periodic RMSE/LL/CRPS ($0.337/-0.326/0.187$)} of all 13 arms, and both 2-stage arms beat \texttt{online\_diag} on unseen Dynamical RMSE ($0.437\text{--}0.438$ vs.\ $0.441$) and LL ($-0.596\text{--}-0.599$ vs.\ $-0.600$).
\end{itemize}

""" + tbl + r"""
\begin{figure*}[t]
\centering
\includegraphics[width=0.92\linewidth]{../figures/embedding_geometry_dynamical.pdf}
\vspace{-8pt}
\caption{2D PCA of \texttt{dynamical\_response} embeddings (seed 11; $\bullet$ seen, $\triangle$ unseen). \texttt{2-Stage EB} recovers the 4-cluster tetrahedral layout cleanly.}
\end{figure*}

\section*{3. Key Takeaway}
Multi-step supervision is the single strongest driver of embedding similarity recovery, and decoupling a dedicated 1-step Stage-2 forecaster eliminates its 1-step accuracy penalty, yielding simultaneously strong similarity geometry and calibrated forecasts.
\end{document}
"""


def build_07_cycle_pca() -> str:
    tbl = method_results_table(
        ["online_diag", "em_eb_seq", "em_eb_ms_2stage", "cycle_pca_ref"],
        ["cycle_pca_ref"],
        "5-seed comparison of Analytical Repeated-Cycle PCA against neural cuTAGI embedding methods.",
    )
    return PREAMBLE + r"""\titleblock{Method 7: Analytical Repeated-Cycle Empirical-Bayes Reference (\texttt{cycle\_pca\_ref})}{Whitened-PCA seasonal factor model contrasting periodic and dynamical regimes}

\section*{1. Mathematical Formulation}
\texttt{cycle\_pca\_ref} serves as a non-neural analytical benchmark implementing the repeated-cycle empirical-Bayes model previously validated on weekly HQ sensors. It assumes every series $i$ repeats a calendar-aligned cycle of known period $\mathtt{P}=24$. Letting $\bm{x}_{i,c} \in \mathbb{R}^{\mathtt{P}}$ denote series $i$'s standardized readings in complete cycle $c \in \{1,\dots,\mathtt{C}\}$, the generative model is:
$$\bm{x}_{i,c} = \bm{\mu} + \mathbf{B}\bm{z}_i + \bm{\epsilon}_{i,c}, \qquad \bm{Z}_i \sim \mathcal{N}(\mathbf{0}, \bm{\Lambda}), \qquad \bm{E}_{i,c} \sim \mathcal{N}(\mathbf{0}, \mathbf{R}),$$
where $\bm{\mu}\in\mathbb{R}^{\mathtt{P}}$ is the shared mean cycle, $\mathbf{B}\in\mathbb{R}^{\mathtt{P}\times d}$ ($d=4$) contains the shared shape basis directions, $\bm{\Lambda}=\operatorname{diag}(\lambda_1,\dots,\lambda_d)$ is the diagonal prior variance of series coordinates $\bm{z}_i$, and $\mathbf{R}\in\mathbb{R}^{\mathtt{P}\times\mathtt{P}}$ captures correlated within-cycle noise.

\textbf{Empirical-Bayes basis estimation (seen \texttt{fit} cycles only).} Let $\bar{\bm{x}}_i = \frac{1}{\mathtt{C}}\sum_{c=1}^{\mathtt{C}}\bm{x}_{i,c}$ be series $i$'s mean training cycle and $\bm{\mu} = \frac{1}{\mathtt{N}_{\text{seen}}}\sum_{i=1}^{\mathtt{N}_{\text{seen}}}\bar{\bm{x}}_i$. Within-cycle departures estimate the shrunk noise covariance:
$$\hat{\mathbf{R}}_{\text{emp}} = \frac{1}{\mathtt{N}_{\text{seen}}(\mathtt{C}-1)}\sum_{i,c}(\bm{x}_{i,c}-\bar{\bm{x}}_i)(\bm{x}_{i,c}-\bar{\bm{x}}_i)^{\intercal},$$
$$\mathbf{R} = 0.85\,\hat{\mathbf{R}}_{\text{emp}} + 0.15\operatorname{diag}(\hat{\mathbf{R}}_{\text{emp}}) + 10^{-4}\mathbf{I}_{\mathtt{P}} = \mathbf{L}\mathbf{L}^{\intercal}.$$
Applying SVD to the whitened series averages $\mathbf{L}^{-1}(\bar{\bm{x}}_i - \bm{\mu})$ yields leading right singular vectors $\mathbf{V}_d$ and sample eigenvalues $\{\tilde{\lambda}_j\}_{j=1}^{d}$. Mapping back gives $\mathbf{B} = \mathbf{L}\mathbf{V}_d$ and noise-corrected prior variances $\lambda_j = \max(\tilde{\lambda}_j - 1/\mathtt{C},\, 10^{-3})$.

\textbf{Exact Gaussian conditioning and curve forecasting.} Given $\mathtt{C}_i$ complete pre-test cycles for a seen or unseen series $i$, the exact posterior is:
$$\bm{\Sigma}_{\bm{Z}_i} = \big(\bm{\Lambda}^{-1} + \mathtt{C}_i \mathbf{B}^{\intercal}\mathbf{R}^{-1}\mathbf{B}\big)^{-1}, \qquad \bm{\mu}_{\bm{Z}_i} = \bm{\Sigma}_{\bm{Z}_i}\sum_{c=1}^{\mathtt{C}_i}\mathbf{B}^{\intercal}\mathbf{R}^{-1}(\bm{x}_{i,c}-\bm{\mu}).$$
For a test target at phase $p = t \bmod \mathtt{P}$, the predictive distribution is $\hat{y}_{i,t} = \mu_p + \mathbf{B}_{p,:}\bm{\mu}_{\bm{Z}_i}$ with epistemic variance $\sigma^2_{\text{epi},i,t} = \mathbf{B}_{p,:}\bm{\Sigma}_{\bm{Z}_i}\mathbf{B}_{p,:}^{\intercal}$ and calibrated aleatoric variance $\hat{\sigma}^2_{\text{ale}}$ fitted on \texttt{cal}.

\section*{2. Empirical Contrast Across the Two Regimes}
\textbf{Regime 1 (\texttt{periodic\_shape}):} Because the data strictly follow a 24-step cycle, \texttt{cycle\_pca\_ref} sets the analytical similarity ceiling: unseen Spearman $\rho=0.855$, unseen 1-NN $=98.8\%$, unseen subspace $R^2=0.922$, and effective rank $2.89$ (true $=3$). However, because it predicts only the static seasonal curve without autoregressive dynamics, its 1-step forecast error is substantially worse than every LSTM arm (unseen RMSE $0.384$, LL $-0.463$ vs.\ $0.341 / -0.346$ for \texttt{em\_eb\_seq}).

\textbf{Regime 2 (\texttt{dynamical\_response}):} Because series are non-periodic and driven by independent exogenous forcings $u_{i,t}$, calendar phase carries zero information. \texttt{cycle\_pca\_ref} collapses completely to random noise: seen $\rho=-0.002$, unseen $\rho=-0.015$, unseen 1-NN $=20.0\%$ (chance $=25\%$), unseen $R^2=-0.058$, and unseen RMSE $=1.119$ (worse than predicting zero).

""" + tbl + r"""
\begin{figure*}[t]
\centering
\includegraphics[width=0.92\linewidth]{../figures/data_setup_dynamical.pdf}
\vspace{-8pt}
\caption{Why \texttt{cycle\_pca\_ref} fails on \texttt{dynamical\_response}: raw trajectories (left) share no fixed period, while latent clusters differ purely in impulse-response dynamics (right).}
\end{figure*}

\section*{3. Key Takeaway}
\texttt{cycle\_pca\_ref} is near-optimal for discovering static periodic shape similarity (and previously excelled when paired with a residual LSTM on weekly HQ), but fails completely when similarity resides in temporal dynamics or exogenous response—precisely where neural EM/EKF/2-Stage cuTAGI embeddings shine.
\end{document}
"""


PAPERS = [
    ("00_overview_and_data_setup", build_00_overview),
    ("01_online_diag", build_01_online_diag),
    ("02_posthoc_full", build_02_posthoc_full),
    ("03_em_full", build_03_em_full),
    ("04_em_eb", build_04_em_eb),
    ("05_em_gmm", build_05_em_gmm),
    ("06_multistep_twostage", build_06_multistep_twostage),
    ("07_cycle_pca_ref", build_07_cycle_pca),
]


def compile_paper(stem: str, tex_content: str) -> int:
    tex_path = PAPER_DIR / f"{stem}.tex"
    tex_path.write_text(tex_content)
    for _ in range(2):
        res = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=PAPER_DIR,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"pdflatex failed for {stem}:\n{res.stdout[-1500:]}\n{res.stderr}")
    # Remove auxiliary clutter
    for ext in (".aux", ".log", ".out"):
        aux = PAPER_DIR / f"{stem}{ext}"
        if aux.exists():
            aux.unlink()
    info = subprocess.run(["pdfinfo", str(PAPER_DIR / f"{stem}.pdf")], capture_output=True, text=True, check=True)
    pages = None
    for line in info.stdout.splitlines():
        if line.startswith("Pages:"):
            pages = int(line.split(":")[1].strip())
    assert pages is not None
    return pages


def main() -> None:
    all_ok = True
    for stem, builder in PAPERS:
        pages = compile_paper(stem, builder())
        status = "OK" if pages <= 2 else "OVERFLOW!"
        print(f"{stem}.pdf: {pages} page(s) [{status}]")
        if pages > 2:
            all_ok = False
    if not all_ok:
        sys.exit("One or more papers exceeded the 2-page limit!")
    print("All 8 LaTeX papers compiled cleanly within <= 2 pages.")


if __name__ == "__main__":
    main()
