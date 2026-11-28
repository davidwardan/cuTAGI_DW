"""Generate and compile single-column, max 2-page LaTeX papers with TikZ diagrams in Strunk concise style."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
RES_DIR = EXP_ROOT / "results"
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
    "hbl_posthoc": "HBL post-hoc",
    "hbl_l2": r"HBL-TAGI ($L_2$)",
    "hbl_factor": "HBL-TAGI (Factor)",
    "cycle_pca_ref": "Cycle PCA",
}

PREAMBLE = r"""\documentclass[9pt]{extarticle}
\usepackage[margin=0.58in,top=0.48in,bottom=0.48in]{geometry}
\usepackage{amsmath,amssymb,bm,booktabs,graphicx,microtype,xcolor,tikz}
\usetikzlibrary{arrows.meta,positioning,fit,backgrounds}
\usepackage[hidelinks]{hyperref}
\setlength{\parskip}{3pt}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.05}
\makeatletter
\renewcommand\section{\@startsection{section}{1}{\z@}{-5pt}{2pt}{\normalsize\bfseries}}
\makeatother
\tikzset{
  box/.style={draw=black!75, rounded corners=2pt, fill=blue!5, inner sep=3.5pt,
              font=\scriptsize, align=center, minimum height=18pt},
  prior/.style={draw=teal!80!black, rounded corners=2pt, fill=teal!7, inner sep=3.5pt,
                font=\scriptsize, align=center, minimum height=18pt},
  warn/.style={draw=red!75!black, rounded corners=2pt, fill=red!6, inner sep=3.5pt,
               font=\scriptsize, align=center, minimum height=18pt},
  outbox/.style={draw=orange!80!black, rounded corners=2pt, fill=orange!8, inner sep=3.5pt,
                 font=\scriptsize, align=center, minimum height=18pt},
  arr/.style={-{Latex[length=4.5pt]}, semithick, draw=black!80},
  darr/.style={-{Latex[length=4.5pt]}, semithick, dashed, draw=black!65},
  lbl/.style={font=\tiny, fill=white, inner sep=1pt}
}
\newcommand{\titleblock}[2]{%
  \begin{center}
    {\large\bfseries #1\par}\vspace{2pt}
    {\small\color{black!70} #2\par}
  \end{center}
  \vspace{1pt}\hrule\vspace{5pt}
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


def results_table(arms: list[str], highlight: list[str], caption: str) -> str:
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
    return rf"""\begin{{table}}[htbp]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{2.6pt}}
\caption{{{caption}}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{llccccccccc}}
\toprule
Regime & Method & Seen $\rho$ & Unseen $\rho$ & U-1NN & U-$R^2$ & Rank & S-RMSE & U-RMSE & U-LL & U-CRPS \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}
"""


def build_00_overview() -> str:
    all_arms = [
        "no_id", "online_diag", "posthoc_full", "em_full", "em_eb", "em_gmm",
        "em_eb_seq", "em_gmm_seq", "em_eb_ms", "em_gmm_ms",
        "em_eb_ms_2stage", "em_gmm_ms_2stage", "hbl_posthoc", "hbl_l2", "hbl_factor", "cycle_pca_ref",
    ]
    rows = []
    for reg, reg_lbl in (("periodic_shape", "Periodic"), ("dynamical_response", "Dynamical")):
        for idx, arm in enumerate(all_arms):
            tag = reg_lbl if idx == 0 else ""
            hl = arm in ("hbl_l2", "hbl_factor")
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
    table_all = rf"""\begin{{table}}[htbp]
\centering
\fontsize{{6.4pt}}{{7.2pt}}\selectfont
\setlength{{\tabcolsep}}{{2.6pt}}
\caption{{Five-seed results across all 16 arms (mean $\pm$ SD, standardized 1-step scale). U-1NN: unseen 1-NN cluster accuracy; U-$R^2$: unseen linear subspace alignment; Rank: effective rank (true $=3$); U-RMSE/LL/CRPS: unseen test forecast metrics.}}
\begin{{tabular}}{{llcccccccc}}
\toprule
Regime & Method & Seen $\rho$ & Unseen $\rho$ & U-1NN & U-$R^2$ & Rank & U-RMSE & U-LL & U-CRPS \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    return PREAMBLE + r"""\titleblock{Per-Series Similarity Embeddings in cuTAGI LSTMs: Benchmark Setup and 5-Seed Overview}{Two-regime CUDA suite (96 series, 4 clusters, 5 seeds, commits \texttt{2a1e9e4}, \texttt{2d062e0}, and \texttt{c4d5944})}

\section*{1. Synthetic Benchmark and Latent Clusters}
We test whether Bayesian per-series embeddings $\bm{E}_i \in \mathbb{R}^{\mathtt{E}}$ ($\mathtt{E}=8$) inside a 24-unit CUDA cuTAGI sequential LSTM recover true pairwise similarity while improving calibrated probabilistic forecasts. Each panel holds $\mathtt{N}=96$ series ($\mathtt{N}_{\text{seen}}=64$ seen, $\mathtt{N}_{\text{unseen}}=32$ unseen) drawn evenly from $\mathtt{K}_{\text{true}}=4$ latent clusters centered on a regular 3D tetrahedron of radius $1.2$:
$$\check{\bm{z}}_i : \bm{Z}_i|c_i \sim \mathcal{N}(\bm{m}^{\text{true}}_{c_i},\, 0.35^2\mathbf{I}_3), \qquad c_i \in \{1,2,3,4\}.$$
Setting $\mathtt{E}=8 > 3$ tests whether each method prunes the five nuisance dimensions. Each series spans $\mathtt{T}=192$ steps (lookback $\mathtt{W}=16$, multi-step horizon $\mathtt{H}=6$), split chronologically with zero leakage:

\begin{center}
\begin{tikzpicture}[node distance=4pt]
  \node[box, fill=blue!12, minimum width=2.9cm] (fit) {\textbf{fit} $[0,108)$\\LSTM \& seen IDs};
  \node[box, fill=teal!12, right=of fit, minimum width=1.8cm] (cal) {\textbf{cal} $[108,132)$\\noise $\hat{\sigma}^2_{\text{ale}}$};
  \node[box, fill=orange!14, right=of cal, minimum width=2.0cm] (val) {\textbf{val} $[132,162)$\\selection};
  \node[box, fill=red!12, right=of val, minimum width=2.0cm] (tst) {\textbf{test} $[162,192)$\\final score};
  \node[prior, below=7pt of fit.south west, anchor=north west, minimum width=4.85cm] (pre) {\textbf{unseen prefix} $[0,132)$\\infer $\bm{E}_i$ (frozen LSTM \& prior)};
  \node[box, fill=red!12, below=7pt of tst.south west, anchor=north west, minimum width=2.0cm] (utst) {\textbf{unseen test}\\$[162,192)$};
  \draw[arr] (pre) -- node[lbl, above] {frozen $\bm{E}_i$} (utst);
\end{tikzpicture}
\end{center}

Per-series standardization uses only \texttt{fit} (seen) or \texttt{prefix} (unseen), blocking level and scale leakage.

\textbf{Regime 1: Periodic shape (\texttt{periodic\_shape}).} With period $\mathtt{P}=24$ and $\phi_t \equiv 2\pi t/\mathtt{P}$, each series follows a recurring harmonic curve plus AR(1) residuals:
$$s_i(t) = \check{z}_{i,1}\sin\phi_t + \check{z}_{i,2}\cos\phi_t + 0.65\check{z}_{i,3}\sin(2\phi_t+0.7\check{z}_{i,1}) + 0.40\tanh\!\big(\check{z}_{i,2}\cos 2\phi_t - \check{z}_{i,3}\sin 3\phi_t\big),$$
$$x_{i,t} = s_i(t)+\eta_{i,t}, \qquad \eta_{i,t}=0.55\eta_{i,t-1}+\varepsilon_{i,t}, \qquad \varepsilon_{i,t}\sim\mathcal{N}(0,\,0.25^2).$$
The LSTM reads $[x_{i,\tau}, \sin\phi_\tau, \cos\phi_\tau, \bm{e}_i]$.

\textbf{Regime 2: Dynamical response (\texttt{dynamical\_response}).} Each series $i$ receives an independent causal AR(1) forcing $u_{i,t}=0.85u_{i,t-1}+\nu_{i,t}$ driving a damped nonlinear oscillator with decay $r_i = 0.72+0.16\sigma(\check{z}_{i,1})$, frequency $\omega_i=0.45+0.35\sigma(\check{z}_{i,2})$, and gains $(\beta_i,\gamma_i)=(0.75\check{z}_{i,3},0.45\check{z}_{i,1})$:
$$\bm{s}_{i,t} = r_i\mathbf{R}(\omega_i)\bm{s}_{i,t-1} + \begin{bmatrix}\beta_i u_{i,t-1}+\gamma_i\tanh(u_{i,t-1})\\ 0.35\check{z}_{i,2}u_{i,t-1}\end{bmatrix} + \bm{\zeta}_{i,t}, \qquad x_{i,t}=a_{i,t}+\varepsilon_{i,t}, \quad \sigma_\zeta=0.10, \quad \sigma_\varepsilon=0.20.$$
The LSTM reads $[x_{i,\tau}, u_{i,\tau}, \Delta u_{i,\tau}, \bm{e}_i]$. Independent forcing leaves raw trajectories unaligned, so static calendar averages fail while dynamical models separate all four clusters.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.49\linewidth]{../figures/data_setup_periodic.pdf}\hfill
\includegraphics[width=0.49\linewidth]{../figures/data_setup_dynamical.pdf}
\vspace{-6pt}
\caption{Data clusters (seed 11). Left pair (\texttt{periodic\_shape}): 2D PCA of true $\check{\bm{z}}$ ($\bullet$ seen, $\triangle$ unseen) and standardized 24-step curves per cluster. Right pair (\texttt{dynamical\_response}): unaligned trajectories $x_{i,t}$ and cluster unit-shock impulse responses $a_{i,t}$ (mean $\pm 1$ SD).}
\end{figure}

\section*{2. Main Results}
""" + table_all + r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=0.66\linewidth]{../figures/forecast_calibration.pdf}
\vspace{-6pt}
\caption{Unseen test RMSE vs.\ Gaussian log-likelihood (mean $\pm$ SD, 5 seeds). Top-left is best; zero-hyperparameter \texttt{HBL-TAGI} dominates both regimes.}
\end{figure}

\textbf{Summary.} Zero-hyperparameter Hierarchical Bayesian Last-Layer TAGI (\texttt{hbl\_l2}, \texttt{hbl\_factor}; Method 8) keeps the exact 1-step 24-unit LSTM and sweeps every forecasting and neural similarity metric on both regimes: Periodic unseen RMSE $0.318$, LL $-0.273$, CRPS $0.177$, unseen $\rho=0.807$, U-1NN $98.8\%$ (tying analytical \texttt{Cycle PCA}), U-$R^2=0.872$, and exact rank $2.89$; Dynamical unseen RMSE $0.424$, LL $-0.555$, CRPS $0.229$, unseen $\rho=0.760$, U-1NN $88.7\%$, and U-$R^2=0.747$. Every run satisfies $\sigma^2_{\text{total}}=\sigma^2_{\text{epi}}+\sigma^2_{\text{ale}}$ within $10^{-5}$.
\end{document}
"""


def build_01_online_diag() -> str:
    tbl = results_table(
        ["no_id", "online_diag", "em_eb_seq", "em_eb_ms_2stage"],
        ["online_diag"],
        "Online Diagonal TAGI vs.\ No-ID control and upgraded EM arms (mean $\pm$ SD, 5 seeds).",
    )
    return PREAMBLE + r"""\titleblock{Method 1: Online Diagonal TAGI Embeddings (\texttt{online\_diag})}{Tied multi-step input sensitivity and natural-parameter message fusion}

\section*{1. Model and Update Equations}
Each series $i$ holds a diagonal Gaussian embedding $\bm{E}_i \sim \mathcal{N}(\bm{\mu}_{\bm{E}_i}, \operatorname{diag}(\bm{v}_{\bm{E}_i}))$ in $\mathbb{R}^{\mathtt{E}}$ ($\mathtt{E}=8$), initialized at $(\mathbf{0}, 0.1\mathbf{I}_{\mathtt{E}})$. The LSTM appends the same vector $\bm{E}_i$ to every step $\tau \in \{1,\dots,\mathtt{W}\}$ of a causal window.

\begin{center}
\begin{tikzpicture}[node distance=14pt]
  \node[prior] (tab) {Diagonal Table\\$(\bm{\mu}_{\bm{E}_i}, \bm{v}_{\bm{E}_i})$};
  \node[box, right=of tab] (rep) {Repeat $\bm{E}_i$\\over $\mathtt{W}$ steps};
  \node[box, right=of rep] (lstm) {cuTAGI LSTM\\weights $\bm{\Theta}$};
  \node[box, right=of lstm] (sens) {Sum Jacobians\\$\bm{g}_{i,t}=\sum_\tau \partial f/\partial \bm{e}_\tau$};
  \node[outbox, right=of sens] (upd) {\texttt{OutputUpdater}\\$(\delta\mu_y,\delta v_y)$};
  \node[warn, below=14pt of sens] (fuse) {Natural-param fusion\\$\sum_t(\Delta\tau_{i,t}, \Delta\eta_{i,t})$};
  \draw[arr] (tab) -- (rep);
  \draw[arr] (rep) -- (lstm);
  \draw[arr] (lstm) -- (sens);
  \draw[arr] (sens) -- (upd);
  \draw[arr] (upd) |- (fuse);
  \draw[arr] (fuse) -| node[lbl, pos=0.25, below] {update IDs online} (tab);
  \draw[darr] (upd.south) -- ++(0,-4pt) -| node[lbl, pos=0.25, above] {co-update $\bm{\Theta}$ (coordinate drift)} (lstm.south);
\end{tikzpicture}
\end{center}

\textbf{Tied sensitivity forward pass.} Treating the $\mathtt{W}$ copies of $\bm{E}_i$ as independent omits cross-step covariance. Instead, cuTAGI runs a conditional pass at $(\bm{\mu}_{\bm{E}_i}, \mathbf{0})$ to obtain mean $\hat{y}_{i,t}$ and weight variance $v^{\text{net}}_{i,t}$, then sums input sensitivities across the window via \texttt{input\_sensitivity(0)}:
$$\bm{g}_{i,t} \equiv \sum_{\tau=1}^{\mathtt{W}} \frac{\partial f(\bm{x}_{i,t},\bm{e}_i)}{\partial \bm{e}_{i,\tau}}\Bigg|_{\bm{e}_i=\bm{\mu}_{\bm{E}_i}}, \qquad \bm{c}_{i,t} = \bm{v}_{\bm{E}_i}\odot\bm{g}_{i,t}, \qquad v^{\text{pred}}_{i,t} = v^{\text{net}}_{i,t} + \bm{g}_{i,t}^{\intercal}\bm{c}_{i,t}.$$

\textbf{Natural-parameter likelihood fusion.} Given observation $y_{i,t}$ and training noise $\sigma^2_{\text{obs}}=0.25$, \texttt{OutputUpdater} computes $\delta\mu_y = (y_{i,t}-\hat{y}_{i,t})/(v^{\text{pred}}_{i,t}+\sigma^2_{\text{obs}})$ and $\delta v_y = -1/(v^{\text{pred}}_{i,t}+\sigma^2_{\text{obs}})$. Projecting to $\bm{E}_i$ gives $\Delta\mu_{i,t,d} = c_{i,t,d}\,\delta\mu_y$ and $\Delta v_{i,t,d} = c_{i,t,d}^2\,\delta v_y$. With $v^{+}_{i,t,d}=\max(v_{\bm{E}_i,d}+\Delta v_{i,t,d}, 10^{-6})$, \texttt{EmbeddingLayer} converts each observation into an additive natural-parameter message:
$$\Delta\tau_{i,t,d} = \frac{v_{\bm{E}_i,d}-v^{+}_{i,t,d}}{v_{\bm{E}_i,d}\,v^{+}_{i,t,d}}, \qquad \Delta\eta_{i,t,d} = \frac{\Delta\mu_{i,t,d}}{v^{+}_{i,t,d}} + \mu_{\bm{E}_i,d}\,\Delta\tau_{i,t,d}.$$
Summing $(\Delta\tau, \Delta\eta)$ over all occurrences of ID $i$ in the minibatch produces the fused posterior:
$$\tau^{+}_{i,d} = v_{\bm{E}_i,d}^{-1} + \sum_t \Delta\tau_{i,t,d}, \qquad \mu^{+}_{i,d} = \mu_{\bm{E}_i,d} + (\tau^{+}_{i,d})^{-1}\!\left(\sum_t \Delta\eta_{i,t,d} - \mu_{\bm{E}_i,d}\sum_t \Delta\tau_{i,t,d}\right).$$

\textbf{Training and inference.} LSTM weights and seen embeddings update together for 5 epochs on \texttt{fit}; \texttt{val} RMSE selects the checkpoint, and \texttt{cal} marginal NLL calibrates $\hat{\sigma}^2_{\text{ale}}$. For unseen series, the frozen LSTM updates a fresh prior table chronologically over \texttt{prefix}.

\section*{2. Results and Diagnosis}
\texttt{online\_diag} beats \texttt{no\_id} on both regimes. On \texttt{dynamical\_response}, it cuts unseen RMSE by $15\%$ ($0.519 \to 0.441$) and recovers $\rho=0.652$ where static \texttt{cycle\_pca\_ref} scores $-0.015$. Stepping chronologically through $\sim 110$ unseen prefix windows re-linearizes the LSTM at every observation, keeping nonlinear tracking accurate.

Three weaknesses cap its representation quality. First, updating weights and IDs together shifts the Jacobian $\bm{g}_{i,t}$ mid-epoch, pushing similar series into inconsistent directions (Periodic unseen $\rho=0.173$, U-$R^2=0.157$). Second, diagonal updates drop off-diagonal couplings in $\mathbf{G}_i^{\intercal}\mathbf{R}_i^{-1}\mathbf{G}_i$. Third, an isotropic prior leaves nuisance axes active (Periodic rank $5.66$ vs.\ true $3$).

""" + tbl + r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=0.78\linewidth]{../figures/similarity_comparison.pdf}
\vspace{-6pt}
\caption{Pairwise similarity Spearman $\rho$ across all ID methods (mean $\pm$ SD, 5 seeds).}
\end{figure}
\end{document}
"""


def build_02_posthoc_full() -> str:
    tbl = results_table(
        ["online_diag", "posthoc_full", "em_full", "em_eb_seq"],
        ["posthoc_full"],
        "Post-Hoc Full-Covariance Conditioning vs.\ Online Diagonal and EM arms (mean $\pm$ SD, 5 seeds).",
    )
    return PREAMBLE + r"""\titleblock{Method 2: Post-Hoc Full-Covariance Conditioning (\texttt{posthoc\_full})}{Single-pass full-covariance Gaussian re-inference on a frozen online LSTM}

\section*{1. Model and Update Equations}
Following the structured HQ study (\texttt{hq\_structured\_id}), \texttt{posthoc\_full} freezes the trained LSTM weights $\bm{\Theta}^{*}$ from \texttt{online\_diag} and replaces the diagonal ID table with an exact full-covariance Gaussian posterior conditioned once from a shared isotropic prior $\bm{E}_i \sim \mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$, $\bm{\Sigma}_0 = 0.1\mathbf{I}_{\mathtt{E}}$.

\begin{center}
\begin{tikzpicture}[node distance=16pt]
  \node[box] (froz) {Frozen \texttt{online\_diag}\\LSTM $\bm{\Theta}^{*}$};
  \node[warn, right=16pt of froz] (lin) {Single-shot linearize\\at $\bm{m}_i$ ($\mathbf{0}$ if unseen)};
  \node[box, right=30pt of lin] (stat) {Accumulate full\\$(\bm{\Lambda}_i, \bm{\eta}_i)$};
  \node[prior, above=10pt of stat] (pri) {Isotropic prior\\$\mathcal{N}(\mathbf{0}, 0.1\mathbf{I}_{\mathtt{E}})$};
  \node[outbox, right=18pt of stat] (post) {Closed-form posterior\\$\bm{\Sigma}_{\bm{E}_i}=(\bm{\Sigma}_0^{-1}+\bm{\Lambda}_i)^{-1}$\\$\bm{\mu}_{\bm{E}_i}=\bm{\Sigma}_{\bm{E}_i}\bm{\eta}_i$};
  \draw[arr] (froz) -- (lin);
  \draw[arr] (lin) -- node[lbl, above=2pt] {$\bm{g}_{i,t}, \tilde{y}_{i,t}$} (stat);
  \draw[arr] (pri) -- (stat);
  \draw[arr] (stat) -- (post);
\end{tikzpicture}
\end{center}

\textbf{Linearized sufficient statistics.} After calibrating $\hat{\sigma}^2_{\text{ale}}$ on \texttt{cal}, we linearize every window $(i,t)$ around $\bm{m}_i$ (the \texttt{online\_diag} mean for seen series; $\mathbf{0}$ for unseen series). Define the pseudo-observation and effective variance:
$$\tilde{y}_{i,t} \equiv y_{i,t} - \hat{y}_{i,t}(\bm{m}_i) + \bm{g}_{i,t}^{\intercal}\bm{m}_i \approx \bm{g}_{i,t}^{\intercal}\bm{E}_i + \epsilon_{i,t}, \qquad r_{i,t} \equiv v^{\text{net}}_{i,t} + \hat{\sigma}^2_{\text{ale}}.$$
Summing over all observed windows $t \in \mathcal{T}_i$ gives the $\mathtt{E}\times\mathtt{E}$ Fisher information matrix and linear potential:
$$\bm{\Lambda}_i = \sum_{t\in\mathcal{T}_i} \frac{1}{r_{i,t}}\,\bm{g}_{i,t}\bm{g}_{i,t}^{\intercal}, \qquad \bm{\eta}_i = \sum_{t\in\mathcal{T}_i} \frac{\tilde{y}_{i,t}}{r_{i,t}}\,\bm{g}_{i,t}.$$

\textbf{Closed-form posterior and predictive uncertainty.} Conditioning the shared prior on $(\bm{\Lambda}_i, \bm{\eta}_i)$ yields:
$$\bm{\Sigma}_{\bm{E}_i} = \big(\bm{\Sigma}_0^{-1} + \bm{\Lambda}_i\big)^{-1}, \qquad \bm{\mu}_{\bm{E}_i} = \bm{\Sigma}_{\bm{E}_i}\bm{\eta}_i.$$
At test time, the nonlinear LSTM evaluates at $\bm{\mu}_{\bm{E}_i}$ with variance decomposition:
$$\sigma^2_{\text{epi},i,t} = v^{\text{net}}_{i,t} + \bm{g}_{i,t}^{\intercal}\bm{\Sigma}_{\bm{E}_i}\bm{g}_{i,t}, \qquad \sigma^2_{\text{total},i,t} = \sigma^2_{\text{epi},i,t} + \hat{\sigma}^2_{\text{ale}}.$$

\section*{2. Results and Failure Diagnosis}
On seen \texttt{periodic\_shape} series, \texttt{posthoc\_full} improves slightly over \texttt{online\_diag} (RMSE $0.345 \to 0.342$, LL $-0.353 \to -0.345$). On unseen \texttt{dynamical\_response} series, it fails sharply: RMSE rises from $0.441$ to $0.546$, LL drops from $-0.600$ to $-0.867$, 1-SD coverage falls to $62.5\%$, and subspace $R^2$ collapses to $-0.232$.

Two errors cause this failure. First, linearizing all $\sim 110$ unseen prefix windows once at $\mathbf{0}$ overshoots when the LSTM's dynamical response is nonlinear in $\bm{e}_i$. Second, the frozen LSTM weights co-adapted to drifted diagonal embeddings rather than prior-centered full-covariance posteriors. Both failures justify alternating EM (Method 3) and sequential EKF+Laplace prefix inference (Method 4).

""" + tbl + r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=0.76\linewidth]{../figures/forecast_calibration.pdf}
\vspace{-6pt}
\caption{Unseen RMSE vs.\ log-likelihood (5 seeds). Cyan triangles (\texttt{posthoc\_full}) drop well below \texttt{online\_diag} on \texttt{dynamical\_response}.}
\end{figure}
\end{document}
"""


def build_03_em_full() -> str:
    tbl = results_table(
        ["online_diag", "posthoc_full", "em_full", "em_eb"],
        ["em_full"],
        "Alternating EM (isotropic prior) vs.\ Online Diagonal, Post-Hoc, and EB arms (mean $\pm$ SD, 5 seeds).",
    )
    return PREAMBLE + r"""\titleblock{Method 3: Alternating EM with Full-Covariance E-Step (\texttt{em\_full})}{Eliminating coordinate-system drift via alternating Laplace E-steps and cuTAGI M-steps}

\section*{1. Model and Algorithm}
\texttt{em\_full} couples LSTM weight learning and full-covariance embedding inference inside an alternating Expectation--Maximization loop under a fixed isotropic prior $\bm{E}_i \sim \mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$, $\bm{\Sigma}_0 = 0.1\mathbf{I}_{\mathtt{E}}$. Every series shares the same frozen coordinate system during each E-step, and the LSTM adapts to those consistent posteriors during each M-step.

\begin{center}
\begin{tikzpicture}[node distance=18pt]
  \node[box] (warm) {Round 0 warm-start\\1 online epoch + E-step};
  \node[box, right=18pt of warm, fill=blue!9] (mstep) {\textbf{M-step} (IDs fixed)\\1 cuTAGI epoch on $\bm{\Theta}$};
  \node[prior, right=56pt of mstep] (estep) {\textbf{E-step} ($\bm{\Theta}$ fixed)\\2-pass Gauss-Newton\\from $\mathcal{N}(\mathbf{0},0.1\mathbf{I}_{\mathtt{E}})$};
  \node[outbox, right=18pt of estep] (val) {Select best\\round on \texttt{val}};
  \draw[arr] (warm) -- (mstep);
  \draw[arr] (mstep.15) to[bend left=18] node[lbl, above=2pt] {cal $\hat{\sigma}^2_{\text{ale}}$} (estep.165);
  \draw[arr] (estep.195) to[bend left=18] node[lbl, below=2pt] {$r=1\dots 4$: $(\bm{\mu}_{\bm{E}_i}, \bm{\Sigma}_{\bm{E}_i})$} (mstep.-15);
  \draw[arr] (estep) -- (val);
\end{tikzpicture}
\end{center}

\textbf{Warm-start (Round 0).} Zero embeddings give zero weight--output cross-covariance on embedding input weights $\mathbf{W}^{e}$. We therefore run one online diagonal epoch on \texttt{fit} to break symmetry, calibrate $\hat{\sigma}^2_{\text{ale}}$ on \texttt{cal}, and immediately erase online drift by re-inferring all seen series from $\mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$ against the frozen Round-0 LSTM.

\textbf{Alternating rounds ($r=1,\dots,4$).} Each round uses one M-step epoch (matching \texttt{online\_diag}'s 5-epoch total budget):
\begin{enumerate}
\setlength{\itemsep}{1pt}
\item \textbf{M-step (embeddings fixed):} Train LSTM weights $\bm{\Theta}$ for one cuTAGI epoch on \texttt{fit} using fixed $(\bm{\mu}_{\bm{E}_i}^{(r-1)}, \operatorname{diag}(\bm{\Sigma}_{\bm{E}_i}^{(r-1)}))$ via \texttt{forecast\_with\_embeddings} at step-1 training noise $0.25$.
\item \textbf{E-step (LSTM fixed):} Calibrate $\hat{\sigma}^2_{\text{ale}}$ on \texttt{cal}, then run two damped Gauss-Newton Laplace passes from $\mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$:
$$\bm{\Lambda}_i^{(p)} = \sum_{t\in\mathcal{T}_i} \frac{\bm{g}_{i,t}^{(p)}\bm{g}_{i,t}^{(p)\intercal}}{v^{\text{net},(p)}_{i,t}+\hat{\sigma}^2_{\text{ale}}}, \qquad \bm{\eta}_i^{(p)} = \sum_{t\in\mathcal{T}_i} \frac{\tilde{y}_{i,t}^{(p)}\,\bm{g}_{i,t}^{(p)}}{v^{\text{net},(p)}_{i,t}+\hat{\sigma}^2_{\text{ale}}}, \qquad \bm{\Sigma}_{\bm{E}_i}^{(p)} = \big(\bm{\Sigma}_0^{-1}+\bm{\Lambda}_i^{(p)}\big)^{-1}, \qquad \bm{\mu}^{\text{raw},(p)}_i = \bm{\Sigma}_{\bm{E}_i}^{(p)}\bm{\eta}_i^{(p)}.$$
Pass 1 sets $\bm{m}_i^{(1)} = 0.3\bm{m}_i^{(0)} + 0.7\bm{\mu}^{\text{raw},(1)}_i$; pass 2 re-linearizes at $\bm{m}_i^{(1)}$ and outputs $(\bm{\mu}_{\bm{E}_i}^{(r)}, \bm{\Sigma}_{\bm{E}_i}^{(r)})$.
\end{enumerate}
Validation RMSE selects the best round $r^{*}$. Unseen series run the same two-pass E-step from $\mathbf{0}$ on \texttt{prefix} using frozen $\bm{\Theta}^{(r^{*})}$.

\section*{2. Results and Remaining Gaps}
Alternating EM repairs the \texttt{posthoc\_full} breakdown and beats \texttt{online\_diag} across every \texttt{periodic\_shape} metric: unseen $\rho$ rises $0.173 \to 0.217$, unseen 1-NN rises $57.5\% \to 69.4\%$, unseen donor gain rises $7.0\% \to 9.0\%$, and unseen RMSE/LL/CRPS improve to $0.342 / -0.349 / 0.190$. On seen \texttt{dynamical\_response} series, similarity rises $0.654 \to 0.683$ and LL improves $-0.591 \to -0.585$.

Two defects persist. First, the fixed isotropic prior leaves all eight dimensions active (effective rank $6.52$ on Periodic and $4.65$ on Dynamical vs.\ true rank $3$). Second, two batch passes from $\mathbf{0}$ still under-converge on unseen nonlinear dynamical prefixes (unseen RMSE $0.468$ vs.\ $0.441$ for \texttt{online\_diag}). Method 4 resolves both.

""" + tbl + r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=0.78\linewidth]{../figures/similarity_comparison.pdf}
\vspace{-6pt}
\caption{Seen and unseen pairwise similarity Spearman $\rho$ across all methods (mean $\pm$ SD, 5 seeds).}
\end{figure}
\end{document}
"""


def build_04_em_eb() -> str:
    tbl = results_table(
        ["online_diag", "em_full", "em_eb", "em_eb_seq"],
        ["em_eb", "em_eb_seq"],
        "Trace-Normalized Empirical-Bayes Prior (EM+EB) and Sequential EKF+Laplace upgrade (EM+EB EKF), 5 seeds.",
    )
    return PREAMBLE + r"""\titleblock{Method 4: Empirical-Bayes Prior Shrinkage and EKF+Laplace (\texttt{em\_eb}, \texttt{em\_eb\_seq})}{Rotation-invariant ARD covariance shrinkage and sequential nonlinear prefix inference}

\section*{1. Model and Update Equations}
This method adds two targeted components to \texttt{em\_full}: a rotation-invariant Empirical-Bayes (EB) prior covariance to collapse nuisance coordinates, and a two-phase EKF+Laplace encoder (\texttt{em\_eb\_seq}) to reach the exact nonlinear mode on unseen prefixes.

\begin{center}
\begin{tikzpicture}[node distance=14pt]
  \node[box] (em) {Seen EM loop\\($\bm{\Theta} \leftrightarrow \bm{E}_i$)};
  \node[prior, right=22pt of em] (eb) {Trace-norm EB prior\\$\bm{\Sigma}_0 \leftarrow \frac{\mathtt{E}\sigma_0^2}{\operatorname{tr}(\tilde{\bm{\Sigma}}_0)}\tilde{\bm{\Sigma}}_0$};
  \node[box, right=42pt of eb, fill=blue!9] (pha) {\textbf{Unseen Phase A}\\Chronological EKF\\(chunks of 10 steps)};
  \node[outbox, right=28pt of pha] (phb) {\textbf{Unseen Phase B}\\4-pass Laplace\\from frozen $\bm{\Sigma}_0$};
  \draw[arr] (em.15) to[bend left=14] (eb.165);
  \draw[arr] (eb.195) to[bend left=14] (em.-15);
  \draw[darr] (eb) -- node[lbl, above=2pt] {freeze $\bm{\Theta},\bm{\Sigma}_0$} (pha);
  \draw[arr] (pha) -- node[lbl, above=2pt] {$\bm{m}_i^{\text{ekf}}$} (phb);
\end{tikzpicture}
\end{center}

\textbf{Trace-normalized EB prior (\texttt{em\_eb}).} Because LSTM weights can rotate the latent subspace, diagonal ARD misses rotated nuisance axes. After each seen-series E-step, we form the full posterior second moment and normalize its trace to the fixed budget $\mathtt{E}\sigma_0^2 = 0.8$:
$$\tilde{\bm{\Sigma}}_0 = \frac{1}{\mathtt{N}_{\text{seen}}}\sum_{i=1}^{\mathtt{N}_{\text{seen}}}\Big(\bm{\mu}_{\bm{E}_i}\bm{\mu}_{\bm{E}_i}^{\intercal} + \bm{\Sigma}_{\bm{E}_i}\Big) + \epsilon_{\text{floor}}\mathbf{I}_{\mathtt{E}}, \qquad \bm{\Sigma}_0 \leftarrow \frac{\mathtt{E}\sigma_0^2}{\operatorname{tr}(\tilde{\bm{\Sigma}}_0)}\,\tilde{\bm{\Sigma}}_0 + \epsilon_{\text{floor}}\mathbf{I}_{\mathtt{E}}, \quad \epsilon_{\text{floor}}=10^{-4}.$$
Trace normalization blocks scale drift ($\bm{e}_i \to \alpha\bm{e}_i$, $\mathbf{W}^{e}\to\alpha^{-1}\mathbf{W}^{e}$) that would saturate LSTM gates, while shifting prior variance from uninformative directions into the active 3D subspace.

\textbf{Sequential EKF + Iterated Laplace (\texttt{em\_eb\_seq}).} Seen E-steps run four damped Gauss-Newton passes ($\lambda_{\text{damp}}=0.6$). Unseen prefixes infer $(\bm{\mu}_{\bm{E}_i}, \bm{\Sigma}_{\bm{E}_i})$ in two phases under the frozen LSTM and frozen $\bm{\Sigma}_0$:
\begin{enumerate}
\setlength{\itemsep}{1pt}
\item \textbf{Phase A (Chronological full-covariance EKF walk):} Initialize $(\bm{\Lambda}_i^{(0)}, \bm{\eta}_i^{(0)}) = (\bm{\Sigma}_0^{-1}, \mathbf{0})$ and march across chronological prefix chunks $b=1,\dots,\mathtt{B}_{\text{pre}}$ of width $10$. Linearizing chunk $b$ at $\bm{m}_i^{(b-1)}$ gives $(\Delta\bm{\Lambda}_{i,b}, \Delta\bm{\eta}_{i,b})$ and updates:
$$\bm{\Lambda}_i^{(b)} = \bm{\Lambda}_i^{(b-1)} + \Delta\bm{\Lambda}_{i,b}, \qquad \bm{\eta}_i^{(b)} = \bm{\eta}_i^{(b-1)} + \Delta\bm{\eta}_{i,b}, \qquad \bm{m}_i^{(b)} = 0.25\,\bm{m}_i^{(b-1)} + 0.75\,(\bm{\Lambda}_i^{(b)})^{-1}\bm{\eta}_i^{(b)}.$$
\item \textbf{Phase B (Order-invariant Laplace refinement):} Starting from $\bm{m}_i^{(\mathtt{B}_{\text{pre}})}$, run four damped Gauss-Newton passes ($\lambda_{\text{damp}}=0.6$) over the full prefix from the frozen prior $\mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$. Phase B removes chunk-order dependence and locks onto the nonlinear full-covariance mode.
\end{enumerate}

\section*{2. Results}
Trace-normalized EB shrinkage cuts effective rank immediately ($6.52 \to 5.21$ on Periodic; $4.65 \to 3.26$ on Dynamical, matching true rank $3$). Adding EKF+Laplace (\texttt{em\_eb\_seq}) removes the unseen dynamical error gap and delivers the \textbf{best unseen 1-step forecasts of all 13 arms on both regimes}: Periodic unseen RMSE $0.341$, LL $-0.346$, CRPS $0.190$ (unseen $\rho$ up $+42\%$ over \texttt{online\_diag}, $0.173 \to 0.246$); Dynamical unseen RMSE $0.433$ (vs.\ $0.441$ \texttt{online\_diag}), LL $-0.583$, CRPS $0.234$, unseen $\rho=0.688$, and unseen subspace $R^2=0.526 \pm 0.052$ (vs.\ $0.387 \pm 0.177$).

""" + tbl + r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=0.50\linewidth]{../figures/unseen_forecast_uncertainty.pdf}
\vspace{-6pt}
\caption{Unseen \texttt{dynamical\_response} test trajectory (seed 11) from \texttt{em\_eb\_seq}, showing nested $\pm 1\sigma_{\text{epi}}$ (blue) and $\pm 1\sigma_{\text{total}}$ (green) bands.}
\end{figure}
\end{document}
"""


def build_05_em_gmm() -> str:
    tbl = results_table(
        ["online_diag", "em_eb_seq", "em_gmm", "em_gmm_seq"],
        ["em_gmm", "em_gmm_seq"],
        "Hierarchical Gaussian Mixture Prior (EM+GMM) and EKF+Laplace upgrade (EM+GMM EKF), 5 seeds.",
    )
    return PREAMBLE + r"""\titleblock{Method 5: Hierarchical Gaussian Mixture Prior (\texttt{em\_gmm}, \texttt{em\_gmm\_seq})}{Exact linearized component evidence and moment-matched mixture posteriors}

\section*{1. Model and Update Equations}
A unimodal prior $\mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$ pulls every series toward the origin. When series form latent families, \texttt{em\_gmm} replaces that prior with a $\mathtt{K}$-component Gaussian Mixture:
$$f(\bm{e}_i) = \sum_{k=1}^{\mathtt{K}} \pi_k\,\mathcal{N}(\bm{e}_i;\, \bm{m}_k,\, \mathbf{C}_k), \qquad \sum_{k=1}^{\mathtt{K}} \pi_k = 1, \quad \pi_k > 0.$$
To avoid leaking $\mathtt{K}_{\text{true}}=4$, round 1 fits candidates $\mathtt{K} \in \{2,4,6\}$ on \texttt{fit} sufficient statistics and selects $\mathtt{K}^{*}$ strictly by \texttt{val} Gaussian NLL.

\begin{center}
\begin{tikzpicture}[node distance=13pt]
  \node[box] (stats) {Series stats\\$(\bm{\Lambda}_i, \bm{\eta}_i)$};
  \node[prior, right=16pt of stats] (comp) {Condition $\mathtt{K}$ components\\$(\bm{\mu}_{i|k},\bm{\Sigma}_{i|k}),\; \ln\mathcal{L}_{i,k}$};
  \node[box, right=16pt of comp] (resp) {Bayes weights\\$\gamma_{i,k} \propto \pi_k\mathcal{L}_{i,k}$};
  \node[outbox, right=16pt of resp] (coll) {Moment-matched collapse\\$(\bm{\mu}_{\bm{E}_i}, \bm{\Sigma}_{\bm{E}_i})$};
  \node[prior, below=10pt of comp] (mstep) {Hierarchical prior M-step: update $(\pi_k, \bm{m}_k, \mathbf{C}_k)$ (trace-normalized)};
  \draw[arr] (stats) -- (comp);
  \draw[arr] (comp) -- (resp);
  \draw[arr] (resp) -- (coll);
  \draw[darr] (resp.south) |- (mstep.east);
  \draw[darr] (mstep.north) -- (comp.south);
\end{tikzpicture}
\end{center}

\textbf{Exact linearized component evidence and posterior collapse.} Given $(\bm{\Lambda}_i, \bm{\eta}_i)$, conditioning component $k$ yields a closed-form Gaussian posterior and exact log marginal evidence (up to a data-only constant):
$$\bm{\Sigma}_{i|k} = \big(\mathbf{C}_k^{-1} + \bm{\Lambda}_i\big)^{-1}, \qquad \bm{\mu}_{i|k} = \bm{\Sigma}_{i|k}\big(\mathbf{C}_k^{-1}\bm{m}_k + \bm{\eta}_i\big),$$
$$\ln\mathcal{L}_{i,k} = \tfrac{1}{2}\Big(\ln|\bm{\Sigma}_{i|k}| - \ln|\mathbf{C}_k| + \bm{\mu}_{i|k}^{\intercal}\bm{\Sigma}_{i|k}^{-1}\bm{\mu}_{i|k} - \bm{m}_k^{\intercal}\mathbf{C}_k^{-1}\bm{m}_k\Big) + \text{const}_i, \qquad \gamma_{i,k} = \frac{\pi_k\exp(\ln\mathcal{L}_{i,k})}{\sum_{j=1}^{\mathtt{K}}\pi_j\exp(\ln\mathcal{L}_{i,j})}.$$
Exact moment matching collapses the posterior mixture into one Gaussian for cuTAGI while keeping between-component variance:
$$\bm{\mu}_{\bm{E}_i} = \sum_{k=1}^{\mathtt{K}} \gamma_{i,k}\bm{\mu}_{i|k}, \qquad \bm{\Sigma}_{\bm{E}_i} = \sum_{k=1}^{\mathtt{K}} \gamma_{i,k}\Big(\bm{\Sigma}_{i|k} + (\bm{\mu}_{i|k}-\bm{\mu}_{\bm{E}_i})(\bm{\mu}_{i|k}-\bm{\mu}_{\bm{E}_i})^{\intercal}\Big).$$

\textbf{Trace-normalized hierarchical M-step.} With $N_k = \sum_{i=1}^{\mathtt{N}_{\text{seen}}}\gamma_{i,k}$ and Dirichlet smoothing $\alpha_0=0.5$, the prior updates are:
$$\pi_k \leftarrow \frac{N_k+\alpha_0}{\mathtt{N}_{\text{seen}}+\mathtt{K}\alpha_0}, \qquad \bm{m}_k \leftarrow \frac{1}{N_k}\sum_{i=1}^{\mathtt{N}_{\text{seen}}}\gamma_{i,k}\bm{\mu}_{i|k}, \qquad \mathbf{C}_k \leftarrow \frac{1}{N_k}\sum_{i=1}^{\mathtt{N}_{\text{seen}}}\gamma_{i,k}\Big(\bm{\Sigma}_{i|k}+(\bm{\mu}_{i|k}-\bm{m}_k)(\bm{\mu}_{i|k}-\bm{m}_k)^{\intercal}\Big)+\epsilon_{\text{cov}}\mathbf{I}_{\mathtt{E}},$$
rescaled so $\operatorname{tr}(\sum_k \pi_k(\mathbf{C}_k+\bm{m}_k\bm{m}_k^{\intercal})) = \mathtt{E}\sigma_0^2$. In \texttt{em\_gmm\_seq}, unseen prefixes first run Phase A full-covariance EKF from the mixture mean and total covariance, then refine with four Phase B GMM Laplace passes under frozen $(\pi_k,\bm{m}_k,\mathbf{C}_k)$.

\section*{2. Results}
\texttt{em\_gmm\_seq} achieves the \textbf{highest unseen subspace $R^2$ of all 13 arms ($0.586 \pm 0.077$ vs.\ $0.387$ for \texttt{online\_diag})} and the \textbf{highest unseen Top-5 neighbor overlap ($0.646 \pm 0.031$)} on \texttt{dynamical\_response}, with $85.6\% \pm 3.6\%$ unseen 1-NN accuracy and better unseen RMSE/LL/CRPS than \texttt{online\_diag} ($0.439 / -0.596 / 0.236$). On \texttt{periodic\_shape}, it compresses effective rank from $5.66$ down to $2.59$ and reaches the best single-stage seen LL ($-0.339$). Pulling series toward cluster centers sharpens local neighborhood precision ($R^2$, Top-5, 1-NN), but slightly narrows within-cluster angular spread, placing global cosine $\rho$ ($0.596$) below unimodal \texttt{em\_eb\_seq} ($0.688$).

""" + tbl + r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=0.74\linewidth]{../figures/forecast_calibration.pdf}
\vspace{-6pt}
\caption{Unseen RMSE vs.\ log-likelihood (5 seeds). \texttt{em\_gmm\_seq} (red diamond) eliminates the unseen dynamical error gap and beats \texttt{online\_diag} on both regimes.}
\end{figure}
\end{document}
"""


def build_06_multistep_twostage() -> str:
    tbl = results_table(
        ["online_diag", "em_eb_ms", "em_gmm_ms", "em_eb_ms_2stage", "em_gmm_ms_2stage"],
        ["em_eb_ms", "em_eb_ms_2stage", "em_gmm_ms_2stage"],
        "Multi-Step (H=6) and Two-Stage Decoupled 1-Step arms vs.\ Online Diagonal baseline (mean $\pm$ SD, 5 seeds).",
    )
    return PREAMBLE + r"""\titleblock{Method 6: Multi-Step Objective and Two-Stage Readout (\texttt{em\_*\_ms}, \texttt{*\_2stage})}{Amplifying persistent-identity Fisher information while preserving 1-step accuracy}

\section*{1. Model and Update Equations}
One-step training from lookback $\mathtt{W}=16$ lets short-term autocorrelation explain most variance on \texttt{periodic\_shape}, producing small ID Jacobians and weak similarity ($\rho \approx 0.17\text{--}0.25$). Widening the linear readout to $\mathtt{H}=6$ direct outputs $\hat{\bm{y}}_{i,t} = [f_1,\dots,f_{\mathtt{H}}]^{\intercal}$ forces the LSTM to encode persistent series identity.

\begin{center}
\begin{tikzpicture}[node distance=14pt]
  \node[box, fill=blue!9] (s1) {\textbf{Stage 1: Multi-Step Encoder}\\$\mathtt{H}=6$ EM+EB/GMM LSTM\\$\bm{\Lambda}_i = \sum_{t,h} \bm{g}_{i,t,h}\bm{g}_{i,t,h}^{\intercal}/r_{i,t,h}$};
  \node[prior, right=16pt of s1] (emb) {Frozen Gaussian IDs\\$(\bm{\mu}_{\bm{E}_i}, \bm{\Sigma}_{\bm{E}_i})$\\(EKF+Laplace on unseen)};
  \node[box, right=16pt of emb, fill=teal!9] (s2) {\textbf{Stage 2: 1-Step Forecaster}\\Dedicated $\mathtt{H}=1$ cuTAGI LSTM\\trained on \texttt{fit} with frozen IDs};
  \node[outbox, right=16pt of s2] (out) {Test 1-step forecast\\$\sigma^2_{\text{epi}}=v^{\text{net,S2}}+\bm{g}^{\text{S2}\intercal}\bm{\Sigma}_{\bm{E}_i}\bm{g}^{\text{S2}}$};
  \draw[arr] (s1) -- (emb);
  \draw[arr] (emb) -- (s2);
  \draw[arr] (s2) -- (out);
\end{tikzpicture}
\end{center}

\textbf{Multi-step Fisher accumulation (\texttt{em\_eb\_ms}, \texttt{em\_gmm\_ms}).} Calling \texttt{input\_sensitivity(h)} for $h=0,\dots,\mathtt{H}-1$ forms $\mathbf{G}_{i,t} \in \mathbb{R}^{\mathtt{H}\times\mathtt{E}}$, and the E-step sums multi-horizon information using per-horizon noise $\hat{\sigma}^2_{\text{ale},h}$ calibrated on \texttt{cal}:
$$\bm{\Lambda}_i = \sum_{t\in\mathcal{T}_i}\sum_{h=1}^{\mathtt{H}} \frac{\bm{g}_{i,t,h}\bm{g}_{i,t,h}^{\intercal}}{v^{\text{net}}_{i,t,h}+\hat{\sigma}^2_{\text{ale},h}}, \qquad \bm{\eta}_i = \sum_{t\in\mathcal{T}_i}\sum_{h=1}^{\mathtt{H}} \frac{\tilde{y}_{i,t,h}\,\bm{g}_{i,t,h}}{v^{\text{net}}_{i,t,h}+\hat{\sigma}^2_{\text{ale},h}}.$$
During the cuTAGI M-step, step-1 training noise stays at $0.25$ while longer horizons scale by $\sigma^2_{\text{train},h} = 0.25\,\operatorname{clip}(\hat{\sigma}^2_{\text{ale},h}/\hat{\sigma}^2_{\text{ale},1},\, 1,\, 10)$ so unpredictable distant shocks never distort near-term weights.

\textbf{Two-stage decoupled readout (\texttt{em\_eb\_ms\_2stage}, \texttt{em\_gmm\_ms\_2stage}).} Sharing 24 hidden units across six horizons raises Periodic 1-step RMSE ($0.342 \to 0.359$). Decoupling representation from forecasting removes this penalty without leakage: Stage 1 fits the $\mathtt{H}=6$ encoder on \texttt{fit}/\texttt{cal}/\texttt{val} and infers frozen $(\bm{\mu}_{\bm{E}_i}, \bm{\Sigma}_{\bm{E}_i})$ (using EKF+Laplace on unseen \texttt{prefix}); Stage 2 trains a dedicated 1-step 24-unit cuTAGI LSTM on \texttt{fit} with those frozen embeddings, selects checkpoints on \texttt{val}, calibrates $\hat{\sigma}^2_{\text{ale}}$ on \texttt{cal}, and propagates full Stage-1 embedding covariance at test time.

\section*{2. Results}
Multi-step supervision drives the largest neural similarity gains on both regimes. On \texttt{periodic\_shape}, \texttt{em\_eb\_ms\_2stage} raises unseen $\rho$ by $+68\%$ over \texttt{online\_diag} ($0.173 \to 0.290$), unseen 1-NN from $57.5\% \to 79.4\%$, unseen $R^2$ from $0.157 \to \mathbf{0.299}$, and donor gain from $7.0\% \to \mathbf{19.0\%}$; \texttt{em\_gmm\_ms\_2stage} achieves the \textbf{best seen Periodic RMSE/LL/CRPS of all 13 arms ($0.337 / -0.326 / 0.187$)}. On \texttt{dynamical\_response}, \texttt{em\_eb\_ms\_2stage} achieves the \textbf{highest unseen $\rho$ ($0.697 \pm 0.044$)} and \textbf{highest donor gain ($57.1\%$)}, while \texttt{em\_gmm\_ms\_2stage} achieves the \textbf{highest unseen 1-NN ($86.3\%$)} and exact effective rank $\mathbf{3.01 \pm 0.62}$ (true $=3$); both beat \texttt{online\_diag} on unseen RMSE and LL.

""" + tbl + r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=0.82\linewidth]{../figures/embedding_geometry_dynamical.pdf}
\vspace{-6pt}
\caption{2D PCA of \texttt{dynamical\_response} embeddings (seed 11; $\bullet$ seen, $\triangle$ unseen). \texttt{2-Stage EB} recovers the four tetrahedral clusters cleanly.}
\end{figure}
\end{document}
"""


def build_07_cycle_pca() -> str:
    tbl = results_table(
        ["online_diag", "em_eb_seq", "em_eb_ms_2stage", "cycle_pca_ref"],
        ["cycle_pca_ref"],
        "Analytical Repeated-Cycle PCA vs.\ neural cuTAGI embedding methods (mean $\pm$ SD, 5 seeds).",
    )
    return PREAMBLE + r"""\titleblock{Method 7: Analytical Repeated-Cycle Empirical-Bayes Reference (\texttt{cycle\_pca\_ref})}{Whitened-PCA seasonal factor model contrasting periodic and dynamical regimes}

\section*{1. Model and Estimation}
\texttt{cycle\_pca\_ref} implements the non-neural repeated-cycle empirical-Bayes model previously tested on weekly HQ sensors. It models each complete cycle $\bm{x}_{i,c} \in \mathbb{R}^{\mathtt{P}}$ ($\mathtt{P}=24$, $c=1,\dots,\mathtt{C}$) as a shared mean curve plus a $d$-dimensional ($d=4$) series-specific mixture of shared basis shapes:
$$\bm{x}_{i,c} = \bm{\mu} + \mathbf{B}\bm{z}_i + \bm{\epsilon}_{i,c}, \qquad \bm{Z}_i \sim \mathcal{N}(\mathbf{0}, \bm{\Lambda}), \qquad \bm{E}_{i,c} \sim \mathcal{N}(\mathbf{0}, \mathbf{R}).$$

\begin{center}
\begin{tikzpicture}[node distance=12pt]
  \node[box] (cyc) {Complete cycles\\$\bm{x}_{i,1:\mathtt{C}} \in \mathbb{R}^{\mathtt{P}}$};
  \node[box, above right=2pt and 16pt of cyc] (rcov) {Within-cycle residuals\\$\mathbf{R} = \mathbf{L}\mathbf{L}^{\intercal}$ (shrunk)};
  \node[box, below right=2pt and 16pt of cyc] (avg) {Series cycle means\\$\bar{\bm{x}}_i - \bm{\mu}$};
  \node[prior, right=78pt of cyc] (svd) {Whiten $\mathbf{L}^{-1}$ + SVD\\$\mathbf{B}=\mathbf{L}\mathbf{V}_d,\; \bm{\Lambda}$};
  \node[outbox, right=16pt of svd] (cond) {Exact conditioning\\$(\bm{\mu}_{\bm{Z}_i}, \bm{\Sigma}_{\bm{Z}_i})$\\$\hat{y}_{i,t}=\mu_p+\mathbf{B}_{p,:}\bm{\mu}_{\bm{Z}_i}$};
  \draw[arr] (cyc.east) |- (rcov.west);
  \draw[arr] (cyc.east) |- (avg.west);
  \draw[arr] (rcov.east) -| (svd.north);
  \draw[arr] (avg.east) -| (svd.south);
  \draw[arr] (svd) -- (cond);
\end{tikzpicture}
\end{center}

\textbf{Whitened-PCA basis fit (seen \texttt{fit} cycles only).} Let $\bar{\bm{x}}_i = \frac{1}{\mathtt{C}}\sum_c \bm{x}_{i,c}$ and $\bm{\mu}=\frac{1}{\mathtt{N}_{\text{seen}}}\sum_i \bar{\bm{x}}_i$. Deviations around each series' mean cycle estimate the shrunk within-cycle noise covariance:
$$\hat{\mathbf{R}}_{\text{emp}} = \frac{1}{\mathtt{N}_{\text{seen}}(\mathtt{C}-1)}\sum_{i,c}(\bm{x}_{i,c}-\bar{\bm{x}}_i)(\bm{x}_{i,c}-\bar{\bm{x}}_i)^{\intercal}, \qquad \mathbf{R} = 0.85\,\hat{\mathbf{R}}_{\text{emp}} + 0.15\operatorname{diag}(\hat{\mathbf{R}}_{\text{emp}}) + 10^{-4}\mathbf{I}_{\mathtt{P}} = \mathbf{L}\mathbf{L}^{\intercal}.$$
Computing the SVD of whitened averages $\mathbf{L}^{-1}(\bar{\bm{x}}_i-\bm{\mu})$ yields leading right singular vectors $\mathbf{V}_d$ and eigenvalues $\{\tilde{\lambda}_j\}_{j=1}^{d}$. Mapping back gives $\mathbf{B}=\mathbf{L}\mathbf{V}_d$ and noise-corrected prior variances $\lambda_j = \max(\tilde{\lambda}_j - 1/\mathtt{C},\, 10^{-3})$.

\textbf{Exact conditioning and curve forecast.} For any seen or unseen series with $\mathtt{C}_i$ complete pre-test cycles:
$$\bm{\Sigma}_{\bm{Z}_i} = \big(\bm{\Lambda}^{-1} + \mathtt{C}_i\mathbf{B}^{\intercal}\mathbf{R}^{-1}\mathbf{B}\big)^{-1}, \qquad \bm{\mu}_{\bm{Z}_i} = \bm{\Sigma}_{\bm{Z}_i}\sum_{c=1}^{\mathtt{C}_i}\mathbf{B}^{\intercal}\mathbf{R}^{-1}(\bm{x}_{i,c}-\bm{\mu}).$$
At test phase $p = t \bmod \mathtt{P}$, the forecast is $\hat{y}_{i,t} = \mu_p + \mathbf{B}_{p,:}\bm{\mu}_{\bm{Z}_i}$ with $\sigma^2_{\text{epi},i,t} = \mathbf{B}_{p,:}\bm{\Sigma}_{\bm{Z}_i}\mathbf{B}_{p,:}^{\intercal}$ and calibrated $\hat{\sigma}^2_{\text{ale}}$ from \texttt{cal}.

\section*{2. Regime Contrast}
On \texttt{periodic\_shape}, \texttt{cycle\_pca\_ref} sets the similarity upper bound: unseen $\rho=0.855$, unseen 1-NN $=98.8\%$, unseen $R^2=0.922$, and effective rank $2.89$. Because it predicts a static curve without autoregressive dynamics, its 1-step forecasts lag every LSTM arm (unseen RMSE $0.384$, LL $-0.463$ vs.\ $0.341 / -0.346$ for \texttt{em\_eb\_seq}).

On \texttt{dynamical\_response}, independent exogenous forcing removes calendar alignment. \texttt{cycle\_pca\_ref} drops to random noise: unseen $\rho=-0.015$, unseen 1-NN $=20.0\%$, unseen $R^2=-0.058$, and unseen RMSE $=1.119$. Static cycle embeddings excel on aligned seasonal shapes (especially paired with a residual LSTM), whereas neural EM/EKF/2-Stage embeddings are essential when similarity lives in temporal dynamics.

""" + tbl + r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=0.76\linewidth]{../figures/data_setup_dynamical.pdf}
\vspace{-6pt}
\caption{Dynamical response setup (seed 11): raw trajectories (left) lack calendar alignment, while impulse responses (right) separate all four clusters.}
\end{figure}
\end{document}
"""


def build_08_hbl_tagi() -> str:
    tbl = results_table(
        ["online_diag", "em_eb_seq", "em_eb_ms_2stage", "hbl_posthoc", "hbl_l2", "hbl_factor", "cycle_pca_ref"],
        ["hbl_l2", "hbl_factor"],
        "Zero-hyperparameter HBL-TAGI vs.\ prior best neural arms and analytical Cycle PCA (mean $\pm$ SD, 5 seeds).",
    )
    return PREAMBLE + r"""\titleblock{Method 8: Hierarchical Bayesian Last-Layer TAGI (\texttt{hbl\_l2}, \texttt{hbl\_factor})}{Zero-hyperparameter exact closed-form inference and personalized TAGI backprop in a 1-step LSTM}

\section*{1. Diagnosis and Hierarchical Model}
Input-concatenated ID methods (\texttt{online\_diag}, \texttt{em\_*}) stall on \texttt{periodic\_shape} ($\rho \approx 0.17\text{--}0.29$) because initializing $\bm{\mu}_{\bm{E}_i}=\mathbf{0}$ zeros out $\operatorname{cov}(W^{e},Z)=\operatorname{var}(W^{e})\mu_e$, letting lookback weights absorb the signal before embedding weights move, while nonlinear input linearization overshoots on \texttt{dynamical\_response} and forces damping, chunking, trace-normalization, or multi-step two-stage pipelines.

\texttt{HBL-TAGI} keeps the exact 1-step 24-unit CUDA cuTAGI LSTM architecture ($\mathtt{A}=24$ hidden units, 5 epochs, identical prior variance $0.1$ and training noise $0.25$) and replaces the input lookup table with a \textbf{hierarchical Bayesian linear readout} over the augmented last-step hidden state $\tilde{\bm{H}}_{i,t} \equiv [\bm{H}_{i,t}^{\intercal},\; 1]^{\intercal} \in \mathbb{R}^{\mathtt{A}+1}$:
$$\bm{W}_i \sim \mathcal{N}(\bm{\mu}_0,\, \bm{\Sigma}_0), \qquad Y_{i,t}|\bm{H}_{i,t},\bm{W}_i \sim \mathcal{N}\!\big(\bm{W}_i^{\intercal}\tilde{\bm{H}}_{i,t},\, \sigma^2_{\text{ale}}\big).$$

\begin{center}
\begin{tikzpicture}[node distance=14pt]
  \node[box] (lstm) {1-Step CUDA LSTM\\$\bm{H}_{i,t}\sim\mathcal{N}(\bm{\mu}_{\bm{H}},\operatorname{diag}(\bm{v}_{\bm{H}}))$};
  \node[prior, right=20pt of lstm] (hier) {Hierarchical Prior\\$\bm{W}_i\sim\mathcal{N}(\bm{\mu}_0,\bm{\Sigma}_0)$\\Exact Type-II ML EB};
  \node[box, right=20pt of hier, fill=blue!9] (post) {Closed-Form Posterior\\$\bm{\Sigma}_{\bm{W}_i}=(\bm{\Sigma}_0^{-1}+\bm{\Lambda}_i)^{-1}$\\$\bm{\mu}_{\bm{W}_i}=\bm{\Sigma}_{\bm{W}_i}(\bm{\Sigma}_0^{-1}\bm{\mu}_0+\bm{\eta}_i)$};
  \node[outbox, right=18pt of post] (emb) {Canonical 8D ID\\$L_2$: $\mathbf{P}_8^{\intercal}\mathbf{G}_{\phi}^{1/2}(\bm{\mu}_{\bm{W}_i}-\bm{\mu}_0)$\\Factor: $\mathbb{E}[\bm{E}_i|\mathcal{D}_i]$};
  \draw[arr] (lstm) -- (hier);
  \draw[arr] (hier) -- (post);
  \draw[arr] (post) -- (emb);
  \draw[darr] (post.south) -- ++(0,-8pt) -| node[lbl, pos=0.25, below] {exact personalized TAGI backward pass through $\bm{\mu}_{\bm{W}_i}^{(h)}$ via \texttt{OutputUpdater}} (lstm.south);
\end{tikzpicture}
\end{center}

\textbf{Exact TAGI forward moments and personalized backward pass.} Writing $\bm{W}_i \sim \mathcal{N}(\bm{\mu}_{\bm{W}_i}, \bm{\Sigma}_{\bm{W}_i})$ with hidden weight mean $\bm{\mu}_{\bm{W}_i}^{(h)}$ and diagonal variance $\bm{v}_{\bm{W}_i}^{(h)}$, exact Gaussian product moment matching yields:
$$\mu_{Y_{i,t}} = \bm{\mu}_{\bm{W}_i}^{\intercal}\tilde{\bm{\mu}}_{\bm{H}_{i,t}}, \qquad v^{\text{net}}_{i,t} = \sum_{a=1}^{\mathtt{A}}\!\Big(\big(\mu_{\bm{W}_i,a}^{(h)}\big)^2 + v_{\bm{W}_i,a}^{(h)}\Big) v_{\bm{H}_{i,t},a}, \qquad v^{\text{id}}_{i,t} = \tilde{\bm{\mu}}_{\bm{H}_{i,t}}^{\intercal}\bm{\Sigma}_{\bm{W}_i}\tilde{\bm{\mu}}_{\bm{H}_{i,t}},$$
with exact variance decomposition $\sigma^2_{\text{epi},i,t} = v^{\text{net}}_{i,t} + v^{\text{id}}_{i,t}$ and $\sigma^2_{\text{total},i,t} = \sigma^2_{\text{epi},i,t} + \hat{\sigma}^2_{\text{ale}}$. With $s^2_{i,t} \equiv \sigma^2_{\text{epi},i,t} + \sigma^2_{\text{obs}}$, the output innovation projects back into hidden unit $a$ through series $i$'s personalized weight $\mu_{\bm{W}_i,a}^{(h)}$:
$$\delta_{\mu,H_a} = \mu_{\bm{W}_i,a}^{(h)}\,\frac{y_{i,t}-\mu_{Y_{i,t}}}{s^2_{i,t}}, \qquad \delta_{v,H_a} = -\frac{\big(\mu_{\bm{W}_i,a}^{(h)}\big)^2}{s^2_{i,t}},$$
realized on CUDA via \texttt{OutputUpdater.update} with exact pseudo-observations $v^{\text{pseudo}}_{i,t,a} = s^2_{i,t}/(\mu_{\bm{W}_i,a}^{(h)})^2 - v_{\bm{H}_{i,t},a} > 0$ and $y^{\text{pseudo}}_{i,t,a} = \mu_{\bm{H}_{i,t},a} + (y_{i,t}-\mu_{Y_{i,t}})/\mu_{\bm{W}_i,a}^{(h)}$ (verified against native \texttt{Sequential(LSTM, Linear)} to $3.9\times 10^{-8}$).

\textbf{Closed-form Empirical Bayes and canonical 8D embeddings (zero new hyperparameters).} Because $Y_{i,t}$ is strictly linear in $\bm{W}_i$ and $\bm{h}_{i,t}\in(-1,1)^{\mathtt{A}}$ is bounded, exact Type-II ML EM over seen sufficient statistics $(\bm{\Lambda}_i,\bm{\eta}_i)$ with $r_{i,t}=v^{\text{net}}_{i,t}+\hat{\sigma}^2_{\text{ale}}$ converges monotonically with zero damping, chunking, or trace-normalization:
$$\bm{\mu}_0 \leftarrow \frac{1}{\mathtt{N}_{\text{seen}}}\sum_{i=1}^{\mathtt{N}_{\text{seen}}}\bm{\mu}_{\bm{W}_i}, \qquad \bm{\Sigma}_0 \leftarrow \frac{1}{\mathtt{N}_{\text{seen}}}\sum_{i=1}^{\mathtt{N}_{\text{seen}}}\Big((\bm{\mu}_{\bm{W}_i}-\bm{\mu}_0)(\bm{\mu}_{\bm{W}_i}-\bm{\mu}_0)^{\intercal}+\bm{\Sigma}_{\bm{W}_i}\Big).$$
Unseen series condition the frozen $(\bm{\mu}_0,\bm{\Sigma}_0)$ over \texttt{prefix} in one closed-form pass. With seen hidden Gram matrix $\mathbf{G}_\phi \equiv \frac{1}{\mathtt{M}_{\text{fit}}}\sum_m \tilde{\bm{\mu}}_{\bm{H},m}\tilde{\bm{\mu}}_{\bm{H},m}^{\intercal}$, two canonical 8D embeddings require zero extra parameters: (1) \textbf{$L_2$ functional (\texttt{hbl\_l2})}: $\bm{\mu}_{\bm{E}_i}^{(L_2)} = \mathbf{P}_8^{\intercal}\mathbf{G}_\phi^{1/2}(\bm{\mu}_{\bm{W}_i}-\bm{\mu}_0)$ where $\mathbf{P}_8$ are the top-8 eigenvectors of $\mathbf{G}_\phi^{1/2}\bm{\Sigma}_0\mathbf{G}_\phi^{1/2}$; (2) \textbf{Canonical factor (\texttt{hbl\_factor})}: under $\bm{W}_i = \bm{\mu}_0 + \mathbf{B}\bm{E}_i$, $\bm{E}_i \sim \mathcal{N}(\mathbf{0},\mathbf{I}_8)$ with $\mathbf{B}=\mathbf{U}_8\mathbf{D}_8^{1/2}$ from $\bm{\Sigma}_0$, exact conditioning yields $\bm{\mu}_{\bm{E}_i} = (\mathbf{I}_8+\mathbf{B}^{\intercal}\bm{\Lambda}_i\mathbf{B})^{-1}\mathbf{B}^{\intercal}(\bm{\eta}_i-\bm{\Lambda}_i\bm{\mu}_0)$.

\section*{2. Results}
Coupling the personalized TAGI backward pass with closed-form hierarchical EB dominates every prior arm on both regimes without a single added hyperparameter. On \texttt{periodic\_shape}, \texttt{hbl\_l2} raises unseen $\rho$ by $+366\%$ over \texttt{online\_diag} ($0.173 \to \mathbf{0.807}$), collapses effective rank to $\mathbf{2.89\pm 0.10}$ (matching \texttt{Cycle PCA} and true rank 3), lifts donor gain to $\mathbf{52.6\%}$, and cuts unseen RMSE to $\mathbf{0.318}$ (LL $\mathbf{-0.273}$, CRPS $\mathbf{0.177}$, 95\% coverage $94.7\%$); \texttt{hbl\_factor} ties analytical \texttt{Cycle PCA} on unseen 1-NN ($\mathbf{98.8\%}$) and reaches U-$R^2 = \mathbf{0.872}$. On \texttt{dynamical\_response}, \texttt{hbl\_factor} achieves the highest similarity ($\mathbf{0.760}$ unseen $\rho$, $\mathbf{88.7\%}$ U-1NN), \texttt{hbl\_l2} achieves the highest U-$R^2$ ($\mathbf{0.747}$ vs.\ $0.387$ baseline) and donor gain ($\mathbf{59.7\%}$), and both achieve the lowest unseen RMSE ($\mathbf{0.424}$), highest LL ($\mathbf{-0.555}$), and lowest CRPS ($\mathbf{0.229}$). The uncoupled ablation \texttt{hbl\_posthoc} lags strongly on Periodic ($0.570$ vs.\ $0.807$) and forecasts ($0.334/0.445$ vs.\ $0.318/0.424$), confirming the decisive role of personalized TAGI backpropagation.

""" + tbl + r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=0.78\linewidth]{../figures/embedding_geometry_periodic.pdf}\\[4pt]
\includegraphics[width=0.78\linewidth]{../figures/embedding_geometry_dynamical.pdf}
\vspace{-4pt}
\caption{2D PCA of true $\check{\bm{z}}$, \texttt{online\_diag}, and \texttt{HBL-TAGI (Factor)} (seed 11; $\bullet$ seen, $\triangle$ unseen) on \texttt{periodic\_shape} (top) and \texttt{dynamical\_response} (bottom).}
\end{figure}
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
    ("08_hbl_tagi", build_08_hbl_tagi),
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
    for ext in (".aux", ".log", ".out"):
        aux = PAPER_DIR / f"{stem}{ext}"
        if aux.exists():
            aux.unlink()
    info = subprocess.run(["pdfinfo", str(PAPER_DIR / f"{stem}.pdf")], capture_output=True, text=True, check=True)
    for line in info.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":")[1].strip())
    raise RuntimeError(f"Could not read page count for {stem}.pdf")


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
    print(f"All {len(PAPERS)} single-column LaTeX papers with TikZ diagrams compiled cleanly within <= 2 pages.")


if __name__ == "__main__":
    main()
