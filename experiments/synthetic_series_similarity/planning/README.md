# Synthetic Series Similarity & Bayesian Embedding Learning

- **Branch:** `exp/synthetic_series_similarity`
- **Worktree:** `.worktrees/synthetic_series_similarity`

## Research question and hypothesis

- **Question:** How can we improve direct Bayesian per-series embeddings inside a global CUDA cuTAGI sequential LSTM so that learned embeddings simultaneously recover the **true underlying pairwise similarity structure** among time series and produce **more accurate, better-calibrated probabilistic forecasts** for both seen and held-out unseen series?
- **Diagnosis of current baseline failure modes:**
  1. *Coordinate-system drift:* In online joint training (`EmbeddingLayer` + tied `forecast_with_embeddings`), LSTM weights and IDs co-adapt in a single pass. Identical series updated at different steps experience different local Jacobians $\bm{g}_{i,t}$, pushing them into inconsistent embedding directions.
  2. *Diagonal covariance and isotropic prior:* Diagonal updates neglect cross-coordinate posterior couplings in $\mathbf{G}_i^{\intercal}\mathbf{R}_i^{-1}\mathbf{G}_i$, while a fixed isotropic prior $\mathcal{N}(\mathbf{0}, 0.1\,\mathbf{I}_{\mathtt{E}})$ leaves overparameterized nuisance coordinates active and distorts cosine/Euclidean similarity.
  3. *Short-horizon identifiability:* One-step-ahead forecasting allows the LSTM to rely heavily on recent observations $x_{i,t-\mathtt{W}+1:t}$, attenuating the evidence available to identify persistent series characteristics.
  4. *Unimodal prior:* An independent zero-mean Gaussian prior cannot borrow statistical strength across series belonging to the same latent family when histories are noisy or short.
- **Hypotheses:**
  - **H1 (Alternating EM with full-covariance E-step):** Alternating frozen-LSTM full-covariance Gaussian re-inference of all series IDs from a shared prior (E-step, re-linearized each round) with cuTAGI LSTM weight updates (M-step) eliminates coordinate drift and improves both similarity recovery and probabilistic forecast quality.
  - **H2 (Empirical-Bayes prior covariance / ARD shrinkage):** Updating a shared full empirical-Bayes prior covariance $\bm{\Sigma}_0$ across seen series collapses nuisance dimensions in any rotation of the embedding space, concentrating variance in the true latent subspace and improving pairwise similarity recovery.
  - **H3 (Multi-step direct $\mathtt{H}$-step objective):** Training the LSTM to forecast $\mathtt{H}=6$ steps ahead simultaneously forces greater reliance on persistent series identity, strengthening ID Jacobians and improving both similarity geometry and multi-step forecasts.
  - **H4 (Hierarchical Gaussian Mixture prior):** Replacing the unimodal prior with an empirical-Bayes $\mathtt{K}$-component Gaussian Mixture prior pools information across latent series families via exact linearized component evidence, improving neighbor/cluster similarity and held-out unseen-series prefix inference.

## Dataset and split

We construct a **two-regime synthetic panel suite** where every series $i \in \{1,\dots,\mathtt{N}\}$ has a known ground-truth latent vector $\check{\bm{z}}_i \in \mathbb{R}^{3}$ drawn from $\mathtt{K}_{\text{true}} = 4$ balanced clusters (centers on a regular 3D tetrahedron of radius $1.2$, isotropic within-cluster standard deviation $0.35$). This provides both continuous ground-truth similarity (pairwise cosine and Euclidean distances in $\check{\bm{z}}$-space) and discrete family membership $c_i \in \{0,1,2,3\}$.

- **Panel size:** $\mathtt{N} = 96$ series per regime, split by series identity into:
  - **Seen series ($\mathtt{N}_{\text{seen}} = 64$, 16 per cluster):** used to train the LSTM, calibrate observation noise, select validation hyperparameters, and evaluate temporal generalization.
  - **Unseen series ($\mathtt{N}_{\text{unseen}} = 32$, 8 per cluster):** never used during LSTM training, noise calibration, or prior estimation; inferred strictly from their prefix using the frozen LSTM and frozen prior, then evaluated on a disjoint future test horizon.
- **Chronological split ($\mathtt{T} = 192$ steps per series, lookback $\mathtt{W} = 16$, horizon $\mathtt{H} = 6$):**
  - `fit`: $t \in [0, 108)$ (targets up to $t=107$) — LSTM training and seen-series E-step updates.
  - `cal`: $t \in [108, 132)$ — disjoint noise variance calibration ($\hat{\sigma}^2_{\text{ale}}$ via Gaussian marginal likelihood).
  - `val`: $t \in [132, 162)$ — model / round selection and GMM component-count selection ($\mathtt{K} \in \{2, 4, 6\}$).
  - `test`: $t \in [162, 192)$ — held-out final evaluation (touched once).
  - For unseen series, `prefix` $= [0, 132)$ is used only to infer $(\bm{\mu}_{\bm{E}_i}, \bm{\Sigma}_{\bm{E}_i})$, and `test` $= [162, 192)$ is scored.
- **Preprocessing (leakage-free):** Each seen series is standardized using mean and standard deviation computed strictly on `fit` ($[0, 108)$); each unseen series is standardized strictly on its `prefix` ($[0, 132)$). This prevents any method from inferring similarity trivially from level or amplitude scale.
- **Two synthetic regimes:**
  1. **`periodic_shape`:** Period $P = 24$ nonlinear harmonic curve $s_i(t)$ determined by $\check{\bm{z}}_i$, plus correlated AR(1) residuals ($\rho = 0.55$, innovation SD $0.25$). LSTM inputs at step $\tau$: $[x_{i,\tau}, \sin(2\pi\tau/24), \cos(2\pi\tau/24), \bm{e}_i]$.
  2. **`dynamical_response`:** Non-periodic 2D damped oscillatory system driven by a shared causal exogenous AR(1) forcing $u_\tau$ ($\phi_u = 0.85$), where $\check{\bm{z}}_i$ controls decay rate $r_i$, rotation frequency $\omega_i$, and nonlinear input response $(\beta_i, \gamma_i)$. Static calendar/profile methods fail here; similarity must be learned from temporal dynamics. LSTM inputs at step $\tau$: $[x_{i,\tau}, u_\tau, 0, \bm{e}_i]$ (or 2-feature $[x_{i,\tau}, u_\tau]$ + $\bm{e}_i$).
- **Data seeds:** Each experimental seed $s \in \{11, 22, 33, 44, 55\}$ controls both the synthetic panel realization and all neural initializations/minibatch permutations.

## Baselines and metrics

All neural arms share an identical CUDA cuTAGI sequential LSTM backbone (1 LSTM layer, $\mathtt{A} = 24$ hidden units, lookback $\mathtt{W} = 16$, batch size $\mathtt{B} = 64$, embedding dimension $\mathtt{E} = 8$ — deliberately overparameterized vs. true rank $3$ to test nuisance-dimension collapse):

1. `no_id`: Zero-ID LSTM control.
2. `online_diag`: Current cuTAGI online diagonal `EmbeddingLayer` + tied `forecast_with_embeddings` + calibrated noise.
3. `posthoc_full`: Frozen `online_diag` LSTM + single-pass full-covariance Gaussian re-conditioning (as in `hq_structured_id`).
4. `em_full`: Alternating EM (4 rounds) with full-covariance E-step from shared isotropic prior $\mathcal{N}(\mathbf{0}, 0.1\,\mathbf{I}_{\mathtt{E}})$.
5. `em_eb`: Alternating EM + shared full empirical-Bayes prior covariance $\bm{\Sigma}_0$ (rotation-invariant ARD shrinkage).
6. `em_eb_ms`: `em_eb` + direct $\mathtt{H}=6$-step forecasting objective.
7. `em_gmm_ms`: `em_eb_ms` + hierarchical $\mathtt{K}$-component Gaussian Mixture prior on series IDs ($\mathtt{K} \in \{2, 4, 6\}$ selected by validation marginal likelihood/RMSE).
8. `cycle_pca_ref`: Non-neural analytical reference (`RepeatedCycleEmbedding`, period 24, dim 4) to contrast periodic vs. dynamical regimes.

**Metrics (mean $\pm$ sample SD across 5 seeds, reported separately for Seen and Unseen series on standardized scale):**
- *Similarity & representation recovery:*
  - Pairwise cosine similarity Spearman rank correlation (`sim_spearman`) vs. ground-truth $\check{\bm{z}}$ cosine similarity.
  - Pairwise Euclidean distance Spearman rank correlation (`dist_spearman`) vs. ground-truth $\check{\bm{z}}$ Euclidean distance.
  - Top-5 nearest-neighbor overlap (`top5_overlap`) vs. true $\check{\bm{z}}$ neighbors.
  - Leave-one-out 1-NN cluster accuracy (`cluster_1nn`) on true latent family $c_i$ (unsupervised).
  - Cross-series linear subspace $R^2$ (`subspace_r2`: linear map from $\bm{\mu}_{\bm{E}}$ to $\check{\bm{z}}$ fitted on seen, evaluated on unseen) and effective rank (`eff_rank`) of posterior means.
  - Functional donor-swap gap: nearest-neighbor donor RMSE vs. 5-random-donor RMSE (`donor_gain_pct`).
- *Probabilistic forecasting (step-1 for all arms, plus 6-step for multi-step arms):*
  - RMSE, MAE, Gaussian log-likelihood (LL), Gaussian CRPS, 1-SD and 95% empirical coverage, and strict variance decomposition verification ($\sigma^2_{\text{total}} = \sigma^2_{\text{epi}} + \sigma^2_{\text{ale}}$).

## Expected outcome

- On `periodic_shape`, `em_full` and `em_eb` should substantially improve similarity correlation and neighbor overlap over `online_diag` and `posthoc_full`; `em_eb_ms` and `em_gmm_ms` should approach or match the analytical `cycle_pca_ref` in similarity while delivering superior probabilistic forecasts.
- On `dynamical_response`, `cycle_pca_ref` should fail (near-random similarity), whereas `em_eb_ms` and `em_gmm_ms` should strongly recover the latent dynamical similarity (both on seen and unseen series), collapse the effective embedding rank toward $\approx 3$, and achieve the lowest RMSE/CRPS and highest LL.

## Toy-problem check

- **Problem:**
  1. *Exact Gaussian & GMM conditioning check:* Synthetic linear observation model $\bm{y}_i = \mathbf{G}_i \bm{e}_i + \bm{\varepsilon}_i$ with known full covariance, ARD/EB prior shrinkage, and 2-component GMM prior — verify closed-form posterior moments, component responsibilities, and marginal log-likelihood match brute-force dense matrix algebra to $<10^{-10}$.
  2. *Mini CUDA LSTM pipeline check:* 16-series 2-cluster synthetic panel (2-D true latent, 4-D embedding, 1 EM round on CUDA) — verify finite gradients, exact variance decomposition ($\sigma^2_{\text{total}} = \sigma^2_{\text{epi}} + \sigma^2_{\text{ale}}$), and non-trivial similarity recovery (`sim_spearman > 0.5`, `cluster_1nn > 0.75`) before launching the full 5-seed suite.
- **Expected behaviour:** Exact analytical agreement on linear/GMM checks; clean separation of clusters and consistent variance decomposition on the CUDA toy run.
- **Result:** *(to be recorded after running the toy check)*

## Changes to `src/`

Base commit `9f271bf` on `feature/global-model` consolidated the existing C++/Python core changes (`include/lstm_layer.h`, `include/sequential.h`, `src/sequential.cpp`, `src/bindings/sequential_bindings.cpp`, `pytagi/nn/sequential.py`, `src/lstm_layer.cpp`, `src/lstm_layer_cuda.cu`, `experiments/embedding_loader.py`, `experiments/utils.py`, `experiments/data_loader.py`, `experiments/stateful_global_sequential.py`) providing `Sequential.input_sensitivity`, `Sequential.add_output_variance`, `Sequential.get_output_deltas`, and natural-parameter Gaussian message fusion in `EmbeddingLayer`. No further `src/` changes are planned for this experiment.
