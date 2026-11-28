# Synthetic Series Similarity: Mathematical Basis

This document follows the house probabilistic machine learning notation: italic lowercase for deterministic scalars ($x$), bold italic lowercase for deterministic vectors ($\bm{x}$), italic uppercase for scalar random variables ($X$), bold italic uppercase for random vectors/matrices ($\bm{X}$), bold upright uppercase for deterministic matrices ($\mathbf{A}$), typewriter uppercase for counts ($\mathtt{N}, \mathtt{T}, \mathtt{W}, \mathtt{H}, \mathtt{E}, \mathtt{K}$), transpose $^{\intercal}$, natural logarithm $\ln$, and semicolon syntax $\mathcal{N}(\bm{y};\bm{\mu},\bm{\Sigma})$ for Gaussian densities.

---

## 1. Synthetic Generative Models

Each panel contains $\mathtt{N} = \mathtt{N}_{\text{seen}} + \mathtt{N}_{\text{unseen}}$ series. Every series $i \in \{1,\dots,\mathtt{N}\}$ is assigned a cluster index $c_i \in \{1,\dots,\mathtt{K}_{\text{true}}\}$ ($\mathtt{K}_{\text{true}}=4$, balanced across clusters) and a ground-truth latent coordinate
$$\check{\bm{z}}_i : \bm{Z}_i|c_i \sim \mathcal{N}\big(\bm{m}^{\text{true}}_{c_i},\, \sigma_z^2 \mathbf{I}_3\big), \qquad \sigma_z = 0.35,$$
where $\{\bm{m}^{\text{true}}_1, \dots, \bm{m}^{\text{true}}_4\} \subset \mathbb{R}^3$ are the vertices of a regular tetrahedron of radius $1.2$.

### Regime 1: Periodic Seasonal Shape (`periodic_shape`)
With period $\mathtt{P}=24$ and phase $\phi_t \equiv 2\pi t / \mathtt{P}$, the series-specific recurring curve is
$$s_i(t) = \check{z}_{i,1}\sin(\phi_t) + \check{z}_{i,2}\cos(\phi_t) + 0.65\,\check{z}_{i,3}\sin(2\phi_t + 0.7\,\check{z}_{i,1}) + 0.40\,\tanh\!\big(\check{z}_{i,2}\cos(2\phi_t) - \check{z}_{i,3}\sin(3\phi_t)\big).$$
Observed values follow a correlated autoregressive residual process:
$$x_{i,t} = s_i(t) + \eta_{i,t}, \qquad \eta_{i,t} = 0.55\,\eta_{i,t-1} + \varepsilon_{i,t}, \qquad \varepsilon_{i,t} : E_{i,t} \sim \mathcal{N}(0,\, 0.25^2).$$

### Regime 2: Dynamical Exogenous-Response (`dynamical_response`)
Each series $i$ receives an independent causal exogenous forcing $u_{i,t} = 0.85\,u_{i,t-1} + \nu_{i,t}$ with $\nu_{i,t} : V_{i,t} \sim \mathcal{N}(0,\, 1 - 0.85^2)$ (unit stationary variance). Each series has a 2D latent dynamical state $\bm{s}_{i,t} = [a_{i,t}\; b_{i,t}]^{\intercal}$ with series-specific decay, oscillation frequency, and nonlinear input response:
$$r_i = 0.72 + 0.16\,\sigma(\check{z}_{i,1}), \qquad \omega_i = 0.45 + 0.35\,\sigma(\check{z}_{i,2}), \qquad \beta_i = 0.75\,\check{z}_{i,3}, \qquad \gamma_i = 0.45\,\check{z}_{i,1},$$
evolving causally from the previous step's forcing $u_{i,t-1}$:
$$\bm{s}_{i,t} = r_i \begin{bmatrix}\cos\omega_i & -\sin\omega_i \\ \sin\omega_i & \cos\omega_i\end{bmatrix} \bm{s}_{i,t-1} + \begin{bmatrix}\beta_i u_{i,t-1} + \gamma_i \tanh(u_{i,t-1}) \\ 0.35\,\check{z}_{i,2}\,u_{i,t-1}\end{bmatrix} + \bm{\zeta}_{i,t}, \qquad \bm{\zeta}_{i,t} : \bm{Z}^{\text{proc}}_{i,t} \sim \mathcal{N}(\mathbf{0},\, 0.10^2\mathbf{I}_2),$$
$$x_{i,t} = a_{i,t} + \varepsilon_{i,t}, \qquad \varepsilon_{i,t} : E_{i,t} \sim \mathcal{N}(0,\, 0.20^2).$$

---

## 2. Tied Bayesian Input Embedding in a cuTAGI LSTM

Each series $i$ has a time-invariant Gaussian embedding $\bm{E}_i \sim \mathcal{N}(\bm{\mu}_{\bm{E}_i}, \bm{\Sigma}_{\bm{E}_i})$ with $\bm{E}_i \in \mathbb{R}^{\mathtt{E}}$ ($\mathtt{E}=8$). For a window ending at $t$ with lookback $\mathtt{W}=16$, the same vector $\bm{E}_i$ is appended to the covariates at every step $\tau \in \{t-\mathtt{W}+1,\dots,t\}$. Let the cuTAGI sequential LSTM with random weights $\bm{\Theta}$ output $\mathtt{H} \in \{1, 6\}$ direct horizon predictions $\hat{\bm{y}}_{i,t} = [f_1(\bm{x}_{i,t}, \bm{e}_i)\; \cdots\; f_{\mathtt{H}}(\bm{x}_{i,t}, \bm{e}_i)]^{\intercal}$ with conditional weight-induced predictive variance vector $\bm{v}^{\text{net}}_{i,t} \in \mathbb{R}^{\mathtt{H}}_{>0}$.

Linearizing each output $h \in \{1,\dots,\mathtt{H}\}$ around the current embedding mean $\bm{m}_i$ via cuTAGI's native backward sensitivity gives the tied sensitivity row
$$\bm{g}_{i,t,h} \equiv \sum_{\tau=1}^{\mathtt{W}} \frac{\partial f_h(\bm{x}_{i,t}, \bm{e}_i)}{\partial \bm{e}_{i,\tau}}\Bigg|_{\bm{e}_i = \bm{m}_i} \in \mathbb{R}^{\mathtt{E}},$$
collected into $\mathbf{G}_{i,t} \in \mathbb{R}^{\mathtt{H}\times\mathtt{E}}$. Conditioned on $\bm{m}_i$, the linearized observation model for target $\bm{y}_{i,t} \equiv [x_{i,t+1}\;\cdots\;x_{i,t+\mathtt{H}}]^{\intercal}$ is
$$\bm{y}_{i,t} - \hat{\bm{y}}_{i,t}(\bm{m}_i) + \mathbf{G}_{i,t}\bm{m}_i \approx \mathbf{G}_{i,t}\bm{E}_i + \bm{\epsilon}_{i,t}, \qquad \bm{\epsilon}_{i,t} : \bm{E}^{\text{obs}}_{i,t} \sim \mathcal{N}\!\big(\mathbf{0},\, \mathbf{R}_{i,t}\big),$$
where $\mathbf{R}_{i,t} \equiv \operatorname{diag}(\bm{v}^{\text{net}}_{i,t} + \sigma^2_{\text{ale}}\mathbf{1}_{\mathtt{H}})$ and $\sigma^2_{\text{ale}} > 0$ is the calibrated scalar observation noise variance (or per-horizon $\sigma^2_{\text{ale},h}$ for multi-step outputs).

---

## 3. Exact Full-Covariance E-Step, Empirical-Bayes Prior, and Hierarchical GMM Prior

For any frozen LSTM checkpoint, define the linearized pseudo-observation $\tilde{\bm{y}}_{i,t} \equiv \bm{y}_{i,t} - \hat{\bm{y}}_{i,t}(\bm{m}_i) + \mathbf{G}_{i,t}\bm{m}_i$. Accumulating all training (or prefix) windows $t \in \mathcal{T}_i$ for series $i$ produces sufficient Gaussian likelihood natural parameters:
$$\bm{\Lambda}_i \equiv \sum_{t\in\mathcal{T}_i} \mathbf{G}_{i,t}^{\intercal}\mathbf{R}_{i,t}^{-1}\mathbf{G}_{i,t} \in \mathbb{R}^{\mathtt{E}\times\mathtt{E}}, \qquad \bm{\eta}_i \equiv \sum_{t\in\mathcal{T}_i} \mathbf{G}_{i,t}^{\intercal}\mathbf{R}_{i,t}^{-1}\tilde{\bm{y}}_{i,t} \in \mathbb{R}^{\mathtt{E}}, \qquad q_i \equiv \sum_{t\in\mathcal{T}_i} \tilde{\bm{y}}_{i,t}^{\intercal}\mathbf{R}_{i,t}^{-1}\tilde{\bm{y}}_{i,t}.$$
Here $\bm{\Lambda}_i \succeq \mathbf{0}$ is the Fisher information contributed by series $i$'s observations in the *fixed* coordinate system of the current LSTM.

### 3.1 Unimodal Prior & Alternating EM (`em_full`, `em_eb`, `em_eb_ms`)
Under a shared prior $\bm{E}_i \sim \mathcal{N}(\bm{\mu}_0, \bm{\Sigma}_0)$ (with $\bm{\mu}_0 = \mathbf{0}$), the exact linearized posterior for series $i$ is
$$\bm{\Sigma}_{\bm{E}_i} = \big(\bm{\Sigma}_0^{-1} + \bm{\Lambda}_i\big)^{-1}, \qquad \bm{\mu}_{\bm{E}_i} = \bm{\Sigma}_{\bm{E}_i}\big(\bm{\Sigma}_0^{-1}\bm{\mu}_0 + \bm{\eta}_i\big).$$
Re-inferring all series from the shared prior at each EM round eliminates coordinate-system drift. In the **Empirical-Bayes (rotation-invariant ARD) M-step**, the shared prior covariance is updated from the seen-series posteriors and trace-normalized to the fixed variance budget $\mathtt{E}\sigma_0^2$ ($\sigma_0^2=0.1$) to avoid scale non-identifiability drift against the LSTM input weights:
$$\tilde{\bm{\Sigma}}_0 = \frac{1}{\mathtt{N}_{\text{seen}}}\sum_{i=1}^{\mathtt{N}_{\text{seen}}}\Big(\bm{\mu}_{\bm{E}_i}\bm{\mu}_{\bm{E}_i}^{\intercal} + \bm{\Sigma}_{\bm{E}_i}\Big) + \epsilon_{\text{floor}}\mathbf{I}_{\mathtt{E}}, \qquad \bm{\Sigma}_0 \leftarrow \frac{\mathtt{E}\sigma_0^2}{\operatorname{tr}(\tilde{\bm{\Sigma}}_0)}\tilde{\bm{\Sigma}}_0 + \epsilon_{\text{floor}}\mathbf{I}_{\mathtt{E}}, \qquad \epsilon_{\text{floor}} = 10^{-4}.$$
Eigenvalues of $\bm{\Sigma}_0$ along directions with weak likelihood evidence $\bm{\Lambda}_i$ contract smoothly toward $\epsilon_{\text{floor}}$ while reallocating prior variance to the active latent subspace regardless of how the LSTM weights rotate the input space.

In the **LSTM M-step**, the cuTAGI network weights $\bm{\Theta}$ are updated for one epoch using the updated posteriors $(\bm{\mu}_{\bm{E}_i}, \operatorname{diag}(\bm{\Sigma}_{\bm{E}_i}))$ fed through `forecast_with_embeddings` (holding the embeddings fixed during the weight pass), with step-1 training noise anchored at $0.25$ and longer horizons $h > 1$ scaled proportionally by $\operatorname{clip}(\hat{\sigma}^2_{\text{ale},h}/\hat{\sigma}^2_{\text{ale},1}, 1, 10)$. Observation variance $\sigma^2_{\text{ale},h}$ is calibrated on the disjoint `cal` split by minimizing the Gaussian marginal negative log-likelihood integrating out $\bm{\Sigma}_{\bm{E}_i}$:
$$\sigma^2_{\text{ale},h}{}^{*} = \operatorname*{arg\,min}_{\sigma^2 > 0} \frac{1}{2}\sum_{i,t \in \mathcal{D}_{\text{cal}}} \left[\ln\!\big(2\pi s_{i,t,h}^2\big) + \frac{\big(y_{i,t,h} - \hat{y}_{i,t,h}(\bm{\mu}_{\bm{E}_i})\big)^2}{s_{i,t,h}^2}\right], \qquad s_{i,t,h}^2 \equiv v^{\text{net}}_{i,t,h} + \bm{g}_{i,t,h}^{\intercal}\bm{\Sigma}_{\bm{E}_i}\bm{g}_{i,t,h} + \sigma^2.$$

### 3.2 Hierarchical Gaussian Mixture Prior (`em_gmm_ms`)
Let the shared prior over embeddings be a $\mathtt{K}$-component Gaussian Mixture:
$$f(\bm{e}_i) = \sum_{k=1}^{\mathtt{K}} \pi_k\,\mathcal{N}(\bm{e}_i;\, \bm{m}_k,\, \mathbf{C}_k), \qquad \sum_{k=1}^{\mathtt{K}} \pi_k = 1, \quad \pi_k > 0.$$
Given series $i$'s sufficient statistics $(\bm{\Lambda}_i, \bm{\eta}_i, q_i)$, the conditional posterior given component $k$ is Gaussian:
$$\bm{\Sigma}_{i|k} = \big(\mathbf{C}_k^{-1} + \bm{\Lambda}_i\big)^{-1}, \qquad \bm{\mu}_{i|k} = \bm{\Sigma}_{i|k}\big(\mathbf{C}_k^{-1}\bm{m}_k + \bm{\eta}_i\big),$$
and the component log marginal evidence (up to an additive constant independent of $k$) is exact in closed form:
$$\ln \mathcal{L}_{i,k} = \frac{1}{2}\Big[\ln|\bm{\Sigma}_{i|k}| - \ln|\mathbf{C}_k| + \bm{\mu}_{i|k}^{\intercal}\bm{\Sigma}_{i|k}^{-1}\bm{\mu}_{i|k} - \bm{m}_k^{\intercal}\mathbf{C}_k^{-1}\bm{m}_k\Big] + \text{const}_i.$$
The exact posterior responsibility of component $k$ for series $i$ is
$$\gamma_{i,k} = \frac{\pi_k \exp(\ln \mathcal{L}_{i,k})}{\sum_{j=1}^{\mathtt{K}} \pi_j \exp(\ln \mathcal{L}_{i,j})}.$$
Collapsing the Gaussian mixture posterior via exact moment matching yields a single Gaussian posterior per series for feeding into the cuTAGI LSTM:
$$\bm{\mu}_{\bm{E}_i} = \sum_{k=1}^{\mathtt{K}} \gamma_{i,k}\bm{\mu}_{i|k}, \qquad \bm{\Sigma}_{\bm{E}_i} = \sum_{k=1}^{\mathtt{K}} \gamma_{i,k}\Big(\bm{\Sigma}_{i|k} + (\bm{\mu}_{i|k} - \bm{\mu}_{\bm{E}_i})(\bm{\mu}_{i|k} - \bm{\mu}_{\bm{E}_i})^{\intercal}\Big).$$
In the hierarchical prior M-step over seen series, with effective counts $N_k \equiv \sum_{i=1}^{\mathtt{N}_{\text{seen}}} \gamma_{i,k}$ and weak Dirichlet smoothing $\alpha_0 = 0.5$:
$$\pi_k \leftarrow \frac{N_k + \alpha_0}{\mathtt{N}_{\text{seen}} + \mathtt{K}\alpha_0}, \qquad \bm{m}_k \leftarrow \frac{1}{N_k}\sum_{i=1}^{\mathtt{N}_{\text{seen}}} \gamma_{i,k}\bm{\mu}_{i|k},$$
$$\mathbf{C}_k \leftarrow \frac{1}{N_k}\sum_{i=1}^{\mathtt{N}_{\text{seen}}} \gamma_{i,k}\Big(\bm{\Sigma}_{i|k} + (\bm{\mu}_{i|k}-\bm{m}_k)(\bm{\mu}_{i|k}-\bm{m}_k)^{\intercal}\Big) + \epsilon_{\text{cov}}\mathbf{I}_{\mathtt{E}}, \qquad \epsilon_{\text{cov}} = 10^{-3},$$
with total mixture second moment $\sum_{k=1}^{\mathtt{K}} \pi_k (\mathbf{C}_k + \bm{m}_k\bm{m}_k^{\intercal})$ trace-normalized to $\mathtt{E}\sigma_0^2$ so the mixture prior stays on the same variance scale as the unimodal priors.
For unseen test series, $(\pi_k, \bm{m}_k, \mathbf{C}_k)$ remain frozen and the same closed-form equation computes $\gamma_{i,k}$ and $(\bm{\mu}_{\bm{E}_i}, \bm{\Sigma}_{\bm{E}_i})$ strictly from prefix observations.

### 3.3 Sequential Full-Covariance EKF + Iterated Laplace Prefix Inference (`em_eb_seq`, `em_gmm_seq`)
In strongly nonlinear dynamical systems, linearizing all prefix windows simultaneously at $\bm{m}_i^{(0)} = \mathbf{0}$ can under-converge in 1–2 batch passes. We replace 2-pass batch initialization with a two-phase inference procedure strictly over the unseen prefix:
1. **Phase A (Sequential Full-Covariance EKF Walk):** Initialize $(\bm{\Lambda}_i^{(0)}, \bm{\eta}_i^{(0)}) = (\bm{\Sigma}_0^{-1}, \bm{\Sigma}_0^{-1}\bm{\mu}_0)$ (or the total mixture precision/mean for a GMM prior) and march chronologically through prefix chunks $b = 1,\dots,\mathtt{B}_{\text{pre}}$ of width $10$:
   $$\bm{\Lambda}_i^{(b)} = \bm{\Lambda}_i^{(b-1)} + \Delta\bm{\Lambda}_{i,b}, \qquad \bm{\eta}_i^{(b)} = \bm{\eta}_i^{(b-1)} + \Delta\bm{\eta}_{i,b}, \qquad \bm{m}_i^{(b)} = 0.25\,\bm{m}_i^{(b-1)} + 0.75\,(\bm{\Lambda}_i^{(b)})^{-1}\bm{\eta}_i^{(b)},$$
   where $(\Delta\bm{\Lambda}_{i,b}, \Delta\bm{\eta}_{i,b})$ are linearized at the running mean $\bm{m}_i^{(b-1)}$.
2. **Phase B (Order-Invariant Iterated Laplace Refinement):** Starting from $\bm{m}_i^{(\mathtt{B}_{\text{pre}})}$, perform $4$ damped Gauss-Newton re-linearization passes ($\lambda_{\text{damp}} = 0.6$) over the full prefix from the **frozen shared prior** ($\mathcal{N}(\mathbf{0}, \bm{\Sigma}_0)$ or GMM), erasing path dependence while converging to the exact nonlinear full-covariance Laplace mode.

### 3.4 Two-Stage Decoupled Multi-Step Representation + 1-Step Forecaster (`em_eb_ms_2stage`, `em_gmm_ms_2stage`)
To retain the superior identifiability and similarity geometry of the $\mathtt{H}=6$ multi-step objective without splitting the 24-unit hidden capacity across 6 horizons at step 1:
- **Stage 1 (Representation Encoder):** Fit the multi-step ($\mathtt{H}=6$) EM+EB (or EM+GMM) LSTM on `fit`/`cal`/`val`, obtaining frozen Gaussian embeddings $(\bm{\mu}_{\bm{E}_i}, \bm{\Sigma}_{\bm{E}_i})$ for seen series (from `fit`) and unseen series (from `prefix` via Phase A+B EKF+Laplace).
- **Stage 2 (Dedicated 1-Step Forecaster):** Freeze all Stage-1 embeddings and train a dedicated 1-step ($\mathtt{H}=1$) 24-unit cuTAGI LSTM on `fit` via `forecast_with_embeddings`, selecting the checkpoint on `val` and calibrating $\sigma^2_{\text{ale}}$ on `cal`. Final test predictions propagate both Stage-2 weight variance and Stage-1 full-covariance embedding uncertainty: $\sigma^2_{\text{epi},i,t} = v^{\text{net,S2}}_{i,t} + \bm{g}^{\text{S2}\,\intercal}_{i,t}\bm{\Sigma}_{\bm{E}_i}\bm{g}^{\text{S2}}_{i,t}$.

### 3.5 Zero-Hyperparameter Hierarchical Bayesian Last-Layer TAGI (`hbl_posthoc`, `hbl_l2`, `hbl_factor`)
Keeping the exact 1-step 24-unit CUDA cuTAGI LSTM architecture, let $\bm{H}_{i,t} \sim \mathcal{N}(\bm{\mu}_{\bm{H}_{i,t}}, \operatorname{diag}(\bm{v}_{\bm{H}_{i,t}}))$ be the stochastic last-step hidden state produced by the LSTM from causal window $\bm{x}_{i,t}$ (with zero input-concatenated IDs), and define the augmented feature vector $\tilde{\bm{\mu}}_{\bm{H}_{i,t}} \equiv [\bm{\mu}_{\bm{H}_{i,t}}^{\intercal},\; 1]^{\intercal} \in \mathbb{R}^{\mathtt{A}+1}$ ($\mathtt{A}=24$). Instead of a single shared readout vector, each series $i$ draws a Gaussian readout weight vector from a shared population prior:
$$\bm{W}_i \sim \mathcal{N}(\bm{\mu}_0,\, \bm{\Sigma}_0), \qquad Y_{i,t} \mid \bm{H}_{i,t}, \bm{W}_i \sim \mathcal{N}\!\big(\bm{W}_i^{\intercal}\tilde{\bm{H}}_{i,t},\, \sigma^2_{\text{ale}}\big).$$

**Exact TAGI forward moments and variance decomposition.** Writing $\bm{W}_i \sim \mathcal{N}(\bm{\mu}_{\bm{W}_i}, \bm{\Sigma}_{\bm{W}_i})$ and splitting off the $\mathtt{A}$-dimensional hidden weight subvector $\bm{\mu}_{\bm{W}_i}^{(h)}$ and diagonal variance $\bm{v}_{\bm{W}_i}^{(h)} \equiv \operatorname{diag}(\bm{\Sigma}_{\bm{W}_i}^{(h)})$, exact Gaussian product moment matching yields:
$$\mu_{Y_{i,t}} = \bm{\mu}_{\bm{W}_i}^{\intercal}\tilde{\bm{\mu}}_{\bm{H}_{i,t}}, \qquad v^{\text{net}}_{i,t} = \sum_{a=1}^{\mathtt{A}}\!\Big(\big(\mu_{\bm{W}_i,a}^{(h)}\big)^2 + v_{\bm{W}_i,a}^{(h)}\Big) v_{\bm{H}_{i,t},a}, \qquad v^{\text{id}}_{i,t} = \tilde{\bm{\mu}}_{\bm{H}_{i,t}}^{\intercal}\bm{\Sigma}_{\bm{W}_i}\tilde{\bm{\mu}}_{\bm{H}_{i,t}},$$
$$\sigma^2_{\text{epi},i,t} = v^{\text{net}}_{i,t} + v^{\text{id}}_{i,t}, \qquad \sigma^2_{\text{total},i,t} = \sigma^2_{\text{epi},i,t} + \sigma^2_{\text{ale}}.$$

**Exact personalized TAGI backward pass into the CUDA LSTM.** Given observation $y_{i,t}$ and predictive variance $s^2_{i,t} \equiv \sigma^2_{\text{epi},i,t} + \sigma^2_{\text{obs}}$, the exact TAGI output innovation is $\delta_{\mu,Y} = (y_{i,t}-\mu_{Y_{i,t}})/s^2_{i,t}$, $\delta_{v,Y} = -1/s^2_{i,t}$, projecting to hidden unit $a \in \{1,\dots,\mathtt{A}\}$ through series $i$'s personalized readout weight as
$$\delta_{\mu,H_a} = \mu_{\bm{W}_i,a}^{(h)}\,\delta_{\mu,Y}, \qquad \delta_{v,H_a} = \big(\mu_{\bm{W}_i,a}^{(h)}\big)^2\,\delta_{v,Y}.$$
Because $s^2_{i,t} > \big(\mu_{\bm{W}_i,a}^{(h)}\big)^2 v_{\bm{H}_{i,t},a}$ strictly, these exact deltas are realized on CUDA via `OutputUpdater.update` with exact pseudo-observations $v^{\text{pseudo}}_{i,t,a} = s^2_{i,t}/(\mu_{\bm{W}_i,a}^{(h)})^2 - v_{\bm{H}_{i,t},a} > 0$ and $y^{\text{pseudo}}_{i,t,a} = \mu_{\bm{H}_{i,t},a} + (y_{i,t}-\mu_{Y_{i,t}})/\mu_{\bm{W}_i,a}^{(h)}$ (matching native `Sequential(LSTM, Linear)` to float32 machine precision $<10^{-7}$).

**Exact closed-form Type-II ML Empirical Bayes (zero new hyperparameters).** Conditioned on the LSTM hidden states, the observation model is strictly linear-Gaussian in $\bm{W}_i$. With $r_{i,t} \equiv v^{\text{net}}_{i,t} + \sigma^2_{\text{ale}}$, the exact sufficient statistics per series are
$$\bm{\Lambda}_i = \sum_{t\in\mathcal{T}_i} \frac{\tilde{\bm{\mu}}_{\bm{H}_{i,t}}\tilde{\bm{\mu}}_{\bm{H}_{i,t}}^{\intercal}}{r_{i,t}}, \qquad \bm{\eta}_i = \sum_{t\in\mathcal{T}_i} \frac{y_{i,t}\,\tilde{\bm{\mu}}_{\bm{H}_{i,t}}}{r_{i,t}},$$
giving exact closed-form posteriors and exact monotone EM updates for the population prior $(\bm{\mu}_0, \bm{\Sigma}_0)$ (no damping, no chunking, no trace-normalization because $\bm{h}_{i,t} \in (-1,1)^{\mathtt{A}}$ is bounded):
$$\bm{\Sigma}_{\bm{W}_i} = \big(\bm{\Sigma}_0^{-1} + \bm{\Lambda}_i\big)^{-1}, \qquad \bm{\mu}_{\bm{W}_i} = \bm{\Sigma}_{\bm{W}_i}\big(\bm{\Sigma}_0^{-1}\bm{\mu}_0 + \bm{\eta}_i\big),$$
$$\bm{\mu}_0 \leftarrow \frac{1}{\mathtt{N}_{\text{seen}}}\sum_{i=1}^{\mathtt{N}_{\text{seen}}} \bm{\mu}_{\bm{W}_i}, \qquad \bm{\Sigma}_0 \leftarrow \frac{1}{\mathtt{N}_{\text{seen}}}\sum_{i=1}^{\mathtt{N}_{\text{seen}}}\Big((\bm{\mu}_{\bm{W}_i}-\bm{\mu}_0)(\bm{\mu}_{\bm{W}_i}-\bm{\mu}_0)^{\intercal} + \bm{\Sigma}_{\bm{W}_i}\Big).$$
For unseen series, the frozen LSTM and frozen $(\bm{\mu}_0, \bm{\Sigma}_0)$ yield the exact globally optimal posterior $(\bm{\mu}_{\bm{W}_i}, \bm{\Sigma}_{\bm{W}_i})$ over `prefix` in closed form.

**Canonical $\mathtt{E}$-dimensional embeddings (zero new hyperparameters).** Every series defines a centered predictive correction $\Delta f_i(\bm{x}) = (\bm{W}_i - \bm{\mu}_0)^{\intercal}\tilde{\bm{\mu}}_{\bm{H}}(\bm{x})$. Let $\mathbf{G}_\phi \equiv \frac{1}{\mathtt{M}_{\text{fit}}}\sum_{m=1}^{\mathtt{M}_{\text{fit}}}\tilde{\bm{\mu}}_{\bm{H},m}\tilde{\bm{\mu}}_{\bm{H},m}^{\intercal}$ be the seen-data hidden Gram matrix.
1. **$L_2$ functional coordinates (`hbl_l2`):** With $\mathbf{P}_{\mathtt{E}} \in \mathbb{R}^{(\mathtt{A}+1)\times\mathtt{E}}$ the top-$\mathtt{E}$ eigenvectors of $\mathbf{G}_\phi^{1/2}\bm{\Sigma}_0\mathbf{G}_\phi^{1/2}$, set $\bm{\mu}_{\bm{E}_i}^{(L_2)} = \mathbf{P}_{\mathtt{E}}^{\intercal}\mathbf{G}_\phi^{1/2}(\bm{\mu}_{\bm{W}_i}-\bm{\mu}_0)$. Pairwise Euclidean distance equals the exact $L_2$ predictive function distance $\|\Delta f_i - \Delta f_j\|_{L_2}$ and automatically collapses nuisance modes.
2. **Canonical isotropic Bayesian factor coordinates (`hbl_factor`):** Writing $\bm{W}_i = \bm{\mu}_0 + \mathbf{B}\bm{E}_i$ with $\bm{E}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{\mathtt{E}})$ and $\mathbf{B} = \mathbf{U}_{\mathtt{E}}\mathbf{D}_{\mathtt{E}}^{1/2}$ the top-$\mathtt{E}$ spectral square root of $\bm{\Sigma}_0$, exact Bayesian conditioning gives
$$\bm{\Sigma}_{\bm{E}_i} = \big(\mathbf{I}_{\mathtt{E}} + \mathbf{B}^{\intercal}\bm{\Lambda}_i\mathbf{B}\big)^{-1}, \qquad \bm{\mu}_{\bm{E}_i} = \bm{\Sigma}_{\bm{E}_i}\,\mathbf{B}^{\intercal}\big(\bm{\eta}_i - \bm{\Lambda}_i\bm{\mu}_0\big),$$
putting every identifiable latent factor (both high-amplitude and subtle dynamical modes) on canonical unit prior variance scale while automatically shrinking zero-variance directions toward $\mathbf{0}$.

---

## 4. Assumptions and Approximations

1. **Local linearization in the E-step:** Each EM round linearizes the LSTM output around the current embedding mean $\bm{m}_i$. Re-linearizing at every EM round (and iteratively on unseen prefixes, e.g., 2 Gauss-Newton / Laplace passes) corrects curvature errors.
2. **Conditional independence across windows in the E-step:** Observation residuals $\bm{\epsilon}_{i,t}$ across windows are treated as conditionally independent given $\bm{E}_i$ and lookback $\bm{x}_{i,t}$. On `periodic_shape` where residuals are AR(1), the multi-step windows overlap; therefore empirical calibration of $\sigma^2_{\text{ale}}$ on the disjoint `cal` block is used to check predictive coverage, and we monitor whether posterior uncertainty remains well calibrated.
3. **Diagonal input variance during LSTM M-step:** `forecast_with_embeddings` propagates the diagonal of $\bm{\Sigma}_{\bm{E}_i}$ during weight updates, while full $\bm{\Sigma}_{\bm{E}_i}$ is retained in the E-step and in final predictive uncertainty evaluation.

---

## 5. Evaluation Metrics and Uncertainty Decomposition

All forecasting metrics are computed on the **training-standardized scale** for both seen and unseen test series. For each test observation $y_n$ with Gaussian predictive distribution $\mathcal{N}(\mu_n, \sigma^2_{\text{total},n})$:

$$\mathrm{RMSE} = \sqrt{\frac{1}{\mathtt{D}}\sum_{n=1}^{\mathtt{D}} (y_n - \mu_n)^2}, \qquad \mathrm{MAE} = \frac{1}{\mathtt{D}}\sum_{n=1}^{\mathtt{D}} |y_n - \mu_n|,$$

$$\mathrm{LL} = \frac{1}{\mathtt{D}}\sum_{n=1}^{\mathtt{D}} \left[-\tfrac{1}{2}\ln(2\pi\sigma^2_{\text{total},n}) - \frac{(y_n-\mu_n)^2}{2\sigma^2_{\text{total},n}}\right],$$

$$\mathrm{CRPS} = \frac{1}{\mathtt{D}}\sum_{n=1}^{\mathtt{D}} \sigma_{\text{total},n}\!\left[z_n\big(2\Phi(z_n)-1\big) + 2\varphi(z_n) - \frac{1}{\sqrt{\pi}}\right], \qquad z_n \equiv \frac{y_n - \mu_n}{\sigma_{\text{total},n}}.$$

### Epistemic / Aleatoric Variance Decomposition
For horizon $h$ at test window $(i,t)$:
- **Epistemic variance:** $\sigma^2_{\text{epi},i,t,h} \equiv v^{\text{net}}_{i,t,h} + \bm{g}_{i,t,h}^{\intercal}\bm{\Sigma}_{\bm{E}_i}\bm{g}_{i,t,h}$, combining cuTAGI weight uncertainty and full-covariance latent ID uncertainty.
- **Aleatoric variance:** $\sigma^2_{\text{ale},h} \equiv \hat{\sigma}^2_{\text{ale},h}$, the noise variance calibrated on `cal`.
- **Total predictive variance:** $\sigma^2_{\text{total},i,t,h} = \sigma^2_{\text{epi},i,t,h} + \sigma^2_{\text{ale},h}$, verified numerically via `check_variance_decomposition`.

### Similarity Representation Metrics
Let $\mathbf{S}^{\text{true}}_{ij} \equiv \frac{\langle \check{\bm{z}}_i, \check{\bm{z}}_j\rangle}{\|\check{\bm{z}}_i\|_2\|\check{\bm{z}}_j\|_2}$ and $\hat{\mathbf{S}}_{ij} \equiv \frac{\langle \tilde{\bm{\mu}}_i, \tilde{\bm{\mu}}_j\rangle}{\|\tilde{\bm{\mu}}_i\|_2\|\tilde{\bm{\mu}}_j\|_2}$ where $\tilde{\bm{\mu}}_i \equiv \bm{\mu}_{\bm{E}_i} - \bar{\bm{\mu}}_{\bm{E}}$ is the centered embedding mean across the evaluated series cohort.
- `sim_spearman`: Spearman rank correlation between off-diagonal upper triangles of $\hat{\mathbf{S}}$ and $\mathbf{S}^{\text{true}}$.
- `dist_spearman`: Spearman rank correlation between pairwise Euclidean distances $\|\bm{\mu}_{\bm{E}_i} - \bm{\mu}_{\bm{E}_j}\|_2$ and $\|\check{\bm{z}}_i - \check{\bm{z}}_j\|_2$.
- `top5_overlap`: Mean fraction of top-5 cosine neighbors in $\hat{\mathbf{S}}$ that appear in the top-5 cosine neighbors of $\mathbf{S}^{\text{true}}$.
- `cluster_1nn`: Leave-one-out 1-NN classification accuracy on true latent family $c_i$ using Euclidean distance in $\bm{\mu}_{\bm{E}}$ (for unseen series, matching against seen reference embeddings or leave-one-out within unseen).
- `subspace_r2`: Ridge-free OLS linear $R^2$ mapping $\bm{\mu}_{\bm{E}} \to \check{\bm{z}}$, fitted on seen series and evaluated on unseen series.
- `eff_rank`: Effective rank $\exp\!\big(-\sum_{d=1}^{\mathtt{E}} p_d \ln p_d\big)$ where $p_d \equiv \lambda_d / \sum_j \lambda_j$ are normalized eigenvalues of the sample covariance of $\bm{\mu}_{\bm{E}}$.
- `donor_gain_pct`: Percentage RMSE reduction when replacing each series' embedding with its nearest learned cosine neighbor compared to the mean RMSE across 5 fixed random donors.
