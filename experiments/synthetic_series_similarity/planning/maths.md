# synthetic_series_similarity: mathematical basis

## Model and notation


## Key equations and derivations


## Assumptions and approximations


## Metrics
For a Gaussian prediction $\mathcal{N}(\mu, \sigma^2)$ and observation $y$:

$$\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (y_i - \mu_i)^2}$$

$$\log p(y_i) = -\tfrac{1}{2}\log(2\pi\sigma_i^2) - \frac{(y_i-\mu_i)^2}{2\sigma_i^2}$$

$$\mathrm{CRPS}_i = \sigma_i\left[z_i\,(2\Phi(z_i)-1) + 2\varphi(z_i) - \tfrac{1}{\sqrt{\pi}}\right], \quad z_i = \frac{y_i-\mu_i}{\sigma_i}$$

Scale on which metrics are computed: (normalized / original)

## Uncertainty components
- Epistemic $\sigma^2_{\text{epi}}$: 
- Aleatoric $\sigma^2_{\text{ale}}$: 
- Consistency: $\sigma^2_{\text{total}} = \sigma^2_{\text{epi}} + \sigma^2_{\text{ale}}$
