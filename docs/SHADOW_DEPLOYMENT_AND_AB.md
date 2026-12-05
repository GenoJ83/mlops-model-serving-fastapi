# Shadow Deployment, Canary Routing & Online A/B Testing

The `src/deployment/` package supports low-risk production rollouts and statistically sound online model comparison.

## Capabilities
- **`CanaryTrafficRouter`**: Routes traffic deterministically via salted SHA-256 bucketing with instant rollback.
- **`ShadowDeploymentRunner`**: Invokes challenger models in parallel while isolating errors and logging agreement/latency deltas.
- **`UCB1Bandit` & `ThompsonSamplingBandit`**: Adaptively shifts traffic toward higher-rewarding models.
- **`ABTestAnalyzer`**: Computes two-proportion z-tests, 95% confidence intervals, and minimum sample size plans.
- **`ModelCardGenerator`**: Produces auditable JSON and Markdown governance model cards.
