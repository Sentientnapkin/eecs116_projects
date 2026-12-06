# Translation measurement bias and correlation diagnostic

GT-only diagnostic on the cached 24-flight screen cohort. It does not make a learned-accuracy or promotion claim.

All arms use current relative-body-translation truth with OR_RT_EV=10 and OR_RT_SPAN=10. Fixed-scale arms add no stochastic measurement noise. White 5% and AR(1) tau=1 s share the same assumed diagonal event covariance: sigma = 0.05 × true displacement norm + 0.002 m per axis.

| Arm | Mean ATE | Paired delta vs cached baseline | Attempts | Clone map errors | Actual scale | Std lag-1 corr mean | Expected lag-1 | Pair-age changes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ar1_tau1 | 0.388379 | -0.061651 | 2856 | 0 | +0% | 0.596 | 0.607 | 24 |
| scale_m05 | 0.413653 | -0.036378 | 2856 | 0 | -5% | — | — | 24 |
| scale_m10 | 0.683991 | +0.233961 | 2856 | 0 | -10% | — | — | 24 |
| scale_p05 | 0.421834 | -0.028197 | 2856 | 0 | +5% | — | — | 24 |
| scale_p10 | 0.698394 | +0.248364 | 2856 | 0 | +10% | — | — | 24 |
| white05 | 0.296513 | -0.153517 | 2856 | 0 | +0% | -0.009 | 0.000 | 24 |

The correlation statistic is computed per axis from event residuals divided by the assumed event sigma, then pooled across flight-local adjacent measurement events. The theoretical AR(1) correlation uses the 0.5 s interval implied by 10 frames at 0.05 s/frame.

Per-flight event noise, event time, actual selected clone age, and attempt count are preserved in `status.json`. Exact active-off identity and original baseline immutability are recorded there as well.
With matched assumed covariance and episode pairing, AR(1) minus white 5% mean ATE was +0.091866 across 24 flights.

