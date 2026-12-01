# Correlation-aware cached-translation diagnostic

This isolated experiment tests one calibration-derived AR(1) noise model on the 512-flight checkpoint, without changing production source. The 512 cached-prediction artifact was usable: the prior fusion failure was a schema identifier mismatch. The 11,448 rows have unique flight/frame pairs and match the 96-model artifact's causal input SHA256, timestamps, and horizon. The exact 512 checkpoint hash and prediction hash are in `results.json`; CAL24 and original VAL use the same checkpoint. No TEST, server, model training, or network inference in the backend was used.

## Method, frozen before flight results

Use the existing K10 0.5 s nonoverlapping schedule, same clone policy and no-measurement control. CAL24 alone fits the residual mean [0.015024, -0.001539, -0.018490] m, an isotropic pooled stationary standard deviation 0.149370 m, and scalar lag-one coefficient 0.461004 from 2,856 K10 events over 24 disjoint calibration flights. No parameters are fit on the three validation flights. A single candidate is evaluated; the unmodified 0.35 m white-noise update is an additional existing-policy comparator, not a tuned parameter.

For observation z_k=h_k+b+e_k, with AR(1) e_k=rho e_(k-1)+eta_k, the first event uses z_1-b and variance sigma^2. Subsequent events use z_k-b-rho(z_(k-1)-b), predict h_k-rho h_(k-1), and use variance sigma^2(1-rho^2). The previous observation function is recomputed using both retained historical clones; its full Jacobian is included in the update so retained-state cross-covariances participate. Missing any exact clone or measurement is an error, not a fallback. Body-frame error vectors are modeled directly across frames, an approximation when the body rotates. As in the original filter, its other updates and SO(3) injection policy are unchanged.

`synthetic_filter.py` independently tests sequential whitening in a linear Gaussian three-state filter over 30,000 runs of 30 steps: mean NIS 3.0032, mean NEES 3.0074, and NIS above the 95% chi-square threshold 5.03% (nominal 3, 3, and 5%). `calibration_synthetic.json` additionally checks noise decorrelation and a linear displacement Jacobian. These matched-model tests do not establish nonlinear MSCKF consistency or independence from visual/IMU inputs. Earlier isolated finite-difference checks of the backend's unwhitened relative-pose Jacobian are in `research/fusion_consistency_round2`.

## Results

All three fresh control, AR(1), and fixed-sigma arms completed with no filled samples, exactly the same 119 `(k-10,k)` pairs per flight, and no missing clone/measurement events. Control ATE exactly matches the prior same-policy control. Values in metres; full 60 s unaligned ATE:

| Flight | Control | 512 white noise, sigma 0.35 | 512 CAL24 AR(1) | AR(1) NIS mean | AR(1) NIS > 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 0.65253 | 0.67163 | 0.94447 | 2.534 | 5.88% |
| Room | 0.36781 | 0.34252 | 0.43539 | 4.399 | 12.61% |
| Warehouse | 0.32948 | 0.48131 | 0.49319 | 1.712 | 1.68% |
| Equal-flight mean | 0.44994 | 0.49849 | 0.62435 | 2.881 | 6.86% |

NIS is computed before each update as r^T(HPH^T+R)^-1r with three degrees of freedom and no gating, using the backend's own covariance. The aggregate average near 3 hides substantial flight-to-flight differences and does not validate calibration or cross-sensor independence. White-noise arm mean NIS is 0.461, reflecting its much larger assumed variance; the two NIS values do not compare the same model.

CAL24 lag-one residual correlations per axis are 0.465, 0.548, and 0.345; correlations at four events (2 seconds) remain 0.017, 0.144, and 0.095. After scalar AR(1) differencing, lag-one correlations remain 0.023, 0.107, and -0.131. Per-flight mean residual standard deviations are 0.030, 0.039, 0.041 m, confirming flight-dependent persistent offsets; these statistics are descriptive and do not isolate causal mechanisms. Full diagnostics are in `cal_diagnostics.json`.

This candidate worsens every selected flight, by 0.292, 0.068, and 0.164 m against control. On these data, modeling one scalar temporal coefficient is not enough to make the updates useful. The synthetic result separates an implementation sanity check from real-model mismatch; it does not prove that temporal correlation caused the ATE harm. Other plausible contributors include scene-dependent residual bias and covariance, shared image and IMU information with the filter, unmodeled cross-axis or longer-lag dependence, and filter linearization/reset issues. These are hypotheses, not established attribution. The limited three-flight evidence does not justify promoting this backend or investing in a large fusion implementation on this basis; a narrowly scoped study of cross-sensor dependence and uncertainty by scene/flight would be needed before further backend investment.

Run with `/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/correlation_aware_fusion/run.py`; completed arms resume from `results.json`. Run `synthetic_filter.py` and `cal_diagnostics.py` separately. WASM uses cached predictions; reported fuel, if inspected, excludes neural inference. The current diagnostic logs NIS even in disabled control arms, where it is counterfactual and should not be interpreted as an applied measurement.
