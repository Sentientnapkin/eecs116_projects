# Cached learned-measurement error audit

## Scope and reproducibility

This is an offline reanalysis of the existing seed6-wide ctx5 validation
prediction cache and the already-built round 4 screen/confirmation table
binaries. It reads cached predictions, cached target labels, and target-frame
orientation for diagnostic residual rotation only. Labels and orientation are
never measurement inputs. No model inference, training, downloads, or new
flight evaluation ran. Commands and SHA-256 input/output receipts are in
`status.json`; rerun with `./run.sh`.

The cache supplies 5,664 target rows for each 24-flight cohort. Targets are
placed at raw frame `5*(pos+1)`; consecutive outputs are 0.25 s apart and
adjacent five-image windows overlap 4/5 inputs. World residuals rotate the
body-frame prediction-minus-label error using target-frame orientation. World
z is reported as vertical under the dataset's z-up convention.

## Results

| Cohort | Mean body error norm | Pooled signed body bias norm | Pooled world bias norm | Mean per-flight world bias norm | Lag-1 world error correlation |
|---|---:|---:|---:|---:|---:|
| Screen | 0.2340 m/s | 0.0147 m/s | 0.0152 m/s | 0.0648 m/s | 0.540 |
| Confirmation | 0.2296 m/s | 0.0082 m/s | 0.0097 m/s | 0.0561 m/s | 0.550 |

The smaller pooled bias reflects cancellation across flights; persistent
per-flight bias is several times larger. Screen horizontal world error RMSE is
0.242 m/s and vertical signed bias is +0.0137 m/s (vertical RMSE 0.143 m/s).
Confirmation values are 0.240 m/s, +0.0061 m/s, and 0.132 m/s respectively.

Saved per-axis standard deviations are close to pooled residual RMS calibration:
screen `[1.051, 1.049, 1.031]`, confirmation `[1.038, 1.013, 1.004]` (1 is
nominal). Median flight-level axis RMS values are also near 1; see JSON for
the full per-flight calibration values. The residuals are temporally correlated:
lag-1 world error correlation is about 0.54–0.55 at 0.25 s spacing. With only
the lag-1 term, the variance of an average would be multiplied by roughly
`1 + 2*rho1 = 2.08–2.10` (standard error ×1.44–1.45), before any higher-lag
terms. This links confidence in averaged measurements to observed correlation;
it is not a recommended multiplier for single updates and is not a tuned
confidence setting.

No three-flight calibration claim is made. Standalone prediction-error
summaries do not establish downstream ATE.

## Delay and model comparison limits

The timestamps give target alignment, context length, and 0.25 s output spacing,
but the cache has no alternative delayed predictions or wall-clock inference
latency. Therefore it cannot estimate causal accuracy-vs-delay. Future-label
compensation would leak information and was not applied. Model bias would appear
in residual means; process uncertainty grows when propagating a state from a
measurement timestamp to its later use. Separating them requires replay with
known measurement timestamps, varied delay, and timestamp-correct propagation.

No A2_L2 or A2_kd prediction caches were available among inspected inputs, so
there is no A2 comparison. The detailed per-flight records, vertical/horizontal
breakdown, calibration, lag-1 correlations, and timing caveats are in
`measurement_error_audit.json`.
