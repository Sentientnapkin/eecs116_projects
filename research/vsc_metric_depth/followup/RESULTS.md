# Results on the 24-flight public VAL proxy

Matched depth-off ATE agreed with the packaged estimator results to 1.31e-9 m
per flight. The two playback jobs produced identical depth-off ATE across
all flights. The first three caches use the original CPU inference path.
On a 16-frame check, CUDA FP32 batching agreed with the CPU path to 4.30e-6
maximum absolute log-depth error. The proxy is distinct from the 0.407 m
journal panel.

| Arm | Mean ATE (m) | Median | Worst | Six hardest on control | Improved / degraded | Peak filter fuel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 0.6515 | 0.4534 | 3.0271 | 1.5207 | — | 3,897,040 |
| Exact seed | 0.6675 | 0.4604 | 3.3834 | 1.4593 | 10 / 14 | 4,086,723 |
| Exact row, 0.10 | 0.6487 | 0.4522 | 3.2848 | 1.1695 | 9 / 15 | 4,050,216 |
| CNN seed | 0.6588 | 0.4873 | 2.8297 | 1.4011 | 12 / 12 | 3,836,018 |
| CNN row, 0.10 | 0.8521 | 0.8402 | 2.2935 | 1.1645 | 6 / 18 | 3,934,061 |
| CNN row, 0.30 | 0.7426 | 0.4165 | 3.4812 | 1.3421 | 8 / 16 | 3,983,943 |
| CNN row, 0.30, first 2 s | 0.5821 | 0.3952 | 3.0271 | 1.1205 | 11 / 12 | 4,012,914 |

The startup row changed warehouse mean from 0.6722 to 0.5026 m, forest from
0.7066 to 0.6375 m, and room from 0.5756 to 0.6063 m. Mean paired change was
−0.0694 m, with an episode bootstrap 95% interval of [−0.2159, +0.0557] m.
Flights that share assets and selection of the startup arm after screening
limit the use of this interval for generalization.

Nine flights share a scene asset with CNN training. Their mean paired change
was −0.191 m. Eleven share an asset with model selection and averaged
−0.011 m. Four share neither and averaged +0.043 m. Those four provide a
small check on generalization within this proxy.

Largest startup wins include warehouse 9300313 (1.962 to 0.768 m), forest
9300452 (1.442 to 0.725 m), and warehouse 9300300 (0.802 to 0.301 m).
Warehouse 9300321 regressed from 0.906 to 1.370 m despite a depth residual RMS
of 0.150 in log units. The worst room, 9300016, produced zero attempted
startup depth rows and was unchanged. A small pre-projection depth residual
alone is insufficient to explain which flights benefit.

Exact always-on depth reduced the mean on the six hardest flights while
leaving the overall mean nearly flat. Continuous CNN rows worsened the
overall mean at both weights. The startup arm is the strongest candidate
for an independent asset-disjoint test, with the same settings fixed in
advance.

WASM fuel includes the experimental filter and counters. CNN inference,
rendering, and host transport ran outside the measured guest step. A
40-frame startup interval bounds the number of 20 Hz input exposures, but
scheduling those exposures still needs a separate peak-fuel solution.
