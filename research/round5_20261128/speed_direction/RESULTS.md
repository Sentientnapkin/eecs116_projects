# R5 matched speed/direction oracle results

Frozen anchor and both round-five controls passed their gates. OR=0 output hash
matched the frozen anchor `1a169f...c69b1b8`; OR=1-off ATE was exactly identical
per episode (24/24 screen and 24/24 confirmation). Screen/confirmation are
episode-disjoint but share some scenes; they are not unseen-scene validation.
The existing full-vector measurement reference is reused by exact episode ID and
WASM SHA256 `05e0bf89...dae7f`.

All intervention episodes completed (24/24 each), with no failures or filled
frames. Each arm retained native SN and all existing fusion/governor behavior.
GT was available only through the offline oracle table. Measurements were at 10
frame (0.5 s) intervals; actual injected measurement noise was zero (`OR_NK=0`).

| Arm | Screen mean ATE | Paired delta vs anchor | 95% scene-cluster CI | Room delta | Warehouse delta | Forest delta | Peak WASM fuel |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anchor | 0.45003 m | — | — | — | — | — | 4,032,692 |
| GT full body velocity, sigma 0.02 m/s | 0.16989 m | -0.28014 m | [-0.34894, -0.20364] | -0.15985 m | -0.26543 m | -0.41513 m | 3,866,078 |
| GT speed magnitude, sigma 0.02 m/s | 0.41459 m | -0.03545 m | [-0.19308, 0.23466] | **+0.20902 m** | -0.06965 m | -0.24570 m | 4,201,469 |
| GT direction, tangent sigma 0.002 | 2.27537 m | +1.82534 m | [+0.01716, +5.40699] | **+5.28929 m** | +0.11538 m | +0.07135 m | 3,831,486 |

The cluster bootstrap resampled the 13 observed scenes with replacement and
pooled their per-flight paired deltas within each draw (20,000 draws, seed
20261128, percentile interval). The scalar speed mean hides a severe room tail:
one room episode regressed +2.13166 m and one warehouse episode +0.64509 m.
Its screen gate therefore failed; no scalar arm was promoted to confirmation.
Direction regressed sharply in rooms, with two room episodes at +29.134 m and
+12.554 m; its screen and confirmation gates failed. Confirmation was not run
for either arm. The full-vector reference had paired delta -0.44242 m on
confirmation with scene-cluster 95% CI [-0.55378, -0.29243] m.

## Direction-mode implementation QA

The direction residual is `z - h`, where `z` is normalized GT body velocity and
`h = R^T v / |v|`. The implemented velocity Jacobian is
`(I - hh^T) R^T / |v|`; the right-attitude-error Jacobian is `[h]_x`. On a
nontrivial synthetic rotation `Exp(0.31, -0.47, 0.22)` and world velocity
`(1.1, -0.7, 1.35) m/s`, central finite differences at `1e-7` matched the
velocity and attitude Jacobians to maximum absolute errors `3.54e-10` and
`4.53e-10`. Both Jacobians have rank two as expected for a unit direction; the
opposite attitude-Jacobian sign differed by 1.60. The high-error direction
outcome is not explained by a sign error in these Jacobians.

The mode skips observations when GT speed is <=0.3 m/s or estimated speed is
<=0.05 m/s. It attempted and accepted every remaining update; no statistical
innovation gate was enabled. For the worst room episode, post-update reported
body velocity differs from GT body direction by 9.4 degrees at 0.53 s, 97.6
degrees at 1.03 s, and 155.3 degrees at 10.03 s. This supports a startup or
large-angle fusion-instability hypothesis, not a claim that all geometric
direction measurements are intrinsically unhelpful.

## Decision

Stop the ungated speed and direction oracle branches. They are diagnostics, not
deployable candidates. An initial delay pilot on one room, warehouse, and forest
episode is excluded from the one-time startup-gate decision: it gated on
`lc_applied` directly, but that flag resets at each `lc_begin()` during native
re-anchors. It therefore deferred 112 / 114 / 50 direction opportunities and
accepted only 8 / 6 / 58. The pilot mean ATE was 4.2800 m (max WASM peak fuel
3,877,250), with deltas vs anchor +8.0645 / +1.5335 / +1.6535 m. It improved the
room flight by 21.0696 m versus ungated direction but did not test a one-time
gate. No 24-flight screen was started from this invalid pilot.

A corrected one-shot pilot then tested the same three episodes. Its oracle-local
`or_lc_seen` latch reset in `or_init()`, set after the first observed native K5
fusion, and stayed set across later `lc_begin()` resets. OR=0 hash and OR=1-off
ATE identity passed; the gated variant's ATE was exactly identical to ungated
direction on all three episodes. Counters explain why: native K5 fused at frame
k=5 and the first eligible GT-direction update occurred at k=10 (0.5 s). Only
one scheduled opportunity was deferred per flight; later direction updates
were unchanged. No 24-flight screen was started. This rules out the proposed
native-K5 startup delay as a remedy for the direction failures. The per-episode
first-event and latch-persistence counters are in gen3's
`research/round5_20261128/speed_direction_firstlc/status.json`.

No K5 scalar-speed replay is warranted because the speed-only screen failed its
class guard.
