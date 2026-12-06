# Round 5 speed and direction oracle screen

Offline GT-only measurement diagnostics for the current frozen SN anchor. This
run reuses the matched balanced screen and episode-disjoint confirmation manifests
from round 4; confirmation scenes overlap the screen. It compares a 0.5 s GT
speed magnitude measurement (assumed sigma 0.02 m/s) and a 0.5 s GT unit
direction measurement (assumed tangent sigma 0.002, dimensionless/radians) against
the identical anchor and OR=1-off control, with the existing full-vector GT
velocity arm reported as a reference. These are headroom measurements only.

The port's speed mode (OR_VEL_MODE=1) observes the scalar norm of body velocity
and linearizes with `v / |v|`; it intentionally does not constrain direction.
Direction mode (OR_VEL_MODE=2) observes normalized body velocity with a tangent
Jacobian and projects estimated velocity onto its direction tangent plane; it
intentionally does not constrain magnitude. Both preserve the native SN path,
startup prior, and governor semantics. GT rows are embedded in the offline oracle
table and are unavailable to candidate inference.

Run `r5spd_supervise.py` detached after its first build/hash and OR-off identity
gate. Status is atomic. Screen all five? Four required arms are anchor, OR-off,
speed, direction; full-vector results are reused by exact IDs and anchor/source
hash from round four. Each active arm is evaluated on the 24-flight screen.
Confirm only arms that improve mean ATE by >=0.02 m without any environment-class
mean regression >0.02 m, and only with all 24 rows complete, no failures, and no
filled frames. No GPU or PNG cache is used; at most two evaluator workers run.

The runner retains per-flight evaluator rows, per-scene paired ATE deltas,
actual WASM peak-fuel summaries, and ORV per-flight attempted/accepted/low-speed
skip counters parsed from evaluator logs. The scene overlap limitation remains:
confirmation is episode-disjoint, not unseen-scene validation.

Screen outcomes, pooled scene-cluster bootstrap intervals, direction Jacobian QA,
and branch decisions are recorded in `RESULTS.md`. The corrected isolated
one-shot direction pilot is in `r5spd_firstlc.py`; its live status is in the
gen3 round-five workspace. `r5spd_delaylc.py` is the explicitly excluded pilot
that deferred repeatedly at later re-anchors.
