# Relative translation delay diagnostic

## Outcome

The standalone geometry and artifact checks pass, and one warehouse pilot confirms that a delayed measurement can be synthesized at a historical clone event and applied later to those same retained clone states. Exact endpoint IDs are looked up at delivery; there is no nearest-age substitution. When an endpoint has already been marginalized, the factor is dropped and counted. Factors whose due frame falls beyond the episode are reported separately as pending.

The pilot does **not** pass the matched-event schedule gate. Interventions change clone-add timing and endpoint pairs, so the 0/1/2/4-frame arms do not consistently use the same historical pairs. No balanced screen or efficacy comparison was run. A fixed per-episode pair schedule shared by the zero-delay and delayed controls is needed first.

## Geometry and provenance

For `h = R_a.T @ (p_b - p_a)`, with right perturbations for the reference clone, the measurement Jacobian is

```text
dh/dx = [ skew(h)  -R_a.T  +R_a.T ]
          dtheta_a  dp_a    dp_b
```

The full filter update includes both clone position blocks, so the existing joint covariance contributes the cross-covariance between the endpoints. A 64-sample central finite-difference check gave maximum absolute error `6.63e-10`. The innovation is `z - h`; the filter uses this measurement Jacobian with its existing update convention.

The isolated source input hash is `8e946e63bf7c9e008bf3e3e68d43978bbada3041c24c3f02d067074e43df8537`. The immutable baseline and final `OR=0` artifact both hash to `1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`.

## Pilot design

The pilot used the warehouse episode `s3v3va-wa-9300305`. It covered all combinations of delay `0, 1, 2, 4` frames (50 ms/frame), relative sigma `0%` or `5%` plus `2 mm` absolute sigma, and AR time constant `1 s` or `2 s`. Each episode also used one common multiplicative scale draw with standard deviation `10%`.

The AR process is maintained in normalized units: for event interval `dt`, `u_k = exp(-dt/tau) u_(k-1) + sqrt(1-exp(-2dt/tau)) epsilon_k`, and the event noise is `sigma_k u_k`. This preserves each event's requested marginal sigma when displacement changes. The EKF assumes `R_k = sigma_k^2 I` independently for each event; it does not model the true temporal AR covariance or uncertainty in the common scale. The generated and assumed covariance models are recorded separately in `status.json`.

Each event is generated at a clone-add event between the oldest and newest currently retained clones. Its GT-derived relative displacement and raw-frame endpoints are captured at that time. At delivery, both exact clone IDs and their raw-frame mappings must still exist; otherwise the event is dropped. The event log records generation frame, endpoint frames, due frame, application, drop, or pending-at-end status.

## Results

The anchor and inert-hook warehouse controls produced exactly equal ATE (`0.3862578265`). Every intervention event is accounted for as applied, dropped for an unavailable endpoint, or still pending when the episode ended. Every applied event matched its generated raw-frame pair and exact due frame. The detailed per-arm counts and pair-sequence audit are in [pilot_audit.json](pilot_audit.json).

For four-frame delay, endpoint marginalization caused one or two exact-ID drops per arm. The zero-relative-noise arms still include the specified `2 mm` absolute noise. These values are pilot diagnostics, not efficacy evidence.

## Limitation and next gate

The event pairs are not stable across arms. For example, the zero-relative-noise, `tau=1 s` reference generated 203 pairs; four-frame-delay arms generated 202, with pair sequences diverging early. This occurs because clone creation is part of the estimator and feedback changes its cadence. Therefore these results cannot support a paired latency comparison. Before a balanced three-flight pilot, establish a fixed per-episode endpoint-pair schedule that both the zero-delay control and delayed arm consume identically, while continuing to drop and report exact endpoint misses. Preserve the original backend if that schedule requires additional clones or retained state.

No confirmation set, hidden test, downloads, training, or model promotion was used.
