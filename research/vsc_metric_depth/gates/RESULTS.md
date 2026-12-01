# Gate results on the 32-flight confirmation set

| Policy | Mean ATE (m) | Room | Warehouse | Forest | Improved / degraded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth off | 0.44847 | 0.3248 | 0.4816 | 0.6627 | — |
| Full startup | 0.46941 | 0.3246 | 0.5028 | 0.7257 | 16 / 16 |
| Delayed-all startup | 0.46621 | 0.3365 | 0.5506 | 0.6413 | 15 / 16 |
| First-image warehouse gate | 0.45069 | 0.3186 | 0.5028 | 0.6627 | 8 / 4 |
| First-image open-scene gate | 0.46952 | 0.3248 | 0.5028 | 0.7257 | 8 / 8 |
| Geometry gate | 0.42907 | 0.3248 | 0.4847 | 0.5820 | 4 / 1 |

The open-scene classifier matched all 32 scene labels. The warehouse
classifier matched 28 of 32, mistaking four rooms for warehouses. A
diagnostic that activates only on true warehouse labels scored 0.45377 m.
Classification accuracy alone did not translate into trajectory gains.

The geometry gate activated on two warehouses and three forests, with
zero room activations. Its paired mean change against depth off was
−0.01940 m, with an episode-bootstrap 95% interval of [−0.04704, +0.00078] m.
It improved three forest trajectories and one warehouse. The remaining
warehouse regressed from 0.600 to 0.674 m. A forest that would have
improved from 1.023 to 0.464 m with full startup stayed disabled: the
decision window had only one track supporting the translation model.
The small number of active flights and shared assets limit generalization.

Peak WASM filter fuel was 3,835,450 off and 3,920,056 for the geometry
policy. The gate's OpenCV operations and CNN inference ran on the host and
are excluded. The result supports an independent verification of the
geometry policy with its current thresholds fixed before a C port.
