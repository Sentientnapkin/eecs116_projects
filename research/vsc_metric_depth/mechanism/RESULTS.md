# What changes when the startup depth gate fires

## Frozen five-flight replay

The original geometry gate fired on five of 32 confirmation flights.
Depth off and gated CNN reproduced the original ATEs within 1e-8 m per
flight. Same cache timestamps, clone schedule, feature tracker and
measurement code were used before trajectories diverged. An intervention
can change later track selection, so correspondence histories are no
longer exactly matched after the first update.

| Activated flight | Depth off | CNN | Rendered exact | Next A2 σ ×2 |
| --- | ---: | ---: | ---: | ---: |
| Warehouse 9300365 | 0.379 | 0.331 | 0.405 | 0.544 |
| Warehouse 9300433 | 0.600 | 0.674 | 0.896 | 0.612 |
| Forest 9300481 | 0.731 | 0.409 | 1.103 | 0.470 |
| Forest 9300597 | 0.426 | 0.228 | 0.385 | 0.469 |
| Forest 9300488 | 0.726 | 0.599 | 1.004 | 0.546 |
| **Mean** | **0.572** | **0.448** | **0.759** | **0.528** |

Values are mean unaligned ATE in metres. These five share known scene
assets and were identified as an exploratory diagnostic subset. Filter
peak fuel was 3.73M depth off, 3.92M with CNN and 3.77M with A2 reweighting.
CNN and host gate inference are excluded.

## Mechanism evidence

- The first changes occurred at **1.09–1.62 s**. Although the eligible
  images were captured before 2 s, their retained anchors generated
  accepted batches until **3.69–4.32 s**. All arms had applied the
  original A2 startup estimate by **0.27–0.29 s**.
- CNN augmented tracks passed the feature gate **47–85** times, across
  **29–47** visual batches per flight. The first CNN-bearing batch moved
  the nominal velocity by **0.079–0.360 m/s**, position by
  **0.052–0.229 m**, and attitude by **0.43–2.50°**. Those are whole-batch
  deltas. The isolated effect of each metric row is open.
- The two strongest forest gains had different short-term signatures.
  On 9300481, first-update velocity error rose **0.495 → 0.570 m/s**,
  while position error at 2 s fell **0.348 → 0.087 m**. On 9300597,
  first-update velocity error fell **0.493 → 0.242 m/s**, while the 2 s
  position error rose **0.213 → 0.266 m**. A universal initial velocity
  correction does not explain both.
- On the harmed warehouse, CNN and exact depth both improved 2 s
  position error (**0.714 → 0.633 and 0.516 m**), then worsened whole-flight
  ATE. Feature NIS was lower for exact depth on four of five flights.
  Its mean accepted-track NIS relative to the rejection threshold
  remained below **0.44** on all five. Poor downstream accuracy can
  coexist with a plausible local innovation.
- Finite-difference and translation/yaw gauge checks passed again
  (max errors **2.99e-10** and **2.78e-16**). The rasterized rendered
  depth is sharp mid-exposure optical-axis depth sampled at the KLT
  anchor. With blur, edge sampling and occlusions can mismatch the surface
  represented by a track. The experiment does not establish that
  perfectly associated landmark depth would behave the same way.

See [trace summary](trace_summary.json) and the per-frame files
under `telemetry/` for axis errors, bias estimates and covariance traces.
Raw sensor biases were not stored by the generator.

## Information ablations

| Input or intervention | Five-flight mean ATE (m) |
| --- | ---: |
| CNN full / 16×12 / 8×6 / 4×3 | 0.448 / 0.576 / 0.526 / 0.564 |
| CNN single median / near-far / shuffled | 1.097 / 0.723 / 0.804 |
| Fixed 8 m / CNN with rendered frame-scale correction | 0.754 / 0.548 |
| CNN σ 0.60 / extra depth Jacobian with zero innovation | 0.586 / 0.568 |
| Exact depth + independent σ 0.25 log noise, three seeds | 0.614–0.706 |
| Exact depth + shared σ 0.18 log scale error, three seeds | 0.636–0.851 |
| Six-frame minimum clone spacing / next A2 σ ×2 | 0.684 / 0.528 |
| One-shot velocity / tilt / both oracles | 0.528 / 0.616 / 0.577 |

The zero-innovation arm retains the extra depth Jacobian and changes the
projected visual update. Its near-control mean suggests the CNN values
matter on this diagnostic set. The metrics do not distinguish useful
depth information from compensation for estimator and association errors.
Rendered scale correction and coarse representations can preserve or
undo gains on individual flights. A cheaper 8×6 head would need
independent evidence. Global and fixed scene-depth priors did not carry
the gains.

Reweighting the first A2 update after the gate helped two of five
flights, especially 9300481 and 9300488. It made the other three worse.
One-shot truth velocity helped three of five. The oracles correct the
current state through the filter while retaining earlier outputs and
clones. Neither demonstrates a universally correct startup fix.

## Fresh-mesh confirmation

All 12 planned 60-second flights completed on four fresh meshes (two
forests, two warehouses). The meshes are from the same procedural
families and their content hashes are absent from CNN training,
checkpoint selection and earlier gate experiments. The gate was frozen
before generation and activated on five of 12 flights, three forest and
two warehouse. The other seven flew with depth-off behavior.

| Frozen policy | Mean ATE (m) | Median | Forest | Warehouse | Mean Δ on active | Improved / worse | Paired asset-bootstrap 95% Δ (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Depth off | **0.547** | **0.492** | **0.553** | 0.542 | — | — | — |
| Full CNN | 0.581 | 0.613 | 0.624 | **0.537** | +0.079 | 1 / 4 | −0.025 to +0.071 |
| Exact rendered depth | 0.572 | 0.515 | 0.570 | 0.574 | +0.059 | 3 / 2 | −0.028 to +0.077 |
| CNN pooled to 8×6 | 0.641 | 0.667 | 0.711 | 0.571 | +0.225 | 1 / 4 | +0.029 to +0.163 |
| Next A2 σ ×2 | 0.599 | 0.568 | 0.624 | 0.575 | +0.124 | 1 / 4 | +0.003 to +0.108 |

All arms measured **3.879M peak guest filter fuel** on this cohort.
Mean filter fuel was **2.321–2.325M**. Host gate, CNN and rendering costs
are excluded. The intervals resample the four meshes as clusters.
With only two meshes per environment they are descriptive rather than a
strong population-level accuracy claim.

Full depth and rendered depth both reduced error on warehouse 712-10
(from 0.345 to 0.182 and 0.262 m respectively). Both hurt warehouse
711-07 (from 0.285 to 0.421 and 0.560 m). Three of five exact-depth
updates improved the flight, reversing the known-asset pattern, but
larger regressions outweighed those gains. The earlier gate selects
distant structure and supported translational motion. It did not
reliably predict successful fusion on the fresh meshes.

Keep production depth off. The observed gains do not support porting
the frozen gate, replacing it with the cheap A2 policy, or training a
compact depth head yet. The most informative follow-up would keep the
same causal tracks while improving rendered-depth association and
explicitly controlling shared depth-scale information at the batch
level. This would distinguish a useful depth cue with an inadequate
measurement model from sensitivity to the startup perturbation.

[Per-flight holdout scores](holdout/summary.json) ·
[Asset bootstrap and scenes](holdout/asset_summary.json) ·
[Frozen generated roster](holdout/roster.json)
