# Fixed-five matched translation delay validation

Status: `complete`. Coverage valid: **True**.

24 cached flights, balanced 8 per class; fixed backend `AN_ACE=1 AN_DTH=0 AN_CEF=5`. All arms use zero injected noise and assumed EKF sigma 2 mm. The 119 raw endpoint pairs `(k-10,k)` were frozen before delay arms.

| Arm | Mean ATE (m) | Median (m) | Worst (m) |
|---|---:|---:|---:|
| original_baseline | 0.450030 | 0.388635 | 0.934189 |
| fixed5_control | 0.493154 | 0.461341 | 1.217492 |
| delay0 | 0.168986 | 0.115844 | 0.903195 |
| delay4 | 0.158680 | 0.090318 | 0.896026 |

Paired d4−d0 mean: **-0.010306 m**; scene cluster bootstrap 95% interval [-0.03444642666218601, 0.005014832860023898] m.

13 distinct scene labels for 24 episodes; cluster bootstrap uses observed labels, aliases may reduce effective independent scene count

Ground truth is diagnostic and queried only during measurement generation. This is not a deployable model or production result. Actual fuel is recorded in status.json from evaluator outputs where available.
