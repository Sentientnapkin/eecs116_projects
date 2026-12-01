# Frozen correspondence and metric-depth decomposition

Standalone diagnostic on the eight frozen, asset-distinct VAL flights from `stage3_depth_geometry_eval`. Those flights were used for depth-model selection; this is not an untouched test. No TEST, server, filter integration, new scene renders, or large training. The previous full-depth waiter is untouched.

Run from the repository root with the existing teacher environment:

```bash
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
$PY research/stage3_correspondence_geometry/evaluate.py
$PY research/stage3_correspondence_geometry/generate_samples.py --manifest research/stage3_depth_geometry_eval/frozen_manifest.json --tracks research/stage3_depth_geometry_eval --output research/stage3_correspondence_geometry/confidence_samples.json
$PY research/stage3_correspondence_geometry/train_confidence.py
```

The generator accepts another manifest with the same `val` record schema and existing exact-track files, checks the depth-label hashes and window identity, and makes per-track features and renderer-derived labels without rendering. Its output records manifest, track and generator hashes. Audit asset separation, cache/metadata alignment and renderer labels for any new dataset before interpreting results. `train_confidence.py` trains a small NumPy logistic baseline and evaluates leave-one-asset-out when asset keys exist (otherwise leave-one-flight-out). It can optionally export an all-samples model with `--model-output`; that model must be assessed on independent assets. This is preparation for small confidence experiments, not a large training run. The generator currently covers only source points supplied by the existing tracker labels, not new candidate detections.

The prototype initializes pyramidal LK at the gyro-only rotation projection and applies forward/backward validation. It uses the same source coordinates as the existing stored KLT survivors. Renderer projection and depth at those coordinates supply correspondence and visibility truth. All translation arms share oracle-visible, in-range exact depth and valid learned-depth source points; guided tracking may reject additional points. This permits a controlled depth/correspondence comparison, but uses ground-truth visibility and omits KLT-rejected detections. Exact correspondence visibility is oracle. Coverage below refers to this selected oracle-valid set and solver success, not deployable tracking coverage. Gyro translation also uses GT rotation for the lever-arm correction, as in the corrected prior evaluator. Every arm uses the same per-window random seed, and comparisons use windows on which all six arms succeeded. Compare medians descriptively; differences between medians are not estimates of additive causal effects. Full per-window and scene results are in `results.json`.

For 3,503 KLT survivors, 2,882 (82.3%) are renderer-visible. Among visible points KLT has median / p90 error 0.864 / 4.371 px and 76.7% within 2 px. Guided LK retains 3,406 of 3,503 source points and 2,835 of the visible points; its visible median / p90 is 0.844 / 4.086 px, with 77.7% within 2 px. Visibility among retained guided tracks is 83.2%. KLT retention is 100% by construction. The forest, room, warehouse KLT visible median errors are 1.096, 0.975, 0.630 px respectively; visible fractions are 69.3%, 92.2%, 93.9%.

On 95 jointly successful gyro windows, median endpoint errors (direction in degrees) are:

| Correspondence | Exact depth | Learned depth |
| --- | --- | --- |
| KLT | 0.095 m (8.86°) | 0.148 m (9.20°) |
| Gyro-initialized LK | 0.095 m (8.86°) | 0.148 m (9.19°) |
| Exact | 0.065 m (6.15°) | 0.119 m (7.19°) |

On these same paired windows the exact-depth substitution changes median endpoint by about 0.053 m with KLT, and exact correspondence changes it by about 0.029 m with learned depth. Both are material; the depth substitution is larger for this aggregate and particularly forest (28 paired forest windows: KLT learned/exact 0.333/0.145 m, exact correspondence learned/exact 0.243/0.081 m). The experiment does not isolate an additive error budget or prove results generalize. With GT rotation, 93 paired windows give 0.116 m KLT/learned, 0.067 m KLT/exact, 0.060 m exact/learned, and near-zero with both exact; this also checks sign/extrinsic consistency. Unrestricted selected-set gyro success is KLT 97/160 exact depth and 100/160 learned, guided 96/160 and 99/160, exact correspondence 103/160 and 102/160. Joint selection means these are different samples from the paired medians.

The confidence prototype uses forward/backward error, LK photometric error, and matched displacement; labels are visible and within 2 px. On 3,406 guided tracks, leave-one-asset-out pooled precision is 64.7% before filtering and 76.8% at score >= 0.7, retaining 50.0% of tracks and 59.4% of correct tracks. Thresholds are exploratory on these selected validation flights, not calibrated on an independent test. Its impact on translation and coverage is not established. The gyro initialization alone gives negligible improvement; the decomposition supports investigating both metric depth and correspondence quality, but does not justify launching large training without independent asset-disjoint validation and a translation-level confidence experiment.

## Translation-level confidence gate

Run after generating samples:

```bash
$PY research/stage3_correspondence_geometry/evaluate_confidence_translation.py
```

This evaluates leave-one-asset-out predicted confidence, retaining the best 50%, 75%, or 100% in each window. At each fraction it compares confidence selection with confidence-weighted consensus refitting, the same confidence selection with uniform weights, and uniform fits on the same number of tracks ranked by forward/backward error or LK photometric error. The 100% uniform fit is also included in each paired comparison. RANSAC uses the same seed within each window, fraction and depth arm, and selected indices are returned to the same order before sampling. Confidence affects only the refit of the consensus, not RANSAC selection. Both learned and exact depth results are saved in `confidence_translation.json`. A synthetic outlier check gave exactly the same unweighted solution as the existing geometry solver.

The candidate set includes visible and invisible retained guided tracks, but requires valid learned depth and in-range exact source-ray depth for both depth arms. This common-depth mask and the original KLT-survivor source points use unavailable-at-deployment information; there is no GT visibility filter. The frozen validation flights also selected the depth model. Coverage means solver success within this selected diagnostic set, not deployment coverage. The 50%, 75%, and 100% fractions refer to candidate tracks per window (rounded down); paired summaries require all quality controls and the full-track baseline to succeed. Repeated windows from the same eight assets are correlated. There are only two forest assets, so forest findings are exploratory.

For learned depth and gyro rotation, 100% confidence-weighted refitting gives median endpoint 0.162 m and direction 10.13° versus 0.153 m and 9.67° for uniform fitting on all 101 jointly successful windows. The median *per-window* endpoint change from weighting is -0.00019 m, with 56/101 windows improving; the difference in the two aggregate medians is not the median per-window change. Thus there is no compelling overall weighting improvement.

At 50% retention, the four selection arms succeed on 78–82 of 160 windows and 77 windows succeed in all arms plus the full-track baseline. On those 77 windows, median endpoint / direction are 0.150 m / 9.20° for confidence weighting, 0.147 m / 9.37° for unweighted confidence selection, 0.148 m / 9.81° for forward/backward ranking, 0.149 m / 9.34° for photometric ranking, and 0.152 m / 8.80° for the full-track uniform baseline. Selected confidence tracks have 79.0% visible-and-within-2-px precision versus 76.5% for forward/backward and 75.6% for photometric selection, but do not produce a clear translation advantage. On the 90 paired windows at 75%, corresponding endpoint medians are 0.153, 0.153, 0.148, 0.151, and 0.146 m. Selection loses success coverage relative to all-track fitting (101/160 for the full-track fit), especially in feature-sparse rooms.

Forest is a possible exception for selection, not weighting: on 25 jointly successful forest windows at 50%, confidence weighted/unweighted medians are 0.280/0.277 m, forward/backward 0.409 m, photometric 0.304 m, and full-track uniform 0.462 m; directions are 7.95°, 7.93°, 10.73°, 6.48°, and 9.67°. Confidence-weighted fitting improves 12/25 individual endpoints relative to the identical unweighted selection, with essentially zero median change. This result involves 25 of 40 forest windows and two forest assets; it warrants a separately designed independent-assets experiment before further training. At the same fraction, 17/80 room and 35/40 warehouse windows enter the joint comparison; rooms show worse median direction than full-track fitting and warehouse median endpoint is worse. The results do not support a general confidence-weighting gain or a large training launch.
