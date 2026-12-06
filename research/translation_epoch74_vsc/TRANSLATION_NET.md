# What the epoch-74 translation net learns

The net estimates **how far the drone moved between two camera exposures**, in meters, along the drone's body axes at the earlier exposure. **K5** covers five frame intervals (about **0.25 s** at 20 Hz), and **K10** covers ten (about **0.50 s**). The estimate becomes available once the second image and the intervening IMU samples have arrived. A2 provides a velocity estimate in m/s. This net provides a displacement that can constrain two poses in the filter.

## What goes in

- **Two grayscale images at 64×48.** The gyro estimates the rotation between exposures. Camera–IMU calibration lets us warp the newer image into the older image's view to account for that rotation. The network receives five image planes containing the older image, the warped newer image, the warp-validity mask, and calibrated horizontal and vertical ray coordinates.
- **19 auxiliary values.** These include the mean and standard deviation of each accelerometer and gyro axis over the interval, its duration, two indicators for K5/K10, and four normalized camera intrinsics.
- **A three-number output.** Four convolution layers keep the spatial layout down to an 8×6 feature grid. Fully connected layers combine it with the auxiliary values and output the three displacement components. The model has **683,475 parameters** and uses one set of weights for both horizons. [Architecture](../stage2_translation_full/training_model.py) · [Preprocessing](../stage2_translation_full/training.py)

## How we trained it

We used **9,682 simulated training flights**, or **4.62 million image pairs per epoch**, and **749 development-validation flights**. For each pair we interpolated simulator poses to the two camera timestamps. The label is the displacement of the **body origin** expressed in the older body frame, computed as $R_a^\top(p_b-p_a)$. Ground truth supplies the training labels. The input path uses images, raw IMU, and calibration. [Label generation](../stage1_20261128/translation_pose_labels/build_labels.py)

Training used mixed precision, batches of 256, AdamW with a peak learning rate of 0.001 and weight decay of 0.0001, and a 5% warm-up followed by cosine decay over a planned 200 epochs. The loss is Smooth L1 on normalized displacement components. Auxiliary and target normalization are fit on training data. We pinned epoch 74 for the integration experiment using the mean validation endpoint error across K5 and K10. [Training config](../stage2_translation_full/config.json) · [Pinned checkpoint receipt](checkpoint/receipt.json)

| Epoch-74 mean endpoint error | K5 (0.25 s) | K10 (0.50 s) |
| --- | ---: | ---: |
| 749-flight development validation | 6.8 cm | 13.7 cm |
| 24-flight local comparison panel | 6.5 cm | 13.0 cm |

Endpoint error is the Euclidean error of one predicted displacement. The scores characterize pair prediction on local validation data. Full-flight ATE also depends on how the filter uses those measurements. [Local validation results](evaluation/original24_metrics.json)

## What we know about using it in the filter

In the first **single-flight** K5 replay, we kept the production `snace_vsc` frontend and A2 anchors. A translation update used the earlier pose clone and the current propagated pose, with an initial **0.35 m per-axis standard deviation**. Only **41 of 239 candidates** were fused. The other **198** lacked an exact retained start clone. ATE worsened from **0.428 m to 0.532 m**. The standalone C/WASM forward pass matched PyTorch within **1.08 µm** on prepared pairs and cost about **98.3M fuel per call**. Live input preparation and full estimator fuel remain unmeasured. [Fusion replay](fusion/README.md) · [WASM parity and fuel](inference/README.md)

The open question is whether the model's displacement estimates improve trajectories when measurement windows match the available clones and the filter accounts for errors shared with its own image and IMU measurements. The current replay only tested one scheduling and weighting policy on one flight.
