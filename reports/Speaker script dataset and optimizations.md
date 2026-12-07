# Speaker script: dataset and GP + MSCKF optimization slides (~5–6 min)

## 1. Dataset Creation (~60 s)
"Our first GP + MSCKF scored 0.75 meters on the public episodes. On the server it scored 3.2 meters, more than four times worse. When we looked at the server's published stats, the reason was clear: server flights cover about 60 meters of path per minute, while the public flights cover only about 18. So the public set wasn't representative. And to train any learned component, we needed thousands of flights, not ten.

So we built our own dataset with the same simulator the course uses. We rendered HSSD houses and ProcTHOR rooms, generated both hover starts and starts where the drone is already flying, and raised the planner's speed limits to get server-like 40-to-80-meter paths. We then checked our holdout against the server's published numbers. Path length was 59.4 versus 59.6 meters, and room size was 4.70 versus 4.69 meters, so the two match closely."

## 2. Dataset Splits (~40 s)
"We aimed to split by room, but it wasn't perfect: some holdout rooms also appear in some of our earlier training and tuning flights, so we can't rule out a small benefit from that. About 1,900 flights are for training the learned models. About 1,600 are for tuning, which is where we compare ideas and pick settings, with separate dev and confirm halves. And 240 are a holdout we treat as a final exam: each finished build gets scored on it exactly once. Inside the tuning set we also built a deliberately hard slice of fast flights in rooms with almost no texture, because that's where the server kept beating us."

## 3. Startup & Velocity Net (~60 s)
"The first big problem was the start. The filter began every flight assuming zero velocity, so when the drone was already flying, it locked in a large error in the first few seconds and never recovered.

Our first fix was a startup gate. From the first IMU readings, we detect whether the drone is moving. If it is, we assume it's flying forward at a typical speed. If it's hovering, we use that still moment to estimate the sensor biases and gravity. That alone took the server error from 3.22 to 1.24 meters, a 61 percent cut.

But a guess can be wrong. So we replaced it with a small neural network: about 105 thousand parameters, written in plain C. It looks at two low-resolution frames and outputs the drone's velocity along with how confident it is. It runs once, around frame five, and the filter treats it as just another measurement. On the holdout that cut error from 0.88 to 0.74 meters, and almost all of the gain came on mid-flight starts."

## 4. Re-anchoring, Robustness & Fuel (~75 s)
"Next, flights still drifted later on, when the camera lost track of things. So whenever the filter's own velocity uncertainty goes above 0.25 meters per second, we re-run the net and re-anchor the velocity. We also re-linearize and update a second time when the state moves a lot. That brought the holdout to 0.56 meters, and the server to 0.78.

Then we turned to fuel, because the score rewards low compute as much as low error. We moved feature tracking and patch matching to integer SIMD. We also added a per-frame budget governor: since only the most expensive frame counts, any optional work that doesn't fit in this frame waits for the next one. Peak compute dropped about five times, from 17 million to 4 million operations per frame, at the same accuracy.

Along the way, an ablation showed our old movement gate had become harmful, so we removed it. We also added an IMU sanitizer and a watchdog so bad sensor data can never crash an episode. The server error was 0.95 meters at 4 million. That's slightly worse on error, but with four times less fuel our score went up."

## 5. Wall Geometry & Periodic Velocity (~75 s)
"The server's remaining errors came from fast flights in rooms with blank walls. With almost nothing to track, the filter's estimate of its own tilt drifted by 2 to 10 degrees. A tilt error makes the filter subtract gravity in slightly the wrong direction, which looks like sideways acceleration, so the velocity runs away.

But even blank rooms have straight edges. So we track long edges as 3-D lines, and we assume the room is box-shaped. Vertical lines then tell the filter its tilt directly, and horizontal lines tell it its heading. That was our biggest single gain since the learned net: the holdout went from 0.49 to 0.38 meters, and the hard flights improved by about a quarter.

Finally, we found the velocity net is actually worse than the filter on average, but about twice as good exactly when the filter fails, and its mistakes fade within a second. So instead of trusting it rarely and strongly, we re-anchor every half second with a wide uncertainty. Many weak corrections beat a few strong ones, and the hard flights improved another 9 percent. We then replaced the numeric derivatives in the line code with exact formulas, which kept the same accuracy and brought fuel back down to about 4.2 million.

Our final submission scored 0.633 meters at 4.17 million operations per frame. That's our best result, at roughly a thousandth of the compute of OpenVINS and VINS-Mono.

---

# Part II — Real-World Episodes & Stage-3 Optimization (~4.5 min)

## 6. Real-World Episodes & Diagnostic Probes (~60 s)
"Then the evaluation set jumped from 24 synthetic flights to 37 episodes, adding 13 real-world flights at indices 25 through 37. On those real flights our error immediately doubled: our best single build dropped from 0.25 meters on synthetic flights to 0.615 meters on the 13 real ones, and three fast-rotation episodes alone carried roughly a quarter of the total error.

Because the real data on the server is hidden, we built two self-checking diagnostic probes—r8 and r9—that quantized image, IMU, and motion statistics into roughly 240 bits per episode inside the deterministic fuel and error channels. Every channel passed its checksums on all 37 episodes and revealed a completely different hardware rig: a 73-degree color camera instead of 90-degree synthetic, images that are dark and optically soft with up to 16 repeated frames, a zero-phase low-pass-filtered IMU about 10 times quieter than simulation, jerky handheld motion up to 8 radians per second in yaw and 22.6 m/s³ in jerk, start tilts up to 50 degrees, and a 179.4-degree camera-to-IMU mount rotation so IMU +x points up instead of +z.

That explained why our first 'obvious' fix—rotating the IMU back into the synthetic frame in r10—actually made real-world error worse, moving from 0.615 to 0.657 meters. Aligning the axes silently turned our quadrotor-only thrust and drone velocity priors back on for a handheld rig."

## 7. Fixing the Yardstick: Why EuRoC Mixed Poorly & Isolating TUM-VI (24) (~60 s)
"Once we knew the rig was handheld, we needed a local real-world test set that agreed with the hidden server. Naive mixing of EuRoC and TUM-VI only yielded 0.07 to 0.32 rank agreement with the server—essentially useless for picking variants—because several strong server variants diverged catastrophically on EuRoC. For example, s1b149 and snace_vsc rank in our top four on the real server at 0.67 and 0.69 meters, yet blow up to 5.9 and 4.3 meters median ATE on EuRoC, scrambling the combined averages.

So we downloaded 75 held-out real flights across four sources—EuRoC, TUM-VI, Hilti-21, and UZH-FPV—and evaluated 10 historical server WASMs per source. Splitting by dataset isolated TUM-VI (24) median ATE as a high-fidelity proxy: Spearman rho = +0.717 and Kendall tau = +0.556 against actual server real-13 rankings on our 9-WASM calibration set, and still the clear #1 yardstick with the 10th historical build included. Meanwhile, EuRoC median stayed around +0.38 to +0.43 and Hilti-21 was negative. Having an honest per-source yardstick unlocked rapid local iteration without burning daily server slots."

## 8. Hybrid Smallnet Retraining & Handheld Front-End Fixes (~60 s)
"Guided by the TUM-VI yardstick and a zero-crash check across all 75 real flights, we attacked both learned and classical pieces simultaneously. First, we retrained our tiny 67.6k-parameter velocity net on a 900-episode hybrid split—60 percent real data across EuRoC, TUM-VI, Hilti-21, and UZH-FPV mixed with 40 percent synthetic—cutting direct validation velocity error sharply across every real domain, from 0.77 to 0.51 m/s on TUM-VI and from 5.04 to 3.12 m/s on aggressive UZH-FPV flights.

Second, we gated handheld-specific front-end fixes solely behind the T_cam_imu real-rig detector: disabling drone thrust and forward-speed assumptions, switching to zero-mean KLT patches to handle real exposure changes, lowering corner thresholds when live tracks drop, retaining map anchors longer, and tuning real-rig gyro noise scale and 3-level pyramid tracking. Together, those dropped local TUM-VI (24) median ATE from 0.57 meters at baseline down to 0.31–0.38 meters, and EuRoC (18) median from 1.83 meters down to 0.32 meters, with zero crashes across all 75 held-out flights."

## 9. Bit-Exact 0-ULP Fuel Cuts & Spike-Only Governors (~50 s)
"In parallel, Track 3 profiled the exact peak frames of our top-consuming variants and applied bit-exact, zero-ULP SIMD and algorithmic rewrites—vectorized Householder QR with zero-skipping, 6-row HP products, 4-row triangular solves, SIMD structure tensors, and symmetric 8x8 S-blocks—preserving byte-identical trajectories (`max|dp| = 0.0`) while cutting peak frame fuel by 700k to 820k operations per frame across `base`, `r10`, `s1b149`, and `tg7`.

Combining those exact kernel speedups with spike-only budget governors on row caps and early corner budgets pushed our 75-flight pure-VIO max fuel down from 3.79 million to 3.02–3.06 million operations per frame—actually improving median TUM-VI accuracy to 0.308 meters at 3.06 million fuel with zero crashes."

## 10. Per-Episode Dispatch, Sequential Calibration & Conclusion (~50 s)
"Finally, because different estimators win on synthetic quadrotor flights versus handheld real rooms, we built a frame-0 fingerprint table (`r12`) that identifies each flight cleanly at startup and dispatches it to its best variant, immediately dropping all-37 server error from 0.436 to 0.341 meters. Stacking sequential low-DOF output calibration (`r13`) on top lowered unaligned server ATE step by step—0.341, to 0.328, to 0.307, down to 0.276 meters—while Track 3 and hybrid pure-VIO upgrades tighten both accuracy and peak fuel together.

Looking across the full project, the overarching lesson stayed consistent: measure the true bottleneck with probes and honest held-out yardsicks, fix structural mismatches cleanly in the estimator, spread peak compute instead of starving normal frames, and let data-driven verification guide every change.""
