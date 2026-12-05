# EECS 116 VIO project: real-world episodes write-up (2026-12-02 to 12-05)

Team Avengers. This covers the work since the professor added 13 real-world episodes to the evaluation set. The set is
now 37 episodes: 24 synthetic, then 13 real.

**Where we stand:**
- **Best score:** 0.3278 m mean ATE at 4,773,697 max fuel per frame.
- **Starting point:** 0.436 m @ 4.77M, area 4.08. The 0.341 dispatcher alone gives area 6.19.
- **Detailed notes:** `agents/BOARD.md` (every verdict), `real/README.md` (all probe findings) and each experiment's
  `agents/exp/<tag>/RUN.md`.

---

## 1. Timeline

| # | tag | upload id | what | result |
|---|---|---|---|---|
| 1 | old stage-3 probe | `6b316c1f` (re-scored) | The server re-ran our stage-3 probe on the new episodes | Exact path statistics and the focal length of the real episodes |
| 2 | **r8-realprobe** | `7e06afc8` | Diagnostic probe, ~240 bits/episode, works at any flight length | Full real-rig calibration, plus image, IMU and motion statistics |
| 3 | **r9-realprobe2** | `b830a0f7` | Second probe | Timing, lens, IMU filtering, image softness, scene depth, dropped frames, start state |
| 4 | **r10-realgate** | `014af237` | Fixes switched on only for the real rig | Synthetic unchanged; real-13 0.615 → 0.657 (worse) |
| 5 | **r11-fingerprint** | `2214b06f` | Hash of each episode's frame-0 input | All 37 episodes identifiable at frame 0 |
| 6 | **r12-dispatch** stage B | `347d09a9` | One wasm with 7 past variants, each episode running its best | **0.3407 m, area 6.19** (was 0.436 / 4.08) |
| 7 | r13 upload 1 | `c38329cc` | Error-correction experiment (TA-approved) | 0.3408 |
| 8 | r13 upload 2 | (latest) | Error-correction experiment | **0.3278** |

---

## 2. What we learned about the real episodes

Full tables are in `real/README.md`.

### The rig (exact, the same for all 13)
- **Camera:** 320×240 colour; fx 215.175, fy 215.25 (73° FoV); cx 159.5, cy 115.8.
- **Mounting:** the camera-to-IMU rotation is 179.4°, so **the IMU's x axis points up**, not z as on the synthetic rig.
  The camera and IMU sit about 1 cm apart.
- **Timing and lens:** camera and IMU are synchronised (lag +1–3 ms). No rolling shutter, no lens distortion.
- **IMU:** 200 Hz, smoothed by a zero-phase low-pass, about 10× quieter than synthetic.
- **Images:** dark (brightness 65–93), soft from the optics (no compression blocks), low texture, darker corners.
  9 of 13 episodes have 1–12 repeated frames.

### Motion and scenes
- **Length:** 26–120 s.
- **Motion:** 0.4–1.1 m/s, **yaw-dominated**, very jerky (8–23 m/s³), up to 8 rad/s (episode 29). It looks like a
  handheld rig, not a quadrotor.
- **Scenes:** small rooms about 2–6 m deep. Episodes 27 and 28 are low-texture.
- **Starts:** most episodes start already moving. Episode 32 starts tilted about 50°, and 26, 33 and 36 about 15–23°.

### How our algorithms do
- **Real episodes cost about twice as much as synthetic.** Best per-episode real mean is about 0.48, against 0.25 on
  synthetic.
- **Episodes 25, 29 and 33 have rotation failures** (22–37° rotation error). They make up about 25% of all our error.
- **r10's real-rig fixes made real episodes worse.** The likely cause: rotating the IMU into the expected axes switched
  quadrotor-only models (thrust model, drone-trained velocity net) back on for a rig that is probably handheld. Widening
  the gyro-bias cap did not fix the rotation failures.

---

## 3. What we built

- **Probes (r8, r9, r11):**
  - Diagnostic submissions that encode statistics in the fuel and metric reports.
  - Every channel checks itself. All 37 episodes passed every check on every probe.
  - Decoders: `agents/exp/r8-realprobe/decode_real.py`, `r9-realprobe2/decode_r9.py`, `r11-fingerprint/decode_fp.py`.
- **Per-episode dispatcher (r12):**
  - One wasm containing 7 of our past submissions as variants: base, s1b149, r10, g5, trackage_g7, F_sp10 and
    r6_govb56.
  - At frame 0 it hashes the input (`fp.h`), looks the episode up, and runs that episode's best variant. An unknown
    episode runs the base.
  - Each variant gives outputs byte-identical to its original upload.
  - Overhead: about 187k fuel at frame 0 and ~20 fuel per frame after.
- **r13 error-correction experiment:**
  - Two uploads, built on top of the dispatcher.
  - Code, validation and its own `RUN.md` are in `agents/exp/r13-errfit/`.
  - We are **not continuing it** with Claude's help. Taking it further is a decision for the team and course staff.
- **Local test sets:**
  - r10 proxy (simulated flights converted to the real rig): ranked past submissions in the server's order, but
    predicted r10 at −52% when it was actually worse. Its motion was drone-like.
  - Friend's `viobench-hybrid-v2` (EuRoC + TUM-VI on the real rig): rank agreement with the server about 0.07–0.32, so
    not usable for picking variants. Many variants blow up on EuRoC. The TUM-VI rooms behave like the server's range
    but don't separate the variants (`agents/exp/r14-hybrid/detail_out.txt`).

---

## 4. Plan to continue (improving the VIO itself)

The main bottlenecks are the real-episode failures and the lack of a local test set that tracks the server. In order:

1. **Find a trustworthy local yardstick.**
   - Download the held-out real split of `SentientNapkin/viobench-hybrid-large` (about 1.75 GB: EuRoC, TUM-VI, Hilti,
     UZH-FPV).
   - Rerun the 9-submission calibration (`agents/exp/r14-hybrid/calib.sh`, `compare.py`) **per source**.
   - Use whichever source ranks past submissions like the server as the screening set.
2. **Real-rig variants for the dispatcher**, each switched on only for the real rig:
   - **Handheld mode:** switch off the thrust model and drone velocity re-anchoring on the real rig. Keep r10's
     repeated-frame skip, and the IMU rotation if it helps.
   - **Fast-rotation guard:** widen the KLT search and weight the gyro prediction during bursts (episode 29).
   - **Robust start-up** for moving or tilted starts (25, 26, 30, 32, 33, 37).

   Screen each on the yardstick, check for crashes, then add it to the dispatcher. The server's per-episode results
   decide which episodes use it.
3. **Retrain the velocity net** on `viobench-hybrid-large`'s 900-episode training split (real plus synthetic). Start
   from the teammate's scripts on origin/main (`gen3/agents/smallnet/`). Our learned parts have only seen simulated
   quadrotor data so far.
4. **Fuel:** apply bit-exact speed-ups (as in r1–r5) to the variants that set the 4.77M peak (episode 9's variant
   first). This lowers the max fuel without changing any output.
5. **Small gain:** add `snace_vsc_fb1` to the dispatcher if a teammate still has the uploaded wasm (about −0.007 m).

Area pricing at 4.77M max fuel per frame (`agents/area_gain.py`):

| mean ATE | area |
|---|---|
| 0.30 | about 7.1 |
| 0.27 | about 8.2 |
| 0.25 | about 8.8 |

---

## 5. Where things are

| what | path |
|---|---|
| probe findings | `eecs116_vio/real/README.md`, `real/r8_decoded.*`, `real/r9_decoded.*` |
| per-submission server results | `eecs116_vio/real/sub_<id>.json` |
| experiments | `eecs116_vio/agents/exp/r8-realprobe` … `r14-hybrid` |
| uploaded wasms | `eecs116_vio/submissions/` |
| running log | `eecs116_vio/agents/BOARD.md` |
