# r7-cnnerr: error structure of the friend's metric-depth CNN (analysis only, no wasm)

Question: is the CNN's log-depth error a shared per-episode / per-frame scale bias, or iid per-pixel noise?

## Inputs
- CNN: origin/main 13c4df32, `research/stage2_depth_full/{model.py,depth_cnn_epoch95.pt}` (sha256 844d591f...da1a),
  README copied to `cnn/README.md`.
- Pose replay harness: origin/main `gen3/research/i5/rr.py` (copied to `rr.py`, unchanged).
- Flights: `flights.txt`, 26 local flights from WSL `~/data/s3match`, all manifest split test/val (none from the
  train split, which has 9,782 flights vs the CNN's "9,682 Stage 3 flights"; the CNN's exact training list is not
  published, so "not trained on" is inferred, not confirmed).
  - ro (10): 10 heldout_s3 ProcTHOR rooms; their scenes do not appear in any train-split flight. The 4 heldout HSSD
    rooms (s3te-ro-9010728, s3v3te-ro-9300632/636/646) fail to render on llvmpipe ("buffer exceeds
    maxStorageBufferBindingSize") and were swapped for heldout ProcTHOR rooms 9300649/713/741/764. No HSSD coverage.
  - wa (8): all heldout_s3 official-`Warehouse` flights. The scene IS in the train split (other trajectories).
  - fo (8): the 2 heldout_s3 official-`Forest` flights + 6 more test-split official-Forest flights. Scene is in train.
  - The warehouse-02x / forest-02x variant scenes are .glb files on the teammate's server and cannot be rendered here.

## Commands
```sh
D=eecs116_vio/agents/exp/r7-cnnerr; mkdir -p $D/cnn $D/gt
git show 13c4df32:research/stage2_depth_full/model.py > $D/cnn/model.py
git show 13c4df32:research/stage2_depth_full/depth_cnn_epoch95.pt > $D/cnn/depth_cnn_epoch95.pt
git show 13c4df32:research/depth_wasm_inference/README.md > $D/cnn/README.md
git show origin/main:gen3/research/i5/rr.py > $D/rr.py
# 1. GT depth (WSL, ~/.venv: hyperlux 0.1.10, conta 0.0.8; llvmpipe render, ~5-15 s and <1 GB per flight)
wsl.exe bash /mnt/c/.../r7-cnnerr/render_list.sh /mnt/c/.../r7-cnnerr/flights.txt /home/alexa/data/r7cnnerr_gt
cp ~/data/r7cnnerr_gt/*.npz <GT_DIR>       # (WSL side; Windows cannot read \\wsl.localhost here)
# 2. CNN + decomposition (Windows python, torch 2.12 cpu, 2 threads)
python $D/analyze.py <GT_DIR> $D/flights.txt $D/result.json > $D/result.txt
```
`render_gt.py`: frames `linspace(30, n-31, 20)` (same as the friend's `depth_smoke.py`), sharp depth render at the frame
timestamp at native 640x480; stored-vs-render NCC is saved as an alignment check.
`analyze.py`: CNN input = stored (blurred) frame, INTER_AREA to 128x96, /255, ray channels from K resized with the
README's (c+0.5)*s-0.5 rule. Deterministic (no randomness).
- dense: every 48x64 output cell, GT = median log depth of its 10x10 native block (cells <80% valid dropped).
- feat: up to 100 Shi-Tomasi corners per frame (quality 0.01, minDistance 15) on the native stored frame; GT = native
  depth at the corner; prediction = bilinear sample of metric depth on the 48x64 grid.
- e = log(pred/gt); episode median; frame median - episode median; residual = e - frame median, robust sigma =
  1.4826*MAD; outliers |resid| > 3 sigma; abs-rel raw / episode-scale-corrected / frame-scale-corrected.

Outputs: `result.txt` (tables), `result.json` (plus per-episode medians), `gt/render.log` (per-flight render stats;
stored-vs-render NCC 0.87-0.99, so poses/timing line up). 0 of the 26 flights are in twin120
(`stage3/twin/twin120.txt`).
Pixel sets in the tables: dense, feat (GT at the corner pixel), featfg (GT = min valid depth in the 5x5 window, since
corners sit on occlusion edges; this matters a lot in forest).

No training, so leak_check does not apply. No twin120 flights were used.
