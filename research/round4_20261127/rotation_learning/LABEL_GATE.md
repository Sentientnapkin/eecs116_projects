# Rotation residual pilot: label gate

One remote train label proof is complete. The compact stage-3 caches are
available at `gen3/agents/net/cache/{train,val}` (9,682 train / 749 val files).
Current train cache has only images, measured gyro integration, and velocity
targets; it does not contain ground-truth rotations. The validation ZIP pool is
local under `gen3/out/keep`.

`r4_rotation_labels.py` filters to roster-version-3 train IDs and fetches remote ZIP members only through `HfFileSystem`
byte-range reads and materializes a temporary metadata-only ZIP for the pinned
`read_episode(..., frames="none")` conversion. Required members are episode
metadata, camera calibration/timestamps, IMU CSV (reader-required), and GT CSV;
no image PNG is read. It checks the HF LFS SHA256 against the cached metadata,
size, per-archive range-read limit (7 MB), and cumulative 1 GB limit. The first
command is `--probe-train`, restricted to one train episode and resumable.

Frame pairing is cache anchor `a=0+5k`, `b=a+5`, not the raw ground-truth row
index as the anchor ordinal. It interpolates official ground truth at camera
frame timestamps through the official geometry helper, transforms world/body
orientation into camera orientation with the episode `T_body_camera`, and forms
`R_gt = R_world_camera[a].T @ R_world_camera[b]`. The residual target is to be
`Log(R_gyro_camera.T @ R_gt)`; measured `Rcum0` is not a GT label. Before model
training, a synthetic known-rotation/extrinsic test must verify this convention;
`r4_rotation_convention_test.py` passes with matrix Frobenius error 2.2e-8.

Proof ID `s3v3tr-fo-9308700`: HF LFS SHA256 and train metadata both report
`47ad008b013af43f5bc3409d9ba8cdddc8d06f16088a86d8159c30207228ec28`; source
archive 623,064,845 bytes; only 2,504,643 range bytes were read; 239 adjacent
labels were emitted. First anchor pair is raw camera frames `[0,5]` at times
`[0.0275, 0.2775]` s. Against the matching cached gyro relative rotation the
median/p90 error is 0.399/0.571 degrees. This is a conversion sanity check,
not evidence that a learned visual model improves a deployable system.

The local five-frame rotation-oracle headroom check has now passed; its paired
24-flight confirm reduced mean ATE from 0.63643 m to 0.45813 m with perfect
local rotation (scene-bootstrap 95% delta CI [-0.2630, -0.0855] m). The separate
fixed-velocity arm improved from 0.19402 m to 0.14718 m. This permits the
standalone measurement-quality pilot; it does not establish that a learned
measurement will help.

The 128 train flights are capped at two episodes per scene. Local validation is
24 episodes, 8 per class. Train/val episode IDs and proxy scene keys do not
overlap; the proxy is GLB basename or catalog+scene. There are only 2 proxy
scenes each for forest and warehouse, 8 for rooms. Geometric asset identity was
not verified, so this is reported as proxy-disjoint only. Compare zero gyro
correction, IMU-only, and image+IMU on this panel. Pilot recipe and live status
are in `PILOT_PROTOCOL.md` and the round-4 working status. No model claim is a
VIO/ATE/fuel claim until integrated and ported.
