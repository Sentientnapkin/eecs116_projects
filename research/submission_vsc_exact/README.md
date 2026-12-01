# snace_vsc kernel-port candidate

This standalone WASM ports the R2 batched covariance and innovation kernels to the packaged snace_vsc source and uses the R2 compiler flags. It retains the production A2 velocity CNN. The filename refers to the accumulation order of the original R2 kernels. The port changes trajectories on snace_vsc and has no bit-exactness claim. The kernel and compiler changes were evaluated together.

Each row below uses paired local development flights, the packaged snace_vsc control, and the same VIOBench evaluator. All flights completed with no filled frames. The two panels are previously inspected and may overlap.

| Panel | Mean ATE, control → candidate | Median ATE | Worst ATE | Peak fuel | Flights improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 depth-validation proxy flights | 0.651 → 0.622 m | 0.453 → 0.472 m | 3.027 → 3.251 m | 3,896,655 → 3,452,910 | 11/24 |
| 48 translation-development flights | 0.563 → 0.542 m | 0.483 → 0.533 m | 2.177 → 1.295 m | 3,869,896 → 3,331,626 | 24/48 |

The 24-flight proxy is distinct from the server benchmark. The server-tested r5_klt build scored 0.391 m at 2.8M peak fuel. There is no direct paired comparison to r5_klt for this port.

The compact K5 translation fallback on the packaged source completed the same local 24-flight proxy and scored 0.714 m at 16,979,927 peak fuel. Its build and receipts are in `../submission_k5_vsc/`.

## Reproduction

Build with `bash research/submission_vsc_exact/build.sh` from the repository root. The WASM passes `viobench check`. Run `research.single_model.run_variant.run_guest_fast` on the built module with episode pools `research/vsc_metric_depth/baseline/pool` and `research/translation_epoch74_vsc/next/information/pool`. Per-flight reports are in the two evaluation directories and controls are in each pool's parent `runs/` directory. The module digest is recorded beside the WASM.
