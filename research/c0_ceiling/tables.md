
### HEADLINE ceiling: causal, from first valid frame onward, GT-anchored at first valid frame (frames lost before init excluded)

| system | scene | n | mean | median | fail(>3.0m or no-init) | mean excl fail |
|---|---|---|---|---|---|---|
| ORB3 VI loop ON | Room | 22/22 | 5.137 | 4.084 | 16 | 0.977 |
| ORB3 VI loop ON | w13 | 13/13 | 16.902 | 12.441 | 12 | 0.833 |
| ORB3 VI loop ON | rest26 | 26/26 | 31.263 | 10.000 | 23 | 1.573 |
| ORB3 VI loop OFF | Room | 21/22 | 6.664 | 5.245 | 14 | 1.639 |
| ORB3 VI loop OFF | w13 | 13/13 | 9.192 | 10.000 | 10 | 2.070 |
| ORB3 VI loop OFF | rest26 | 26/26 | 10.566 | 10.000 | 24 | 1.738 |
| ORB3 VI loop ON, 3000 feat/low FAST | Room | 22/22 | 3.709 | 2.684 | 10 | 1.676 |
| ORB3 VI loop ON, 3000 feat/low FAST | w13 | 13/13 | 22.051 | 16.129 | 13 | - |
| DPVO (visual) | Room | 22/22 | 4.025 | 1.461 | 4 | 1.194 |
| DPVO (visual) | w13 | 13/13 | 12.649 | 12.194 | 13 | - |
| DPVO (visual) | rest26 | 26/26 | 10.939 | 10.113 | 25 | 2.254 |
| DPV-SLAM loop (visual) | Room | 22/22 | 202.286 | 1.379 | 4 | 1.237 |
| DPV-SLAM loop (visual) | w13 | 13/13 | 12.766 | 12.718 | 13 | - |
| DPV-SLAM loop (visual) | rest26 | 2/26 | 8.305 | 8.305 | 2 | - |
| g38d100 (wasm, 3-rep mean) | ref | | | | | |
| g38d100 | Room | 22 | 0.239 | 0.210 | 0 | |
| g38d100 | w13 | 13 | 1.088 | 0.988 | 0 | |
| g38d100 | rest26 | 26 | 0.620 | 0.514 | 0 | |

### HEADLINE ceiling (offline): final trajectory, from first valid frame onward, GT-anchored

| system | scene | n | mean | median | fail(>3.0m or no-init) | mean excl fail |
|---|---|---|---|---|---|---|
| ORB3 VI loop ON | Room | 22/22 | 4.340 | 0.826 | 9 | 0.422 |
| ORB3 VI loop ON | w13 | 13/13 | 11.125 | 10.000 | 7 | 0.896 |
| ORB3 VI loop ON | rest26 | 26/26 | 26.319 | 1.190 | 12 | 0.406 |
| ORB3 VI loop OFF | Room | 21/22 | 7.257 | 10.000 | 11 | 0.306 |
| ORB3 VI loop OFF | w13 | 13/13 | 3.561 | 0.958 | 4 | 0.699 |
| ORB3 VI loop OFF | rest26 | 26/26 | 5.439 | 6.279 | 13 | 0.877 |
| ORB3 VI loop ON, 3000 feat/low FAST | Room | 22/22 | 4.786 | 0.166 | 8 | 0.197 |
| ORB3 VI loop ON, 3000 feat/low FAST | w13 | 13/13 | 12.873 | 4.105 | 7 | 0.445 |
| DPVO (visual) | Room | 22/22 | 4.018 | 1.448 | 4 | 1.206 |
| DPVO (visual) | w13 | 13/13 | 12.732 | 12.163 | 13 | - |
| DPVO (visual) | rest26 | 26/26 | 10.932 | 10.422 | 25 | 2.226 |
| DPV-SLAM loop (visual) | Room | 22/22 | 512.256 | 0.984 | 5 | 0.912 |
| DPV-SLAM loop (visual) | w13 | 13/13 | 12.728 | 12.867 | 13 | - |
| DPV-SLAM loop (visual) | rest26 | 2/26 | 8.360 | 8.360 | 2 | - |
| g38d100 (wasm, 3-rep mean) | ref | | | | | |
| g38d100 | Room | 22 | 0.239 | 0.210 | 0 | |
| g38d100 | w13 | 13 | 1.088 | 0.988 | 0 | |
| g38d100 | rest26 | 26 | 0.620 | 0.514 | 0 | |

### Causal, GT-anchored, RMSE over valid (tracked, initialised) frames only

| system | scene | n | mean | median | fail(>3.0m or no-init) | mean excl fail |
|---|---|---|---|---|---|---|
| ORB3 VI loop ON | Room | 22/22 | 5.025 | 4.548 | 13 | 1.035 |
| ORB3 VI loop ON | w13 | 13/13 | 7.604 | 5.293 | 9 | 0.208 |
| ORB3 VI loop ON | rest26 | 26/26 | 29.781 | 10.000 | 20 | 0.938 |
| ORB3 VI loop OFF | Room | 21/22 | 5.527 | 5.245 | 14 | 0.660 |
| ORB3 VI loop OFF | w13 | 13/13 | 6.680 | 7.691 | 7 | 1.633 |
| ORB3 VI loop OFF | rest26 | 26/26 | 9.295 | 10.000 | 21 | 1.013 |
| ORB3 VI loop ON, 3000 feat/low FAST | Room | 22/22 | 3.247 | 2.418 | 8 | 1.486 |
| ORB3 VI loop ON, 3000 feat/low FAST | w13 | 13/13 | 21.387 | 14.988 | 13 | - |
| DPVO (visual) | Room | 22/22 | 4.025 | 1.461 | 4 | 1.194 |
| DPVO (visual) | w13 | 13/13 | 12.649 | 12.194 | 13 | - |
| DPVO (visual) | rest26 | 26/26 | 10.939 | 10.113 | 25 | 2.254 |
| DPV-SLAM loop (visual) | Room | 22/22 | 202.286 | 1.379 | 4 | 1.237 |
| DPV-SLAM loop (visual) | w13 | 13/13 | 12.766 | 12.718 | 13 | - |
| DPV-SLAM loop (visual) | rest26 | 2/26 | 8.305 | 8.305 | 2 | - |
| g38d100 (wasm, 3-rep mean) | ref | | | | | |
| g38d100 | Room | 22 | 0.239 | 0.210 | 0 | |
| g38d100 | w13 | 13 | 1.088 | 0.988 | 0 | |
| g38d100 | rest26 | 26 | 0.620 | 0.514 | 0 | |

### Causal online, VIOBench-style (first-estimate frame, identity before init, hold-last after loss), frames 0-1199, ATE m

| system | scene | n | mean | median | fail(>3.0m or no-init) | mean excl fail |
|---|---|---|---|---|---|---|
| ORB3 VI loop ON | Room | 22/22 | 5.904 | 5.236 | 18 | 1.930 |
| ORB3 VI loop ON | w13 | 13/13 | 18.050 | 15.067 | 13 | - |
| ORB3 VI loop ON | rest26 | 26/26 | 29.384 | 12.200 | 26 | - |
| ORB3 VI loop OFF | Room | 21/22 | 7.178 | 5.018 | 17 | 2.264 |
| ORB3 VI loop OFF | w13 | 13/13 | 14.246 | 11.844 | 13 | - |
| ORB3 VI loop OFF | rest26 | 26/26 | 13.485 | 10.621 | 26 | - |
| ORB3 VI loop ON, 3000 feat/low FAST | Room | 22/22 | 4.583 | 3.564 | 18 | 2.174 |
| ORB3 VI loop ON, 3000 feat/low FAST | w13 | 13/13 | 24.508 | 20.108 | 13 | - |
| DPVO (visual) | Room | 22/22 | 4.287 | 1.586 | 4 | 1.512 |
| DPVO (visual) | w13 | 13/13 | 12.834 | 12.236 | 13 | - |
| DPVO (visual) | rest26 | 26/26 | 11.077 | 10.495 | 25 | 2.926 |
| DPV-SLAM loop (visual) | Room | 22/22 | 201.861 | 1.600 | 4 | 1.447 |
| DPV-SLAM loop (visual) | w13 | 13/13 | 12.962 | 12.947 | 13 | - |
| DPV-SLAM loop (visual) | rest26 | 2/26 | 8.335 | 8.335 | 2 | - |
| g38d100 (wasm, 3-rep mean) | ref | | | | | |
| g38d100 | Room | 22 | 0.239 | 0.210 | 0 | |
| g38d100 | w13 | 13 | 1.088 | 0.988 | 0 | |
| g38d100 | rest26 | 26 | 0.620 | 0.514 | 0 | |

### Causal online, frames 90-1199

| system | scene | n | mean | median | fail(>3.0m or no-init) | mean excl fail |
|---|---|---|---|---|---|---|
| ORB3 VI loop ON | Room | 22/22 | 6.037 | 5.405 | 18 | 1.950 |
| ORB3 VI loop ON | w13 | 13/13 | 18.684 | 15.624 | 13 | - |
| ORB3 VI loop ON | rest26 | 26/26 | 30.429 | 12.656 | 26 | - |
| ORB3 VI loop OFF | Room | 21/22 | 7.355 | 5.142 | 17 | 2.306 |
| ORB3 VI loop OFF | w13 | 13/13 | 14.669 | 12.255 | 13 | - |
| ORB3 VI loop OFF | rest26 | 26/26 | 13.866 | 11.007 | 26 | - |
| ORB3 VI loop ON, 3000 feat/low FAST | Room | 22/22 | 4.709 | 3.676 | 19 | 1.942 |
| ORB3 VI loop ON, 3000 feat/low FAST | w13 | 13/13 | 25.458 | 20.892 | 13 | - |
| DPVO (visual) | Room | 22/22 | 4.424 | 1.597 | 4 | 1.537 |
| DPVO (visual) | w13 | 13/13 | 13.317 | 12.711 | 13 | - |
| DPVO (visual) | rest26 | 26/26 | 11.496 | 10.879 | 26 | - |
| DPV-SLAM loop (visual) | Room | 22/22 | 209.841 | 1.618 | 4 | 1.451 |
| DPV-SLAM loop (visual) | w13 | 13/13 | 13.449 | 13.423 | 13 | - |
| DPV-SLAM loop (visual) | rest26 | 2/26 | 8.658 | 8.658 | 2 | - |
| g38d100 (wasm, 3-rep mean) | ref | | | | | |
| g38d100 | Room | 22 | 0.239 | 0.210 | 0 | |
| g38d100 | w13 | 13 | 1.088 | 0.988 | 0 | |
| g38d100 | rest26 | 26 | 0.620 | 0.514 | 0 | |

### Final offline, frames 0-1199

| system | scene | n | mean | median | fail(>3.0m or no-init) | mean excl fail |
|---|---|---|---|---|---|---|
| ORB3 VI loop ON | Room | 22/22 | 5.699 | 3.922 | 14 | 1.889 |
| ORB3 VI loop ON | w13 | 13/13 | 17.242 | 15.400 | 13 | - |
| ORB3 VI loop ON | rest26 | 26/26 | 29.669 | 11.793 | 26 | - |
| ORB3 VI loop OFF | Room | 21/22 | 7.899 | 10.000 | 17 | 1.226 |
| ORB3 VI loop OFF | w13 | 13/13 | 14.952 | 11.379 | 13 | - |
| ORB3 VI loop OFF | rest26 | 26/26 | 13.270 | 10.000 | 26 | - |
| ORB3 VI loop ON, 3000 feat/low FAST | Room | 22/22 | 6.106 | 3.966 | 14 | 1.908 |
| ORB3 VI loop ON, 3000 feat/low FAST | w13 | 13/13 | 23.600 | 16.602 | 13 | - |
| DPVO (visual) | Room | 22/22 | 4.018 | 1.448 | 4 | 1.206 |
| DPVO (visual) | w13 | 13/13 | 12.732 | 12.163 | 13 | - |
| DPVO (visual) | rest26 | 26/26 | 10.932 | 10.422 | 25 | 2.226 |
| DPV-SLAM loop (visual) | Room | 22/22 | 512.256 | 0.984 | 5 | 0.912 |
| DPV-SLAM loop (visual) | w13 | 13/13 | 12.728 | 12.867 | 13 | - |
| DPV-SLAM loop (visual) | rest26 | 2/26 | 8.360 | 8.360 | 2 | - |
| g38d100 (wasm, 3-rep mean) | ref | | | | | |
| g38d100 | Room | 22 | 0.239 | 0.210 | 0 | |
| g38d100 | w13 | 13 | 1.088 | 0.988 | 0 | |
| g38d100 | rest26 | 26 | 0.620 | 0.514 | 0 | |

### Causal, GT-anchored at first valid frame (pure tracking error, init alignment removed), frames 0-1199

| system | scene | n | mean | median | fail(>3.0m or no-init) | mean excl fail |
|---|---|---|---|---|---|---|
| ORB3 VI loop ON | Room | 22/22 | 5.071 | 3.979 | 15 | 1.374 |
| ORB3 VI loop ON | w13 | 13/13 | 16.702 | 12.791 | 13 | - |
| ORB3 VI loop ON | rest26 | 26/26 | 26.456 | 10.000 | 25 | 2.492 |
| ORB3 VI loop OFF | Room | 21/22 | 6.553 | 5.081 | 14 | 1.853 |
| ORB3 VI loop OFF | w13 | 13/13 | 9.674 | 10.000 | 13 | - |
| ORB3 VI loop OFF | rest26 | 26/26 | 10.930 | 10.000 | 26 | - |
| ORB3 VI loop ON, 3000 feat/low FAST | Room | 22/22 | 3.834 | 2.760 | 10 | 1.975 |
| ORB3 VI loop ON, 3000 feat/low FAST | w13 | 13/13 | 20.493 | 14.437 | 13 | - |
| DPVO (visual) | Room | 22/22 | 4.011 | 1.457 | 4 | 1.188 |
| DPVO (visual) | w13 | 13/13 | 12.554 | 12.123 | 13 | - |
| DPVO (visual) | rest26 | 26/26 | 10.816 | 10.050 | 25 | 2.227 |
| DPV-SLAM loop (visual) | Room | 22/22 | 201.694 | 1.375 | 4 | 1.231 |
| DPV-SLAM loop (visual) | w13 | 13/13 | 12.674 | 12.660 | 13 | - |
| DPV-SLAM loop (visual) | rest26 | 2/26 | 8.240 | 8.240 | 2 | - |
| g38d100 (wasm, 3-rep mean) | ref | | | | | |
| g38d100 | Room | 22 | 0.239 | 0.210 | 0 | |
| g38d100 | w13 | 13 | 1.088 | 0.988 | 0 | |
| g38d100 | rest26 | 26 | 0.620 | 0.514 | 0 | |

### Final offline, GT-anchored

| system | scene | n | mean | median | fail(>3.0m or no-init) | mean excl fail |
|---|---|---|---|---|---|---|
| ORB3 VI loop ON | Room | 22/22 | 5.156 | 3.258 | 11 | 1.321 |
| ORB3 VI loop ON | w13 | 13/13 | 15.499 | 10.000 | 13 | - |
| ORB3 VI loop ON | rest26 | 26/26 | 27.061 | 10.000 | 23 | 1.733 |
| ORB3 VI loop OFF | Room | 21/22 | 7.022 | 10.000 | 12 | 0.905 |
| ORB3 VI loop OFF | w13 | 13/13 | 10.228 | 10.000 | 12 | 2.464 |
| ORB3 VI loop OFF | rest26 | 26/26 | 10.823 | 10.000 | 25 | 0.619 |
| ORB3 VI loop ON, 3000 feat/low FAST | Room | 22/22 | 5.072 | 2.453 | 9 | 1.111 |
| ORB3 VI loop ON, 3000 feat/low FAST | w13 | 13/13 | 17.619 | 10.496 | 13 | - |
| DPVO (visual) | Room | 22/22 | 4.018 | 1.448 | 4 | 1.206 |
| DPVO (visual) | w13 | 13/13 | 12.732 | 12.163 | 13 | - |
| DPVO (visual) | rest26 | 26/26 | 10.932 | 10.422 | 25 | 2.226 |
| DPV-SLAM loop (visual) | Room | 22/22 | 512.256 | 0.984 | 5 | 0.912 |
| DPV-SLAM loop (visual) | w13 | 13/13 | 12.728 | 12.867 | 13 | - |
| DPV-SLAM loop (visual) | rest26 | 2/26 | 8.360 | 8.360 | 2 | - |
| g38d100 (wasm, 3-rep mean) | ref | | | | | |
| g38d100 | Room | 22 | 0.239 | 0.210 | 0 | |
| g38d100 | w13 | 13 | 1.088 | 0.988 | 0 | |
| g38d100 | rest26 | 26 | 0.620 | 0.514 | 0 | |

### Diagnostic: Sim3-aligned ATE, causal stream

| system | scene | n | mean | median | fail(>3.0m or no-init) | mean excl fail |
|---|---|---|---|---|---|---|
| ORB3 VI loop ON | Room | 22/22 | 3.126 | 1.647 | 6 | 1.411 |
| ORB3 VI loop ON | w13 | 13/13 | 8.522 | 9.606 | 13 | - |
| ORB3 VI loop ON | rest26 | 26/26 | 7.748 | 8.387 | 23 | 2.167 |
| ORB3 VI loop OFF | Room | 21/22 | 3.173 | 1.583 | 5 | 1.455 |
| ORB3 VI loop OFF | w13 | 13/13 | 7.088 | 6.628 | 12 | 1.621 |
| ORB3 VI loop OFF | rest26 | 26/26 | 7.888 | 8.753 | 25 | 2.272 |
| ORB3 VI loop ON, 3000 feat/low FAST | Room | 22/22 | 1.881 | 1.453 | 1 | 1.494 |
| ORB3 VI loop ON, 3000 feat/low FAST | w13 | 13/13 | 7.211 | 6.991 | 13 | - |
| DPVO (visual) | Room | 22/22 | 0.468 | 0.137 | 0 | 0.468 |
| DPVO (visual) | w13 | 13/13 | 0.213 | 0.137 | 0 | 0.213 |
| DPVO (visual) | rest26 | 26/26 | 0.351 | 0.154 | 0 | 0.351 |
| DPV-SLAM loop (visual) | Room | 22/22 | 0.720 | 0.583 | 0 | 0.720 |
| DPV-SLAM loop (visual) | w13 | 13/13 | 2.128 | 1.906 | 3 | 1.623 |
| DPV-SLAM loop (visual) | rest26 | 2/26 | 1.742 | 1.742 | 1 | 0.461 |
| g38d100 (wasm, 3-rep mean) | ref | | | | | |
| g38d100 | Room | 22 | 0.239 | 0.210 | 0 | |
| g38d100 | w13 | 13 | 1.088 | 0.988 | 0 | |
| g38d100 | rest26 | 26 | 0.620 | 0.514 | 0 | |

### Diagnostic: Sim3-aligned ATE, final trajectory

| system | scene | n | mean | median | fail(>3.0m or no-init) | mean excl fail |
|---|---|---|---|---|---|---|
| ORB3 VI loop ON | Room | 22/22 | 4.870 | 2.554 | 11 | 0.929 |
| ORB3 VI loop ON | w13 | 13/13 | 8.708 | 10.000 | 13 | - |
| ORB3 VI loop ON | rest26 | 26/26 | 7.926 | 9.595 | 22 | 1.653 |
| ORB3 VI loop OFF | Room | 21/22 | 5.002 | 3.428 | 11 | 0.817 |
| ORB3 VI loop OFF | w13 | 13/13 | 8.344 | 9.828 | 12 | 1.267 |
| ORB3 VI loop OFF | rest26 | 26/26 | 8.747 | 10.000 | 25 | 0.426 |
| ORB3 VI loop ON, 3000 feat/low FAST | Room | 22/22 | 3.609 | 1.506 | 7 | 1.066 |
| ORB3 VI loop ON, 3000 feat/low FAST | w13 | 13/13 | 7.666 | 7.035 | 13 | - |
| DPVO (visual) | Room | 22/22 | 0.464 | 0.133 | 0 | 0.464 |
| DPVO (visual) | w13 | 13/13 | 0.194 | 0.101 | 0 | 0.194 |
| DPVO (visual) | rest26 | 26/26 | 0.331 | 0.126 | 0 | 0.331 |
| DPV-SLAM loop (visual) | Room | 22/22 | 0.340 | 0.022 | 0 | 0.340 |
| DPV-SLAM loop (visual) | w13 | 13/13 | 0.163 | 0.118 | 0 | 0.163 |
| DPV-SLAM loop (visual) | rest26 | 2/26 | 0.042 | 0.042 | 0 | 0.042 |
| g38d100 (wasm, 3-rep mean) | ref | | | | | |
| g38d100 | Room | 22 | 0.239 | 0.210 | 0 | |
| g38d100 | w13 | 13 | 1.088 | 0.988 | 0 | |
| g38d100 | rest26 | 26 | 0.620 | 0.514 | 0 | |

### Frames lost before init (median first valid frame)

| system | mode | Room | w13 | rest26 |
|---|---|---|---|---|
| ORB3 VI loop ON | causal | 124 | 460 | 472 |
| ORB3 VI loop ON | final | 1140 | 1186 | 1173 |
| ORB3 VI loop OFF | causal | 139 | 444 | 568 |
| ORB3 VI loop OFF | final | 878 | 1192 | 1200 |
| ORB3 VI loop ON, 3000 feat/low FAST | causal | 96 | 194 | - |
| ORB3 VI loop ON, 3000 feat/low FAST | final | 604 | 823 | - |
| DPVO (visual) | causal | 7 | 14 | 21 |
| DPVO (visual) | final | 0 | 0 | 0 |
| DPV-SLAM loop (visual) | causal | 7 | 14 | 18 |
| DPV-SLAM loop (visual) | final | 0 | 0 | 0 |

### Causal penalty (final - causal, mean ATE_A over flights where both defined) and loop ON - OFF delta

- ORB3 VI loop ON / Room: causal-minus-final = +2.862 m (n=13)
- ORB3 VI loop ON / w13: causal-minus-final = -1.409 m (n=8)
- ORB3 VI loop ON / rest26: causal-minus-final = -0.216 m (n=17)
- ORB3 VI loop OFF / Room: causal-minus-final = +1.784 m (n=12)
- ORB3 VI loop OFF / w13: causal-minus-final = +0.187 m (n=7)
- ORB3 VI loop OFF / rest26: causal-minus-final = +0.587 m (n=12)
- ORB3 VI loop ON, 3000 feat/low FAST / Room: causal-minus-final = +0.027 m (n=16)
- ORB3 VI loop ON, 3000 feat/low FAST / w13: causal-minus-final = +0.907 m (n=13)
- DPVO (visual) / Room: causal-minus-final = +0.269 m (n=22)
- DPVO (visual) / w13: causal-minus-final = +0.102 m (n=13)
- DPVO (visual) / rest26: causal-minus-final = +0.145 m (n=26)
- DPV-SLAM loop (visual) / Room: causal-minus-final = -310.395 m (n=22)
- DPV-SLAM loop (visual) / w13: causal-minus-final = +0.234 m (n=13)
- DPV-SLAM loop (visual) / rest26: causal-minus-final = -0.024 m (n=2)
- ORB3 loop ON minus OFF, causal, Room: -1.432 m (n=17, wins ON 9)
- ORB3 loop ON minus OFF, causal, w13: +4.407 m (n=9, wins ON 4)
- ORB3 loop ON minus OFF, causal, rest26: +26.865 m (n=15, wins ON 6)
- ORB3 loop ON minus OFF, final, Room: -3.602 m (n=12, wins ON 5)
- ORB3 loop ON minus OFF, final, w13: +3.342 m (n=6, wins ON 3)
- ORB3 loop ON minus OFF, final, rest26: +31.590 m (n=13, wins ON 5)