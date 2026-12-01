# Standalone metric depth CNN

The [PyTorch model](../stage2_depth_full/model.py) and
[trained weights](../stage2_depth_full/depth_cnn_epoch95.pt) are the width-16
encoder-decoder selected at epoch 95 of the 200-epoch run on 9,682 Stage 3
flights (193,640 training images). The weights file contains the exact
227,265 trained float32 parameters in the `model` state dictionary. Mean
absolute relative depth error was 19.82% on the masked checkpoint-selection
metric across eight validation flights from assets held out of training.
An all-valid-pixel evaluation on the same flights gave 25.99%.

## Input and output

Supply one float32 NCHW tensor of shape `[1, 3, 96, 128]`. Channel 0 is
grayscale in [0, 1]. Channels 1 and 2 are `(u - cx) / fx` and
`(v - cy) / fy`, using intrinsics resized to the input grid. With
integer pixel centers, resize each focal length by the corresponding scale
`s` and each principal point as `(c + 0.5) * s - 0.5`.

The output is a `[1, 48, 64]` tensor of natural log optical-axis depth.
Exponentiate to obtain meters, then bilinearly resize in metric space if
needed. A pixel with metric depth `Z` back-projects to
`Z * ((u - cx) / fx, (v - cy) / fy, 1)` in the camera frame.

```python
# Run from the repository root with PyTorch installed.
import torch
from research.stage2_depth_full.model import build_model

model = build_model(torch).eval()
checkpoint = torch.load(
    "research/stage2_depth_full/depth_cnn_epoch95.pt",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(checkpoint["model"], strict=True)
# x is the calibrated [1, 3, 96, 128] input described above.
with torch.inference_mode():
    depth_m = model(x).exp()
```

## C and WebAssembly

Run from the repository root. Set `WASI_CC` to the path to your WASI SDK
`clang`. The parity check also requires NumPy and the Python Wasmtime package.

```sh
python research/depth_wasm_inference/export.py
"$WASI_CC" -O3 -ffp-contract=off -Wl,--no-entry \
  -Wl,--export=depth_infer -Wl,--export=depth_input -Wl,--export=depth_output \
  -Wl,--export-memory research/depth_wasm_inference/inference.c -lm \
  -o research/depth_wasm_inference/inference.wasm
python research/depth_wasm_inference/verify.py
```

The module uses static buffers and is non-reentrant. Call `depth_input()`
and `depth_output()` for byte addresses in linear memory. Write the input
tensor, call `depth_infer()`, and read the contiguous log-depth output.
Image preprocessing, calibration, and estimator integration are the caller's
responsibility.

On two seeded test inputs with the epoch-95 weights, C/WASM and PyTorch
differed by at most 1.44e-6 log-depth units. This scalar WASM build used
7,503,044,472 Wasmtime fuel per inference, excluding preprocessing and VIO.
