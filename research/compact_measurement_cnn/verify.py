"""Export trainable compact models and verify their C/WASM execution."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
import wasmtime

from model import MeasurementCNN

HERE = Path(__file__).resolve().parent
CLANG = HERE.parents[2] / "tmp/viobench-toolchain/wasi-sdk/bin/clang"


def build(model, directory, clang):
    depth = model.task == "depth"
    lines = [
        f"#define IS_DEPTH {int(depth)}",
        f"#define CHANNELS {3 if depth else 5}",
        f"#define OUTPUTS {192 if depth else 3}",
    ]
    for name, tensor in model.state_dict().items():
        values = ",".join(f"{x:.9e}f" for x in tensor.flatten().tolist())
        lines.append(f"static const float {name.replace('.', '_')}[] = {{{values}}};")
    (directory / "weights.h").write_text("\n".join(lines) + "\n")
    binary = directory / f"{model.task}.wasm"
    subprocess.run([
        str(clang), "-O3", "-ffp-contract=off", "-msimd128", "-nostdlib", "-Wl,--no-entry",
        "-Wl,--export=model_input", "-Wl,--export=model_aux",
        "-Wl,--export=model_output", "-Wl,--export=model_infer", "-Wl,--export-memory",
        "-I", str(directory), str(HERE / "inference.c"), "-o", str(binary),
    ], check=True)
    return binary


def verify(model, binary):
    config = wasmtime.Config()
    config.consume_fuel = True
    engine = wasmtime.Engine(config)
    store = wasmtime.Store(engine)
    store.set_fuel(100_000_000)
    guest = wasmtime.Instance(store, wasmtime.Module.from_file(engine, binary), []).exports(store)
    memory = guest["memory"]
    image = torch.randn(1, 3 if model.task == "depth" else 5, 48, 64)
    aux = torch.randn(1, 19)
    memory.write(store, image.numpy().tobytes(), guest["model_input"](store))
    memory.write(store, aux.numpy().tobytes(), guest["model_aux"](store))
    before = store.get_fuel()
    guest["model_infer"](store)
    fuel = before - store.get_fuel()
    with torch.no_grad():
        expected = model(image, aux).numpy().ravel()
    ptr = guest["model_output"](store)
    actual = np.frombuffer(memory.read(store, ptr, ptr + expected.nbytes), dtype="<f4")
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    return dict(task=model.task, parameters=sum(p.numel() for p in model.parameters()),
                fuel=fuel, max_abs_error=float(np.max(np.abs(actual - expected))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clang", type=Path, default=CLANG)
    parser.add_argument("--task", choices=("depth", "translation"))
    parser.add_argument("--checkpoint", type=Path, help="raw state dict, requires --task")
    parser.add_argument("--output-dir", type=Path, help="keep generated header and WASM")
    args = parser.parse_args()
    if args.checkpoint and not args.task:
        parser.error("--checkpoint requires --task")
    torch.set_num_threads(1)
    torch.manual_seed(116)
    for task in ([args.task] if args.task else ["depth", "translation"]):
        model = MeasurementCNN(task).eval()
        if args.checkpoint:
            model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
        with TemporaryDirectory() as temp:
            directory = args.output_dir / task if args.output_dir else Path(temp)
            directory.mkdir(parents=True, exist_ok=True)
            result = verify(model, build(model, directory, args.clang))
            print(json.dumps({**result, "trained_checkpoint_supplied": bool(args.checkpoint)}))


if __name__ == "__main__":
    main()
