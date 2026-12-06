"""Exercise the real Wasmtime entry points with a synthetic stationary feed."""
import argparse
import json
from pathlib import Path
import struct
import sys

import wasmtime as wasm
from host import DepthFactorHost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module")
    parser.add_argument("--sensor-cache", help="also pass real depth-runtime output into the bridge")
    args = parser.parse_args()
    store = wasm.Store()
    store.set_wasi(wasm.WasiConfig())
    linker = wasm.Linker(store.engine)
    linker.define_wasi()
    exports = linker.instantiate(store, wasm.Module.from_file(store.engine, args.module)).exports(store)
    exports["_initialize"](store)
    memory = exports["memory"]
    config = json.dumps(dict(fx=160, fy=160, cx=159.5, cy=119.5, T_cam_imu=[
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])).encode()
    config_ptr = exports["alloc"](store, len(config))
    memory.write(store, config, config_ptr)
    assert exports["init"](store, config_ptr, len(config)) == 0
    width = exports["frame_width"](store)
    frame = bytes([127]) * (width * (width * 3 // 4) * 3)
    frame_ptr = exports["alloc"](store, len(frame))
    memory.write(store, frame, frame_ptr)
    imu_ptr = exports["alloc"](store, 560)
    out_ptr = exports["alloc"](store, 104)
    host = DepthFactorHost(lambda *a: exports["dt_queue"](store, *a), sigma_m=0.35)
    if args.sensor_cache:
        import numpy as np
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "depth_translation_runtime"))
        from runtime import DepthTranslationRuntime

        with np.load(args.sensor_cache, allow_pickle=False) as cache:
            images = cache["frames0"][:3]
            rotations = cache["Rcum0"][:3].reshape(-1, 3, 3)
            fx, fy, cx, cy = cache["K"]
            intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            camera_to_body = cache["Tbc"]
        runtime = DepthTranslationRuntime()
    events = {}
    for k in range(14):
        t = k / 20
        measurement = None
        if args.sensor_cache and k in (0, 5, 10):
            queued, measurement = host.before_sensor_step(
                runtime, t, images[k // 5], intrinsics, rotations[k // 5], camera_to_body
            )
            if k == 10:
                assert measurement["valid"] and queued, measurement
        elif args.sensor_cache:
            queued = host.before_step(t)
        elif k in (10, 11, 12, 13):
            measurement = dict(
                valid=True, frame="body_at_start",
                start_timestamp_ns=50_000_000 if k == 11 else 0,
                end_timestamp_ns=round(t * 1e9),
                displacement_body_start_m=[1000 if k == 12 else 0, 0, 0],
            )
            if k == 13:
                measurement["valid"] = False
        if not args.sensor_cache:
            queued = host.before_step(t, measurement)
        imu = b"".join(struct.pack("<7d", t - i / 200, 0, 0, 9.81, 0, 0, 0)
                       for i in range(9, -1, -1))
        memory.write(store, imu, imu_ptr)
        assert exports["step"](store, t, frame_ptr, imu_ptr, 10, out_ptr) == 0
        if measurement is not None:
            events[k] = (queued, exports["dt_status"](store))
    if args.sensor_cache:
        assert events.get(10, (False, None))[1] in (2, 3), events
        print(f"Cached depth-runtime output reached the WASM innovation update: {events[10]}")
    else:
        assert events == {10: (True, 2), 11: (True, 4), 12: (True, 3), 13: (False, 3)}, events
        print("14 steps passed; factor accepted, missing clone skipped, outlier rejected")


if __name__ == "__main__":
    main()
