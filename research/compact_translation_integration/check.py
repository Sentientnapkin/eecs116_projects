#!/usr/bin/env python3
"""Check recorded-input inference parity and run matched local MSCKF arms."""
import argparse
import fcntl
import json
from pathlib import Path
import statistics
import subprocess
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
KEEP = ROOT.parent / "gen3/out/keep"
SCREEN = ROOT.parent / "gen3/research/round4_20261127/strong/pools/screen"
CK = RESEARCH / "compact_translation_training/artifacts_gpu3072"
SCALE = RESEARCH / "stage2_translation_512/data_manifest.json"
sys.path.insert(0, str(ROOT))


def models(span, fallbacks=False):
    return {name: HERE / f"k{span}/{name}/out/solution.wasm"
            for name in (("control", "compact", "fallback_support", "fallback_visual")
                         if fallbacks else ("control", "compact"))}


def events(path):
    data = []
    for line in path.read_text().splitlines():
        if line.startswith("LIVE_RT "):
            _, a, b, t0, t1, x, y, z, status = line.split()
            data.append((int(a), int(b), float(t0), float(t1),
                         [float(x), float(y), float(z)], int(status)))
    return data


def smoke(out, span):
    import torch
    sys.path[:0] = [str(RESEARCH / name) for name in (
        "depth_translation_playback", "compact_measurement_cnn", "stage2_translation_adapter"
    )]
    from adapter import causal_pair_inputs, make_input_batch
    from model import MeasurementCNN
    from playback import SensorEpisode, Engine, Sandbox
    torch.set_num_threads(1)
    manifest = json.loads(SCALE.read_text())
    row = next(r for r in manifest["data_shards"]["val"]
               if (KEEP / f"{r['id']}.zip").is_file())
    ep = SensorEpisode(KEEP / f"{row['id']}.zip", 61)
    guest = Sandbox(models(span)["compact"], Engine(), log_dir=out)
    guest.init(ep.guest(guest.resolution))
    fuel = []
    for i, t in enumerate(ep.times):
        raw = ep.image(i)
        rgb = cv2.resize(raw, guest.resolution, interpolation=cv2.INTER_AREA)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=2)
        imu, _ = ep.window(i)
        state = guest.step(float(t), rgb, imu)
        fuel.append(state.fuel)
    trace = events(guest.stderr_path)
    assert [(a, b) for a, b, *_ in trace] == [(i-span, i) for i in range(span, 61, span)]
    assert all(status in (2, 3) for *_, status in trace), trace
    norm = json.loads((CK / "provenance.json").read_text())["normalization"]
    norm = {k: np.asarray(v, dtype=np.float32) for k, v in norm.items()}
    net = MeasurementCNN("translation").eval()
    net.load_state_dict(torch.load(CK / "weights_best.pt", map_location="cpu", weights_only=True))
    with np.load(row["path"], allow_pickle=False) as shard:
        lookup = {(int(a)*5, int(b)*5): j for j, (a, b) in enumerate(zip(
            shard["input_frame_index_a"], shard["input_frame_index_b"]
        ))}
        inputs = [causal_pair_inputs(shard, lookup[a, b]) for a, b, *_ in trace]
        for (_, _, ta, tb, _, _), pair in zip(trace, inputs):
            np.testing.assert_allclose([ta, tb], pair["timestamps_s"], atol=1e-8, rtol=0)
        image, aux = make_input_batch(torch, inputs, norm)
    with torch.no_grad():
        expected = net(image, aux).numpy()*norm["label_std"] + norm["label_mean"]
    actual = np.asarray([row[4] for row in trace])
    error = np.max(np.abs(expected - actual))
    result = {"id": ep.name, "frames": len(ep.times), "expected_pairs": len(trace),
              "accepted": sum(row[-1] == 2 for row in trace),
              "max_abs_prediction_error_m": float(error), "peak_wasm_fuel": max(fuel)}
    print(json.dumps(result), flush=True)
    (out / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    if error > 0.002:
        raise RuntimeError("recorded-input parity failed (>2 mm per component)")


def screen(out, span, workers, fallbacks, confirm=False):
    from research.single_model.run_variant import run_guest_fast
    selection = json.loads(SCALE.read_text())["data_shards"]
    pool = SCREEN.with_name("confirm") if confirm else SCREEN
    ids = {p.stem for p in pool.glob("*.zip")}
    assert len(ids) == 24 and all(i.startswith("s3v3va-") for i in ids)
    if confirm:
        assert not ids.intersection(p.stem for p in SCREEN.glob("*.zip"))
    assert not ids.intersection(r["id"] for r in selection["val"])
    cohort = json.loads((CK / "data_manifest.json").read_text())["data_shards"]["train"]
    assert not ids.intersection(r["id"] for r in cohort)
    all_rows = {}
    for name, path in models(span, fallbacks).items():
        if confirm and name not in ("control", "fallback_visual"):
            continue
        file = run_guest_fast(path, pool, out, workers=workers, name=name)
        all_rows[name] = {r["episode"]: r for r in json.loads(file.read_text())["rows"]}
        assert set(all_rows[name]) == ids
        for eid, row in all_rows[name].items():
            if not row.get("completed") or row.get("filled_full") != 0 or row.get("ate_full") is None:
                raise RuntimeError(f"incomplete {name} flight {eid}: {row}")
            report = json.loads((file.parent / eid / "report/report.json").read_text())
            episode = report["episodes"][0]
            row["mean_fuel"] = episode["fuel_per_frame_mean"]
            if name != "control":
                stderr = next((file.parent / eid / "report/logs").glob("*/stderr.txt"))
                factors = events(stderr)
                expected = [(i-span, i) for i in range(span, row["frames_attempted"], span)]
                if name.startswith("fallback_"):
                    decisions = [tuple(map(int, line.split()[1:])) for line in stderr.read_text().splitlines()
                                 if line.startswith("LIVE_RT_DECISION ")]
                    if [d[:2] for d in decisions] != expected:
                        raise RuntimeError(f"unexpected fallback decision schedule on {eid}")
                    for _, _, triggered, support, parallax in decisions:
                        weak = support < 10 or (name == "fallback_visual" and 2 * parallax < support)
                        if triggered != int(weak):
                            raise RuntimeError(f"incorrect fallback decision on {eid}")
                    expected = [d[:2] for d in decisions if d[2]]
                row["inferences"] = len(factors)
                if [(a, b) for a, b, *_ in factors] != expected or any(e[-1] not in (2, 3) for e in factors):
                    raise RuntimeError(f"unexpected compact factor schedule on {eid}")
                row["accepted"] = sum(e[-1] == 2 for e in factors)
                row["rejected"] = sum(e[-1] == 3 for e in factors)
    names = [n for n in all_rows if n != "control"]
    deltas = {name: {
        group: statistics.mean(all_rows[name][i]["ate_full"] - all_rows["control"][i]["ate_full"]
                               for i in ids if i.split("-")[1] == group)
        for group in ("fo", "ro", "wa")
    } for name in names}
    result = {"rows": all_rows,
              "mean_ate_m": {n: statistics.mean(r["ate_full"] for r in rows.values())
                             for n, rows in all_rows.items()},
              "peak_fuel": {n: max(r["peak_fuel_per_frame"] for r in rows.values())
                            for n, rows in all_rows.items()},
              "mean_fuel": {n: statistics.mean(r["mean_fuel"] for r in rows.values())
                            for n, rows in all_rows.items()},
              "total_inferences": {n: sum(r.get("inferences", 0) for r in rows.values())
                                   for n, rows in all_rows.items()},
              "scene_mean_delta_m": deltas if fallbacks else deltas["compact"]}
    (out / ("fallback_summary.json" if fallbacks else "summary.json")).write_text(
        json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("smoke", "screen"))
    parser.add_argument("--span", type=int, choices=(5, 10), default=5)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--fallbacks", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.confirm and not (args.fallbacks and args.scope == "screen"):
        parser.error("--confirm requires screen --fallbacks")
    out = HERE / f"k{args.span}" / ("confirm" if args.confirm else args.scope)
    out.mkdir(parents=True, exist_ok=True)
    if args.detach:
        log_path = out / ("fallback_run.log" if args.fallbacks else "run.log")
        with log_path.open("ab", buffering=0) as log:
            process = subprocess.Popen([
                sys.executable, "-u", str(Path(__file__).resolve()), args.scope,
                "--span", str(args.span), "--workers", str(args.workers),
                *(["--fallbacks"] if args.fallbacks else []),
                *(["--confirm"] if args.confirm else []),
            ], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
               start_new_session=True)
        print(json.dumps({"pid": process.pid, "log": str(log_path)}))
        return
    if args.scope == "smoke":
        smoke(out, args.span)
    else:
        with (out / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gate = RESEARCH / "stage1_20261128/storage/capacity_gate.py"
            subprocess.run([sys.executable, str(gate), "check"], check=True)
            screen(out, args.span, args.workers, args.fallbacks, args.confirm)


if __name__ == "__main__":
    main()
