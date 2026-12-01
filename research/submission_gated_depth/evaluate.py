#!/usr/bin/env python3
"""Compare the standalone depth guest and packaged stock guest on the prior local panel."""
from pathlib import Path
import json
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.single_model.run_variant import run_guest_fast


def main():
    prior = HERE.parent / "vsc_metric_depth"
    manifest = json.loads((prior / "confirmation/manifest.json").read_text())["locally_selected"]
    frozen = json.loads((prior / "gates/confirmation_summary.json").read_text())
    host_enabled = {row["episode"] for row in frozen["flights"] if row["geometry"]["enabled"]}
    pool = HERE / "confirmation_pool"
    pool.mkdir(exist_ok=True)
    for flight in manifest:
        target = Path(flight["path"]).resolve(strict=True)
        entry = pool / (flight["episode"] + ".zip")
        if not entry.is_symlink():
            entry.symlink_to(target)
        if entry.resolve(strict=True) != target:
            raise ValueError(f"Unexpected flight at {entry}")
    if {p.stem for p in pool.glob("*.zip")} != {f["episode"] for f in manifest}:
        raise ValueError("Evaluation pool differs from the frozen manifest")

    candidate = HERE / "snace_vsc_gated_depth.wasm"
    stock = ROOT / "Final Project/classical_vio/snace_vsc/snace_vsc.wasm"
    run_paths = {
        name: run_guest_fast(wasm, pool, HERE / "eval", workers=4, name=name)
        for name, wasm in (("gated-depth", candidate), ("stock", stock))
    }
    rows = {
        name: {row["episode"]: row for row in json.loads(path.read_text())["rows"]}
        for name, path in run_paths.items()
    }
    paired = []
    for flight in manifest:
        eid = flight["episode"]
        a, b = rows["stock"][eid], rows["gated-depth"][eid]
        if any(not row.get("completed") or row.get("filled_full") != 0 for row in (a, b)):
            raise RuntimeError(f"Evaluation failed for {eid}")
        # The local runs have no other operation with even 1B fuel.
        # A hit measures execution of the embedded depth CNN, not a fused feature.
        executed_cnn = b["peak_fuel_per_frame"] >= 1_000_000_000
        poses_identical = all(
            next((run_paths["stock"].parent / eid / "report").rglob(name)).read_bytes() ==
            next((run_paths["gated-depth"].parent / eid / "report").rglob(name)).read_bytes()
            for name in ("estimate.tum", "twist.txt")
        )
        paired.append({"episode": eid, "scene": flight["scene"],
                       "host_gate_enabled": eid in host_enabled,
                       "executed_cnn": executed_cnn, "pose_twist_files_identical": poses_identical,
                       "stock": a, "gated_depth": b})
    metrics = {}
    for label, selected in [("all", paired)] + [
        (scene, [row for row in paired if row["scene"] == scene])
        for scene in ("room", "warehouse", "forest")
    ]:
        metrics[label] = {
            "flights": len(selected),
            "executed_cnn": sum(row["executed_cnn"] for row in selected),
            "pose_twist_files_identical": sum(row["pose_twist_files_identical"] for row in selected),
            **{name: {
                "mean_ate_m": mean(r[name]["ate_full"] for r in selected),
                "median_ate_m": median(r[name]["ate_full"] for r in selected),
                "worst_ate_m": max(r[name]["ate_full"] for r in selected),
                "peak_fuel": max(r[name]["peak_fuel_per_frame"] for r in selected),
            } for name in ("stock", "gated_depth")},
        }
    (HERE / "summary.json").write_text(json.dumps({"metrics": metrics, "flights": paired}, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
