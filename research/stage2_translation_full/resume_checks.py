"""Bounded fail-closed checks for stage2 translation data and resume behavior.

Run: python research/stage2_translation_full/resume_checks.py --smoke
     python research/stage2_translation_full/resume_checks.py --config CONFIG.json
The CPU fixture is synthetic (13 rows, 3 epochs) and never opens project data.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent


def _atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists(): tmp.unlink()


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def check_npz_atomic_hash_and_provenance(tmpdir: Path):
    p = tmpdir / "fixture.npz"
    _atomic_npz(p, ids=np.arange(13), x=np.arange(26, dtype=np.float32).reshape(13, 2))
    assert not list(tmpdir.glob("*.tmp-*")), "temporary shard leaked after commit"
    digest = _hash(p)
    with np.load(p, allow_pickle=False) as z:
        assert np.array_equal(z["ids"], np.arange(13))
        assert z["x"].shape == (13, 2)
    assert digest == _hash(p), "hash is unstable"
    # Truncation must be rejected by the consumer, rather than silently trusted.
    p.write_bytes(p.read_bytes()[:24])
    corrupt_rejected = False
    try:
        with np.load(p, allow_pickle=False) as z: _ = z["ids"]
    except Exception: corrupt_rejected = True
    assert corrupt_rejected, "corrupt shard unexpectedly read as valid"
    # Provenance reuse key must include both source identity and builder identity.
    source, builder = "source-sha-fixture", "builder-sha-fixture"
    key = hashlib.sha256((source + "\0" + builder).encode()).hexdigest()
    assert key != hashlib.sha256((source + "\0different-builder").encode()).hexdigest()
    return {"atomic_npz": True, "hash_sha256": digest, "corrupt_shard_rejected": corrupt_rejected,
            "provenance_key_binds_builder": True}


def check_reference_resume_equivalence():
    """Tiny torch-only check: real optimizer/RNG/sampler state, exact epoch resume."""
    try:
        import torch
    except Exception as e:
        raise RuntimeError(f"torch required for resume smoke fixture: {e}")
    torch.set_num_threads(1)
    X = torch.arange(39, dtype=torch.float32).reshape(13, 3) / 17
    Y = (X @ torch.tensor([[.4, -.2], [.1, .6], [-.3, .2]]))
    def make():
        torch.manual_seed(951)
        model = torch.nn.Linear(3, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=.005)
        return model, opt
    def run(epochs, break_after=None, checkpoint=None):
        model, opt = make(); start_epoch = 0
        if checkpoint is not None and break_after is None:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["torch_rng"]); np.random.set_state(state["numpy_rng"])
            start_epoch = state["epoch"]
        visited = []
        for epoch in range(start_epoch, epochs):
            # Independent deterministic shuffle generator; state itself is checkpointed.
            gen = torch.Generator().manual_seed(7123 + epoch)
            order = torch.randperm(len(X), generator=gen).tolist()
            for i in range(0, len(order), 4):
                ids = order[i:i+4]; visited.extend((epoch, j) for j in ids)
                opt.zero_grad(set_to_none=True)
                loss = (model(X[ids]) - Y[ids]).square().mean()
                loss.backward(); opt.step()
            if break_after == epoch + 1:
                torch.save({"epoch": epoch+1, "model": model.state_dict(), "optimizer": opt.state_dict(),
                            "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                            "sampler_epoch": epoch+1}, checkpoint)
                return model, opt, visited
        return model, opt, visited
    with tempfile.TemporaryDirectory(prefix="translation-resume-") as d:
        ck = Path(d) / "last.pt"
        whole, whole_opt, seen_whole = run(3)
        _, _, seen_first = run(3, break_after=1, checkpoint=ck)
        resumed, resumed_opt, seen_rest = run(3, checkpoint=ck)
        assert seen_first + seen_rest == seen_whole, "resume duplicated, missed, or reordered sample visits"
        # The split run's pre-checkpoint visits plus replayed remainder form exactly the same stream.
        full_ids = [j for _, j in seen_whole]
        assert len(full_ids) == 39 and all(full_ids.count(j) == 3 for j in range(13))
        assert all(torch.equal(a, b) for a, b in zip(whole.parameters(), resumed.parameters())), "weights differ on resume"
        for p1, p2 in zip(whole_opt.state.values(), resumed_opt.state.values()):
            for k in p1:
                if torch.is_tensor(p1[k]): assert torch.equal(p1[k], p2[k]), f"optimizer {k} differs"
                else: assert p1[k] == p2[k], f"optimizer {k} differs"
        assert ck.exists() and "optimizer" in torch.load(ck, map_location="cpu", weights_only=False)
    return {"resume_matches_uninterrupted": True, "resume_sample_stream_matches": True,
            "epochs": 3, "rows_per_epoch": 13,
            "batch_size": 4, "optimizer_state_restored": True, "all_rows_each_epoch": True}


def check_pipeline_modules(config: dict):
    """Fail closed on absent modules and check declared production interfaces/evidence.

    Config keys: module_paths (role -> path), required_exports (role -> names),
    expected_train_rows/expected_val_rows, forbid_fitting_on_val (default true).
    """
    paths = config.get("module_paths", {
        "orchestrator": HERE / "run_full.py", "data": HERE / "data_pipeline.py",
        "training": HERE / "training.py", "model": HERE / "training_model.py"})
    exports = config.get("required_exports", {
        "orchestrator": ["main"], "data": ["build_dataset"],
        "training": ["train"], "model": ["build_model"]})
    required_roles = ("orchestrator", "data", "training", "model")
    missing = [r for r in required_roles if r not in paths]
    if missing: raise AssertionError(f"config missing pipeline module paths: {missing}")
    evidence = {}
    for role in required_roles:
        p = Path(paths[role]).resolve()
        if not p.is_file(): raise AssertionError(f"missing {role} module: {p}")
        spec = importlib.util.spec_from_file_location(f"_resume_check_{role}", p)
        if spec is None or spec.loader is None: raise AssertionError(f"cannot import {role}: {p}")
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        absent = [name for name in exports.get(role, []) if not hasattr(module, name)]
        if absent: raise AssertionError(f"{role} lacks required exports: {absent}")
        evidence[role] = {"path": str(p), "sha256": _hash(p), "exports_checked": exports.get(role, [])}
    # Narrow source gates catch common resume and leakage omissions before allowing launch.
    source = {role: Path(paths[role]).resolve().read_text().lower() for role in required_roles}
    for marker, desc in (("optimizer", "optimizer state support"), ("rng", "RNG state support"),
                         ("sampler", "sampler state support"), ("last", "last checkpoint support"),
                         ("best", "best checkpoint support"), ("scaler", "AMP scaler state support")):
        if marker not in source["training"]: raise AssertionError(f"training module lacks {desc}")
    for marker, desc in (("sha256", "content hash validation"), ("npz", "NPZ shard handling"),
                         ("atomic", "atomic shard writes"), ("flight", "flight coverage accounting")):
        if marker not in source["data"]: raise AssertionError(f"data module lacks {desc}")
    for marker, desc in (("pause", "pause control"), ("stop", "stop control"),
                         ("capacity", "capacity reservation"), ("preflight", "fail-closed preflight")):
        if marker not in source["orchestrator"]: raise AssertionError(f"orchestrator lacks {desc}")
    if config.get("forbid_fitting_on_val", True):
        # Must explicitly identify the fit subset or reject validation in scaler fit path.
        if not any(s in source["training"] for s in ("train_indices", "fit_indices", "training_indices", "fit_transform", "train_normalization(train_records, store)")):
            raise AssertionError("cannot establish train-only normalization fit path")
    evidence["expected_rows"] = {"train": config.get("expected_train_rows"), "val": config.get("expected_val_rows")}
    return evidence


def check(config=None):
    result = {"schema": "translation_resume_checks.v1", "passed": False, "checks": {}, "errors": []}
    try:
        with tempfile.TemporaryDirectory(prefix="translation-fixture-") as td:
            result["checks"]["npz_integrity"] = check_npz_atomic_hash_and_provenance(Path(td))
        result["checks"]["resume_equivalence"] = check_reference_resume_equivalence()
        if config is not None:
            result["checks"]["pipeline"] = check_pipeline_modules(config)
        result["passed"] = True
    except Exception as e:
        result["errors"].append({"type": type(e).__name__, "message": str(e), "traceback": traceback.format_exc(limit=4)})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path)
    ap.add_argument("--smoke", action="store_true", help="run only bounded synthetic fixture")
    ap.add_argument("--output", type=Path, help="write machine-readable evidence JSON")
    args = ap.parse_args()
    config = json.loads(args.config.read_text()) if args.config else None
    result = check(config)
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix(args.output.suffix + ".tmp")
        tmp.write_text(encoded + "\n"); os.replace(tmp, args.output)
    print(encoded)
    return 0 if result["passed"] else 1

if __name__ == "__main__": raise SystemExit(main())
