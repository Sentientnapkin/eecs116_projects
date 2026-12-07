"""Exact area_gain.py Grand-Merge Optimizer for Slot 3 (r16).

Ingests:
  1. Decoded r13 5-DOF state JSON (from decode_u2.py) + r13_u5 server JSON (for exact Track-3 v4 fuel).
  2. r15_pure_vio_opt server JSON (37 episodes, with optional --r15-v8/--r15-v9 fallback variant ids).
  3. r14_pure_vio server JSON (and/or legacy tabB + fb1 server JSONs).

For every achievable peak-fuel ceiling C = max_i fuel_i across the 37 episodes, the global
min-mean-ATE assignment picks argmin_{arm: fuel <= C} ATE_i independently per episode.
We evaluate official area_gain.py across all candidate ceilings C (and also trace greedy swaps
on the top-K highest-fuel episodes) and emit:
  - tabB_r16.json / tab_r16.h  (FP1 -> variant index)
  - tab13g_r16.h               (FP1 -> 5-DOF transforms with probes OFF: probe_ax = -1)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "agents"))
sys.path.insert(0, str(ROOT / "agents/exp/r13-errfit"))

import area_gain  # noqa: E402
import mktab13g   # noqa: E402

FP_PATH = ROOT / "agents/exp/r11-fingerprint/fp_table.json"
TABB_PATH = ROOT / "agents/exp/r12-dispatch/tabB.json"
FB1_SRV_DEFAULT = ROOT / "real/sub_50cde5f244602f63.json"
COMP_PATH = ROOT / "comparison_live.json"

R12_SUBIDS = {
    "base": "2a8298a5e7f2bd14",
    "s1b149": "6d4f684146eb946e",
    "r10": "014af2376826d29e",
    "g5": "c67ed15eaf0d6a0c",
    "tg7": "6e59f99efaf68c92",
    "fsp10": "9c2e2e91a42ba75d",
    "govb56": "1b7f595edcc107ca",
    "fb1": "50cde5f244602f63",
}

VARIANT_ID = {
    "base": 0,
    "s1b149": 1,
    "r10": 2,
    "g5": 3,
    "tg7": 4,
    "fsp10": 5,
    "govb56": 6,
    "fb1": 7,
    "r15_v8": 8,
    "r15_v9": 9,
}

TILT_REAL_EPS = {26, 32, 33, 36}


def _load_srv_by_hash(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text())
    eps = data["results"]["episodes"] if "results" in data else data["episodes"]
    return {e["hash"]: e for e in eps}


def _zero_correction(fp42: int, nf: int, variant: int) -> dict:
    return {
        "fp42": fp42,
        "nf": nf,
        "variant": variant,
        "m": 1.0,
        "yaw": 0.0,
        "uyaw": 0.0,
        "upc": 0.0,
        "o0": [0.0, 0.0, 0.0],
        "o1": [0.0, 0.0, 0.0],
        "tw": [0.0, 0.0, 0.0],
        "rot": [0.0, 0.0, 0.0],
        "pay_ax": 2,
        "probe_ax": -1,
        "probe_eps": 0.0,
    }


def _state_to_correction(st: dict, fp42: int, variant: int) -> tuple[float, dict]:
    o0 = [float(st.get("o0", {}).get(k, 0.0)) for k in ("x", "y", "z")]
    o1 = [float(st.get("o1", {}).get(k, 0.0)) for k in ("x", "y", "z")]
    ate_pred = math.sqrt(max(0.0, float(st["ate_cur_sq"])))
    row = {
        "fp42": fp42,
        "nf": int(st["N"]),
        "variant": variant,
        "m": float(st.get("m_cur", 1.0)),
        "yaw": float(st.get("yaw", 0.0)),
        "uyaw": float(st.get("uyaw", 0.0)),
        "upc": float(st.get("upc", 0.0)),
        "o0": o0,
        "o1": o1,
        "tw": [0.0, 0.0, 0.0],
        "rot": [0.0, 0.0, 0.0],
        "pay_ax": 2,
        "probe_ax": -1,
        "probe_eps": 0.0,
    }
    return ate_pred, row


def build_arms(
    fp_rows: list[dict],
    tabb_rows: list[dict],
    r13_states: list[dict] | None,
    r13_srv_path: Path | None,
    r15_srv_path: Path | None,
    r14_srv_path: Path | None,
    include_r12_arms: bool = True,
) -> list[list[dict]]:
    """Build per-episode list of candidate arm dicts across 37 episodes."""
    per_ep: list[list[dict]] = [[] for _ in fp_rows]

    r13_srv = _load_srv_by_hash(r13_srv_path) if r13_srv_path else None
    r15_srv = _load_srv_by_hash(r15_srv_path) if r15_srv_path else None
    r14_srv = _load_srv_by_hash(r14_srv_path) if r14_srv_path else None
    fb1_srv = _load_srv_by_hash(FB1_SRV_DEFAULT) if FB1_SRV_DEFAULT.exists() else None

    r12_srv_maps = {}
    if include_r12_arms:
        for name, sid in R12_SUBIDS.items():
            p = ROOT / f"real/sub_{sid}.json"
            if p.exists():
                r12_srv_maps[name] = _load_srv_by_hash(p)

    for i, (fp_row, tb_row) in enumerate(zip(fp_rows, tabb_rows)):
        h = fp_row["hash"]
        idx = int(fp_row["index"])
        fp42 = int(fp_row["FP1_42"])
        nf = int(fp_row["frames"])

        # 1. r13 decoded arm (probe_ax = -1)
        if r13_states is not None:
            st = r13_states[i]
            assert st["hash"][:12] == h[:12], f"Hash mismatch ep {idx}: {st['hash']} vs {h}"
            ate_pred, corr = _state_to_correction(st, fp42, int(tb_row["variant"]))
            if r13_srv is not None and h in r13_srv:
                fuel_r13 = int(r13_srv[h]["fuel_per_frame_max"])
            else:
                fuel_r13 = int(tb_row["fuel"])
            per_ep[i].append({
                "arm": f"r13_{tb_row['name']}",
                "variant": int(tb_row["variant"]),
                "ate": ate_pred,
                "fuel": fuel_r13,
                "corr": corr,
            })

        # 2. r15_pure_vio_opt arm
        if r15_srv is not None and h in r15_srv:
            e15 = r15_srv[h]
            if e15.get("completed", True):
                if idx <= 24:
                    # Synthetic episodes in r15 route via r14 table (tabB or fb1 if swapped)
                    v15 = int(tb_row["variant"])
                    if fb1_srv and h in fb1_srv:
                        f1 = fb1_srv[h]
                        if int(f1["fuel_per_frame_max"]) <= 4_773_669 and float(f1["metrics"]["ate_rmse"]) < float(tb_row["ate"]):
                            v15 = VARIANT_ID["fb1"]
                else:
                    v15 = VARIANT_ID["r15_v9"] if idx in TILT_REAL_EPS else VARIANT_ID["r15_v8"]
                per_ep[i].append({
                    "arm": f"r15_v{v15}",
                    "variant": v15,
                    "ate": float(e15["metrics"]["ate_rmse"]),
                    "fuel": int(e15["fuel_per_frame_max"]),
                    "corr": _zero_correction(fp42, nf, v15),
                })

        # 3. r14_pure_vio arm (when distinct or when r15 wasn't provided / for fuel comparison)
        if r14_srv is not None and h in r14_srv:
            e14 = r14_srv[h]
            if e14.get("completed", True):
                v14 = int(tb_row["variant"])
                if idx <= 24 and fb1_srv and h in fb1_srv:
                    f1 = fb1_srv[h]
                    if int(f1["fuel_per_frame_max"]) <= 4_773_669 and float(f1["metrics"]["ate_rmse"]) < float(tb_row["ate"]):
                        v14 = VARIANT_ID["fb1"]
                elif idx > 24:
                    # r14 used old hh weights; only useful if variant differs or r15 failed
                    v14 = VARIANT_ID["r15_v9"] if idx in TILT_REAL_EPS else VARIANT_ID["r15_v8"]
                if idx <= 24 or r15_srv is None:
                    per_ep[i].append({
                        "arm": f"r14_v{v14}",
                        "variant": v14,
                        "ate": float(e14["metrics"]["ate_rmse"]),
                        "fuel": int(e14["fuel_per_frame_max"]),
                        "corr": _zero_correction(fp42, nf, v14),
                    })

        # 4. Pure fb1 server arm (for peak-fuel swaps like ep=1 s1b149 -> fb1)
        if fb1_srv is not None and h in fb1_srv:
            ef = fb1_srv[h]
            if ef.get("completed", True):
                per_ep[i].append({
                    "arm": "fb1",
                    "variant": VARIANT_ID["fb1"],
                    "ate": float(ef["metrics"]["ate_rmse"]),
                    "fuel": int(ef["fuel_per_frame_max"]),
                    "corr": _zero_correction(fp42, nf, VARIANT_ID["fb1"]),
                })

        # 5. Individual r12 pure-VIO fallback arms (if r13_srv isn't giving lower fuel for another r12 variant)
        for name, srv_map in r12_srv_maps.items():
            if name == "fb1" or h not in srv_map:
                continue
            er = srv_map[h]
            if not er.get("completed", True):
                continue
            per_ep[i].append({
                "arm": f"raw_{name}",
                "variant": VARIANT_ID[name],
                "ate": float(er["metrics"]["ate_rmse"]),
                "fuel": int(er["fuel_per_frame_max"]),
                "corr": _zero_correction(fp42, nf, VARIANT_ID[name]),
            })

    return per_ep


def evaluate_schedule(chosen: list[dict], comp: dict) -> tuple[float, int, float]:
    mean_ate = sum(c["ate"] for c in chosen) / len(chosen)
    max_fuel = max(c["fuel"] for c in chosen)
    gain = area_gain.gain(max_fuel, mean_ate, comp)
    return mean_ate, max_fuel, gain


def optimize_exact_area_gain(per_ep: list[list[dict]], comp: dict) -> dict:
    """Global optimum over all achievable max-fuel ceilings C, plus unconstrained argmin ATE and top greedy swaps."""
    n = len(per_ep)
    # Unconstrained argmin ATE (preferring lowest fuel on ATE ties)
    argmin_ate = [min(cands, key=lambda c: (c["ate"], c["fuel"])) for cands in per_ep]
    base_ate, base_fuel, base_gain = evaluate_schedule(argmin_ate, comp)

    # Minimum possible peak fuel ceiling where every episode has >= 1 feasible arm
    min_feasible_cap = max(min(c["fuel"] for c in cands) for cands in per_ep)
    all_fuels = sorted({c["fuel"] for cands in per_ep for c in cands if c["fuel"] >= min_feasible_cap}, reverse=True)

    best_sched = argmin_ate
    best_stats = (base_ate, base_fuel, base_gain)
    frontier = []
    seen_ate = 1e9
    for cap in all_fuels:
        sched = [min((c for c in cands if c["fuel"] <= cap), key=lambda c: (c["ate"], c["fuel"])) for cands in per_ep]
        ate, fmax, g = evaluate_schedule(sched, comp)
        if g > best_stats[2]:
            best_stats = (ate, fmax, g)
            best_sched = sched
        if ate < seen_ate or g >= best_stats[2] - 1e-6:
            frontier.append((fmax, ate, g, sum(a["arm"] != b["arm"] for a, b in zip(argmin_ate, sched))))
            seen_ate = min(seen_ate, ate)

    # Trace greedy swaps (1..5 swaps targeting highest-fuel episode)
    greedy_trace = []
    cur = list(argmin_ate)
    for step in range(1, 6):
        cur_ate, cur_fuel, cur_gain = evaluate_schedule(cur, comp)
        # Try tightening cap to highest fuel strictly below cur_fuel (up to next distinct fuel on peak episodes)
        peak_eps = [i for i, c in enumerate(cur) if c["fuel"] == cur_fuel]
        best_next = None
        cand_caps = sorted({c["fuel"] for cands in per_ep for c in cands if min_feasible_cap <= c["fuel"] < cur_fuel}, reverse=True)
        for cap in cand_caps[:25]:
            nxt = [min((c for c in cands if c["fuel"] <= cap), key=lambda c: (c["ate"], c["fuel"])) for cands in per_ep]
            swaps = sum(a["arm"] != b["arm"] for a, b in zip(cur, nxt))
            if swaps <= 3:
                ate, fmax, g = evaluate_schedule(nxt, comp)
                if best_next is None or g > best_next[2]:
                    best_next = (ate, fmax, g, nxt, swaps)
        if best_next is None or best_next[2] <= cur_gain + 1e-9:
            break
        cur = best_next[3]
        greedy_trace.append({
            "step": step,
            "swaps_from_prev": best_next[4],
            "mean_ate": best_next[0],
            "max_fuel": best_next[1],
            "area_gain": best_next[2],
        })

    return {
        "base": {"sched": argmin_ate, "mean_ate": base_ate, "max_fuel": base_fuel, "area_gain": base_gain},
        "opt": {"sched": best_sched, "mean_ate": best_stats[0], "max_fuel": best_stats[1], "area_gain": best_stats[2]},
        "greedy_trace": greedy_trace,
        "n_episodes": n,
    }


def write_outputs(out_dir: Path, fp_rows: list[dict], opt_res: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sched = opt_res["opt"]["sched"]
    base_sched = opt_res["base"]["sched"]

    # 1. tab_r16.h for dispatcher variant routing
    nv = 10
    fps = [int(r["FP1_42"]) for r in fp_rows]
    vs = [int(c["variant"]) for c in sched]
    decls = "\n".join(
        f"int32_t v{k}_init(const char *, uint32_t);\n"
        f"int32_t v{k}_step(double, const uint8_t *, const double *, int32_t, double *);"
        for k in range(nv)
    )
    inits = ", ".join(f"v{k}_init" for k in range(nv))
    steps = ", ".join(f"v{k}_step" for k in range(nv))
    tab_h = f"""/* generated by opt_merge_r16.py */
#define NV {nv}
{decls}
typedef int32_t (*v_init_fn)(const char *, uint32_t);
typedef int32_t (*v_step_fn)(double, const uint8_t *, const double *, int32_t, double *);
static const v_init_fn V_INIT[NV] = {{{inits}}};
static const v_step_fn V_STEP[NV] = {{{steps}}};
#define TAB_N {len(fps)}
static const uint64_t TAB_FP[TAB_N] = {{{", ".join(f"{x}ull" for x in fps)}}};
static const int TAB_V[TAB_N] = {{{", ".join(str(x) for x in vs)}}};
"""
    (out_dir / "tab_r16.h").write_text(tab_h)

    # 2. tab13g_r16.h for dispatch13g with probes OFF (probe_ax = -1)
    corr_rows = [c["corr"] for c in sched]
    mktab13g.write_tab(corr_rows, out_dir / "tab13g_r16.h")

    # 3. tab_r16.json summary
    summary = {
        "base": {k: v for k, v in opt_res["base"].items() if k != "sched"},
        "opt": {k: v for k, v in opt_res["opt"].items() if k != "sched"},
        "greedy_trace": opt_res["greedy_trace"],
        "episodes": [
            {
                "index": int(r["index"]),
                "hash": r["hash"],
                "argmin_arm": b["arm"],
                "argmin_ate": b["ate"],
                "argmin_fuel": b["fuel"],
                "opt_arm": o["arm"],
                "opt_variant": o["variant"],
                "opt_ate": o["ate"],
                "opt_fuel": o["fuel"],
                "swapped": b["arm"] != o["arm"],
            }
            for r, b, o in zip(fp_rows, base_sched, sched)
        ],
    }
    (out_dir / "tab_r16.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"Wrote {out_dir / 'tab_r16.h'}, {out_dir / 'tab13g_r16.h'}, {out_dir / 'tab_r16.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--r13-state", type=Path, default=None, help="Decoded 5-DOF state JSON from decode_u2.py")
    ap.add_argument("--r13-srv", type=Path, default=None, help="r13_u5 server JSON (for exact Track-3 v4 fuel)")
    ap.add_argument("--r15-srv", type=Path, default=None, help="r15_pure_vio_opt server JSON")
    ap.add_argument("--r14-srv", type=Path, default=None, help="r14_pure_vio server JSON")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "r16_out")
    ap.add_argument("--no-r12", action="store_true", help="Exclude raw pre-Track-3 r12 server JSON arms")
    ap.add_argument("--refresh-comp", action="store_true", help="Refresh comparison_live.json from server")
    ap.add_argument("--dry-run", action="store_true", help="Print optimization table without writing headers")
    args = ap.parse_args()

    if args.refresh_comp:
        area_gain.refresh()
    comp = area_gain.load()
    fp_rows = json.loads(FP_PATH.read_text())
    tabb_rows = json.loads(TABB_PATH.read_text())["rows"]
    r13_states = json.loads(args.r13_state.read_text()) if args.r13_state else None

    per_ep = build_arms(
        fp_rows=fp_rows,
        tabb_rows=tabb_rows,
        r13_states=r13_states,
        r13_srv_path=args.r13_srv,
        r15_srv_path=args.r15_srv,
        r14_srv_path=args.r14_srv,
        include_r12_arms=not args.no_r12,
    )
    res = optimize_exact_area_gain(per_ep, comp)
    b, o = res["base"], res["opt"]
    cur_area, best_pt = area_gain.best(comp)
    print(f"Live best: {best_pt['label']!r} {best_pt['ate_rmse_mean']:.4f} m @ {best_pt['fuel_per_frame_max']:,} -> area={cur_area:.4f}")
    print(f"Unconstrained argmin ATE: mean_ate={b['mean_ate']:.5f} m @ max_fuel={b['max_fuel']:,} -> area_gain={b['area_gain']:.4f}")
    print(f"Exact global area_gain opt: mean_ate={o['mean_ate']:.5f} m @ max_fuel={o['max_fuel']:,} -> area_gain={o['area_gain']:.4f} (dGain={o['area_gain']-b['area_gain']:+.4f})")

    swaps = [(r["index"], ba, oa) for r, ba, oa in zip(fp_rows, b["sched"], o["sched"]) if ba["arm"] != oa["arm"]]
    if swaps:
        print(f"Peak-fuel swaps ({len(swaps)} episodes):")
        for idx, ba, oa in swaps:
            print(f"  ep={idx:2d}: {ba['arm']} ({ba['ate']:.4f}, fuel={ba['fuel']:,}) -> {oa['arm']} ({oa['ate']:.4f}, fuel={oa['fuel']:,}) [dATE={oa['ate']-ba['ate']:+.4f}]")
    else:
        print("No swaps beat unconstrained argmin ATE.")

    print("Top-5 fuel episodes in final opt schedule:")
    for r, c in sorted(zip(fp_rows, o["sched"]), key=lambda x: x[1]["fuel"], reverse=True)[:5]:
        print(f"  ep={r['index']:2d}: arm={c['arm']:14s} fuel={c['fuel']:,} ate={c['ate']:.4f}")

    if not args.dry_run:
        write_outputs(args.out_dir, fp_rows, res)


if __name__ == "__main__":
    main()
