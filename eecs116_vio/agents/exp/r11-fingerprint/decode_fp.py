"""Decode the r11 fingerprint probe from a results JSON (server /submissions/<id> or local report.json).
    python decode_fp.py RESULTS.json [--out fp_table.json]
velocity_rmse   -> FP1 >> 22 (42 b),  angular_velocity_rmse -> FP2 >> 22 (42 b); frame-0 value V = 64 (2^20 + chk<<42 | P):
N * rmse^2 = V^2 - 2 V u + c with u = the true frame-0 x velocity / angular rate (|u| < 28), candidates 64 apart, 4-bit check."""
import argparse, json
from decimal import Decimal, getcontext
getcontext().prec = 60


def chk15(p):
    return sum((p >> (4 * i)) & 15 for i in range(11)) % 15


def payload(N, rmse, U=28):
    S = Decimal(N) * Decimal(rmse) ** 2
    root = S.sqrt()
    cands = []
    for Q in range(max(int((root - U - 128) / 64) - (1 << 20) - 1, 0), int((root + U + 128) / 64) - (1 << 20) + 2):
        V = Decimal(64 * ((1 << 20) + Q))
        u = (V * V - S) / (2 * V)
        if abs(u) <= U + Decimal(1000 * N) / (2 * V) + 1:
            cands.append(Q)
    ok = [Q for Q in cands if Q < 15 << 42 and (Q >> 42) == chk15(Q & ((1 << 42) - 1))]
    return (ok[0] & ((1 << 42) - 1), None) if len(ok) == 1 else (None, f"{len(cands)} candidates, {len(ok)} valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default="fp_table.json")
    a = ap.parse_args()
    d = json.load(open(a.results))
    eps = (d.get("results", d))["episodes"]
    rows = []
    print(f"{'#':>3} {'hash':10s} {'N':>5} {'FP1_42':>14} {'FP2_42':>14}  checks")
    for i, e in enumerate(eps):
        m = e["metrics"]
        N = m["frames"]
        f1, e1 = payload(N, m["velocity_rmse"])
        f2, e2 = payload(N, m["angular_velocity_rmse"])
        ok = f1 is not None and f2 is not None and e.get("completed", True) and m.get("filled_frames", 0) == 0
        rows.append({"index": i + 1, "hash": e.get("hash"), "frames": N, "FP1_42": f1, "FP2_42": f2, "checks_ok": bool(ok),
                     "errors": [x for x in (e1, e2) if x]})
        print(f"{i + 1:3d} {str(e.get('hash'))[:10]:10s} {N:5d} {str(f1):>14} {str(f2):>14}  {'OK' if ok else 'FAILED ' + str(rows[-1]['errors'])}")
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
