"""Decode one r13 upload against the reference (stage-B) upload.
   python decode13.py REF.json NEW.json SCALES.json OUT.json
   For each episode with a table scale s != 1:  F = <delta, e> = (N (ate1^2 - ate0^2) - S) / 2,  <p, e> = F / (s - 1),
   Flast = <delta_last, e_last> = (fd1^2 - fd0^2 - dl) / 2;  S, dl from the velocity / angular-velocity payloads."""
import json, math, sys

def payload(rmse, N, umax=40.0):
    """N rmse^2 = V^2 - 2 V u + c with |u| < umax, V = 64 (2^20 + chk<<42 + P): returns P or None."""
    r = math.sqrt(N) * rmse
    cands = []
    for k in range(int((r - umax) / 64) - 1, int((r + umax) / 64) + 2):
        K = k - (1 << 20)
        if K < 0: continue
        P, c = K & ((1 << 42) - 1), K >> 42
        if c == sum((P >> (4 * i)) & 15 for i in range(11)) % 15 and abs(64 * k - r) < umax: cands.append(P)
    return cands[0] / 2**26 if len(cands) == 1 else None

def decode(m0, m1, s):
    N = m1["frames"]
    S, dl = payload(m1["velocity_rmse"], N), payload(m1["angular_velocity_rmse"], N)
    out = {"N": N, "s": s, "S": S, "dl": dl, "ok": S is not None and dl is not None and m0["frames"] == N}
    if out["ok"]:
        F = (N * (m1["ate_rmse"] ** 2 - m0["ate_rmse"] ** 2) - S) / 2
        out.update(F=F, pe=F / (s - 1), Flast=(m1["final_drift"] ** 2 - m0["final_drift"] ** 2 - dl) / 2,
                   ate0=m0["ate_rmse"], ate1=m1["ate_rmse"])
    return out

if __name__ == "__main__":
    ref, new, scales = (json.load(open(x)) for x in sys.argv[1:4])
    E0, E1 = ref["results"]["episodes"], new["results"]["episodes"]
    res = []
    for i, (a, b) in enumerate(zip(E0, E1)):
        assert a["hash"] == b["hash"]
        r = decode(a["metrics"], b["metrics"], scales[i]); r.update(index=i + 1, hash=a["hash"]); res.append(r)
        print(f"{i+1:2d} ok={r['ok']} ate {r.get('ate0',0):.4f} -> {r.get('ate1',0):.4f}  <p,e>={r.get('pe',float('nan')):.4f}  Flast={r.get('Flast',float('nan')):.5f}")
    json.dump(res, open(sys.argv[4], "w"), indent=1)
