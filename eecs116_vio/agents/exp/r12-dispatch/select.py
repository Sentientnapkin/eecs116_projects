"""select.py OUT.json VAR=SUBID ... : per server episode (r11 fp_table order) pick argmin ATE over the variants whose
per-episode fuel_per_frame_max <= CAP; first VAR is the base (fallback). Writes the FP1 -> variant table and prints the
predicted all-37 mean ATE and max fuel."""
import json, sys
CAP = 4773669
R = "/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/" if False else "../../../"
fp = json.load(open("../r11-fingerprint/fp_table.json"))
vars_ = [a.split("=") for a in sys.argv[2:]]
per = {}
for k, (name, sid) in enumerate(vars_):
    d = json.load(open(f"{R}real/sub_{sid}.json"))
    per[name] = {e["hash"]: (e["metrics"]["ate_rmse"], e["fuel_per_frame_max"]) for e in d["results"]["episodes"]}
rows, tot, fmax, cnt = [], 0.0, 0, {}
for e in fp:
    h = e["hash"]
    best = None
    for k, (name, _) in enumerate(vars_):
        a, f = per[name][h]
        if f <= CAP and (best is None or a < best[1]):
            best = (k, a, f, name)
    if best is None:
        best = (0, per[vars_[0][0]][h][0], per[vars_[0][0]][h][1], vars_[0][0])
    rows.append({"index": e["index"], "hash": h, "fp1_42": e["FP1_42"], "variant": best[0], "name": best[3], "ate": best[1], "fuel": best[2]})
    tot += best[1]; fmax = max(fmax, best[2]); cnt[best[3]] = cnt.get(best[3], []) + [e["index"]]
json.dump({"variants": [v[0] for v in vars_], "rows": rows}, open(sys.argv[1], "w"), indent=1)
print(f"predicted all-37 mean ATE {tot/len(rows):.4f}  max fuel {fmax}  syn24 {sum(r['ate'] for r in rows[:24])/24:.4f} real13 {sum(r['ate'] for r in rows[24:])/13:.4f}")
for n, l in cnt.items(): print(f"  {n}: {l}")
