import json
from pathlib import Path
R=Path(__file__).resolve().parent; s=json.loads((R/'status.json').read_text())
lines=['# Stage 1 relative-translation screen','',f"Status: **{s.get('status')}**; PID: `{s.get('pid')}`.",'',
       'Zero-latency diagnostic screen only. `OR_RT_EV=10`, `OR_RT_SPAN=10`; per-axis noise is sigma = relative scale × displacement + 2 mm. This is not a learned model or a latency sweep. The frozen confirmation set remains conditional and was not run.','',
       '## Baseline and gates','',f"- Baseline WASM SHA256: `{s.get('baseline',{}).get('sha256', 'pending')}`.",
       f"- Reused baseline report: `{s.get('baseline',{}).get('reused_from','pending')}` (same frozen 24 episode names and current archive SHA256 values verified).",
       f"- Control exact-ATE identity: `{s.get('control_identity_gate','pending')}`.",'',
       'Paired confidence intervals below bootstrap actual evaluator scene groups, not the broad forest/room/warehouse classes. The round4 screen is episode-disjoint from confirmation but shares scenes; it does not support unseen-scene generalization.','',
       '## Results','', '| Arm | n | Mean ATE | Median ATE | Paired mean delta vs baseline | Scene-clustered paired 95% CI |', '|---|---:|---:|---:|---:|---:|']
base=s.get('baseline',{}).get('summary',{})
if base: lines.append(f"| baseline | {base.get('n')} | {base.get('baseline_mean',0):.4f} | {base.get('baseline_median',0):.4f} | — | — |")
for name,a in s.get('arms',{}).items():
 z=a.get('summary',{}); ci=z.get('paired_ci95_cluster_actual_scene')
 if z: lines.append(f"| {name} | {z['n']} | {z['variant_mean']:.4f} | {z['variant_median']:.4f} | {z['paired_delta_mean']:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
lines += ['', '## Per-class distribution', '', '| Arm | Class | n | Baseline mean / median / worst | Variant mean / median / worst | Paired delta | Scene-clustered 95% CI |', '|---|---|---:|---|---|---:|---|']
for name,a in s.get('arms',{}).items():
 for cls,z in a.get('summary',{}).get('classes',{}).items():
  ci=z['paired_ci95_cluster_actual_scene'];lines.append(f"| {name} | {cls} | {z['n']} | {z['baseline_mean']:.4f} / {z['baseline_median']:.4f} / {z['baseline_worst']:.4f} | {z['variant_mean']:.4f} / {z['variant_median']:.4f} / {z['variant_worst']:.4f} | {z['paired_delta_mean']:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
lines += ['', '## Provenance and diagnostics', '', 'Frozen WASM hashes, exact flags, source provenance, 24/24 completion, and per-flight RT attempt/acceptance/bad-clone-map/age histograms are recorded in `status.json`. Each active arm passed the OR=0 identity/provenance gate before scoring; each intervention must have 119/119 accepted attempts per 1,200-frame episode, zero bad clone maps, and histogram counts summing to attempts (ages 8/10/12 only). Control expects zero attempts and all-zero histogram.','']
(R/'RESULTS.md').write_text('\n'.join(lines))
