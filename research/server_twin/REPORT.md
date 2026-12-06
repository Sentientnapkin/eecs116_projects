# server_twin REPORT (Lane 2)
## Data gaps
- Per-episode server tables for g5, r6_trackage_m3, fc2_trackage_g7, r6_govb70 are NOT in the repo (newest local server tables: eecs116_vio/stage3/server, 2026-11-28, old GSLV builds). Only the Fact-3 Forest numbers are known. Twin therefore = existing stage-3 feature-matched twin (eecs116_vio/stage3/twin/match_table.json: twin24 + 5-nearest twin120) re-fetched from HF (train/val only, zips deleted earlier): pools/server_twin_24 (24), pools/server_twin_72 (top-3 per episode, 72). Members: twin_members.json. Episode order 1-12 room, 13-18 warehouse, 19-24 forest (21,22,23 = the TA3 server blowup episodes).
## Twin validation (val_twin.py; old-gen builds with known 24-ep server tables)
auto727 (srv 0.586): twin24 0.830, twin72 0.928; pearson 0.29/0.28, log-pearson 0.40/0.40, spearman 0.44/0.39.
F_sp10 (0.664): twin24 0.726, twin72 0.933; pearson 0.66/0.36, logP 0.65/0.55.
gslvlj (1.178): twin24 1.433, twin72 1.481; pearson 0.55/0.39, logP 0.48/0.58, spearman 0.48/0.69.
Mean: twin/server ratio 1.1-1.6 (~1.4, consistent with local x0.733); per-episode correlation weak-moderate (0.3-0.65); top-5 tail tracks server (srv 1.13/1.49/3.16 vs twin72 1.69/1.79/3.21). Twin is a ranking aid for large effects only; 72-flight noise ~ +-1 cm.
## Scorer
twin_score.py NAME: st_NAME_r{0,1,2}__server_twin_72; episode = mean over 3 twins x reps; mean, tail5 (mean worst 5 episodes), R/W/F, F21-23, peak, claimed gain = score_live.gain(peak, mean/1.40).
## r6 vs fc2 diff (3.5 cm) -- twin_72, 3 reps (mean / tail5 / F / peakM)
r6ref (snace_vsc GOV_B 7e6, default flags) 0.476/0.825/0.580/8.9; r6f2 (+F2 compiler flags) identical ATE; fc2nodef (fc2 kernels, VVP_DEFER=0) identical ATE, peak 6.25 => compiler flags and bit-exact fuel cuts are ATE-neutral.
fc2g7 (VVP_DEFER=1/2=1) 0.480 (+0.4 cm twin); fc2ta3g7 (= fc2_trackage_g7, +TA_MODE=3) 0.498 (+1.8 cm, W +3.3, F +4.0); r6ta3 0.489.
=> source-diff: VVP deferral ~+0.4 cm and TA3 ~+1.8 cm (twin; ~0.3+1.3 cm server-equivalent) explain ~1.6 of 3.5 cm; remainder unexplained (r6 server source never found; r6ref is a reconstruction). TA3 is not a val749 loss (r6ta_m3 val749 weighted 0.4263 vs r6ref 0.4336), so val749 cannot see it; twin and server both do.
## cal40 TA_MODE 0 vs 3 (twin_72 / val749 3-rep weighted)
cal40 (TA3): twin 0.510 tail5 0.847 R/W/F 0.504/0.430/0.601, claimed gain 1.985; val749 0.4382 (plain 0.4545).
cal40ta0: twin 0.494 tail5 0.831 R/W/F 0.469/0.401/0.635, gain 2.107; val749 0.4435 (plain 0.4596) peak 6.05M. TA0 helps Room/Warehouse on twin, Forest twin F worse (0.635 vs 0.601, F21-23 0.601 vs 0.584) but server evidence (Fact 3) says TA3 blows up Forest.
## Regime classifier (zero fuel; server_twin/srcs/rgvar.c, RG_ON switch default OFF)
Runtime TA on/off at frame 150 by mean live tracks (RG_FEAT=0) or mean tracked line samples (RG_FEAT=1) over frames 30-150, thresholds/polarity swept (12 configs x 3 reps, twin_72). No config beats plain TA0 beyond noise (0.490-0.511 vs TA0 0.494); best rg1_10_p1 (TA on only when line samples <=10) twin 0.490, val749 weighted 0.4430. Conclusion: no usable regime split for TA; per-regime GOV_B/A2/line-weight not explored.
## Candidates (viobench check ok)
- cal40ta0_r0 sha d9a9b1be37f6f2d011c976dcd2124bfa33d6970274a09f8ca1c075ba11760930 (builds/cal40ta0_r{0,1,2}; var.c F2 flags VVP_DEFER=1 VVP_DEFER2=1 GOV_B=4.0e6 P1A_CAL=1 TA_MODE=0). Guardrail OK (+0.53 cm weighted).
- rg1_10_p1_r0 sha eef38a25d89f0ec11464238486225f9242b8b94d7c277bc0f598745231f508f4 (equivalent within noise; not preferred).
## Repro
bld.sh NAME SRC "DEFS" (PIXEL_STD reps), run1.sh (builds+twin evals), run2.sh NAME (val749 3-rep), run3.sh (rg sweep), twin_score.py, val_twin.py; evals in gen3/evals/st_*.

# Round 2 (exact r6_govb70 table)
Server table: r6_govb70_server24.json. r6_govb70-equivalent = fc2nodef (fc2 kernels, VVP_DEFER=0, TA0, GOV_B 7e6; ATE bit-identical to r6ref, fuel closer to server). Candidate pool = val749 (749) + the 72 fetched twin flights = 813 (train zips beyond those were not re-downloaded; warehouse/forest match distances are therefore loose, 5-6 vs 1.3-3 for rooms).
Matching (match2.py): same scene class, log-distance on ATE(w2), Sim3, RPE, drift/m, max fuel(w.5), unique flights. Members: twin_members_v2.json (twin24, twin72, dist, server_ids); pool pools/v2_72.
Validation (fc2nodef): rep0 (used for matching) twin72 mean 0.314 (server 0.340) Pearson 0.96, log 0.96; twin24 0.318, 0.94. Out-of-sample reps r1/r2: twin72 0.296/0.291, Pearson 0.79/0.85 (log 0.87/0.87); twin24 0.62/0.81.
Forest TA3 check: twin does NOT reproduce the 1411ebe11cf3 blowup (fc2ta3g7 0.60/0.55 vs TA0 0.41/0.52; server 1.05 vs 0.378); twin Forest-3 TA3 only mildly worse. Twin cannot see the TA3 failure => keep TA_MODE=0.
Buckets (rep0 twin ATEs vs server): (a) calm Forest 616b85ed75c0 0.64 [0.49,0.45,0.62]; 4fb55ea93a6f 0.693 [0.72,0.57,0.79]; ea5ede02321a 0.786 [0.79,0.82,0.93]. (b) high-RPE Rooms bffcea9dd795 0.563 [0.49,0.58,0.37]; 3cc7fd3d0bae 0.607 [0.54,0.62,0.37]; 500bc1fdb426 0.472 [0.41,0.29,0.27] (twin ids in twin_members_v2.json by server_ids index 7,8,2).
## Candidate bench (v2_72, 3 reps, K=1; gain = score_live.gain(local peak, mean))
fc2nodef 0.300 gain 2.688 | cal40 0.303/2.680 | cal40ta0 0.314/2.541 | vd0 (=cal40ta0+VVP_DEFER=0) 0.300 tail5 0.547 peak 5.68 gain 2.716 | vd0gb38 (GOV_B 3.8e6) 0.300 tail5 0.538 peak 5.39 gain 2.733
age0-only downweight (TA_MODE 4, x1.3/1.6/2.0): 0.311/0.309/0.308, no gain. P1A_ROWCAP 100/70: no-op; 40: 0.318 peak 4.65; 25: 0.319 peak 4.06 (ATE +1.8 cm, worse gain). GOV_B 3.6/3.2e6: 0.323/0.324 worse.
val749 3-rep weighted (guardrail <= 0.4382+0.015): vd0 0.4381 peak 5.88M; vd0gb38 0.4431 (+0.5 cm) peak 5.63M.
WINNER (twin gain): vd0gb38 = srcs/tav.c(=p1a var.c + TA_MODE 4 switch, off) flags "-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0 GOV_B=3.8e6", viobench check ok.
sha256 e24164044738ffedc949fa8a8ce2391cef50cca535003f679599577f6361e077 ; wasm research/server_twin/builds/vd0gb38_r0/solution.wasm (r1,r2 = PIXEL_STD 0.606/0.594). Safer-ATE alternative: vd0 sha 76c63c318eb075dbaabc3bbb8ed3363d1db05e44d73044f7a3b7fbfe2d6ec182. Twin is matched on fc2nodef so favors it; compare candidates relative to each other only. Differences vd0 vs vd0gb38 are within noise.

# Round 3: DETECT_MIN_SCORE (default 1000) on vd0gb38 (g38dT, GOV_B 3.8e6) and vd0 (vd0dT, GOV_B 4e6); twin v2_72 / val749 3-rep
build | twin72 mean | tail5 | twin24 | peak(twin) | gain | val749 weighted | val749 plain | peak(val749)
vd0 | 0.300 | 0.547 | 0.300 | 5.68 | 2.716 | 0.4381 | 0.4555 | 5.88
vd0gb38 | 0.300 | 0.538 | 0.279 | 5.39 | 2.733 | 0.4431 | 0.4608 | 5.63
g38d100 | 0.292 | 0.496 | 0.277 | 5.54 | 2.832 | 0.4112 | 0.4324 | 5.78
g38d200 | 0.300 | 0.549 | 0.303 | 5.70 | 2.720 | 0.4157 | 0.4371 | 5.90
g38d400 | 0.302 | 0.564 | 0.302 | 5.57 | 2.695 | 0.4249 | 0.4449 | 5.77
vd0d100 | 0.297 | 0.546 | 0.296 | 5.89 | 2.748 | 0.4074 | 0.4278 | 6.06
vd0d200 | 0.301 | 0.543 | 0.299 | 5.91 | 2.685 | 0.4108 | 0.4314 | 5.97
vd0d400 | 0.296 | 0.540 | 0.292 | 5.86 | 2.758 | 0.4239 | 0.4450 | 5.99
Max single twin flight ATE <= 1.06 m for all (forest). val749 flights >3 m: s3v3va-ro-9300016 (room) and s3v3va-wa-9300377 (warehouse), 2.6-3.6 m in all reps; the SAME flights are 2.6-3.6 m in vd0 / vd0gb38 (no DETECT change), so they are pre-existing outliers, not a DETECT blowup (d100 max 3.34 vs vd0gb38 3.55). Live-track-gated variant therefore not needed/built.
Buckets (twin means over 3 twins x 3 reps) a=[616b85ed75c0,4fb55ea93a6f,ea5ede02321a], b=[bffcea9dd795,3cc7fd3d0bae,500bc1fdb426]: vd0gb38 a .400/.492/.741 b .407/.307/.240; g38d100 a .429/.572/.561 b .349/.270/.250; vd0d100 a .498/.542/.656 b .343/.275/.290.
WINNER g38d100: flags F2 + P1A_CAL=1 VVP_DEFER=0 TA_MODE=0 GOV_B=3.8e6 DETECT_MIN_SCORE=100 (srcs/tav.c). viobench check ok. sha256 706dac8ae0351757187f69926b213ff4dc0d52450d5c4a814c513dfe7c6336f5, wasm research/server_twin/builds/g38d100_r0/solution.wasm. Alternative vd0d100 (best val749 0.4074, peak 6.06M) sha 98a90b5e757cfd2b9846e6ec0435ff02403b6e0278de5459eca669586174d3e4.

# Round 4
Twin v3 (twin_members_v3.json, pools/v3_72; match3.py): joint match to BOTH full server tables (r6_govb70 + g38d100), candidates = val749 + 72 twin flights (813). In-sample Pearson r6 0.93, g38d100 0.94; delta(g38d100-r6) per-episode corr 0.77 in-sample (v2 twins: 0.41; v2 g38d100 Pearson 0.75). Twin still cannot reproduce Forest blowups of 616b/4fb5/1411 (server 0.87/0.90/0.78 vs twin 0.45-0.70). Scorer: twin_score3.py (TWV=v3; scene factors R/W/F 1.22/0.90/1.20; FUEL 4.8/5.54).
## (1) conditional weak-corner fallback (srcs/cw.c, CW_MODE 0 off; 1 weak thr W when live<L; 2 when strong-live<L), GOV_B 3.8e6, twin_72 3 reps: gain / cal / peakL
g38d100 2.39/.331/5.63 | cw1: w100l25 2.39 | w100l30 2.28 | w50l25 2.31 | w50l30 2.33 | w25l25 2.33 | w25l30 2.46 (.327, 5.34) | cw2: w100l25 2.40 | w100l30 2.35 | w50l25 2.43 | w50l30 2.41 (all within +-0.1 = noise). val749 weighted (g38d100 0.4112): cw1w25l30 0.4227, cw2w50l25 0.4219, cw2w100l25 0.4210, cw1w100l25 0.4208 => conditional is ~1 cm WORSE than global d100 on val749; Room gain mostly lost (R 0.282-0.288 vs 0.277).
Trigger rate (val749 rep0, frames with trigger/all): Room 38-59%, Warehouse 5-12%, Forest 0.3-1.1% mean (cw1w100l25: R .38 W .05 F .003; cw2w100l30: R .59 W .12 F .011; ~7-12% of Forest flights exceed 1%).
## (2) GOV_B sweep (twin_72 gain / peakL; val749 weighted / peak)
d1000: gb42 2.22/5.81 | gb46 2.20/6.18; val749 gb46 0.4361/6.41 | gb50 2.25/6.46 | gb55 2.17/6.89
d100:  gd42 2.29/6.13 | gd46 2.30/6.44; val749 0.4105/6.59 | gd50 2.24/6.48 | gd55 2.34/6.92; val749 0.4053/7.00
Twin sees NO ATE gain from extra fuel (raw 0.291-0.303 across GOV_B); val749 gains ~0.1-0.6 cm weighted for d100 only (0.4112 -> 0.4105 -> 0.4053). So 'fuel starvation' is not visible locally; weak-corner pollution in Forest cannot be separated on twin (Forest 0.47-0.51 all builds).
## (3) hygiene (CW_PRIO strong-first lost queue, CW_INFL_ON/CW_INFL weak-born sigma inflation), twin gain: on d100 base hD: p 2.38, i13 2.50 (val749 0.4111 = no change), i16 2.42, pi13 2.35; on cw2w50l25: p 2.45 i13 2.42 i16 2.47 pi13 2.42; on cw1w25l30: all worse (2.17-2.43). No robust gain.
## Picks (GOV_B 4.6e6, local-peak -> server x0.866 (twin) / x0.83 (val749))
SLOT 2 = gd46 (d100, GOV_B 4.6e6): twin gain 2.299 (g38d100 2.392), val749 weighted 0.4105 (<= 0.4112), twin peakL 6.44 -> est server 5.58M, val749 peak 6.59M. viobench ok. sha256 010367d6edc32e4fc8a2ca9b9844df6a733460cd61dc75d508ecc164dd458b83, builds/gd46_r0/solution.wasm.
SLOT 3 = s3g46 (f1c.c F1_CTL=1 F1_NB=-1 F1_SF=1 F1_S=0.80, DETECT default 1000/weak 100, GOV_B 4.6e6): twin gain 2.336, val749 weighted 0.4083, twin peakL 6.32 -> est server 5.47M, val749 peak 6.59M. viobench ok. sha256 5d99856a3cef10f87d5382b4278dc5edd3b289342040e527d974588164f7fe93, builds/s3g46_r0/solution.wasm. Null test: f1c with switch off (nullg46) is ATE-identical (max|d| 0.0 on all 72 twin flights x3 reps) to gd46.
Note GOV_B 4.6 adds ~0.9M local peak for ~no twin ATE gain; the server-side benefit (reclaiming Forest/Warehouse fuel) is only supported by val749 (<=0.1 cm). Higher peak costs ~0.09 gain on the twin.
