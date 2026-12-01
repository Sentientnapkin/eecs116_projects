# VERIFY snace_vsc_fc2_g5
sha256 2f842fb71f79f9757a4088216569b2d57f06b439a9ca5d5b6dcb325a8bcf6e67 (matches fc2_g5.sha).
- viobench check ok (5 steps); exports abi_version/alloc/frame_width/init/step (+memory,_initialize); no import section. Rebuild (mk2.py, REPORT.md flags + GOV_B=5e6, best/snace_vsc_fc2_g5.c) reproduces sha exactly (builds/vfyg5). g5.c is byte-identical to snace_vsc_fc2.c; GOV_B is a -D flag only.
- Local (val90 82 / v3val 258), 3 PIXEL_STD reps, vs snace_vsc (ref): val90 ATE .4988/.4972/.5234 vs .5334/.5479/.5495; v3val .4804/.4922/.4935 vs .5012/.5025/.5038. Paired dATE val90 -0.035/-0.051/-0.026, v3val -0.021/-0.010/-0.010; better on ~50-55% of flights, worst single flight +0.72..+0.95 (same tail as ref).
- Peak fuel (max/frame): val90 3.95/3.81/3.99M; v3val 4.09/4.01/4.84M(r2 spike). ref: val90 4.03/4.01/3.99, v3val 4.06/4.19/4.44. Peak is not governed by GOV_B (<5e6), same as ref; local->server ~0.95 (snace_vsc 4.04 -> 3.83).
- Expect server: ATE ~0.36 (local val90 x0.733: 0.366; v3val 0.352-0.362), peak ~3.8-3.9M (tail risk ~4.6M). gain ~2.07 at 3.85M@0.365 (2.03 if peak 4.6M); ref 1.73. r6_govb70 (0.340@5.9M) for comparison scores 2.23 per BRIEF.
- Risks: v3val paired gain only -0.01..-0.02 (inside ~3% noise); val90 gain is clearer (-5..-9%). Not an extra-peak change vs ref.
