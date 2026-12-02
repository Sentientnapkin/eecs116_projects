# E1 learned image embedding for Room revisit retrieval + verification -- NEGATIVE (v0, v1), stopped
Setup: tiny DW-sep CNN (~240k MAC, 64x48 gray -> 64-d L2-norm, 4x3 spatial layout kept), trained from scratch (no pretrained teacher in HF cache, no transformers; contrastive InfoNCE with GT-pose positives/negatives, same-flight negatives only, 119 train Room flights, 10% held-out flights). Benchmark: L2's 938 true-revisit queries (22 val90 Room flights), gallery = all earlier keyframes; alignment = L2 v0b sparse GN (reused). Code: net.py train_g.py bench_e1.py ana.py ver.py; res/bench_{v0,v1}.json.
Retrieval recall@k (true revisit within 1 m / 45 deg), 938 queries:
- filter-pose nearest-4 (L2 candidate rule): R@1 .948, R@4 .977 (retrieval is NOT the bottleneck)
- v0 embedding (loose positives 1 m/45 deg): R@1 .59, R@4 .82, R@10 .92, R@20 .97. v1 (tight 0.3 m/15 deg): R@4 .81, R@20 .95
- raw 16x12 intensity: R@4 .66, R@20 .90. Embedding beats raw but loses to the filter pose; union filter+desc6 only .977 -> .983.
End-to-end (GN on union of candidates, filter init; verification classifier = small MLP on [cover, cost ratio, rms, Hessian sigma, shift, nv (+cos, +rank)], train on one half of flights, threshold chosen on train half, tested on the other half, both directions pooled; recall over 938, precision err<10cm/3deg):
- geometry only: ~17.5% @ 83% precision (95% target not met), 9.5% @ 86% (98% target not met)
- + embedding cosine (v0): 18.8% @ 82%; v1: 13.6% @ 85%. Cosine alone AUC 0.65-0.70 for "alignment correct"; adds ~nothing (geometry AUC .92-.95).
- No gate met >=95% held-out precision with held-out tuning (L2's 14.6%@95% was tuned on the benchmark itself; optimistic). Median accepted error unchanged vs L2 (~2.5 cm).
Conclusion: bottleneck is alignment convergence / cost-minimum bias on sparse depth, not candidate retrieval or global verification. Global descriptor does not help; no recall gain, so L2 v1 replay was not run. (b) local per-pixel embedding for the GN cost not attempted: L2 learned encoder already showed no gain, and v0/v1 here show no signal to justify a v2. Stopped after 2 of 3 versions.
