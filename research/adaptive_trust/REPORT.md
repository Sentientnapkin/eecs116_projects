# adaptive_trust REPORT

Verdict: NEGATIVE. No switch setting improves val90 robustly; replicates erase the best single-run gains. Do not ship.

Implementation: base.c = snace_vsc/solution.c + AT block (adaptive_trust.patch). AT=0 (default) is byte-identical source behaviour; AT=1 with all knobs 0 is bit-exact on val90 (maxdiff 0.0 vs fa_ref, peak fuel 4.033M identical, atx). Per-frame EMA (AT_EA=0.2) of mean NIS/gate-quantile, used-feature count (att-gate-tri), Pm velocity SD; sigma_pix scale = 1+NISK*max(0,nis-NIS0) (+USEK, +PVK terms, cap SMAX); GK tightens chi2 gate; RS_* rescue (used_ema<RS_U: sigma*=RS_S, A2 re-anchor sigma *= RS_A2).

val90 (82 flights) paired vs snace_vsc (ref mean 0.5334, med 0.4524, p90 0.933, peak 4.033M). d = mean paired diff (negative better) ± SE; per-env d fo/ro/wa.
```
ref    n82 mean 0.5334 med 0.4524 p90 0.933 d +0.0000±0.0000 peak 4.033M | fo +0.000 ro +0.000 wa +0.000 | maxdiff 0.00e+00
n1     n82 mean 0.5242 med 0.4713 p90 0.888 d -0.0092±0.0220 peak 3.986M | fo -0.058 ro +0.014 wa +0.023 | maxdiff 1.23e+00
n2     n82 mean 0.5134 med 0.4263 p90 0.887 d -0.0200±0.0242 peak 3.986M | fo -0.053 ro +0.037 wa -0.029 | maxdiff 1.27e+00
n3     n82 mean 0.5391 med 0.4496 p90 0.954 d +0.0057±0.0216 peak 4.011M | fo -0.001 ro +0.035 wa -0.009 | maxdiff 1.06e+00
u1     n82 mean 0.5421 med 0.4641 p90 0.936 d +0.0088±0.0306 peak 4.158M | fo +0.007 ro +0.035 wa -0.009 | maxdiff 1.53e+00
u2     n82 mean 0.5496 med 0.4871 p90 0.940 d +0.0162±0.0320 peak 4.010M | fo +0.021 ro +0.052 wa -0.014 | maxdiff 1.41e+00
p1     n82 mean 0.5308 med 0.4804 p90 0.957 d -0.0026±0.0203 peak 4.044M | fo -0.041 ro +0.024 wa +0.016 | maxdiff 8.04e-01
p2     n82 mean 0.5364 med 0.4406 p90 0.904 d +0.0030±0.0243 peak 4.013M | fo -0.009 ro +0.018 wa +0.004 | maxdiff 9.56e-01
g1     n82 mean 0.5696 med 0.4745 p90 1.132 d +0.0362±0.0194 peak 3.986M | fo +0.057 ro +0.049 wa +0.006 | maxdiff 6.42e-01
g2     n82 mean 1.7437 med 1.2951 p90 4.018 d +1.2103±0.1515 peak 3.986M | fo +2.273 ro +0.944 wa +0.343 | maxdiff 6.09e+00
r1     n82 mean 0.5241 med 0.4272 p90 1.017 d -0.0092±0.0266 peak 4.159M | fo -0.025 ro +0.029 wa -0.021 | maxdiff 1.23e+00
r2     n82 mean 0.5703 med 0.4603 p90 1.019 d +0.0369±0.0356 peak 3.986M | fo -0.045 ro +0.120 wa +0.058 | maxdiff 1.58e+00
n4     n82 mean 0.5205 med 0.4166 p90 0.916 d -0.0129±0.0164 peak 4.183M | fo -0.062 ro +0.001 wa +0.026 | maxdiff 5.06e-01
n5     n82 mean 0.5176 med 0.4589 p90 0.908 d -0.0158±0.0124 peak 4.032M | fo -0.033 ro +0.016 wa -0.022 | maxdiff 4.31e-01
n6     n82 mean 0.5506 med 0.4688 p90 0.979 d +0.0173±0.0249 peak 3.986M | fo +0.015 ro +0.042 wa +0.002 | maxdiff 1.11e+00
n7     n82 mean 0.5159 med 0.4330 p90 0.960 d -0.0175±0.0244 peak 3.986M | fo -0.044 ro +0.015 wa -0.015 | maxdiff 1.26e+00
g3     n82 mean 0.5395 med 0.4395 p90 0.959 d +0.0061±0.0091 peak 4.033M | fo +0.019 ro +0.005 wa -0.007 | maxdiff 4.38e-01
g4     n82 mean 0.5398 med 0.4581 p90 0.940 d +0.0065±0.0038 peak 4.033M | fo +0.012 ro +0.002 wa +0.004 | maxdiff 2.87e-01
a1     n82 mean 0.5395 med 0.4423 p90 0.953 d +0.0061±0.0090 peak 4.213M | fo +0.004 ro +0.028 wa -0.008 | maxdiff 3.59e-01
a2     n82 mean 0.5263 med 0.4751 p90 0.869 d -0.0070±0.0110 peak 4.178M | fo -0.012 ro +0.016 wa -0.019 | maxdiff 5.96e-01
c1     n82 mean 0.5380 med 0.4536 p90 1.033 d +0.0046±0.0299 peak 4.069M | fo -0.010 ro +0.018 wa +0.010 | maxdiff 1.30e+00
c2     n82 mean 0.5226 med 0.4572 p90 0.958 d -0.0108±0.0249 peak 3.986M | fo -0.040 ro +0.043 wa -0.021 | maxdiff 9.56e-01
q1     n82 mean 0.5476 med 0.4506 p90 1.019 d +0.0142±0.0259 peak 4.032M | fo +0.007 ro +0.035 wa +0.006 | maxdiff 1.07e+00
```

Replicates (AT_PX0 0.606 / 0.594, paired against fa_ref_r1/r2): n5 d = -0.016, +0.003, +0.006 (avg -0.002); n4 d = -0.013, +0.011, +0.007 (avg +0.002). Room is worse in most screened single runs. Paired SE of a single run is 0.01-0.03, same size as every effect; flights are chaotic.

Not run: v3val (258) second opinion (nothing survived replicates). Fuel: peak within -0.05..+0.18M of ref in all variants (<+50k gate not violated by n5: 4.032M; a1/a2/r1 +0.15M, i.e. fail).

Cause: D2 says health features rank error magnitude but errors are near-white per-window noise; inflating sigma when NIS is high is mostly a no-op with a stable filter (inflated sigma deflates NIS) and tightening the gate (g2 GK=5: 1.74 m) rejects good features.

Repro: python3 mk.py NAME "AT=1 AT_NISK=5 AT_NIS0=0.5" base.c ; ./ev.sh NAME val90 ; python summ.py val90 NAME. Variant lists: variants1/2/3.txt via sweep.sh.
