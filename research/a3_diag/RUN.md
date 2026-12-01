# a3_diag (2026-12-01)
Parity: mkdump.py (dump.c = velnet_traj/srcs/vA.c + VTDUMP stderr dump) ; mk2.py dump "<F2> GOV_B=1e9 GOV_UMAX=1000 LV_PERIOD=30 TC_GAP=5 VTDUMP=1" dump.c ; evalpool on pool3 (3 val90 flights) ; mkcache1.py (phase 0,1 caches) ; cmp.py
Injection: run_pred.sh (gen_pred.py A shards, B a3,a2,ft -> tabs/*.bin, 82 val90 flights, python training-pipeline inputs, every frame) ; mkinj.py inj.c ; run_ev.sh (bld.sh + evalpool, 3 reps via PIXEL_STD 0.6/0.606/0.612) ; ../wscore.py ij_ARM_0+ij_ARM_1+ij_ARM_2
