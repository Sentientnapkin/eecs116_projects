# stage1b RUN (all A2 off = LV_PERIOD=0 unless "on_"; val90 = final_accum/pools/val90, 82 flights; zero training)
Envs: build python3 + wasi-sdk (mk.py); analysis /home/rganapa/miniforge3/envs/lerobot/bin/python; eval venv-teacher.
Source chain: final_accum/snace_vsc.c -> src/base.c; mkdiag.py (stderr diagnostics, behaviour-neutral: a2off ATE 0.567 == diag1 0.567);
mktune.py src/base.c src/tun2.c huber fej gtinit ; mktune.py final_accum/r12/f3s.c(=fc2) src/tun3.c huber fej gtinit.
Defaults of every switch are bit-identical (tbase sha == final_accum a2off sha eb53a266; FEJ=2 plumbing check == baseline).
Build+eval: ./runb.sh SRC "name|defs" ...  (A2 off)  /  ./runb_on.sh (A2 on); ./ev.sh NAME POOL; sc.py (plain/peak/score), ../wscore.py (weighted), paired.py (bootstrap).
1B.1: python3 mk.py diag1 "LV_PERIOD=0 DIAG=1" src/diag.c; ./ev.sh diag1 val90; kf_consistency.py diag1 > kf_consistency_diag1.txt (GT biases by LS, gtlib.py)
1B.2: empirical_qr.py (IMU), mk.py diag2 "LV_PERIOD=0 DIAG=2"; ev sub12 (pools/sub12); klt_resid.py diag2; closed loop r065/r050/r080/qa15/qg15/qab15/bw3 (tun.c)
1B.3: gen_gtinit.py -> gtinit_table.h (oracle init, DIAGNOSTIC ONLY); builds f2off,f2pure(LC_ENABLE=0),f2pure_g*(GOV_B),gti*,pure*,on_gti7
1B.4: fej/fej2/fej3 (FEJ=1/2/3), hub*/on_h4*/cau*/invh3, c6o8..c16o16 (MAX_CLONES/MAX_OBS), batch8 fc2 at GOV_B 5e6/9e6.
No training data used (leak_check n/a). Replicates: PIXEL_STD 0.6/0.606/0.594.
