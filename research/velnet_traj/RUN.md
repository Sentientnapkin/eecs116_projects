# velnet_traj reproduction (GPU 7, venv-teacher python)
lists: all train cache ids minus eecs116_vio/stage3/ids_excl_nb_twin.txt -> lists/train_notwin.txt (9429; leak_check: 0 twins, clean). Old (stage-1/2) data 15% via lv4.old_files (not twin-checked, predates stage 3).
1. ./run_s1.sh  (lvt.py, 200 ep x 400 x bs256, arms base / imu(causal past-only IMU window -4..1 anchors + causal-EMA gravity) / imuf3 (+3rd frame a-5) / f3)  -> runs/s1, logs/s1.log
2. python autocorr.py s1 base imu imuf3 f3   (val90 RMSE, z-rms, autocorr lags 1..40)
3. ./run_s2.sh  (ft.py: differentiable ESKF on 10/20 s windows, estimated gyro attitude, causal gravity, loss traj pos err + 0.3 NLL, 3000 steps) -> runs/s2a; predval.py + autocorr.py for velocity metrics
4. mkvt.py (scalar float C export, verified vs torch: cvt_test.py max|d|=3e-6), mkvtsrc.py (history ring + sync net spliced into unlimited/base.c = fc2 SN=1 base), v.sh NAME src "LV_PERIOD=30 TC_GAP=5" 0.7 [PIXEL_STD] (flags GOV_B=1e9 GOV_UMAX=1000 + F2), ev.sh NAME val90, ../wscore.py vn_NAME
