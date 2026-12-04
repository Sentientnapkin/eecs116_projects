"""patch_ndbg.py IN.c OUT.c : R7_NDBG (default 0): one stderr line per net velocity measurement (lc_apply, VKC branch): step of
frame K, step of application, fire type, net mean / sigma and the filter's VK-clone velocity, both in camera axes (lever arm
ignored), and the depth EMA. Diagnosis builds only."""
import sys
s = open(sys.argv[1]).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
s = "#ifndef R7_NDBG\n#define R7_NDBG 0\n#endif\nstatic int r7_stepc, r7_kstep;\n" + s
rep("            memcpy(lc_Rf5, R, sizeof lc_Rf5); memcpy(lc_vf5, vel, sizeof lc_vf5);",
    "            memcpy(lc_Rf5, R, sizeof lc_Rf5); memcpy(lc_vf5, vel, sizeof lc_vf5); r7_kstep = r7_stepc;")
anchor = "        double vb[3]; m3tvec(lc_Rf5, vk_nom, vb); /* clone in frame-K body axes */\n"
rep(anchor, anchor +
    "#if R7_NDBG\n    { double mc[3], vc[3], sc[3];\n"
    "      for (int i = 0; i < 3; i++) { mc[i] = vc[i] = sc[i] = 0; for (int k = 0; k < 3; k++) { double c = T_cam_imu[4 * i + k]; mc[i] += c * mu[k]; vc[i] += c * vb[k]; sc[i] += fabs(c) * sd[k]; } }\n"
    "      fprintf(stderr, \"R7N %d %d %d %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.3f" + chr(92) + "n\", r7_kstep, r7_stepc, r6_f6, mc[0], mc[1], mc[2], sc[0], sc[1], sc[2], vc[0], vc[1], vc[2], exp(an_ld)); }\n#endif\n")
rep("int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {\n",
    "int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {\n    r7_stepc++;\n")
open(sys.argv[2], "w", newline="\n").write(s)
