# patch_vsc.py IN OUT : vsc-specific fix-up after the r1/r2 patches.
# snace_vsc's SC_GATE scales sigma2 by 1/fc_hw^2 before the feature gate builds S. The r1 patch inserted the
# r1_hph(..., sigma2) call above that line, so move the SC_GATE block in front of the r1_hph call (same order as vsc).
import sys
s = open(sys.argv[1]).read()
sc = ("#if SC_GATE && FC_RMAX_ON == 3\n"
      "    sigma2 /= fc_hw * fc_hw;   /* scgate: gate with the feature's own sigma (the rows below are weighted by the same fc_hw) */\n"
      "#endif\n")
r1 = ("#if R1_GATE\n    r1_hph(H0, k0, nzc, nnz, sigma2);\n    if (0)\n#endif\n")
assert s.count(r1 + sc) == 1, s.count(r1 + sc)
s = s.replace(r1 + sc, sc + r1)
open(sys.argv[2], 'w', newline='\n').write(s)
print('patched', sys.argv[2])
