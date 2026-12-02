"""mk_rl.py TAB.inc OUT.c : cal40_or.c + RL block (table #included from an absolute path replaced inline)"""
import sys
s=open('cal40_or.c').read(); b=open('rl_block.c').read(); tab=open(sys.argv[1]).read()
b=b.replace('#include "RL_TAB_PLACEHOLDER"\n',tab)
a='static void or_step(void) {\n    if (or_i < 0) return;\n    int k = or_k;\n'
assert s.count(a)==1
s=s.replace(a,b+a+'#if OR && RL\n    rl_step(k);\n#endif\n')
open(sys.argv[2],'w').write(s)
