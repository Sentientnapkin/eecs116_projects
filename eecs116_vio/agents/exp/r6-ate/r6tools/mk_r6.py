"""r5.c -> r6.c: wrap the top flag block (#define lines among the first 26) in #ifndef so -D overrides work.
    python3 mk_r6.py r5.c r6.c"""
import re, sys
L = open(sys.argv[1]).read().split('\n')
out = []
for i, l in enumerate(L):
    m = re.match(r'#define (\w+) (\S+)\s*$', l)
    out += ['#ifndef ' + m.group(1), l, '#endif'] if i < 26 and m else [l]
open(sys.argv[2], 'w', newline='\n').write('\n'.join(out))
