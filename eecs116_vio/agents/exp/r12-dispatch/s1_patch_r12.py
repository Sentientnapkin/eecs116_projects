"""patch.py : tav.c -> tav_s1.c. Every `#define NAME ...` of the swept macros becomes
#ifdef S1_NAME / #define NAME S1_NAME / #else <orig> / #endif so -DS1_NAME=v overrides whatever layer wins. Also S1_RC1/S1_RC2 row-cost consts."""
import re,sys
NAMES=sys.argv[3].split(',') if len(sys.argv)>3 else []
src=open(sys.argv[1]).read().split('\n')
out=[];cnt={}
pat=re.compile(r'^(\s*)#define\s+(\w+)(\s.*)?$')
for l in src:
    m=pat.match(l)
    if m and m.group(2) in NAMES and not l.rstrip().endswith('\\'):
        n=m.group(2);cnt[n]=cnt.get(n,0)+1
        code,sep,cm=l.partition('/*')
        out+=[f'#ifdef S1_{n}',f'#define {n} S1_{n}','#else',code.rstrip(),'#endif']
        if sep: out.append(sep+cm)
    else: out.append(l)
t='\n'.join(out)
t=t.replace('return 33.7e3 * r + 0.45e3 * r * r;','return S1_RC1 * r + S1_RC2 * r * r;'); assert 'S1_RC1 * r' in t
t=t.replace('#define M_PI 3.14159','#ifndef S1_RC1\n#define S1_RC1 33.7e3\n#endif\n#ifndef S1_RC2\n#define S1_RC2 0.45e3\n#endif\n#define M_PI 3.14159',1) if False else t
t='#ifndef S1_RC1\n#define S1_RC1 33.7e3\n#endif\n#ifndef S1_RC2\n#define S1_RC2 0.45e3\n#endif\n'+t
open(sys.argv[2],'w').write(t)
print({n:cnt.get(n,0) for n in NAMES})
