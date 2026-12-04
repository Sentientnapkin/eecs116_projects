source ~/.venv/bin/activate
python - <<'P'
import viobench.abi as a, inspect, re
for l in inspect.getsource(a).splitlines():
    if re.search(r'quat|qw|qx|STATE|pose', l, re.I): print(l[:160])
P
