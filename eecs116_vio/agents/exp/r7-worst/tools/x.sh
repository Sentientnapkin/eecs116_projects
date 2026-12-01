source ~/.venv/bin/activate
f=$(python -c "import viobench.tools.runner.metrics as m; print(m.__file__)")
grep -n "def \|align\|ate_rmse" $f | head -40
