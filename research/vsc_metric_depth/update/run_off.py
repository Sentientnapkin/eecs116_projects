from pathlib import Path
import sys
root=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(root))
from research.single_model.run_variant import run_guest_fast
d=Path(__file__).resolve().parent
print(run_guest_fast(d/'build-off/solution.wasm',d/'pool',d/'runs',workers=1,name='disabled'),flush=True)
