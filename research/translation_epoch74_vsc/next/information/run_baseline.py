from pathlib import Path
import sys
root=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(root))
from research.single_model.run_variant import run_guest_fast
here=Path(__file__).resolve().parent
print(run_guest_fast(root/'Final Project/classical_vio/snace_vsc/snace_vsc.wasm',here/'pool',here/'runs',workers=4,name='production'),flush=True)
