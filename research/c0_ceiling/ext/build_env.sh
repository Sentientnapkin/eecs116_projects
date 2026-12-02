set -e
export UV_PYTHON_INSTALL_DIR=/data/backups/rganapa/Sebastian/c0_pyinst TMPDIR=/data/backups/rganapa/Sebastian/tmp/c0 UV_CACHE_DIR=/data/backups/rganapa/Sebastian/tmp/c0/uvcache
V=/data/backups/rganapa/Sebastian/c0_venv
uv venv --managed-python --python 3.10 $V
. $V/bin/activate
uv pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
uv pip install "numpy==1.25.0" numpy-quaternion==2022.4.3 opencv-python-headless==4.8.1.78 scipy tqdm gdown einops yacs plyfile pyyaml matplotlib h5py pytest evo setuptools wheel ninja pybind11 pyparsing "setuptools<70"
uv pip install torch-scatter -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
echo ENV_DONE
