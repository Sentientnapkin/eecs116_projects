. /data/backups/rganapa/Sebastian/c0_venv/bin/activate
export UV_PYTHON_INSTALL_DIR=/data/backups/rganapa/Sebastian/c0_pyinst PATH=/usr/local/cuda-11.8/bin:$PATH TMPDIR=/data/backups/rganapa/Sebastian/tmp/c0 CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST="9.0" MAX_JOBS=4
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/ext/dbafusion
mkdir -p ../dbaf_lib
python setup.py build_ext -j4 > ../../logs/dbaf_build_full.log 2>&1
python setup.py install --install-lib=../dbaf_lib --single-version-externally-managed --record=/tmp/dbaf_rec.txt >> ../../logs/dbaf_build_full.log 2>&1
echo DBAF_BUILD_DONE >> ../../logs/dbaf_build_full.log
