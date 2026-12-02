. /data/backups/rganapa/Sebastian/c0_venv/bin/activate
export UV_PYTHON_INSTALL_DIR=/data/backups/rganapa/Sebastian/c0_pyinst PATH=/usr/local/cuda-11.8/bin:$PATH TMPDIR=/data/backups/rganapa/Sebastian/tmp/c0 CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST="9.0" MAX_JOBS=16
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/ext/dpvo
UV_CACHE_DIR=/tmp/uvc uv pip install --no-build-isolation . > ../../logs/dpvo_build_full.log 2>&1
echo DPVO_BUILD_DONE
