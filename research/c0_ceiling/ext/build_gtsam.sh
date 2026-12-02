set -e
export TMPDIR=/data/backups/rganapa/Sebastian/tmp/c0
X=/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/ext
cd $X/boost_1_82_0
./bootstrap.sh --with-libraries=serialization,system,filesystem,thread,program_options,date_time,timer,chrono,regex >/dev/null
./b2 -j24 link=shared variant=release --prefix=$X/boost_inst install >/dev/null
echo BOOST2_DONE
. /data/backups/rganapa/Sebastian/c0_venv/bin/activate
cd $X/gtsam; mkdir -p build; cd build
export CMAKE_PREFIX_PATH="$X/eigen_inst"
cmake .. -DCMAKE_BUILD_TYPE=Release -DGTSAM_BUILD_PYTHON=1 -DGTSAM_PYTHON_VERSION=3.10 -DPYTHON_EXECUTABLE=$(which python) -DBOOST_ROOT=$X/boost_inst -DBoost_NO_SYSTEM_PATHS=ON -DGTSAM_USE_SYSTEM_EIGEN=ON -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_WITH_TBB=OFF -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF -DGTSAM_BUILD_UNSTABLE=ON -DEIGEN3_INCLUDE_DIR=$X/eigen_inst/include/eigen3 -DGTSAM_BUILD_DOCS=OFF 2>&1 | tail -15
make -j32 2>&1 | tail -5
make python-install 2>&1 | tail -5
echo GTSAM_DONE
