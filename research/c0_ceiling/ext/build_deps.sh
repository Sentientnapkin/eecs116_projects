set -e
export TMPDIR=/data/backups/rganapa/Sebastian/tmp/c0
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/ext
[ -d eigen ] || git clone -q --depth 1 --branch 3.4.0 https://gitlab.com/libeigen/eigen.git eigen
[ -d opencv_src ] || git clone -q --depth 1 --branch 4.8.0 https://github.com/opencv/opencv.git opencv_src
mkdir -p opencv_build && cd opencv_build
cmake ../opencv_src -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PWD/../opencv_inst -DBUILD_LIST=core,imgproc,imgcodecs,features2d,calib3d,flann -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DWITH_CUDA=OFF -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_FFMPEG=OFF -DWITH_GTK=OFF -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_PROTOBUF=OFF -DWITH_PROTOBUF=OFF
make -j40 install
echo OPENCV_DONE
