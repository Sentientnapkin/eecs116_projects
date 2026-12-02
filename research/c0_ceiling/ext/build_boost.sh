set -e
export TMPDIR=/data/backups/rganapa/Sebastian/tmp/c0
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/ext
[ -f boost.tgz ] || curl -sL -o boost.tgz https://archives.boost.io/release/1.82.0/source/boost_1_82_0.tar.gz
[ -d boost_1_82_0 ] || tar xzf boost.tgz
cd boost_1_82_0; ./bootstrap.sh --with-libraries=serialization >/dev/null
./b2 -j20 link=shared variant=release --prefix=$PWD/../boost_inst install >/dev/null
echo BOOST_DONE
