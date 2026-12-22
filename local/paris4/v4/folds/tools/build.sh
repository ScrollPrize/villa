#!/usr/bin/env bash
# Builds the fold tools against local/build-vc: ./build.sh [tool...] (default all). foldslices: labelling slices; foldplanes: fold planes from painted traces; crosscache: crossing connectors cache.
set -e;cd $(dirname $0);W=/home/hendrik/villa_super/features/wgraph-lemon;B=$W/local/build-vc
SP=$W/.venv/lib/python3.14/site-packages/blosc2
INC="-I$W/volume-cartographer/core/include -I$W/vc_object_store/include -I$W/vc_reader/include -I$B/reader/include -I$W/vc_reader/third_party/volcomp -I$W/local/build-store/_deps/vc_delta3d-src/include -isystem $W/local/deps/json/include -isystem /usr/include/opencv4 -isystem $W/local/concurrentqueue/include -isystem $W/local/deps/tiff/include -isystem $SP/include"
RP="-Wl,-rpath,$W/local/deps/ceres-ss/lib:$B/core:$B/reader:$B/object_store/src:$W/local/deps/tiff/lib:$SP/lib"
STORE="core/libvc_fiber_tracer.so core/libvc_lasagna.so object_store/src/libvc_objects.a object_store/src/libvc_resident_geometry.a core/libvc_core.so object_store/src/libvc_objects.a object_store/src/libvc_resident_geometry.a object_store/src/libvc_object_formats.a object_store/src/libvc_geometry.a reader/libvc_reader_catalog.a object_store/src/libvc_winding_lemon.a reader/libvc_reader_native.so reader/libvc_reader_sftp.a _deps/vc_delta3d-build/libvc_delta3d.a reader/third_party/volcomp/libvc_reader_volcomp.a reader/libvc_reader_thinning.a"
CER=$W/local/deps/ceres-ss  # Ceres 2.2 with SuiteSparse (foldplanes; built from local/deps/src/ceres-solver-2.2.0)
build(){ /usr/bin/g++-13 $INC -isystem $CER/include -isystem /usr/include/eigen3 -std=gnu++23 -march=x86-64-v3 -O2 -fopenmp -Wno-psabi -o $1 $1.cpp $RP "${@:2}" -lgomp -lpthread; }
for t in ${@:-foldslices foldplanes}; do case $t in
  *) build $t $(for l in $STORE;do echo $B/$l;done) /usr/lib/x86_64-linux-gnu/libopencv_core.so /usr/lib/x86_64-linux-gnu/libopencv_imgproc.so /usr/lib/x86_64-linux-gnu/libopencv_imgcodecs.so /usr/lib/x86_64-linux-gnu/libopencv_calib3d.so $W/local/deps/tiff/lib/libtiff.so -lcurl -lz -lsqlite3 -lblosc $SP/lib/libblosc2.so -lzstd -llz4 -lcrypto $([ $t = foldplanes ] && echo "$CER/lib/libceres.so -lglog");;
esac; done
