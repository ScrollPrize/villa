find_package(Threads REQUIRED)
find_package(CURL 7.65 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(BLOSC REQUIRED IMPORTED_TARGET blosc)
# On Windows, Blosc2's own CMake package is used when it is installed. MSYS2's blosc2 3.9
# pkg-config file defines no prefix to relocate, so pkgconf reports its include directory
# as the MSYS path /ucrt64/include, which a native Windows CMake cannot open.
set(VC_READER_BLOSC2_CMAKE_PACKAGE OFF)
if(WIN32)
    find_package(Blosc2 CONFIG QUIET)
    if(TARGET Blosc2::blosc2_shared)
        # Static-only installs define a placeholder shared target with no exported configurations.
        get_target_property(_vc_reader_blosc2_configs Blosc2::blosc2_shared IMPORTED_CONFIGURATIONS)
        if(_vc_reader_blosc2_configs AND Blosc2_VERSION VERSION_GREATER_EQUAL 2.13)
            set(VC_READER_BLOSC2_CMAKE_PACKAGE ON)
        endif()
    endif()
endif()
if(VC_READER_BLOSC2_CMAKE_PACKAGE)
    set(_vc_reader_blosc2 Blosc2::blosc2_shared)
else()
    pkg_check_modules(BLOSC2 REQUIRED IMPORTED_TARGET blosc2>=2.13)
    set(_vc_reader_blosc2 PkgConfig::BLOSC2)
endif()
pkg_check_modules(ZSTD REQUIRED IMPORTED_TARGET libzstd)
pkg_check_modules(LZ4 REQUIRED IMPORTED_TARGET liblz4)
find_package(SQLite3 3.24 REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(ZLIB REQUIRED)
find_package(TIFF REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
# The vc-delta3d version the reader encodes with is stated in the stores it writes (vcr::zarr::delta3dVersion()):
# an installed package's version, else the fetched source's own project() version; unknown ("") when an embedding
# build brings its own target.
set(VC_READER_DELTA3D_VERSION "")
if(NOT TARGET vc_delta3d::vc_delta3d)
    find_package(vc_delta3d 0.3.2 CONFIG QUIET)
    if(vc_delta3d_FOUND)
        set(VC_READER_DELTA3D_VERSION "${vc_delta3d_VERSION}")
    endif()
endif()
if(NOT TARGET vc_delta3d::vc_delta3d)
    include(FetchContent)
    set(VC_DELTA3D_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
    set(VC_DELTA3D_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(VC_DELTA3D_INSTALL_CPP ON CACHE BOOL "" FORCE)
    FetchContent_Declare(vc_delta3d
        GIT_REPOSITORY https://github.com/ScrollPrize/vc-delta3d.git
        GIT_TAG v0.3.2)
    include("${CMAKE_CURRENT_LIST_DIR}/FetchDelta3D.cmake")
    vc_fetch_delta3d()
    FetchContent_GetProperties(vc_delta3d SOURCE_DIR _vc_delta3d_source)
    file(STRINGS "${_vc_delta3d_source}/CMakeLists.txt" _vc_delta3d_project REGEX "^project\\(vc_delta3d VERSION [0-9.]+")
    string(REGEX REPLACE ".*VERSION ([0-9.]+).*" "\\1" VC_READER_DELTA3D_VERSION "${_vc_delta3d_project}")
endif()
if(TARGET vc_delta3d)
    set_target_properties(vc_delta3d PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
# Embedding builds (the object store's Python module) link the reader statically so
# the module carries no shared library of its own to install. So do builds for the
# Microsoft linker by default: its DLLs export only annotated symbols, and the reader has none.
set(_vc_reader_shared_default ON)
if(MSVC)
    set(_vc_reader_shared_default OFF)
endif()
option(VC_READER_SHARED_READER "Build the native reader as a shared library" ${_vc_reader_shared_default})
if(VC_READER_SHARED_READER)
    add_library(vc_reader_native SHARED)
else()
    add_library(vc_reader_native STATIC)
endif()
target_sources(vc_reader_native PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/decoder_context.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/cache.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/projection/mask.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/projection/transfer.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/sampling/resident.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/display/display.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/display/slab.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/native_reader.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/pathfinding/pathfinding.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/composite/reduce.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/computed.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/grid/grid.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/grid/view.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/sources/aligned_reader.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/sources/caches.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/sources/image_file.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/sources/image_write.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/sources/image_encode.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/sources/resolution.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/sources/source_reader.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/sources/surface_reader.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/tifxyz/tifxyz.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/zarr/meta.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/zarr/access.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/zarr/layers.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/zarr/open.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/zarr/pyramid.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/zarr/source_documents.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/zarr/store.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/zarr/store_metadata.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/zarr/writer.cpp")
target_compile_definitions(vc_reader_native PRIVATE "VC_READER_DELTA3D_VERSION=\"${VC_READER_DELTA3D_VERSION}\"")
# CPU and CUDA composites evaluate the same unfused float32 formulas (the kernels
# build with --fmad=false). Every translation unit holding a copy of the shared inline
# surface math (grid/points.hpp) is unfused too: the linker keeps any one copy, and a
# fused one (an FMA-capable -march) moves nearest-voxel ties.
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/../src/cpp/display/display.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/display/slab.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/composite/reduce.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/projection/mask.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/projection/transfer.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/grid/grid.cpp" PROPERTIES
    COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>")
add_library(vc_reader::reader ALIAS vc_reader_native)
set_target_properties(vc_reader_native PROPERTIES POSITION_INDEPENDENT_CODE ON EXPORT_NAME reader)
target_compile_features(vc_reader_native PUBLIC cxx_std_20)
target_include_directories(vc_reader_native PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(vc_reader_native PUBLIC vc_reader::thinning vc_reader::headers CURL::libcurl PkgConfig::BLOSC ${_vc_reader_blosc2} PkgConfig::ZSTD PkgConfig::LZ4
    SQLite::SQLite3 vc_delta3d::vc_delta3d ZLIB::ZLIB vc_reader::volcomp vc_reader::sftp Threads::Threads nlohmann_json::nlohmann_json
    PRIVATE vc_reader::catalog TIFF::TIFF PNG::PNG JPEG::JPEG)


if(VC_READER_ENABLE_CUDA)
    add_library(vc_reader_reader_cuda STATIC
        src/cpp/sampling/kernels.cu src/cpp/reader_cuda/kernels.cu src/cpp/aligned/kernels.cu src/cpp/projection/kernels.cu
        src/cpp/sheet_normal/kernels.cu src/cpp/geometry/kernels.cu src/cpp/composite/kernels.cu
        src/cpp/grid/kernels.cu src/cpp/pathfinding/kernels.cu src/cpp/display/kernels.cu)
    add_library(vc_reader::reader_cuda ALIAS vc_reader_reader_cuda)
    set_target_properties(vc_reader_reader_cuda PROPERTIES EXPORT_NAME reader_cuda
        POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    # Separate float32 rounding preserves geometric ties and filter agreement.
    set_source_files_properties(src/cpp/projection/kernels.cu src/cpp/sheet_normal/kernels.cu
        src/cpp/geometry/kernels.cu src/cpp/composite/kernels.cu src/cpp/grid/kernels.cu src/cpp/display/kernels.cu
        PROPERTIES COMPILE_OPTIONS "--fmad=false;$<$<CXX_COMPILER_ID:GNU,Clang>:-Xcompiler=-ffp-contract=off>")
    target_compile_definitions(vc_reader_reader_cuda PUBLIC VC_READER_CUDA=1)
    target_link_libraries(vc_reader_reader_cuda PUBLIC vc_reader::headers CUDA::cudart)
    target_link_libraries(vc_reader_native PUBLIC vc_reader::reader_cuda)
endif()

# The C API (include/vc_reader/vc_reader_c.h): a render engine for frontends in any
# language. Only its vcr_* functions are exported.
option(VC_READER_BUILD_C_API "Build libvc_reader_c, the C API" ON)
if(VC_READER_BUILD_C_API)
    add_library(vc_reader_c SHARED "${CMAKE_CURRENT_LIST_DIR}/../src/cpp/c_api/c_api.cpp")
    add_library(vc_reader::c ALIAS vc_reader_c)
    set_target_properties(vc_reader_c PROPERTIES EXPORT_NAME c CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    target_link_libraries(vc_reader_c PUBLIC vc_reader::headers PRIVATE vc_reader::reader)
endif()
