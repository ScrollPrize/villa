include(FetchContent)

# libigl (igl::core) is provided by cmake/FetchLibigl.cmake, included from the
# top-level CMakeLists.

# PaStiX (Fortran + autotools + Scotch) has no practical Windows build. There
# flatboi factorizes with Eigen, on one thread.
if(WIN32)
    option(FLATBOI_USE_PASTIX "Factorize with PaStiX instead of Eigen" OFF)
else()
    option(FLATBOI_USE_PASTIX "Factorize with PaStiX instead of Eigen" ON)
endif()

if(FLATBOI_USE_PASTIX)
# PaStiX 6.x — the SPD solver SLIM uses inside slim.cpp. CHOLMOD plateaus at
# ~1.4× cores on SLIM-shaped sparse SPD systems; PaStiX's task scheduler hits
# 2.5–3× and runs ~8× faster end-to-end. Pulled via FetchContent because no
# distro currently packages PaStiX 6.
set(FLATBOI_PASTIX_TAG "v6.4.0" CACHE STRING "PaStiX tag to fetch")
if(FLATBOI_PASTIX_TAG STREQUAL "v6.4.0")
    # The official release includes spm and the recursive CMake submodules.
    # Use its verified HTTPS archive so unattended builds do not depend on
    # the Git server's availability. Keep the same solver version.
    FetchContent_Declare(pastix
        URL https://files.inria.fr/pastix/releases/v6/pastix-6.4.0.tar.gz
        URL_HASH SHA256=891d426188eed56c1075fb34d2d80132593a1536ffc05cf333567f68a4811e55
        TLS_VERIFY TRUE
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
else()
    FetchContent_Declare(pastix
        GIT_REPOSITORY https://gitlab.inria.fr/solverstack/pastix.git
        GIT_TAG        ${FLATBOI_PASTIX_TAG}
        GIT_SUBMODULES_RECURSE TRUE
    )
endif()
set(PASTIX_INT64           OFF CACHE BOOL "" FORCE)
set(PASTIX_WITH_PARSEC     OFF CACHE BOOL "" FORCE)
set(PASTIX_WITH_STARPU     OFF CACHE BOOL "" FORCE)
set(PASTIX_WITH_MPI        OFF CACHE BOOL "" FORCE)
set(PASTIX_WITH_CUDA       OFF CACHE BOOL "" FORCE)
set(PASTIX_WITH_FORTRAN    OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING          OFF CACHE BOOL "" FORCE)
# Build PaStiX as a static lib so flatboi doesn't need libpastix.so at runtime
# and so the static parent-tree archives don't have to be PIC. Scope to
# PaStiX's add_subdirectory; restore after so it doesn't leak to siblings.
set(_flatboi_saved_bsl "${BUILD_SHARED_LIBS}")
set(BUILD_SHARED_LIBS OFF)

FetchContent_GetProperties(pastix)
if(NOT pastix_POPULATED)
    FetchContent_Populate(pastix)

    # PaStiX's RulesPrecisions.cmake reads RP_${CMAKE_PROJECT_NAME}_*
    # variables to drive codegen.py. CMAKE_PROJECT_NAME is the top-level
    # project name (set once by the first project() call), which for us is
    # "VC3D" — PaStiX's internal `project(PASTIX)` from add_subdirectory()
    # does NOT change CMAKE_PROJECT_NAME, so we must set the cache vars
    # under "VC3D". Without RP_VC3D_DICTIONNARY codegen.py runs with
    # -D "" and fails:
    #   codegen.py: error: -D option requires 1 argument
    # and *_spm.h / precision-templated TUs never get generated.
    set(RP_${CMAKE_PROJECT_NAME}_DICTIONNARY
        "${pastix_SOURCE_DIR}/cmake_modules/local_subs.py"
        CACHE INTERNAL "")
    # flatboi only ever solves double-precision real systems
    # (Pastix6LLT<double>, SpmDouble). Restrict codegen to "d" so PaStiX
    # doesn't auto-generate and compile s/c/z variants of every
    # precision-templated TU.
    set(RP_${CMAKE_PROJECT_NAME}_PRECISIONS "d" CACHE INTERNAL "")
    set(PASTIX_PRECISIONS "d" CACHE STRING "" FORCE)
    set(SPM_PRECISIONS    "d" CACHE STRING "" FORCE)

    # PaStiX 6.4 upstream quirks when consumed as a subproject:
    # 1. Uses ${CMAKE_SOURCE_DIR} where it means ${CMAKE_CURRENT_SOURCE_DIR}.
    # 2. Adds test/, example/, wrappers/ unconditionally; we only want the
    #    libpastix/libspm libraries linked into flatboi. Bundled example
    #    binaries (analyze, compress, simple, ...) would otherwise land in
    #    the shared bin/ next to vc tools and get picked up by the
    #    Dockerfile's bulk copy.
    # Patch PaStiX's top-level CMakeLists.txt. We do this in CMake (rather
    # than calling sed) because BSD sed (macOS) and GNU sed disagree on the
    # syntax of `-i` with multiple `-e` scripts.
    file(READ "${pastix_SOURCE_DIR}/CMakeLists.txt" _pastix_top_cml)
    string(REPLACE "\${CMAKE_SOURCE_DIR}" "\${CMAKE_CURRENT_SOURCE_DIR}"
        _pastix_top_cml "${_pastix_top_cml}")
    foreach(_pat
        "add_subdirectory(test)"
        "add_subdirectory(example)"
        "add_subdirectory(wrappers)"
        "enable_testing()")
        string(REPLACE "${_pat}" "# stripped: ${_pat}" _pastix_top_cml "${_pastix_top_cml}")
    endforeach()
    file(WRITE "${pastix_SOURCE_DIR}/CMakeLists.txt" "${_pastix_top_cml}")

    # spm (the matrix description sublib) ships its own tests/, examples/,
    # and wrappers/ — same reasoning as above, only the library is needed.
    file(READ "${pastix_SOURCE_DIR}/spm/CMakeLists.txt" _pastix_spm_cml)
    foreach(_pat
        "add_subdirectory(tests)"
        "add_subdirectory(examples)"
        "add_subdirectory(wrappers)")
        string(REPLACE "${_pat}" "# stripped: ${_pat}" _pastix_spm_cml "${_pastix_spm_cml}")
    endforeach()
    file(WRITE "${pastix_SOURCE_DIR}/spm/CMakeLists.txt" "${_pastix_spm_cml}")
    add_subdirectory(${pastix_SOURCE_DIR} ${pastix_BINARY_DIR})
endif()

set(BUILD_SHARED_LIBS "${_flatboi_saved_bsl}")
unset(_flatboi_saved_bsl)
endif() # FLATBOI_USE_PASTIX

add_executable(flatboi flatboi.cpp)

# flatboi has no Qt sources; opt out of parent-inherited AUTOMOC/UIC/RCC so
# CMake doesn't scan the PaStiX headers we pull in via FetchContent.
set_target_properties(flatboi PROPERTIES
    AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)

# SLIM caches sparse assembly and symbolic analysis while the mesh topology is
# fixed.
target_compile_definitions(flatboi PRIVATE SLIM_CACHED)
target_link_libraries(flatboi PRIVATE igl::core OpenMP::OpenMP_CXX ${OpenCV_LIBS} vc_core vc_inpaint)
if(FLATBOI_USE_PASTIX)
    target_compile_definitions(flatboi PRIVATE PASTIX6)
    target_link_libraries(flatboi PRIVATE pastix spm)
endif()

option(FLATBOI_BUILD_SLIM_TESTS "Build SLIM assembly and cache regression checks" ${VC_TESTING})
if(FLATBOI_BUILD_SLIM_TESTS)
    if(VC_TESTING)
        enable_testing()
    endif()
    add_subdirectory(tests)
endif()
