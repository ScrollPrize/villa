cmake_minimum_required(VERSION 3.22)
project(vc_object_store VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
if(APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path/../lib")
else()
    set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
option(VC_OBJECT_STORE_BUILD_ADAPTERS "Build native format adapters" ON)
option(VC_OBJECT_STORE_BUILD_LINKING "Build relationship detectors" ${VC_OBJECT_STORE_BUILD_ADAPTERS})
option(VC_OBJECT_STORE_BUILD_TOOLS "Build command-line tools" ON)
option(VC_OBJECT_STORE_BUILD_PYTHON "Build Python package" OFF)
option(VC_OBJECT_STORE_BUILD_TESTS "Build object-store C++ regression tests" ${PROJECT_IS_TOP_LEVEL})
option(VC_OBJECT_STORE_BUILD_BENCHMARKS "Build prepared-input storage diagnostics" OFF)
option(VC_OBJECT_STORE_SHARED "Build the runtime libraries as shared libraries" OFF)
option(VC_OBJECT_STORE_BUILD_SERVER "Build vc_object_server (Boost.Beast/Asio)" ON)
option(VC_OBJECT_STORE_WITH_LEMON "Build the LEMON min-cost-flow winding solver when liblemon-dev is installed" ON)
# CUDA: crossing-feature pooling (FiberCrossingStream) and the winding field solve; on where a CUDA compiler is found.
include(CheckLanguage)
check_language(CUDA)
set(_vc_object_store_cuda_default OFF)
if(CMAKE_CUDA_COMPILER AND VC_OBJECT_STORE_BUILD_LINKING)
    set(_vc_object_store_cuda_default ON)
endif()
option(VC_OBJECT_STORE_WITH_CUDA "Pool crossing features and solve the winding field on CUDA devices" ${_vc_object_store_cuda_default})
if(VC_OBJECT_STORE_WITH_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()
if(APPLE AND NOT DEFINED SQLite3_LIBRARY AND NOT DEFINED SQLite3_ROOT)
    # The system SQLite (/usr/lib/libsqlite3.dylib) cannot open a store
    # read-only once its -wal and -shm files are gone: a sealed store (the
    # spiral fit's track-crossing cache) or a copied .vcobj fails with
    # "unable to open database file". Prefer Homebrew's keg-only sqlite
    # (volume-cartographer/scripts/build_macos.sh installs the formula).
    find_program(VC_OBJECT_STORE_BREW brew)
    if(VC_OBJECT_STORE_BREW)
        execute_process(
            COMMAND "${VC_OBJECT_STORE_BREW}" --prefix sqlite
            OUTPUT_VARIABLE vc_object_store_sqlite_prefix
            OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET
            RESULT_VARIABLE vc_object_store_brew_result)
        if(vc_object_store_brew_result EQUAL 0
                AND EXISTS "${vc_object_store_sqlite_prefix}/include/sqlite3.h")
            list(PREPEND CMAKE_PREFIX_PATH "${vc_object_store_sqlite_prefix}")
        endif()
    endif()
endif()
find_package(SQLite3 3.37 REQUIRED)
if(APPLE AND SQLite3_LIBRARIES MATCHES "^/usr/lib/|/SDKs/")
    message(WARNING
        "vc_object_store links the system SQLite (${SQLite3_LIBRARIES}), which "
        "cannot open sealed or copied stores read-only. Install Homebrew's "
        "(brew install sqlite), then reconfigure with "
        "-U 'SQLite3_*' -DSQLite3_ROOT=\"$(brew --prefix sqlite)\", or for the "
        "Python package add --reinstall-package vc-object-store to your usual "
        "uv sync command.")
endif()
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(ZSTD REQUIRED IMPORTED_TARGET libzstd)
if(VC_OBJECT_STORE_BUILD_SERVER)
    # Beast and Asio are header-only; Boost.System has been since 1.69.
    find_package(Boost 1.74 CONFIG REQUIRED)
    find_package(Threads REQUIRED)
endif()
if(NOT TARGET zstd::libzstd)
    add_library(zstd::libzstd ALIAS PkgConfig::ZSTD)
endif()
if(VC_OBJECT_STORE_BUILD_ADAPTERS)
    find_package(OpenCV REQUIRED COMPONENTS core)
endif()
if(VC_OBJECT_STORE_WITH_LEMON)
    # Ubuntu's liblemon-dev ships lemonConfig.cmake (LEMON_INCLUDE_DIRS); the
    # solver uses LEMON's header-only algorithms, so only headers are needed.
    find_package(lemon CONFIG QUIET)
    if(NOT LEMON_INCLUDE_DIRS)
        find_path(LEMON_INCLUDE_DIRS lemon/network_simplex.h)
    endif()
    if(NOT LEMON_INCLUDE_DIRS OR NOT EXISTS "${LEMON_INCLUDE_DIRS}/lemon/network_simplex.h")
        # Not packaged everywhere (macOS, MSYS2): the library then builds without the solver, and asking for
        # it fails at run time with a message that names this option.
        message(WARNING "LEMON headers not found (liblemon-dev): building without the LEMON min-cost-flow winding solver")
        set(VC_OBJECT_STORE_WITH_LEMON OFF)
    endif()
endif()
set(VC_OBJECT_STORE_DETECTORS_OPENMP OFF)
if(VC_OBJECT_STORE_BUILD_LINKING)
    if(NOT VC_OBJECT_STORE_BUILD_ADAPTERS)
        message(FATAL_ERROR "Relationship detectors require adapters")
    endif()
    if((APPLE OR WIN32) AND VC_OBJECT_STORE_BUILD_PYTHON)
        # The Python module is imported next to torch, whose macOS wheels load
        # their own libomp.dylib (Windows wheels libiomp5md.dll); linking
        # Homebrew's or LLVM's libomp into it would put a second OpenMP runtime
        # in the process (OMP Error #15 at import). So the
        # module links a serial copy of the detectors (TrackCrossings.cpp has a
        # serial path; see src/CMakeLists.txt), and the native tools and the
        # server keep OpenMP when it is found. Apple's clang finds it with a
        # hint such as -DOpenMP_ROOT=$(brew --prefix libomp).
        find_package(OpenMP QUIET COMPONENTS CXX)
        if(OpenMP_CXX_FOUND)
            set(VC_OBJECT_STORE_DETECTORS_OPENMP ON)
        else()
            message(STATUS "vc_object_store: OpenMP not found, so vc_object_links and "
                           "vc_object_server find track crossings on one worker")
        endif()
    else()
        find_package(OpenMP REQUIRED)
        set(VC_OBJECT_STORE_DETECTORS_OPENMP ON)
    endif()
endif()
add_subdirectory(src)
if(VC_OBJECT_STORE_BUILD_BENCHMARKS)
    add_executable(vc_bench_fiber_graph_read benchmarks/fiber_graph_read.cpp)
    target_link_libraries(vc_bench_fiber_graph_read PRIVATE vc_objects)
    add_executable(vc_bench_prepared_import benchmarks/prepared_import.cpp)
    target_link_libraries(vc_bench_prepared_import PRIVATE vc_objects)
    target_include_directories(vc_bench_prepared_import PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
endif()
if(VC_OBJECT_STORE_BUILD_TOOLS OR VC_OBJECT_STORE_BUILD_TESTS)
    add_executable(vc_object_import_afv apps/vc_object_import_afv.cpp)
    target_link_libraries(vc_object_import_afv PRIVATE vc_objects ${CMAKE_DL_LIBS})
    target_include_directories(vc_object_import_afv PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    # A tests-only build (VC3D with VC_TESTING) builds the tool for the tests
    # but does not install it: such a build need not build it before packaging.
    if(VC_OBJECT_STORE_BUILD_TOOLS)
        install(TARGETS vc_object_import_afv RUNTIME DESTINATION bin)
    endif()
endif()
if(VC_OBJECT_STORE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests/cpp)
endif()
# Schema conversion is needed by every build that opens stores (VC3D included).
add_executable(vc_object_convert apps/vc_object_convert.cpp)
target_link_libraries(vc_object_convert PRIVATE vc_object_migration)
install(TARGETS vc_object_convert RUNTIME DESTINATION bin)
# Listing and dropping extension tables: needed wherever stores are kept.
add_executable(vc_object_extensions apps/vc_object_extensions.cpp)
target_link_libraries(vc_object_extensions PRIVATE vc_objects)
install(TARGETS vc_object_extensions RUNTIME DESTINATION bin)
add_executable(vc_object_sync apps/vc_object_sync.cpp)
target_link_libraries(vc_object_sync PRIVATE vc_objects)
install(TARGETS vc_object_sync RUNTIME DESTINATION bin)
if(VC_OBJECT_STORE_BUILD_TESTS)
    # Argument checks of the command-line tools (exit codes and messages).
    add_test(NAME object_store_sync_cli_usage COMMAND vc_object_sync)
    set_tests_properties(object_store_sync_cli_usage PROPERTIES WILL_FAIL TRUE)
    add_test(NAME object_store_sync_cli_missing_value
             COMMAND vc_object_sync a.vcobj b.vcobj --kind fiber --author --dry-run)
    set_tests_properties(object_store_sync_cli_missing_value PROPERTIES
                         PASS_REGULAR_EXPRESSION "--author needs a value, not --dry-run")
endif()
if(VC_OBJECT_STORE_BUILD_SERVER)
    add_executable(vc_object_server_app apps/vc_object_server.cpp)
    set_target_properties(vc_object_server_app PROPERTIES OUTPUT_NAME vc_object_server)
    target_link_libraries(vc_object_server_app PRIVATE vc_object_server)
    install(TARGETS vc_object_server_app RUNTIME DESTINATION bin)
    if(VC_OBJECT_STORE_BUILD_TESTS)
        foreach(value 0 x 99999999999999999999)
            add_test(NAME object_store_server_max_command_mib_${value}
                     COMMAND vc_object_server_app missing.vcobj --max-command-mib ${value})
            set_tests_properties(object_store_server_max_command_mib_${value} PROPERTIES
                                 PASS_REGULAR_EXPRESSION "--max-command-mib must be a positive whole number of MiB")
        endforeach()
    endif()
endif()
if(VC_OBJECT_STORE_BUILD_TOOLS)
    if(NOT VC_OBJECT_STORE_BUILD_ADAPTERS)
        message(FATAL_ERROR "Tools require adapters")
    endif()
    add_executable(vc_object_ingest apps/vc_object_ingest.cpp)
    add_executable(vc_object_export apps/vc_object_export.cpp)
    target_link_libraries(vc_object_ingest PRIVATE vc_object_geometry)
    target_link_libraries(vc_object_export PRIVATE vc_object_geometry)
    install(TARGETS vc_object_ingest vc_object_export RUNTIME DESTINATION bin)
    if(VC_OBJECT_STORE_BUILD_LINKING)
        add_executable(vc_object_links_cli apps/vc_object_links.cpp)
        set_target_properties(vc_object_links_cli PROPERTIES OUTPUT_NAME vc_object_links)
        target_link_libraries(vc_object_links_cli PRIVATE vc_object_links nlohmann_json::nlohmann_json)
        install(TARGETS vc_object_links_cli RUNTIME DESTINATION bin)
    endif()
endif()
if(VC_OBJECT_STORE_BUILD_PYTHON)
    if(NOT VC_OBJECT_STORE_BUILD_LINKING)
        message(FATAL_ERROR "Python package requires relationship detectors")
    endif()
    add_subdirectory(python)
endif()
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(_vc_store_targets vc_geometry vc_objects)
if(VC_OBJECT_STORE_BUILD_ADAPTERS)
    list(APPEND _vc_store_targets vc_object_geometry vc_object_formats vc_resident_geometry)
endif()
if(VC_OBJECT_STORE_BUILD_LINKING)
    list(APPEND _vc_store_targets vc_object_links vc_track_crossings)
endif()
if(VC_OBJECT_STORE_BUILD_SERVER)
    list(APPEND _vc_store_targets vc_object_server)
endif()
if(VC_OBJECT_STORE_WITH_LEMON)
    list(APPEND _vc_store_targets vc_winding_lemon)
endif()
if(VC_OBJECT_STORE_WITH_CUDA)
    list(APPEND _vc_store_targets vc_winding_field_cuda)
endif()
install(TARGETS ${_vc_store_targets} EXPORT vc_object_storeTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT vc_object_storeTargets NAMESPACE vc_object_store:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vc_object_store)
configure_package_config_file(cmake/vc_object_storeConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/vc_object_storeConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vc_object_store)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/vc_object_storeConfig.cmake" DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vc_object_store)
