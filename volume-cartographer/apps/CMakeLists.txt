if(VC_BUILD_FIBERLETS OR VC_BUILD_APPS OR VC_BUILD_PYTHON)
    add_executable(vc_cache_root src/vc_cache_root.cpp)
    target_link_libraries(vc_cache_root PRIVATE vc_core)
    add_executable(vc_fiber_trace_metric src/vc_fiber_trace_metric.cpp src/FiberTraceEvaluationCli.cpp)
    target_link_libraries(vc_fiber_trace_metric PRIVATE vc_fiber_tracer vc_lasagna)
    add_executable(vc_fiber_bake_annotations src/vc_fiber_bake_annotations.cpp)
    target_link_libraries(vc_fiber_bake_annotations PRIVATE vc_fiber_tracer vc_lasagna)
    add_executable(vc_fiber_constraints src/vc_fiber_constraints.cpp
        src/FiberConstraintExtraction.cpp src/FiberConstraintDatabase.cpp src/FiberConstraintChunks.cpp src/FiberConstraintStripNormals.cpp src/FiberGeometryStageBenchmark.cpp)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    target_link_libraries(vc_fiber_constraints PRIVATE vc_fiber_tracer vc_lasagna vc_object_store::vc_objects OpenSSL::Crypto)
    add_executable(vc_fiber_sign src/vc_fiber_sign.cpp)
    target_link_libraries(vc_fiber_sign PRIVATE vc_fiber_tracer vc_object_store::vc_objects nlohmann_json::nlohmann_json)
    # Fold labelling: slices to paint fold traces on, the crossing connector cache, and fold planes fitted to the traces
    # (dinovol/dinovol_2/folds/README.md).
    find_package(TIFF REQUIRED)
    add_executable(vc_fold_slices src/vc_fold_slices.cpp)
    target_link_libraries(vc_fold_slices PRIVATE vc_fiber_tracer vc_object_store::vc_objects vc_reader::reader
        nlohmann_json::nlohmann_json opencv_core opencv_imgproc opencv_imgcodecs TIFF::TIFF OpenMP::OpenMP_CXX)
    add_executable(vc_fold_crossing_cache src/vc_fold_crossing_cache.cpp)
    target_link_libraries(vc_fold_crossing_cache PRIVATE vc_fiber_tracer vc_object_store::vc_objects vc_reader::reader
        opencv_core opencv_imgproc TIFF::TIFF)
    if(Ceres_VERSION VERSION_GREATER_EQUAL 2.1)  # manifolds (SphereManifold)
        add_executable(vc_fold_planes src/vc_fold_planes.cpp)
        target_link_libraries(vc_fold_planes PRIVATE vc_fiber_tracer vc_object_store::vc_objects vc_reader::reader
            nlohmann_json::nlohmann_json opencv_core opencv_imgproc opencv_imgcodecs TIFF::TIFF Ceres::ceres OpenMP::OpenMP_CXX)
    else()
        message(STATUS "vc_fold_planes is not built: it needs Ceres >= 2.1, found ${Ceres_VERSION}")
    endif()
    add_executable(vc_scaffold_solve src/vc_scaffold_solve.cpp)
    target_link_libraries(vc_scaffold_solve PRIVATE vc_fiber_graph_solve nlohmann_json::nlohmann_json)
    add_executable(vc_winding_surface src/vc_winding_surface.cpp)
    target_link_libraries(vc_winding_surface PRIVATE vc_fiber_tracer vc_object_store::vc_objects vc_object_store::vc_geometry
        vc_reader::reader nlohmann_json::nlohmann_json)
    add_executable(vc_fiber_cache src/vc_fiber_cache.cpp)
    target_link_libraries(vc_fiber_cache PRIVATE vc_fiber_graph_solve nlohmann_json::nlohmann_json)
    add_executable(vc_winding_unwrap src/vc_winding_unwrap.cpp)
    target_link_libraries(vc_winding_unwrap PRIVATE vc_object_store::vc_objects vc_object_store::vc_geometry
        vc_reader::reader nlohmann_json::nlohmann_json)
    add_executable(vc_winding_stitch src/vc_winding_stitch.cpp)
    target_link_libraries(vc_winding_stitch PRIVATE vc_object_store::vc_objects vc_object_store::vc_geometry
        vc_reader::reader nlohmann_json::nlohmann_json)
    add_executable(vc_tifxyz_half_thickness src/vc_tifxyz_half_thickness.cpp)
    target_link_libraries(vc_tifxyz_half_thickness PRIVATE vc_object_store::vc_objects vc_object_store::vc_geometry vc_reader::reader nlohmann_json::nlohmann_json)
    add_executable(vc_winding_map src/vc_winding_map.cpp)
    target_link_libraries(vc_winding_map PRIVATE vc_object_store::vc_objects vc_object_store::vc_geometry
        vc_reader::reader nlohmann_json::nlohmann_json opencv_core opencv_imgcodecs opencv_imgproc)
    add_executable(vc_fiber_surface_contacts src/vc_fiber_surface_contacts.cpp)
    target_link_libraries(vc_fiber_surface_contacts PRIVATE vc_fiber_tracer vc_lasagna vc_object_store::vc_objects
        vc_object_store::vc_resident_geometry nlohmann_json::nlohmann_json)
    add_executable(vc_fiber_neighbours src/vc_fiber_neighbours.cpp)
    target_link_libraries(vc_fiber_neighbours PRIVATE vc_fiber_tracer vc_object_store::vc_objects vc_reader::reader nlohmann_json::nlohmann_json)
    add_executable(vc_winding_handedness src/vc_winding_handedness.cpp)
    target_link_libraries(vc_winding_handedness PRIVATE vc_object_store::vc_objects vc_reader::catalog nlohmann_json::nlohmann_json)
    add_executable(bench_fiber_projection EXCLUDE_FROM_ALL src/bench_fiber_projection.cpp)
    target_link_libraries(bench_fiber_projection PRIVATE vc_fiber_tracer vc_object_store::vc_objects)
    add_executable(test_fiber_normal_publication EXCLUDE_FROM_ALL
        src/test_fiber_normal_publication.cpp src/FiberConstraintDatabase.cpp src/FiberConstraintChunks.cpp src/FiberConstraintStripNormals.cpp)
    target_link_libraries(test_fiber_normal_publication PRIVATE vc_fiber_tracer vc_lasagna vc_object_store::vc_objects)
    # Wheel libraries live at its root, immediately above bin/.
    if(VC_BUILD_PYTHON AND NOT VC_BUILD_APPS)
        if(APPLE)
            set(_vc_headless_rpath "@loader_path/..")
        elseif(NOT WIN32)
            set(_vc_headless_rpath "$ORIGIN/..")
        endif()
        set_target_properties(vc_fiber_bake_annotations vc_fiber_cache vc_winding_map vc_winding_unwrap vc_winding_stitch vc_fiber_constraints vc_fiber_neighbours vc_fiber_sign vc_fiber_surface_contacts vc_scaffold_solve vc_winding_handedness vc_winding_surface
            vc_fiber_trace_metric vc_cache_root
            PROPERTIES INSTALL_RPATH "${_vc_headless_rpath}")
    endif()
    install(TARGETS vc_fiber_bake_annotations vc_fiber_cache vc_winding_map vc_winding_unwrap vc_winding_stitch vc_fiber_constraints vc_fiber_neighbours vc_fiber_sign vc_fiber_surface_contacts vc_scaffold_solve vc_winding_handedness vc_winding_surface
        vc_fiber_trace_metric vc_cache_root
        RUNTIME DESTINATION bin COMPONENT vc_runtime)
endif()

if(VC_BUILD_FIBERLETS)
    add_executable(vc_fiberlets src/vc_fiberlets.cpp)
    target_link_libraries(vc_fiberlets PRIVATE vc_fiber_tracer vc_lasagna)
    target_compile_definitions(vc_fiberlets PRIVATE
        VC_FIBERLET_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
        VC_FIBERLET_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
        VC_FIBERLET_BUILD_CONFIG="$<CONFIG>")
    if(VC_BUILD_PYTHON AND NOT VC_BUILD_APPS)
        if(APPLE)
            set_target_properties(vc_fiberlets PROPERTIES INSTALL_RPATH "@loader_path/../..")
        elseif(NOT WIN32)
            set_target_properties(vc_fiberlets PROPERTIES INSTALL_RPATH "$ORIGIN/../..")
        endif()
    elseif(NOT VC_BUILD_APPS)
        install(TARGETS vc_fiberlets RUNTIME DESTINATION bin COMPONENT vc_runtime)
    endif()
endif()

if(NOT VC_BUILD_APPS)
    return()
endif()

############
# GUI Apps #
############
add_subdirectory(VC3D)

#################
# CMD Line Apps #
#################

add_executable(vc_render_tifxyz src/vc_render_tifxyz.cpp)
target_link_libraries(vc_render_tifxyz vc_core Boost::program_options)

add_executable(vc_snap_surface src/vc_snap_surface.cpp)
target_link_libraries(vc_snap_surface vc_core Boost::program_options OpenMP::OpenMP_CXX)

add_executable(vc_objrefine src/ObjAlphaCompRefinement.cpp)
target_link_libraries(vc_objrefine vc_core)

add_executable(vc_grow_seg_from_seed src/vc_grow_seg_from_seed.cpp)
target_link_libraries(vc_grow_seg_from_seed vc_core vc_tracer Boost::program_options)

add_executable(vc_grow_seg_from_segments src/vc_grow_seg_from_segments.cpp)
target_link_libraries(vc_grow_seg_from_segments vc_core vc_tracer Boost::program_options)

add_executable(vc_tifxyz2obj src/vc_tifxyz2obj.cpp)
target_link_libraries(vc_tifxyz2obj vc_core vc_inpaint opencv_imgproc)

add_executable(vc_obj2tifxyz src/vc_obj2tifxyz.cpp)
target_link_libraries(vc_obj2tifxyz vc_core)

add_executable(vc_obj2tifxyz_legacy src/vc_obj2tifxyz_legacy.cpp)
target_link_libraries(vc_obj2tifxyz_legacy vc_core)





add_executable(vc_gen_normalgrids src/vc_gen_normalgrids.cpp)
target_link_libraries(vc_gen_normalgrids vc_core Boost::program_options opencv_core opencv_imgproc OpenMP::OpenMP_CXX)

# Estimate an umbilicus from a NormalGridVolume
add_executable(vc_gen_umbilicus src/vc_gen_umbilicus.cpp)
target_link_libraries(vc_gen_umbilicus vc_core Boost::program_options opencv_core)

# Read / visualize NormalGridVolume
add_executable(vc_ngrids src/vc_ngrids.cpp)
target_link_libraries(vc_ngrids vc_core Boost::program_options opencv_core Ceres::ceres OpenMP::OpenMP_CXX)

add_executable(vc_thinning src/vc_thinning.cpp)
target_link_libraries(vc_thinning vc_core vc_reader::thinning)

# Stable compile-coverage entry point for CI. Keep every command-line
# executable here so the CLI shard cannot silently omit a newly added tool.
set(VC_CLI_TARGETS
    vc_render_tifxyz vc_snap_surface vc_objrefine vc_grow_seg_from_seed
    vc_grow_seg_from_segments vc_tifxyz2obj vc_obj2tifxyz
    vc_obj2tifxyz_legacy
    vc_fiber_trace_metric vc_cache_root vc_fiber_bake_annotations vc_fiber_cache vc_winding_map vc_winding_unwrap vc_winding_stitch vc_fiber_constraints
    vc_fiber_neighbours vc_fiber_sign vc_fiber_surface_contacts vc_scaffold_solve vc_winding_handedness vc_winding_surface
    vc_fold_slices vc_fold_crossing_cache vc_tifxyz_half_thickness

    vc_gen_normalgrids vc_gen_umbilicus vc_ngrids
    vc_thinning)
if(TARGET vc_fold_planes)
    list(APPEND VC_CLI_TARGETS vc_fold_planes)
endif()
if(VC_BUILD_FIBERLETS)
    list(APPEND VC_CLI_TARGETS vc_fiberlets)
endif()
get_property(_vc_apps_directory_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
list(FILTER _vc_apps_directory_targets INCLUDE REGEX "^vc_")
set(_vc_expected_cli_targets ${VC_CLI_TARGETS})
list(SORT _vc_apps_directory_targets)
list(SORT _vc_expected_cli_targets)
if(NOT _vc_apps_directory_targets STREQUAL _vc_expected_cli_targets)
    message(FATAL_ERROR
        "VC_CLI_TARGETS must contain every CLI executable.\n"
        "Actual: ${_vc_apps_directory_targets}\n"
        "Registered: ${_vc_expected_cli_targets}")
endif()
add_custom_target(vc_cli_all DEPENDS ${VC_CLI_TARGETS})

# Reuse the neutral common PCH on the CLI apps that link vc_core.
if(VC_USE_PCH)
    foreach(_app
        vc_render_tifxyz vc_snap_surface vc_objrefine vc_grow_seg_from_seed
        vc_grow_seg_from_segments vc_tifxyz2obj vc_obj2tifxyz
        vc_obj2tifxyz_legacy
        vc_fiber_trace_metric

        vc_gen_normalgrids vc_gen_umbilicus vc_ngrids
        vc_thinning

    )
        target_precompile_headers(${_app} REUSE_FROM vc_common_pch)
    endforeach()
endif()
