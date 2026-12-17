# In-tree minimal doctest replacement (vc_test.hpp). The doctest single-header
# was the heaviest include in the test build (~350s across the suite); ours is
# tiny. The doctest_compat/ shim keeps `#include <doctest/doctest.h>` working,
# and vc_test.hpp provides the doctest API subset the tests use.
add_library(doctest::doctest INTERFACE IMPORTED)
set_target_properties(doctest::doctest PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES
        "${CMAKE_CURRENT_SOURCE_DIR};${CMAKE_CURRENT_SOURCE_DIR}/doctest_compat")

find_package(Qt6 REQUIRED COMPONENTS Concurrent Core Gui Test Widgets)

# Dedicated PCH carrier for the test suite. Keep this STATIC and separate from
# production targets so tests can add test-only headers without bloating the
# common production PCH.
if(VC_USE_PCH)
    add_library(vc_test_pch STATIC vc_test_pch_dummy.cpp)
    set_target_properties(vc_test_pch PROPERTIES
        AUTOMOC OFF AUTOUIC OFF AUTORCC OFF
        POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(vc_test_pch PRIVATE vc_core)
    target_precompile_headers(vc_test_pch PRIVATE ${VC_PCH_HEADERS})
endif()

# vc_add_test(NAME ... [SOURCES ...] [LIBS ...] [INCLUDES ...] [DEFS ...])
#
# Wraps the add_executable / target_link_libraries / add_test trio. SOURCES
# defaults to <name>.cpp, LIBS to "doctest::doctest vc_core" (pass LIBS to
# override, e.g. Qt tests). Appends misc/sanitizer_config.cpp when any *San is
# enabled so __tsan_default_suppressions et al. are present in the test exe
# itself — otherwise the suppressions only land in the canary/VC3D and never
# fire for the real tests. VC_TEST_FIXTURES_DIR is baked into every exe.
function(vc_add_test)
    cmake_parse_arguments(T "" "NAME" "SOURCES;LIBS;INCLUDES;DEFS" ${ARGN})
    if(NOT T_NAME)
        message(FATAL_ERROR "vc_add_test: NAME is required")
    endif()
    if(NOT T_SOURCES)
        set(T_SOURCES ${T_NAME}.cpp)
    endif()
    if(NOT DEFINED T_LIBS)
        set(T_LIBS doctest::doctest vc_core)
    endif()
    if(VC_ENABLE_ASAN OR VC_ENABLE_UBSAN OR VC_ENABLE_TSAN OR VC_ENABLE_LSAN
       OR VC_ENABLE_TYSAN OR VC_ENABLE_NSAN)
        list(APPEND T_SOURCES "${CMAKE_SOURCE_DIR}/misc/sanitizer_config.cpp")
    endif()
    add_executable(${T_NAME} ${T_SOURCES})
    if(T_LIBS)
        target_link_libraries(${T_NAME} PRIVATE ${T_LIBS})
    endif()
    if(VC_USE_PCH AND T_LIBS AND "vc_core" IN_LIST T_LIBS)
        target_precompile_headers(${T_NAME} REUSE_FROM vc_test_pch)
    endif()
    if(T_INCLUDES)
        target_include_directories(${T_NAME} PRIVATE ${T_INCLUDES})
    endif()
    target_compile_definitions(${T_NAME} PRIVATE
        VC_TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
    if(T_DEFS)
        target_compile_definitions(${T_NAME} PRIVATE ${T_DEFS})
    endif()
    add_test(NAME ${T_NAME} COMMAND ${T_NAME})
    vc_register_test_target(${T_NAME})
    vc_register_ctest(${T_NAME} ${T_NAME})
endfunction()



vc_add_test(NAME test_fiber_view LIBS doctest::doctest vc_fiber_view)
vc_add_test(NAME test_fiber_constraint_geometry LIBS doctest::doctest vc_object_store::vc_object_geometry)

vc_add_test(NAME test_omp_thread_point_collection)

# Repeated pool construction/destruction; hung on Windows before the
# destructor held the pool mutex around request_stop() (#1686).
vc_add_test(NAME test_thread_pool_lifecycle)

vc_add_test(NAME test_surface_area_units)


vc_add_test(NAME test_segmentation_autosave_state
    LIBS doctest::doctest
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_volumetric_compositor
    SOURCES test_volumetric_compositor.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/VolumetricCompositor.cpp
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

qt6_wrap_cpp(ink_detection_overlay_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/InkDetectionOverlayController.hpp)
qt6_wrap_cpp(viewer_overlay_base_ink_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/ViewerOverlayControllerBase.hpp)
qt6_wrap_cpp(viewer_manager_overlay_test_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/ViewerManager.hpp)
qt6_wrap_cpp(cstate_ink_detection_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/CState.hpp
             ${PROJECT_SOURCE_DIR}/apps/VC3D/PointCollectionSync.hpp
             ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionDrafts.hpp)
qt6_wrap_cpp(vccollection_ink_detection_moc ${PROJECT_SOURCE_DIR}/core/include/vc/ui/VCCollection.hpp)
qt6_wrap_cpp(surface_catalog_ink_detection_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/SurfaceCatalog.hpp)
vc_add_test(NAME test_ink_detection_overlay
    SOURCES test_ink_detection_overlay.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/Colormaps.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/InkDetectionOverlayController.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/ViewerOverlayControllerBase.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataResourceSelection.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/SurfaceCatalog.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/CState.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenedVolumes.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/PointCollectionSync.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionDrafts.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/COutlinedTextItem.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.cpp
            ${PROJECT_SOURCE_DIR}/core/src/VCCollection.cpp
            test_viewer_manager_stub.cpp
            ${ink_detection_overlay_moc}
            ${viewer_overlay_base_ink_moc}
            ${viewer_manager_overlay_test_moc}
            ${cstate_ink_detection_moc}
            ${vccollection_ink_detection_moc}
            ${surface_catalog_ink_detection_moc}
    LIBS opencv_imgcodecs vc_object_store::vc_objects vc_object_store::vc_object_geometry doctest::doctest Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Test vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D
    DEFS VC_TESTING)

qt6_wrap_cpp(ink_preview_client_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/InkPreviewClient.hpp)
qt6_wrap_cpp(ink_preview_overlay_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/InkPreviewOverlayController.hpp
             ${PROJECT_SOURCE_DIR}/apps/VC3D/viewer_controls/panels/ViewerInkDetectionPanel.hpp
             ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/LabeledControlRow.hpp)
vc_add_test(NAME test_ink_preview_client
    SOURCES test_ink_preview_client.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/InkPreviewClient.cpp
            ${ink_preview_client_moc}
    LIBS doctest::doctest Qt6::Core Qt6::Network vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)
vc_add_test(NAME test_ink_preview_overlay
    SOURCES test_ink_preview_overlay.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/Colormaps.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/InkPreviewClient.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/InkPreviewOverlayController.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/InkDetectionOverlayController.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/ViewerOverlayControllerBase.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/viewer_controls/panels/ViewerInkDetectionPanel.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/LabeledControlRow.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataResourceSelection.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/SurfaceCatalog.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/CState.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenedVolumes.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/PointCollectionSync.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionDrafts.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/COutlinedTextItem.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.cpp
            ${PROJECT_SOURCE_DIR}/core/src/VCCollection.cpp
            test_viewer_manager_stub.cpp
            ${ink_preview_client_moc}
            ${ink_preview_overlay_moc}
            ${ink_detection_overlay_moc}
            ${viewer_overlay_base_ink_moc}
            ${viewer_manager_overlay_test_moc}
            ${cstate_ink_detection_moc}
            ${vccollection_ink_detection_moc}
            ${surface_catalog_ink_detection_moc}
    LIBS opencv_imgcodecs vc_object_store::vc_objects vc_object_store::vc_object_geometry doctest::doctest Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Network Qt6::Concurrent vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D
    DEFS VC_TESTING)
set_tests_properties(test_ink_preview_overlay PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
# One round trip against the ink preview server INK_PREVIEW_TEST_SERVER names;
# skipped (exit 77) when it is unset or no server answers there.
add_test(NAME test_ink_preview_client_server COMMAND test_ink_preview_client --server)
add_test(NAME test_ink_preview_overlay_server COMMAND test_ink_preview_overlay --server)
set_tests_properties(test_ink_preview_client_server PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(test_ink_preview_overlay_server PROPERTIES
    SKIP_RETURN_CODE 77 ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
vc_register_ctest(test_ink_preview_client_server test_ink_preview_client)
vc_register_ctest(test_ink_preview_overlay_server test_ink_preview_overlay)

qt6_wrap_cpp(viewer_overlay_base_surface_primitives_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/ViewerOverlayControllerBase.hpp)
qt6_wrap_cpp(points_overlay_surface_primitives_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/PointsOverlayController.hpp)
qt6_wrap_cpp(vccollection_surface_primitives_moc ${PROJECT_SOURCE_DIR}/core/include/vc/ui/VCCollection.hpp)
vc_add_test(NAME test_viewer_overlay_surface_primitives
    SOURCES test_viewer_overlay_surface_primitives.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/ViewerOverlayControllerBase.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/PointsOverlayController.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/OverlayBatchItem.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/COutlinedTextItem.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.cpp
            ${PROJECT_SOURCE_DIR}/core/src/VCCollection.cpp
            test_viewer_manager_stub.cpp
            ${viewer_overlay_base_surface_primitives_moc}
            ${points_overlay_surface_primitives_moc}
            ${vccollection_surface_primitives_moc}
            ${viewer_manager_overlay_test_moc}
    LIBS Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Test vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_line_annotation_context_menu
    SOURCES test_line_annotation_context_menu.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.cpp
    LIBS Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Test vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_scale_bar_units
    SOURCES test_scale_bar_units.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.hpp
    LIBS doctest::doctest Qt6::Core Qt6::Gui Qt6::Widgets vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

qt6_wrap_cpp(cfiber_widget_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/CFiberWidget.hpp)
vc_add_test(NAME test_fiber_widget
    SOURCES test_fiber_widget.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/CFiberWidget.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberNameDisplay.cpp
            ${cfiber_widget_moc}
    LIBS Qt6::Core Qt6::Gui Qt6::Widgets vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_fiber_trace_review
    SOURCES test_fiber_trace_review.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationFiberSegments.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationFiberSegments.hpp
    LIBS doctest::doctest vc_core vc_lasagna vc_fiber_tracer
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

qt6_wrap_cpp(lasagna_service_manager_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/LasagnaServiceManager.hpp)
qt6_wrap_cpp(lasagna_batch_window_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/LasagnaBatchWindow.hpp)
vc_add_test(NAME test_lasagna_batch_window
    SOURCES test_lasagna_batch_window.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LasagnaBatchWindow.cpp
            test_lasagna_service_manager_stub.cpp
            ${lasagna_batch_window_moc}
            ${lasagna_service_manager_moc}
    LIBS Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Test vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

qt6_wrap_cpp(segmentation_lasagna_panel_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/segmentation/panels/SegmentationLasagnaPanel.hpp)
qt6_wrap_cpp(collapsible_settings_group_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/CollapsibleSettingsGroup.hpp)
qt6_wrap_cpp(cstate_lasagna_panel_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/CState.hpp
             ${PROJECT_SOURCE_DIR}/apps/VC3D/PointCollectionSync.hpp
             ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionDrafts.hpp)
qt6_wrap_cpp(vccollection_lasagna_panel_moc ${PROJECT_SOURCE_DIR}/core/include/vc/ui/VCCollection.hpp)
qt6_wrap_cpp(surface_catalog_lasagna_panel_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/SurfaceCatalog.hpp)
vc_add_test(NAME test_segmentation_lasagna_panel_ui
    SOURCES test_segmentation_lasagna_panel_ui.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/segmentation/panels/SegmentationLasagnaPanel.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LasagnaBatchWindow.cpp
            test_lasagna_service_manager_stub.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/CollapsibleSettingsGroup.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/CState.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenedVolumes.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/PointCollectionSync.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionDrafts.cpp
            ${PROJECT_SOURCE_DIR}/core/src/VCCollection.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/SurfaceCatalog.cpp
            ${segmentation_lasagna_panel_moc}
            ${lasagna_batch_window_moc}
            ${lasagna_service_manager_moc}
            ${collapsible_settings_group_moc}
            ${cstate_lasagna_panel_moc}
            ${vccollection_lasagna_panel_moc}
            ${surface_catalog_lasagna_panel_moc}
    LIBS vc_object_store::vc_objects vc_object_store::vc_object_geometry Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Concurrent Qt6::Test vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D
    DEFS VC_TEST_DISABLE_LASAGNA_DISCOVERY VC_TEST_DISABLE_LASAGNA_DIALOGS)

qt6_wrap_cpp(spiral_config_profile_editor_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/SpiralConfigProfileEditor.hpp)
qt6_wrap_cpp(spiral_descriptions_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/SpiralDescriptions.hpp)
vc_add_test(NAME test_spiral_config_profile_editor
    SOURCES test_spiral_config_profile_editor.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/SpiralConfigProfileEditor.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/CollapsibleSettingsGroup.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/SpiralDescriptions.cpp
            ${spiral_config_profile_editor_moc}
            ${spiral_descriptions_moc}
            ${collapsible_settings_group_moc}
    LIBS Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Test vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

qt6_wrap_cpp(line_annotation_vccollection_moc ${PROJECT_SOURCE_DIR}/core/include/vc/ui/VCCollection.hpp)
qt6_wrap_cpp(line_annotation_cstate_moc ${PROJECT_SOURCE_DIR}/apps/VC3D/CState.hpp
             ${PROJECT_SOURCE_DIR}/apps/VC3D/PointCollectionSync.hpp
             ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionDrafts.hpp)
vc_add_test(NAME test_line_annotation_link_validation
    SOURCES test_line_annotation_link_validation.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberLineGeometry.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberLineGeometry.hpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationFiberSegments.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationFiberSegments.hpp
    LIBS doctest::doctest Qt6::Core vc_core vc_lasagna vc_fiber_tracer
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_line_annotation_structural_edits
    SOURCES test_line_annotation_structural_edits.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberLineGeometry.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberLineGeometry.hpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationFiberSegments.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationFiberSegments.hpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationStructuralEdits.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationStructuralEdits.hpp
    LIBS doctest::doctest Qt6::Core vc_core vc_lasagna vc_fiber_tracer
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_line_annotation_generated_views
    SOURCES test_line_annotation_generated_views.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationFiberSegments.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationFiberSegments.hpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/CState.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenedVolumes.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/CState.hpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/PointCollectionSync.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionDrafts.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/PointCollectionSync.hpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionDrafts.hpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberLineGeometry.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberLineGeometry.hpp
            ${PROJECT_SOURCE_DIR}/core/src/VCCollection.cpp
            ${line_annotation_vccollection_moc}
            ${line_annotation_cstate_moc}
    LIBS vc_object_store::vc_objects vc_object_store::vc_object_geometry doctest::doctest Qt6::Core vc_core vc_lasagna vc_fiber_tracer
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_fiber_line_geometry
    SOURCES test_fiber_line_geometry.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberLineGeometry.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberLineGeometry.hpp
    LIBS doctest::doctest vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_lasagna_maxflow_graph LIBS doctest::doctest vc_lasagna)
vc_add_test(NAME test_fiber_trace3d
    LIBS doctest::doctest vc_fiber_tracer
    DEFS VC_TESTING)
vc_add_test(NAME test_fiber_anchors LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_json LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_trace_winding_bp LIBS doctest::doctest vc_fiber_tracer)

# The native constraint-store regression shares the app's import adapter.
# Register it after the common test-target helpers are available.
if(TARGET test_fiber_normal_publication)
    add_test(NAME test_fiber_normal_publication COMMAND test_fiber_normal_publication)
    vc_register_test_target(test_fiber_normal_publication)
    vc_register_ctest(test_fiber_normal_publication test_fiber_normal_publication)
endif()
vc_add_test(NAME test_lasagna_normal_alignment LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_prediction_channels LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_reference_replay_benchmark LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_replay_metric LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_embedding_scoring LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_width_scoring LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_reverse_consistency LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_reference_replay_core LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_chunk_trace LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_case_queue LIBS doctest::doctest vc_fiber_tracer)
set_tests_properties(test_fiber_case_queue PROPERTIES TIMEOUT 30)
vc_add_test(NAME test_fiberlet_storage LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiberlet_crop_trace LIBS doctest::doctest vc_fiber_tracer)
vc_add_test(NAME test_fiber_replay_visualization LIBS doctest::doctest vc_fiber_tracer opencv_imgcodecs)
target_compile_definitions(test_fiber_replay_visualization PRIVATE VC_TESTING)
vc_add_test(NAME test_fiberlet_paths LIBS doctest::doctest vc_fiber_tracer opencv_imgcodecs DEFS VC_TESTING)
if(TARGET test_fiberlet_paths AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # The inline optimized/reference kernels assert bitwise operation-order
    # equality. Do not let the compiler contract just one expression into FMA.
    # This affects the comparison harness only, not production code.
    target_compile_options(test_fiberlet_paths PRIVATE -ffp-contract=off)
endif()

# Qt-free data/IO layer.
vc_add_test(NAME test_point_collections)

# VCCollection shim: verify the on*() hooks still emit Qt signals. Needs the
# shim TU + its MOC (it isn't built into a lib anymore).
qt6_wrap_cpp(vccollection_test_moc ${PROJECT_SOURCE_DIR}/core/include/vc/ui/VCCollection.hpp)
vc_add_test(NAME test_vccollection_signals
    SOURCES test_vccollection_signals.cpp
            ${PROJECT_SOURCE_DIR}/core/src/VCCollection.cpp
            ${vccollection_test_moc}
    LIBS doctest::doctest vc_core Qt6::Core Qt6::Test)

qt6_wrap_cpp(point_collection_widget_moc
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CPointCollectionWidget.hpp
    ${PROJECT_SOURCE_DIR}/core/include/vc/ui/VCCollection.hpp)
vc_add_test(NAME test_point_collection_widget
    SOURCES test_point_collection_widget.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/CPointCollectionWidget.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.cpp
            ${PROJECT_SOURCE_DIR}/core/src/VCCollection.cpp
            ${point_collection_widget_moc}
    LIBS Qt6::Core Qt6::Gui Qt6::Widgets vc_core
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_quadsurface_save_roundtrip)

vc_add_test(NAME test_post_process SOURCES test_post_process.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/DisplayPalette.cpp ${PROJECT_SOURCE_DIR}/apps/VC3D/Colormaps.cpp
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_surface_meshing)
vc_add_test(NAME test_mesh_scale_convention)
vc_add_test(NAME test_inpaint_surface LIBS doctest::doctest vc_inpaint)

# These spawn the built command-line tools, so they only exist in
# configurations that build the apps -- the test shards configure with
# VC_BUILD_APPS=OFF and apps/ returns before the tool targets are created.
if(VC_BUILD_APPS)
    vc_add_test(NAME test_ngrids_zarr_output LIBS doctest::doctest vc_core Qt6::Core)
    add_dependencies(test_ngrids_zarr_output vc_ngrids)
    set_tests_properties(test_ngrids_zarr_output PROPERTIES
        ENVIRONMENT "VC_NGRIDS_BIN=$<TARGET_FILE:vc_ngrids>"
        TIMEOUT 180)

    # Spawns vc_gen_umbilicus and vc_ngrids on a loopback store with range reads.
    if(NOT WIN32)  # fork() and POSIX sockets
        vc_add_test(NAME test_ngrid_tools_publish)
        add_dependencies(test_ngrid_tools_publish vc_gen_umbilicus vc_ngrids)
        set_tests_properties(test_ngrid_tools_publish PROPERTIES
            ENVIRONMENT "VC_GEN_UMBILICUS_BIN=$<TARGET_FILE:vc_gen_umbilicus>;VC_NGRIDS_BIN=$<TARGET_FILE:vc_ngrids>"
            TIMEOUT 180)
    endif()

    # Spawns the built vc_grow_seg_from_seed on a synthetic sheet in store mode.
    vc_add_test(NAME test_grow_seg_store_mode LIBS doctest::doctest vc_core vc_tracer vc_object_store::vc_object_geometry)
    add_dependencies(test_grow_seg_store_mode vc_grow_seg_from_seed)
    set_tests_properties(test_grow_seg_store_mode PROPERTIES
        ENVIRONMENT "VC_GROW_SEG_FROM_SEED_BIN=$<TARGET_FILE:vc_grow_seg_from_seed>")

    # Outputs of the mesh tools (OBJ export, OBJ rasterization)
    # on small fixed inputs.
    vc_add_test(NAME test_mesh_tool_outputs)
    add_dependencies(test_mesh_tool_outputs vc_tifxyz2obj vc_obj2tifxyz vc_obj2tifxyz_legacy)
    set_tests_properties(test_mesh_tool_outputs PROPERTIES
        ENVIRONMENT "VC_TIFXYZ2OBJ_BIN=$<TARGET_FILE:vc_tifxyz2obj>;VC_OBJ2TIFXYZ_BIN=$<TARGET_FILE:vc_obj2tifxyz>;VC_OBJ2TIFXYZ_LEGACY_BIN=$<TARGET_FILE:vc_obj2tifxyz_legacy>")

    # Store modes of the command-line tools, compared with their tifxyz modes.
    vc_add_test(NAME test_tool_store_modes)
    if(TARGET flatboi)
        add_dependencies(test_tool_store_modes flatboi)
    endif()
    add_dependencies(test_tool_store_modes vc_tifxyz2obj vc_render_tifxyz vc_obj2tifxyz vc_obj2tifxyz_legacy   vc_objrefine  vc_grow_seg_from_segments)
    set_tests_properties(test_tool_store_modes PROPERTIES
        ENVIRONMENT "$<$<TARGET_EXISTS:flatboi>:VC_FLATBOI_BIN=$<TARGET_FILE:flatboi>;>VC_TIFXYZ2OBJ_BIN=$<TARGET_FILE:vc_tifxyz2obj>;VC_RENDER_TIFXYZ_BIN=$<TARGET_FILE:vc_render_tifxyz>;VC_OBJ2TIFXYZ_BIN=$<TARGET_FILE:vc_obj2tifxyz>;VC_OBJ2TIFXYZ_LEGACY_BIN=$<TARGET_FILE:vc_obj2tifxyz_legacy>;VC_OBJREFINE_BIN=$<TARGET_FILE:vc_objrefine>;VC_GROW_SEG_FROM_SEGMENTS_BIN=$<TARGET_FILE:vc_grow_seg_from_segments>")
endif()

# Sanitizer canaries: one exe, one subcommand per sanitizer. Each canary
# triggers a violation that the matching sanitizer must report; ctest
# expects the abort and matches the report text via PASS_REGULAR_EXPRESSION.
# A miss (sanitizer not actually instrumenting) makes the canary exit 0,
# which fails the test — that's the whole point.
set(_canary_srcs sanitizer_canary.cpp)
if(VC_ENABLE_ASAN OR VC_ENABLE_UBSAN OR VC_ENABLE_TSAN OR VC_ENABLE_LSAN
   OR VC_ENABLE_TYSAN OR VC_ENABLE_NSAN)
    list(APPEND _canary_srcs "${CMAKE_SOURCE_DIR}/misc/sanitizer_config.cpp")
endif()
add_executable(sanitizer_canary ${_canary_srcs})
set_target_properties(sanitizer_canary PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
vc_register_test_target(sanitizer_canary)

# ctest: PASS_REGULAR_EXPRESSION must match in stdout/stderr for the test
# to pass. The canary aborts via the sanitizer runtime on success, or
# `exit(1)`s on the fall-through (sanitizer not actually instrumenting), so
# both the regex and a non-zero exit are required for a meaningful signal.
# Regexes are tight — generic substrings like "runtime error" can be emitted
# by unrelated failures and would mask a regression.
function(_add_canary name arg regex)
    add_test(NAME ${name} COMMAND sanitizer_canary ${arg})
    vc_register_ctest(${name} sanitizer_canary)
    set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${regex}")
endfunction()

if(VC_ENABLE_ASAN)
    _add_canary(sanitizer_canary_asan  asan  "AddressSanitizer: heap-buffer-overflow")
endif()
if(VC_ENABLE_UBSAN)
    _add_canary(sanitizer_canary_ubsan ubsan "runtime error: signed integer overflow")
endif()
if(VC_ENABLE_TSAN)
    _add_canary(sanitizer_canary_tsan  tsan  "ThreadSanitizer: data race")
endif()
if(VC_ENABLE_TYSAN)
    _add_canary(sanitizer_canary_tysan tysan "TypeSanitizer: type-aliasing-violation")
endif()
if(VC_ENABLE_NSAN)
    _add_canary(sanitizer_canary_nsan  nsan  "NumericalStabilitySanitizer: inconsistent")
endif()

vc_add_test(NAME test_gridstore)

vc_add_test(NAME test_gridstore_branches)

vc_add_test(NAME test_gridstore_malformed)

# Range reads are POSIX-only (RemoteGridFile throws on Windows, where slices
# are read whole).
if(NOT WIN32)
    vc_add_test(NAME test_remote_grid_file)
endif()

vc_add_test(NAME test_normalgridtools)

# Live S3: PHerc 0139 catalog/object-store identity. Soft-skips when offline;
# VC_TEST_REQUIRE_NETWORK=1 turns that into a failure.
vc_add_test(NAME test_volume_live_s3
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)
set_property(TEST test_volume_live_s3 APPEND PROPERTY LABELS network)

vc_add_test(NAME test_normal_grid_volume)
vc_add_test(NAME test_normal_grid_stream)
vc_add_test(NAME test_normal_grid_generate)

vc_add_test(NAME test_normal_constraint_grid_change
    SOURCES test_normal_constraint_grid_change.cpp
            normal_constraint_grid_change_fixture.cpp
    LIBS doctest::doctest vc_core Ceres::ceres)
set_tests_properties(test_normal_constraint_grid_change PROPERTIES TIMEOUT 30)

vc_add_test(NAME test_surface_query_set)




vc_add_test(NAME test_geometry)

vc_add_test(NAME test_point_index)

vc_add_test(NAME test_plane_surface)


vc_add_test(NAME test_quadsurface_basics)
vc_add_test(NAME test_render_canvas)

vc_add_test(NAME test_load_json)

vc_add_test(NAME test_lasagna_manifest LIBS doctest::doctest vc_lasagna)
vc_add_test(NAME test_lasagna_project_volumes LIBS doctest::doctest vc_lasagna)
# Live S3: a published Lasagna array cached whole as a directory Zarr.
vc_add_test(NAME test_lasagna_cache_live_s3 LIBS doctest::doctest vc_lasagna)
set_property(TEST test_lasagna_cache_live_s3 APPEND PROPERTY LABELS network)

vc_add_test(NAME test_open_data_manifest
    SOURCES test_open_data_manifest.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataResourceSelection.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataLasagna.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataLasagna.hpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataResourceSelection.hpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataSampleProject.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataSampleProject.hpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataNormalGrids.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataNormalGrids.hpp
    LIBS doctest::doctest Qt6::Core vc_core vc_lasagna vc_object_store::vc_objects vc_object_store::vc_object_geometry
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_lasagna_line_optimizer LIBS doctest::doctest vc_lasagna Ceres::ceres)

vc_add_test(NAME test_lasagna_line_view_surfaces LIBS doctest::doctest vc_lasagna)

vc_add_test(NAME test_lasagna_normal_sampler LIBS doctest::doctest vc_lasagna)
vc_add_test(NAME test_volume_caches LIBS doctest::doctest vc_lasagna)

vc_add_test(NAME test_lasagna_activity LIBS doctest::doctest vc_lasagna)

# The Python bindings' tests, when the project's virtual environment has what they need
# (`uv sync --group test`).
if(EXISTS "${PROJECT_SOURCE_DIR}/.venv/bin/python" AND TARGET vc_fiber_trace)
    vc_register_test_target(vc_fiber_trace)
    add_test(NAME vc_python_tests
        COMMAND "${PROJECT_SOURCE_DIR}/.venv/bin/python" -m pytest
            "${PROJECT_SOURCE_DIR}/python/tests" "${PROJECT_SOURCE_DIR}/python/test_fiberlets_cli.py"
            "--vc-build-python=${PROJECT_BINARY_DIR}/python" -q -p no:cacheprovider
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
    set_tests_properties(vc_python_tests PROPERTIES TIMEOUT 300)
    vc_register_ctest(vc_python_tests vc_fiber_trace)
endif()

if(TARGET vc_gen_normalgrids)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    vc_register_test_target(vc_gen_normalgrids)
    add_test(NAME test_normal_grid_threshold_resume
        COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/test_normal_grid_threshold_resume.py"
            $<TARGET_FILE:vc_gen_normalgrids>)
    set_tests_properties(test_normal_grid_threshold_resume PROPERTIES
        LABELS network SKIP_RETURN_CODE 77 TIMEOUT 300)
    vc_register_ctest(test_normal_grid_threshold_resume vc_gen_normalgrids)
endif()

if(TARGET vc_render_tifxyz)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    vc_register_test_target(vc_render_tifxyz)
    add_test(NAME test_render_tifxyz_logging
        COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/test_render_tifxyz_logging.py"
            $<TARGET_FILE:vc_render_tifxyz>)
    set_tests_properties(test_render_tifxyz_logging PROPERTIES TIMEOUT 90)
    vc_register_ctest(test_render_tifxyz_logging vc_render_tifxyz)
    add_test(NAME test_render_tifxyz_normals
        COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/test_render_tifxyz_normals.py"
            $<TARGET_FILE:vc_render_tifxyz>)
    set_tests_properties(test_render_tifxyz_normals PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 90)
    vc_register_ctest(test_render_tifxyz_normals vc_render_tifxyz)
    vc_add_test(NAME test_render_zarr_output)
    add_dependencies(test_render_zarr_output vc_render_tifxyz)
    set_tests_properties(test_render_zarr_output PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "VC_RENDER_TIFXYZ_BIN=$<TARGET_FILE:vc_render_tifxyz>")
    vc_add_test(NAME test_render_layers)
    add_dependencies(test_render_layers vc_render_tifxyz)
    set_tests_properties(test_render_layers PROPERTIES
        TIMEOUT 180
        ENVIRONMENT "VC_RENDER_TIFXYZ_BIN=$<TARGET_FILE:vc_render_tifxyz>")
endif()

vc_add_test(NAME test_fiber_side_strip_intersections LIBS doctest::doctest vc_fiber_tracer)

vc_add_test(NAME test_remote_url)
vc_add_test(NAME test_loopback_http_server)
vc_add_test(NAME test_http_handle_pool)
vc_add_test(NAME test_remote_cache_settings)

vc_add_test(NAME test_logging)

vc_add_test(NAME test_plane_surface_branches)

vc_add_test(NAME test_quadsurface_more)


vc_add_test(NAME test_umbilicus)

vc_add_test(NAME test_colormaps SOURCES test_colormaps.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Colormaps.cpp INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)

vc_add_test(NAME test_quadsurface_io LIBS doctest::doctest vc_core opencv_imgcodecs)

vc_add_test(NAME test_quadsurface_pointto)
vc_add_test(NAME test_surface_losses LIBS doctest::doctest vc_core Ceres::ceres)

vc_add_test(NAME test_quadsurface_snapshot)

vc_add_test(NAME test_quadsurface_save_paths)

vc_add_test(NAME test_growth_config
    LIBS doctest::doctest vc_tracer
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/..)

vc_add_test(NAME test_growpatch_straight_loss
    LIBS doctest::doctest opencv_core OpenMP::OpenMP_CXX
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/..)

vc_add_test(NAME test_growth_helpers
    LIBS doctest::doctest vc_tracer
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/..)

vc_add_test(NAME test_surf_tracker_data
    LIBS doctest::doctest vc_tracer
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/..)

vc_add_test(NAME test_sparse_chunk_spool)

vc_add_test(NAME test_neural_tracer_connection LIBS doctest::doctest vc_tracer)

vc_add_test(NAME test_quadsurface_final)

vc_add_test(NAME test_quadsurface_components)

vc_add_test(NAME test_remote_cache_policy_first_open)

vc_add_test(NAME test_volume_local)

vc_add_test(NAME test_volume_pkg)
vc_add_test(NAME test_opened_volumes
    SOURCES test_opened_volumes.cpp ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenedVolumes.cpp)
vc_add_test(NAME test_viewer_sampling
    SOURCES test_viewer_sampling.cpp ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenedVolumes.cpp
            ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/ViewerSampling.cpp
    INCLUDES ${PROJECT_SOURCE_DIR}/apps/VC3D)



# Real PHerc 0172 segments committed under core/test/data/segments/.
vc_add_test(NAME test_quadsurface_fixtures)

vc_add_test(NAME test_volume_pkg_full)

vc_add_test(NAME test_load_quad_from_tifxyz)


vc_add_test(NAME test_quadsurface_extras)
vc_add_test(NAME test_quadsurface_store)

vc_add_test(NAME test_volume_pkg_more)

vc_add_test(NAME test_seed_anchor LIBS doctest::doctest Ceres::ceres
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/../include")

vc_add_test(NAME test_sheet_seed)
vc_add_test(NAME test_foldbridge_walk)

vc_add_test(NAME test_merger_sheet_lock LIBS doctest::doctest vc_tracer)
