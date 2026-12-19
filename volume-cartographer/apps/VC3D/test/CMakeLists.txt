find_package(Qt6 REQUIRED COMPONENTS Concurrent Core Network Test Widgets)

add_executable(test_plugin_manifest test_plugin_manifest.cpp
    ../plugins/PluginManifest.cpp ../plugins/PluginManifest.hpp)
target_include_directories(test_plugin_manifest PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_plugin_manifest PRIVATE Qt6::Core)
add_test(NAME plugin_manifest COMMAND test_plugin_manifest)
vc_register_test_target(test_plugin_manifest)
vc_register_ctest(plugin_manifest test_plugin_manifest)

add_executable(test_project_store_counts test_project_store_counts.cpp)
set_target_properties(test_project_store_counts PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_project_store_counts PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_project_store_counts PRIVATE vc_core Qt6::Concurrent Qt6::Test)
add_test(NAME project_store_counts COMMAND test_project_store_counts)
set_tests_properties(project_store_counts PROPERTIES TIMEOUT 30)
vc_register_test_target(test_project_store_counts)
vc_register_ctest(project_store_counts test_project_store_counts)

add_executable(test_manual_add_extend test_manual_add_extend.cpp
    ../segmentation/SurfaceGridEdit.cpp
    ../segmentation/tools/AutoExtend.cpp
    ../segmentation/tools/ManualAddTool.cpp
    ../segmentation/tools/ThinPlateSpline3d.cpp)
set_target_properties(test_manual_add_extend PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_manual_add_extend PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_manual_add_extend PRIVATE Qt6::Core Qt6::Test vc_core)
add_test(NAME manual_add_extend COMMAND test_manual_add_extend)
vc_register_test_target(test_manual_add_extend)
vc_register_ctest(manual_add_extend test_manual_add_extend)

add_executable(test_volume_path_labels test_volume_path_labels.cpp
    ../elements/VolumeSelector.cpp ../elements/VolumeSelector.hpp)
set_target_properties(test_volume_path_labels PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_volume_path_labels PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_volume_path_labels PRIVATE Qt6::Widgets Qt6::Test)
add_test(NAME volume_path_labels COMMAND test_volume_path_labels)
set_tests_properties(volume_path_labels PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
vc_register_test_target(test_volume_path_labels)
vc_register_ctest(volume_path_labels test_volume_path_labels)

add_executable(test_catalog_project_dialog
    test_catalog_project_dialog.cpp
    ../OpenDataCatalogWindow.cpp
    ../OpenDataResourceSelection.cpp
    ../OpenDataSampleProject.cpp
    ../OpenDataLasagna.cpp
    ../OpenDataNormalGrids.cpp)
set_target_properties(test_catalog_project_dialog PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_catalog_project_dialog PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D ${PROJECT_SOURCE_DIR}/core/test)
target_link_libraries(test_catalog_project_dialog PRIVATE
    Qt6::Core Qt6::Widgets Qt6::Test Qt6::Concurrent Qt6::Network
    vc_core vc_lasagna vc_object_store::vc_objects vc_object_store::vc_object_geometry)
add_test(NAME catalog_project_dialog COMMAND test_catalog_project_dialog)
vc_register_test_target(test_catalog_project_dialog)
vc_register_ctest(catalog_project_dialog test_catalog_project_dialog)
set_tests_properties(catalog_project_dialog PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen" TIMEOUT 30)

add_executable(test_status_message_history
    test_status_message_history.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/StatusMessageHistory.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/StatusMessageHistory.hpp)

set_target_properties(test_status_message_history PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_status_message_history PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_status_message_history PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Test
    Qt6::Widgets)

add_test(NAME status_message_history COMMAND test_status_message_history)
vc_register_test_target(test_status_message_history)
vc_register_ctest(status_message_history test_status_message_history)
set_tests_properties(status_message_history PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

add_executable(test_settings_filter
    test_settings_filter.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SettingsFilter.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SettingsFilter.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/VCSettings.ui)
# The test also filters the real VCSettings.ui form.
set_target_properties(test_settings_filter PROPERTIES
    AUTOMOC ON AUTOUIC ON AUTORCC OFF
    AUTOUIC_SEARCH_PATHS ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_include_directories(test_settings_filter PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_settings_filter PRIVATE
    Qt6::Core Qt6::Gui Qt6::Test Qt6::Widgets)
add_test(NAME settings_filter COMMAND test_settings_filter)
vc_register_test_target(test_settings_filter)
vc_register_ctest(settings_filter test_settings_filter)
set_tests_properties(settings_filter PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

add_executable(test_line_annotation_coordinate_scale
    test_line_annotation_coordinate_scale.cpp)

set_target_properties(test_line_annotation_coordinate_scale PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_line_annotation_coordinate_scale PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_line_annotation_coordinate_scale PRIVATE
    vc_lasagna
    Qt6::Core
    Qt6::Test)

add_test(NAME line_annotation_coordinate_scale
    COMMAND test_line_annotation_coordinate_scale)
vc_register_test_target(test_line_annotation_coordinate_scale)
vc_register_ctest(line_annotation_coordinate_scale
    test_line_annotation_coordinate_scale)

add_executable(test_command_catalog
    test_command_catalog.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandCatalog.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandCatalog.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/StatusDockPanelHost.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/StatusDockPanelHost.hpp)
set_target_properties(test_command_catalog PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_command_catalog PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)
# StatusDockPanelHost reads the VC3D settings through vc_core.
target_link_libraries(test_command_catalog PRIVATE
    vc_core Qt6::Core Qt6::Gui Qt6::Test Qt6::Widgets)
add_test(NAME command_catalog COMMAND test_command_catalog)
vc_register_test_target(test_command_catalog)
vc_register_ctest(command_catalog test_command_catalog)
set_tests_properties(command_catalog PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

add_executable(test_command_palette
    test_command_palette.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandPalette.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandPalette.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandCatalog.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandCatalog.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.hpp)
set_target_properties(test_command_palette PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
# VCSettings.hpp includes a vc_core header.
target_include_directories(test_command_palette PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D
    ${PROJECT_SOURCE_DIR}/core/include)
target_link_libraries(test_command_palette PRIVATE
    vc_core Qt6::Core Qt6::Gui Qt6::Test Qt6::Widgets)
add_test(NAME command_palette COMMAND test_command_palette)
vc_register_test_target(test_command_palette)
vc_register_ctest(command_palette test_command_palette)
set_tests_properties(command_palette PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

# The File > Stores commands in the command catalog and the palette.
add_executable(test_store_commands
    test_store_commands.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/StoreCommands.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/StoreCommands.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandPalette.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandPalette.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandCatalog.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandCatalog.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.hpp)
set_target_properties(test_store_commands PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
# CommandPalette.cpp includes VCSettings.hpp, which includes a vc_core header.
target_include_directories(test_store_commands PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D
    ${PROJECT_SOURCE_DIR}/core/include)
target_link_libraries(test_store_commands PRIVATE
    vc_core Qt6::Core Qt6::Gui Qt6::Test Qt6::Widgets)
add_test(NAME store_commands COMMAND test_store_commands)
vc_register_test_target(test_store_commands)
vc_register_ctest(store_commands test_store_commands)
set_tests_properties(store_commands PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

add_executable(test_surface_rotation_transform
    test_surface_rotation_transform.cpp)

target_include_directories(test_surface_rotation_transform PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_surface_rotation_transform PRIVATE
    Qt6::Core
    Qt6::Test)

set_target_properties(test_surface_rotation_transform PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

add_test(NAME surface_rotation_transform COMMAND test_surface_rotation_transform)
vc_register_test_target(test_surface_rotation_transform)
vc_register_ctest(surface_rotation_transform test_surface_rotation_transform)

add_executable(test_keybinds_sheet
    test_keybinds_sheet.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/KeybindsSheet.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/KeybindsSheet.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandCatalog.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandCatalog.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SettingsFilter.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SettingsFilter.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.hpp)
set_target_properties(test_keybinds_sheet PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_keybinds_sheet PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)
# The test reads the keybind definitions to check that the help lists them.
target_compile_definitions(test_keybinds_sheet PRIVATE
    VC3D_KEYBINDS_SOURCE="${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.cpp")
target_link_libraries(test_keybinds_sheet PRIVATE
    Qt6::Core Qt6::Gui Qt6::Test Qt6::Widgets)
add_test(NAME keybinds_sheet COMMAND test_keybinds_sheet)
vc_register_test_target(test_keybinds_sheet)
vc_register_ctest(keybinds_sheet test_keybinds_sheet)
set_tests_properties(keybinds_sheet PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

add_executable(test_vc_settings
    test_vc_settings.cpp)

set_target_properties(test_vc_settings PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_vc_settings PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_vc_settings PRIVATE
    vc_core
    Qt6::Core
    Qt6::Test)

add_test(NAME vc_settings COMMAND test_vc_settings)
vc_register_test_target(test_vc_settings)
vc_register_ctest(vc_settings test_vc_settings)

add_executable(test_unified_browser_dialog
    test_unified_browser_dialog.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/UnifiedBrowserDialog.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/UnifiedBrowserDialog.hpp)

set_target_properties(test_unified_browser_dialog PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_unified_browser_dialog PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D ${PROJECT_SOURCE_DIR}/core/test)

target_link_libraries(test_unified_browser_dialog PRIVATE
    vc_core
    Qt6::Concurrent
    Qt6::Core
    Qt6::Test
    Qt6::Widgets)

add_test(NAME unified_browser_dialog COMMAND test_unified_browser_dialog)
vc_register_test_target(test_unified_browser_dialog)
vc_register_ctest(unified_browser_dialog test_unified_browser_dialog)
set_tests_properties(unified_browser_dialog PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

# The VCCollection shim is not built into a library; compile it and its MOC here.
qt6_wrap_cpp(session_recovery_vccollection_moc
    ${PROJECT_SOURCE_DIR}/core/include/vc/ui/VCCollection.hpp)

add_executable(test_session_recovery
    test_session_recovery.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionRecovery.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionRecovery.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionRecoveryDialog.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionRecoveryDialog.hpp
    ${PROJECT_SOURCE_DIR}/core/src/VCCollection.cpp
    ${session_recovery_vccollection_moc})

set_target_properties(test_session_recovery PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_session_recovery PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_session_recovery PRIVATE
    vc_core
    Qt6::Concurrent
    Qt6::Core
    Qt6::Gui
    Qt6::Test
    Qt6::Widgets)

add_test(NAME session_recovery COMMAND test_session_recovery)
vc_register_test_target(test_session_recovery)
vc_register_ctest(session_recovery test_session_recovery)
set_tests_properties(session_recovery PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen" TIMEOUT 60)

add_executable(test_status_dock_panel_host
    test_status_dock_panel_host.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/StatusDockPanelHost.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/StatusDockPanelHost.hpp)

set_target_properties(test_status_dock_panel_host PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_status_dock_panel_host PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_status_dock_panel_host PRIVATE
    vc_core
    Qt6::Core
    Qt6::Test
    Qt6::Widgets)

add_test(NAME status_dock_panel_host COMMAND test_status_dock_panel_host)
vc_register_test_target(test_status_dock_panel_host)
vc_register_ctest(status_dock_panel_host test_status_dock_panel_host)
set_tests_properties(status_dock_panel_host PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

add_executable(test_spiral_reload_comparison
    test_spiral_reload_comparison.cpp)

set_target_properties(test_spiral_reload_comparison PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_spiral_reload_comparison PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_spiral_reload_comparison PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME spiral_reload_comparison COMMAND test_spiral_reload_comparison)
vc_register_test_target(test_spiral_reload_comparison)
vc_register_ctest(spiral_reload_comparison test_spiral_reload_comparison)



add_executable(test_spiral_artifact_pins
    test_spiral_artifact_pins.cpp)

set_target_properties(test_spiral_artifact_pins PROPERTIES
    AUTOMOC ON)

target_include_directories(test_spiral_artifact_pins PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_spiral_artifact_pins PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME spiral_artifact_pins COMMAND test_spiral_artifact_pins)
vc_register_test_target(test_spiral_artifact_pins)
vc_register_ctest(spiral_artifact_pins test_spiral_artifact_pins)

add_executable(test_spiral_point_placement_mode
    test_spiral_point_placement_mode.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SpiralBrushCursorWidget.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SpiralBrushCursorWidget.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SpiralPointPlacementMode.hpp)

set_target_properties(test_spiral_point_placement_mode PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_spiral_point_placement_mode PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_spiral_point_placement_mode PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Test
    Qt6::Widgets)

add_test(NAME spiral_point_placement_mode COMMAND test_spiral_point_placement_mode)
vc_register_test_target(test_spiral_point_placement_mode)
vc_register_ctest(spiral_point_placement_mode test_spiral_point_placement_mode)
set_tests_properties(spiral_point_placement_mode PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

add_executable(test_spiral_point_collection_edit
    test_spiral_point_collection_edit.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SpiralPointCollectionEdit.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SpiralPointCollectionEdit.hpp)

set_target_properties(test_spiral_point_collection_edit PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_spiral_point_collection_edit PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_spiral_point_collection_edit PRIVATE
    vc_object_store::vc_objects
    Qt6::Core
    Qt6::Gui
    Qt6::Test
    opencv_core)

add_test(NAME spiral_point_collection_edit COMMAND test_spiral_point_collection_edit)
vc_register_test_target(test_spiral_point_collection_edit)
vc_register_ctest(spiral_point_collection_edit test_spiral_point_collection_edit)
set_tests_properties(spiral_point_collection_edit PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

add_executable(test_segmentation_undo_history
    test_segmentation_undo_history.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/segmentation/SegmentationUndoHistory.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/segmentation/SurfaceGridEdit.cpp)

set_target_properties(test_segmentation_undo_history PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_segmentation_undo_history PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

# The history holds repair snapshots (QuadSurface) and pads their channels.
target_link_libraries(test_segmentation_undo_history PRIVATE
    vc_core
    Qt6::Core
    Qt6::Gui
    Qt6::Test
    opencv_core)

add_test(NAME segmentation_undo_history COMMAND test_segmentation_undo_history)
vc_register_test_target(test_segmentation_undo_history)
vc_register_ctest(segmentation_undo_history test_segmentation_undo_history)
set_tests_properties(segmentation_undo_history PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

add_executable(test_spiral_store_inputs
    test_spiral_store_inputs.cpp
    ../SpiralStoreInputs.cpp ../SpiralStoreInputs.hpp)
target_include_directories(test_spiral_store_inputs PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_spiral_store_inputs PRIVATE vc_core Qt6::Core)
add_test(NAME spiral_store_inputs COMMAND test_spiral_store_inputs)
vc_register_test_target(test_spiral_store_inputs)
vc_register_ctest(spiral_store_inputs test_spiral_store_inputs)

add_executable(test_spiral_stored_fits
    test_spiral_stored_fits.cpp
    ../SpiralStoredFits.cpp ../SpiralStoredFits.hpp
    ../SpiralPreviewWindings.cpp ../SpiralPreviewWindings.hpp)
target_include_directories(test_spiral_stored_fits PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_spiral_stored_fits PRIVATE vc_core Qt6::Core opencv_core opencv_imgcodecs)
add_test(NAME spiral_stored_fits COMMAND test_spiral_stored_fits)
vc_register_test_target(test_spiral_stored_fits)
vc_register_ctest(spiral_stored_fits test_spiral_stored_fits)

add_executable(test_spiral_project_inputs
    test_spiral_project_inputs.cpp
    ../SpiralProjectInputs.cpp ../SpiralProjectInputs.hpp)
target_include_directories(test_spiral_project_inputs PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_spiral_project_inputs PRIVATE vc_core vc_lasagna Qt6::Core)
add_test(NAME spiral_project_inputs COMMAND test_spiral_project_inputs)
vc_register_test_target(test_spiral_project_inputs)
vc_register_ctest(spiral_project_inputs test_spiral_project_inputs)

add_executable(test_spiral_store_edits
    test_spiral_store_edits.cpp
    ../SpiralStoreEdits.cpp ../SpiralStoreEdits.hpp
    ../SpiralPointCollectionEdit.cpp ../SpiralPointCollectionEdit.hpp)
target_include_directories(test_spiral_store_edits PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_spiral_store_edits PRIVATE vc_core Qt6::Core Qt6::Gui Qt6::Test opencv_core)
add_test(NAME spiral_store_edits COMMAND test_spiral_store_edits)
vc_register_test_target(test_spiral_store_edits)
vc_register_ctest(spiral_store_edits test_spiral_store_edits)
add_executable(test_store_region_requests test_store_region_requests.cpp)
set_target_properties(test_store_region_requests PROPERTIES AUTOMOC ON)
target_include_directories(test_store_region_requests PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_store_region_requests PRIVATE vc_core vc_fiber_view Qt6::Core Qt6::Concurrent Qt6::Test)
add_test(NAME store_region_requests COMMAND test_store_region_requests)
vc_register_test_target(test_store_region_requests)
vc_register_ctest(store_region_requests test_store_region_requests)

add_executable(test_spiral_preview_provenance
    test_spiral_preview_provenance.cpp)

set_target_properties(test_spiral_preview_provenance PROPERTIES
    AUTOMOC ON)

target_include_directories(test_spiral_preview_provenance PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_spiral_preview_provenance PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME spiral_preview_provenance COMMAND test_spiral_preview_provenance)
vc_register_test_target(test_spiral_preview_provenance)
vc_register_ctest(spiral_preview_provenance test_spiral_preview_provenance)

add_executable(test_spiral_updated_drafts
    test_spiral_updated_drafts.cpp)

set_target_properties(test_spiral_updated_drafts PROPERTIES
    AUTOMOC ON)

target_include_directories(test_spiral_updated_drafts PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_spiral_updated_drafts PRIVATE
    vc_object_store::vc_objects
    Qt6::Core
    Qt6::Test)

add_test(NAME spiral_updated_drafts COMMAND test_spiral_updated_drafts)
vc_register_test_target(test_spiral_updated_drafts)
vc_register_ctest(spiral_updated_drafts test_spiral_updated_drafts)

add_executable(test_seeding_batch_tracker
    test_seeding_batch_tracker.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SeedingBatchTracker.cpp)

# The test class itself uses Q_OBJECT (QtTest) and is MOC'd via the in-file
# #include "..._tracker.moc"; SeedingBatchTracker has no Q_OBJECT so AUTOMOC has
# nothing else to do. Keep AUTOMOC ON so QtTest's moc runs.
set_target_properties(test_seeding_batch_tracker PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_seeding_batch_tracker PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_seeding_batch_tracker PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME seeding_batch_tracker COMMAND test_seeding_batch_tracker)
vc_register_test_target(test_seeding_batch_tracker)
vc_register_ctest(seeding_batch_tracker test_seeding_batch_tracker)

add_executable(test_fiber_collection_generator
    test_fiber_collection_generator.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberCollectionGenerator.cpp)
set_target_properties(test_fiber_collection_generator PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_fiber_collection_generator PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_fiber_collection_generator PRIVATE Qt6::Core Qt6::Test)
add_test(NAME fiber_collection_generator COMMAND test_fiber_collection_generator)
vc_register_test_target(test_fiber_collection_generator)
vc_register_ctest(fiber_collection_generator test_fiber_collection_generator)

add_executable(test_fiber_save_batch_tracker
    test_fiber_save_batch_tracker.cpp)

set_target_properties(test_fiber_save_batch_tracker PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_fiber_save_batch_tracker PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_fiber_save_batch_tracker PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME fiber_save_batch_tracker COMMAND test_fiber_save_batch_tracker)
vc_register_test_target(test_fiber_save_batch_tracker)
vc_register_ctest(fiber_save_batch_tracker test_fiber_save_batch_tracker)



add_executable(test_fiber_network_layout
    test_fiber_network_layout.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberNetworkLayout.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberNetworkLayout.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberWindingSolver.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberWindingSolver.hpp)

set_target_properties(test_fiber_network_layout PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_fiber_network_layout PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D
    ${PROJECT_SOURCE_DIR}/core/include
    ${OpenCV_INCLUDE_DIRS})

target_link_libraries(test_fiber_network_layout PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Test)

add_test(NAME fiber_network_layout COMMAND test_fiber_network_layout)
vc_register_test_target(test_fiber_network_layout)
vc_register_ctest(fiber_network_layout test_fiber_network_layout)

add_executable(test_command_line_tool_runner
    test_command_line_tool_runner.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandLineToolRunner.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CommandLineToolRunner.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ToolExecutable.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ToolProcess.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ToolProcess.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ConsoleOutputWidget.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ConsoleOutputWidget.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/ProgressUtil.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/ProgressUtil.hpp)

set_target_properties(test_command_line_tool_runner PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_command_line_tool_runner PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_compile_definitions(test_command_line_tool_runner PRIVATE VC_TESTING)

target_link_libraries(test_command_line_tool_runner PRIVATE
    Qt6::Core
    Qt6::Test
    Qt6::Widgets
    vc_core)

add_test(NAME command_line_tool_runner COMMAND test_command_line_tool_runner)
vc_register_test_target(test_command_line_tool_runner)
vc_register_ctest(command_line_tool_runner test_command_line_tool_runner)
set_tests_properties(command_line_tool_runner PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

add_executable(test_open_data_volume_orientation
    test_open_data_volume_orientation.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataVolumeOrientation.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataVolumeOrientation.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataResourceSelection.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataResourceSelection.hpp)

set_target_properties(test_open_data_volume_orientation PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_open_data_volume_orientation PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_open_data_volume_orientation PRIVATE
    vc_core
    Qt6::Core
    Qt6::Test)

add_test(NAME open_data_volume_orientation COMMAND test_open_data_volume_orientation)
vc_register_test_target(test_open_data_volume_orientation)
vc_register_ctest(open_data_volume_orientation test_open_data_volume_orientation)

add_executable(test_fiber_map_staleness
    test_fiber_map_staleness.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberMapStaleness.hpp)

set_target_properties(test_fiber_map_staleness PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_fiber_map_staleness PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_fiber_map_staleness PRIVATE
    vc_core
    Qt6::Core
    Qt6::Test)

add_test(NAME fiber_map_staleness COMMAND test_fiber_map_staleness)
vc_register_test_target(test_fiber_map_staleness)
vc_register_ctest(fiber_map_staleness test_fiber_map_staleness)

add_executable(test_fiber_winding_solver
    test_fiber_winding_solver.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberWindingSolver.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberWindingSolver.hpp)

set_target_properties(test_fiber_winding_solver PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_fiber_winding_solver PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_fiber_winding_solver PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME fiber_winding_solver COMMAND test_fiber_winding_solver)
vc_register_test_target(test_fiber_winding_solver)
vc_register_ctest(fiber_winding_solver test_fiber_winding_solver)

add_executable(test_fiber_global_layout
    test_fiber_global_layout.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberNetworkLayout.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberNetworkLayout.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberWindingSolver.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberWindingSolver.hpp)

set_target_properties(test_fiber_global_layout PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_fiber_global_layout PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D
    ${OpenCV_INCLUDE_DIRS})

target_link_libraries(test_fiber_global_layout PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME fiber_global_layout COMMAND test_fiber_global_layout)
vc_register_test_target(test_fiber_global_layout)
vc_register_ctest(fiber_global_layout test_fiber_global_layout)

add_executable(test_fiber_map_auto_link
    test_fiber_map_auto_link.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberMapAutoLink.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberMapAutoLink.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberNetworkLayout.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberNetworkLayout.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberWindingSolver.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberWindingSolver.hpp)

set_target_properties(test_fiber_map_auto_link PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_fiber_map_auto_link PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D
    ${OpenCV_INCLUDE_DIRS})

target_link_libraries(test_fiber_map_auto_link PRIVATE
    Qt6::Core
    Qt6::Test
    opencv_core)

add_test(NAME fiber_map_auto_link COMMAND test_fiber_map_auto_link)
vc_register_test_target(test_fiber_map_auto_link)
vc_register_ctest(fiber_map_auto_link test_fiber_map_auto_link)

add_executable(test_fiber_map_gap_field
    test_fiber_map_gap_field.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberMapGapField.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberMapGapField.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberNetworkLayout.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberNetworkLayout.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberWindingSolver.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberWindingSolver.hpp)

set_target_properties(test_fiber_map_gap_field PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_fiber_map_gap_field PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D
    ${OpenCV_INCLUDE_DIRS})

target_link_libraries(test_fiber_map_gap_field PRIVATE
    Qt6::Core
    Qt6::Test
    opencv_core
    opencv_imgproc)

add_test(NAME fiber_map_gap_field COMMAND test_fiber_map_gap_field)
vc_register_test_target(test_fiber_map_gap_field)
vc_register_ctest(fiber_map_gap_field test_fiber_map_gap_field)

add_executable(test_fiber_map_rebuild_queue
    test_fiber_map_rebuild_queue.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberMapRebuildQueue.hpp)

set_target_properties(test_fiber_map_rebuild_queue PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_fiber_map_rebuild_queue PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_fiber_map_rebuild_queue PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME fiber_map_rebuild_queue COMMAND test_fiber_map_rebuild_queue)
vc_register_test_target(test_fiber_map_rebuild_queue)
vc_register_ctest(fiber_map_rebuild_queue test_fiber_map_rebuild_queue)

add_executable(test_fiber_map_ruler_math
    test_fiber_map_ruler_math.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberMapRulerMath.hpp)

set_target_properties(test_fiber_map_ruler_math PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_fiber_map_ruler_math PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_fiber_map_ruler_math PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME fiber_map_ruler_math COMMAND test_fiber_map_ruler_math)
vc_register_test_target(test_fiber_map_ruler_math)
vc_register_ctest(fiber_map_ruler_math test_fiber_map_ruler_math)

add_executable(test_fiber_length_display
    test_fiber_length_display.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberLengthDisplay.hpp)

set_target_properties(test_fiber_length_display PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_fiber_length_display PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_fiber_length_display PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME fiber_length_display COMMAND test_fiber_length_display)
vc_register_test_target(test_fiber_length_display)
vc_register_ctest(fiber_length_display test_fiber_length_display)

add_executable(test_fiber_map_kollesis
    test_fiber_map_kollesis.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberMapKollesis.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/FiberMapKollesis.hpp)

set_target_properties(test_fiber_map_kollesis PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_fiber_map_kollesis PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_fiber_map_kollesis PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME fiber_map_kollesis COMMAND test_fiber_map_kollesis)
vc_register_test_target(test_fiber_map_kollesis)
vc_register_ctest(fiber_map_kollesis test_fiber_map_kollesis)

add_executable(test_line_annotation_fiber_deletion
    test_line_annotation_fiber_deletion.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationFiberDeletion.hpp)

set_target_properties(test_line_annotation_fiber_deletion PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_line_annotation_fiber_deletion PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_line_annotation_fiber_deletion PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME line_annotation_fiber_deletion COMMAND test_line_annotation_fiber_deletion)
vc_register_test_target(test_line_annotation_fiber_deletion)
vc_register_ctest(line_annotation_fiber_deletion test_line_annotation_fiber_deletion)

add_executable(test_line_annotation_optimization_queue
    test_line_annotation_optimization_queue.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/LineAnnotationOptimizationQueue.hpp)

set_target_properties(test_line_annotation_optimization_queue PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)

target_include_directories(test_line_annotation_optimization_queue PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)

target_link_libraries(test_line_annotation_optimization_queue PRIVATE
    Qt6::Core
    Qt6::Test)

add_test(NAME line_annotation_optimization_queue
    COMMAND test_line_annotation_optimization_queue)
vc_register_test_target(test_line_annotation_optimization_queue)
vc_register_ctest(line_annotation_optimization_queue
    test_line_annotation_optimization_queue)

add_executable(test_spiral_service_protocol
    test_spiral_service_protocol.cpp
    ../SpiralServiceManager.cpp ../SpiralServiceManager.hpp
    ../SpiralServiceManagerInputs.cpp
    ../SpiralArtifactCache.cpp ../SpiralArtifactCache.hpp
    ../SpiralSshTunnel.cpp ../SpiralSshTunnel.hpp
    ../SpiralStoreInputs.cpp ../SpiralStoreInputs.hpp
    ../SpiralStoredFits.cpp ../SpiralStoredFits.hpp
    ../SpiralPreviewWindings.cpp ../SpiralPreviewWindings.hpp
    ../SpiralProjectInputs.cpp ../SpiralProjectInputs.hpp)
set_target_properties(test_spiral_service_protocol PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_spiral_service_protocol PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_compile_definitions(test_spiral_service_protocol PRIVATE
    SPIRAL_PROTOCOL_SERVICE_FIXTURE="${PROJECT_SOURCE_DIR}/../spiral-fitting/tests/protocol_client_service.py")
target_link_libraries(test_spiral_service_protocol PRIVATE vc_core vc_lasagna Qt6::Core Qt6::Concurrent Qt6::Network Qt6::Widgets Qt6::Test)
add_test(NAME spiral_service_protocol COMMAND test_spiral_service_protocol)
vc_register_test_target(test_spiral_service_protocol)
vc_register_ctest(spiral_service_protocol test_spiral_service_protocol)
set_tests_properties(spiral_service_protocol PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
add_executable(test_spiral_brush_patch test_spiral_brush_patch.cpp)
set_target_properties(test_spiral_brush_patch PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_spiral_brush_patch PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_spiral_brush_patch PRIVATE vc_core opencv_core opencv_imgproc opencv_imgcodecs Qt6::Core Qt6::Gui Qt6::Test Qt6::Widgets)
add_test(NAME spiral_brush_patch COMMAND test_spiral_brush_patch)
vc_register_test_target(test_spiral_brush_patch)
vc_register_ctest(spiral_brush_patch test_spiral_brush_patch)
set_tests_properties(spiral_brush_patch PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

add_executable(test_viewer_hud
    test_viewer_hud.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/ViewerHud.hpp)
set_target_properties(test_viewer_hud PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_viewer_hud PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_viewer_hud PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Test)
add_test(NAME viewer_hud COMMAND test_viewer_hud)
vc_register_test_target(test_viewer_hud)
vc_register_ctest(viewer_hud test_viewer_hud)

# The overlays inside a real view: click ownership, gap handling, stale frames and
# painting in tiny panes. Standard-library assertions catch inverted clamp bounds.
add_executable(test_viewer_hud_view
    test_viewer_hud_view.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/ViewerHud.hpp)
set_target_properties(test_viewer_hud_view PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_compile_definitions(test_viewer_hud_view PRIVATE _GLIBCXX_ASSERTIONS)
target_include_directories(test_viewer_hud_view PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_viewer_hud_view PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
    Qt6::Test
    vc_core)
add_test(NAME viewer_hud_view COMMAND test_viewer_hud_view)
vc_register_test_target(test_viewer_hud_view)
vc_register_ctest(viewer_hud_view test_viewer_hud_view)
set_tests_properties(viewer_hud_view PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
# Pointer events away from embedded widgets do not shape-test the contours in a slice view.
# VC_VIEW_HIT_TEST_BENCH=<points> also prints timings.
add_executable(test_viewer_view_hit_test
    test_viewer_view_hit_test.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/ViewerHud.hpp)
set_target_properties(test_viewer_view_hit_test PROPERTIES
    AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_viewer_view_hit_test PRIVATE
    ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_viewer_view_hit_test PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
    Qt6::Test
    vc_core)
add_test(NAME viewer_view_hit_test COMMAND test_viewer_view_hit_test)
vc_register_test_target(test_viewer_view_hit_test)
vc_register_ctest(viewer_view_hit_test test_viewer_view_hit_test)
set_tests_properties(viewer_view_hit_test PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
# Line Annotation pane frames and toolbar spin-box sizing: widgets only.
add_executable(test_line_annotation_pane_widgets test_line_annotation_pane_widgets.cpp)
target_include_directories(test_line_annotation_pane_widgets PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(test_line_annotation_pane_widgets PROPERTIES AUTOMOC ON)
target_link_libraries(test_line_annotation_pane_widgets PRIVATE Qt6::Widgets Qt6::Test)
add_test(NAME line_annotation_pane_widgets COMMAND test_line_annotation_pane_widgets)
set_tests_properties(line_annotation_pane_widgets PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
vc_register_test_target(test_line_annotation_pane_widgets)
vc_register_ctest(line_annotation_pane_widgets test_line_annotation_pane_widgets)
# Status-bar data activity icons: stream classification, tracker, widget, order.
add_executable(test_data_activity test_data_activity.cpp)
target_include_directories(test_data_activity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(test_data_activity PROPERTIES AUTOMOC ON)
target_link_libraries(test_data_activity PRIVATE vc_reader::headers Qt6::Widgets Qt6::Test)
add_test(NAME data_activity COMMAND test_data_activity)
set_tests_properties(data_activity PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
vc_register_test_target(test_data_activity)
vc_register_ctest(data_activity test_data_activity)
# Exercise the production controller publication paths after Qt/state cleanup.
# The VC3D app target only exists with VC_BUILD_APPS; CI runs these tests from
# the VC3D compile-and-smoke job.
if(TARGET VC3D)
    add_test(NAME scene_3d_panel COMMAND VC3D --test-scene-3d)
    set_tests_properties(scene_3d_panel PROPERTIES TIMEOUT 180)
    add_test(NAME object_store_vc3d_controller COMMAND VC3D --test-object-store)
    set_tests_properties(object_store_vc3d_controller PROPERTIES
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen" TIMEOUT 180)
    # Its hosted part runs against vc_object_server: named here so that a
    # build without the binary fails the test instead of skipping that part.
    if(TARGET vc_object_server_app)
        set_property(TEST object_store_vc3d_controller APPEND PROPERTY
            ENVIRONMENT "VC3D_OBJECT_SERVER_BIN=$<TARGET_FILE:vc_object_server_app>")
    endif()
    vc_register_test_target(VC3D)
    vc_register_ctest(scene_3d_panel VC3D)
    vc_register_ctest(object_store_vc3d_controller VC3D)
    add_test(NAME surface_panel_store COMMAND VC3D --test-surface-panel)
    set_tests_properties(surface_panel_store PROPERTIES
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen" TIMEOUT 90)
    vc_register_ctest(surface_panel_store VC3D)
    add_test(NAME viewer_regressions COMMAND VC3D --test-viewer-regressions)
    set_tests_properties(viewer_regressions PROPERTIES
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen;VC3D_CONFIG_DIR=${CMAKE_CURRENT_BINARY_DIR}/viewer-regression-config"
        TIMEOUT 90)
    vc_register_ctest(viewer_regressions VC3D)
endif()

add_executable(test_surface_catalog test_surface_catalog.cpp ../SurfaceCatalog.cpp ../SurfaceCatalog.hpp
    ../segmentation/SurfaceGridEdit.cpp ../segmentation/SurfaceGridEdit.hpp
    ../segmentation/SurfaceStoreEdit.cpp ../segmentation/SurfaceStoreEdit.hpp
    ../segmentation/SurfaceCorrections.cpp ../segmentation/SurfaceCorrections.hpp
    ../OpenDataResourceSelection.cpp ../VolumeRegistrations.cpp ../SessionDrafts.cpp ../SessionDrafts.hpp)
set_target_properties(test_surface_catalog PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_surface_catalog PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D ${PROJECT_SOURCE_DIR}/core/test)
target_link_libraries(test_surface_catalog PRIVATE vc_core vc_object_store::vc_object_geometry Qt6::Core Qt6::Concurrent)
if(TARGET vc_object_server)
    target_link_libraries(test_surface_catalog PRIVATE vc_object_server)
    target_compile_definitions(test_surface_catalog PRIVATE VC3D_TEST_HOSTED=1)
endif()
add_test(NAME surface_catalog COMMAND test_surface_catalog)
vc_register_test_target(test_surface_catalog)
vc_register_ctest(surface_catalog test_surface_catalog)
# Read-only 3D geometry adapters: source indices, frames, tags, and clipping.
add_executable(test_fiber_3d_data test_fiber_3d_data.cpp
    ../fibers3d/Fiber3DData.cpp)
set_target_properties(test_fiber_3d_data PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_fiber_3d_data PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_fiber_3d_data PRIVATE
    Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Test vc_core vc_fiber_view)
add_test(NAME fiber_3d_data COMMAND test_fiber_3d_data)
vc_register_test_target(test_fiber_3d_data)
vc_register_ctest(fiber_3d_data test_fiber_3d_data)

add_executable(test_fiber_3d_geometry test_fiber_3d_geometry.cpp)
set_target_properties(test_fiber_3d_geometry PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_fiber_3d_geometry PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_fiber_3d_geometry PRIVATE
    Qt6::Core Qt6::Gui Qt6::Test vc_core vc_fiber_view opencv_core)
add_test(NAME fiber_3d_geometry COMMAND test_fiber_3d_geometry)
vc_register_test_target(test_fiber_3d_geometry)
vc_register_ctest(fiber_3d_geometry test_fiber_3d_geometry)

add_executable(test_fiber_3d_ribbon test_fiber_3d_ribbon.cpp ../OpenedVolumes.cpp ../fibers3d/Fiber3DRibbon.cpp ../fibers3d/Fiber3DCT.cpp)
set_target_properties(test_fiber_3d_ribbon PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_fiber_3d_ribbon PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_fiber_3d_ribbon PRIVATE Qt6::Core Qt6::Gui Qt6::Test vc_core vc_fiber_view vc_lasagna)
add_test(NAME fiber_3d_ribbon COMMAND test_fiber_3d_ribbon)
vc_register_test_target(test_fiber_3d_ribbon)
vc_register_ctest(fiber_3d_ribbon test_fiber_3d_ribbon)

add_executable(test_fiber_3d_slices test_fiber_3d_slices.cpp ../OpenedVolumes.cpp ../fibers3d/Fiber3DSlices.cpp ../fibers3d/Fiber3DCT.cpp)
set_target_properties(test_fiber_3d_slices PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_fiber_3d_slices PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_fiber_3d_slices PRIVATE Qt6::Core Qt6::Gui Qt6::Test vc_core vc_fiber_view)
add_test(NAME fiber_3d_slices COMMAND test_fiber_3d_slices)
vc_register_test_target(test_fiber_3d_slices)
vc_register_ctest(fiber_3d_slices test_fiber_3d_slices)

add_executable(test_fiber_3d_volume test_fiber_3d_volume.cpp ../fibers3d/Fiber3DVolumeRenderer.cpp ../volume_viewers/VolumetricCompositor.cpp)
set_target_properties(test_fiber_3d_volume PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_fiber_3d_volume PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_fiber_3d_volume PRIVATE Qt6::Core Qt6::Gui Qt6::OpenGL Qt6::Test vc_core vc_fiber_view)
add_test(NAME fiber_3d_volume COMMAND test_fiber_3d_volume)
vc_register_test_target(test_fiber_3d_volume)
vc_register_ctest(fiber_3d_volume test_fiber_3d_volume)

add_executable(test_fiber_3d_surface test_fiber_3d_surface.cpp ../fibers3d/Fiber3DSurfaceMesh.cpp ../fibers3d/Fiber3DSurfaceRenderer.cpp ../fibers3d/Fiber3DSurfaceProximity.cpp)
set_target_properties(test_fiber_3d_surface PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_fiber_3d_surface PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_fiber_3d_surface PRIVATE Qt6::Core Qt6::Gui Qt6::OpenGL Qt6::Test vc_core vc_fiber_view)
add_test(NAME fiber_3d_surface COMMAND test_fiber_3d_surface)
vc_register_test_target(test_fiber_3d_surface)
vc_register_ctest(fiber_3d_surface test_fiber_3d_surface)

add_executable(test_fiber_3d_canvas test_fiber_3d_canvas.cpp
    ../fibers3d/Fiber3DCanvas.cpp
    ../scene3d/Scene3DCanvas.cpp
    ../fibers3d/Fiber3DSlices.cpp ../fibers3d/Fiber3DCT.cpp
    ../fibers3d/Fiber3DVolumeRenderer.cpp ../volume_viewers/VolumetricCompositor.cpp
    ../fibers3d/Fiber3DSurfaceRenderer.cpp ../fibers3d/Fiber3DSurfaceProximity.cpp
    ../Colormaps.cpp ../OpenedVolumes.cpp)
set_target_properties(test_fiber_3d_canvas PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_fiber_3d_canvas PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_fiber_3d_canvas PRIVATE Qt6::Core Qt6::Gui Qt6::Widgets
    Qt6::OpenGLWidgets Qt6::Concurrent Qt6::Test vc_core vc_fiber_view)
add_test(NAME fiber_3d_canvas COMMAND test_fiber_3d_canvas)
vc_register_test_target(test_fiber_3d_canvas)
vc_register_ctest(fiber_3d_canvas test_fiber_3d_canvas)

add_executable(test_manual_growth_panel test_manual_growth_panel.cpp
    ../segmentation/panels/SegmentationGrowthPanel.cpp
    ../segmentation/panels/SegmentationManualAddPanel.cpp
    ../elements/VolumeSelector.cpp)
set_target_properties(test_manual_growth_panel PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_manual_growth_panel PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_manual_growth_panel PRIVATE Qt6::Widgets Qt6::Test vc_core)
add_test(NAME manual_growth_panel COMMAND test_manual_growth_panel)
set_tests_properties(manual_growth_panel PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
vc_register_test_target(test_manual_growth_panel)
vc_register_ctest(manual_growth_panel test_manual_growth_panel)

add_executable(test_grow_patch_seed_dialog test_grow_patch_seed_dialog.cpp ../GrowPatchSeedDialog.cpp)
set_target_properties(test_grow_patch_seed_dialog PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_grow_patch_seed_dialog PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_grow_patch_seed_dialog PRIVATE vc_core Qt6::Widgets Qt6::Test)
add_test(NAME grow_patch_seed_dialog COMMAND test_grow_patch_seed_dialog)
set_tests_properties(grow_patch_seed_dialog PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
vc_register_test_target(test_grow_patch_seed_dialog)
vc_register_ctest(grow_patch_seed_dialog test_grow_patch_seed_dialog)

# Ink labels: the GUI-free raster and store, and the controller, overlay and
# panel against a stub ViewerManager (as core/test's ink detection test does).
find_package(TIFF REQUIRED)
# AUTOMOC does not pick up the VCCollection shim header; wrap it here as
# test_session_recovery does.
qt6_wrap_cpp(ink_labels_vccollection_moc
    ${PROJECT_SOURCE_DIR}/core/include/vc/ui/VCCollection.hpp)

add_executable(test_ink_labels
    test_ink_labels.cpp
    ../StatusDockPanelHost.cpp
    ../StatusDockPanelHost.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ink_labels/InkLabelRaster.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ink_labels/InkLabelRaster.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ink_labels/InkLabelStore.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ink_labels/InkLabelStore.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ink_labels/InkLabelAssist.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ink_labels/InkLabelAssist.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ink_labels/InkLabelImport.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ink_labels/InkLabelImport.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ink_labels/InkLabelController.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ink_labels/InkLabelController.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/InkLabelOverlayController.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/InkLabelOverlayController.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/viewer_controls/panels/InkLabelPanel.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/viewer_controls/panels/InkLabelPanel.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/ViewerOverlayControllerBase.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/overlays/ViewerOverlayControllerBase.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CState.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/CState.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenedVolumes.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/PointCollectionSync.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/PointCollectionSync.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionDrafts.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SessionDrafts.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SurfaceCatalog.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SurfaceCatalog.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/OpenDataResourceSelection.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/Keybinds.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SpiralBrushCursorWidget.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/SpiralBrushCursorWidget.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/ViewerManager.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/COutlinedTextItem.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/CollapsibleSettingsGroup.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/CollapsibleSettingsGroup.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/LabeledControlRow.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/elements/LabeledControlRow.hpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.cpp
    ${PROJECT_SOURCE_DIR}/apps/VC3D/volume_viewers/CVolumeViewerView.hpp
    ${PROJECT_SOURCE_DIR}/core/src/VCCollection.cpp
    ${ink_labels_vccollection_moc}
    ${PROJECT_SOURCE_DIR}/core/test/test_viewer_manager_stub.cpp)
set_target_properties(test_ink_labels PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_ink_labels PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_compile_definitions(test_ink_labels PRIVATE VC_TESTING)
target_link_libraries(test_ink_labels PRIVATE
    vc_core vc_fiber_view vc_object_store::vc_objects vc_object_store::vc_object_geometry opencv_core opencv_imgproc opencv_imgcodecs TIFF::TIFF
    Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Concurrent Qt6::Test)
add_test(NAME ink_labels COMMAND test_ink_labels)
vc_register_test_target(test_ink_labels)
vc_register_ctest(ink_labels test_ink_labels)
set_tests_properties(ink_labels PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen" TIMEOUT 120)
add_executable(test_service_endpoint test_service_endpoint.cpp)
set_target_properties(test_service_endpoint PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_service_endpoint PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_service_endpoint PRIVATE Qt6::Core Qt6::Network Qt6::Test)
add_test(NAME service_endpoint COMMAND test_service_endpoint)
vc_register_test_target(test_service_endpoint)
vc_register_ctest(service_endpoint test_service_endpoint)

add_executable(test_overlay_placement test_overlay_placement.cpp ../OpenedVolumes.cpp ../volume_viewers/ViewerSampling.cpp)
set_target_properties(test_overlay_placement PROPERTIES AUTOMOC ON AUTOUIC OFF AUTORCC OFF)
target_include_directories(test_overlay_placement PRIVATE ${PROJECT_SOURCE_DIR}/apps/VC3D)
target_link_libraries(test_overlay_placement PRIVATE Qt6::Core Qt6::Gui Qt6::Test vc_core)
add_test(NAME overlay_placement COMMAND test_overlay_placement)
vc_register_test_target(test_overlay_placement)
vc_register_ctest(overlay_placement test_overlay_placement)
