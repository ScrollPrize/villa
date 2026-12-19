set(CMAKE_AUTORCC ON)

# Qt shim + Qt image helpers formerly in vc_ui; wrap the shim header for MOC.
qt6_wrap_cpp(vccollection_moc ${CMAKE_SOURCE_DIR}/core/include/vc/ui/VCCollection.hpp)

set(srcs
    FileHash.hpp
    DisplayPalette.cpp
    Colormaps.cpp
    ${CMAKE_SOURCE_DIR}/core/src/VCCollection.cpp
    ${vccollection_moc}
    CState.cpp
    OpenedVolumes.cpp
    CState.hpp
    Keybinds.cpp
    Keybinds.hpp
    KeybindsSheet.cpp
    KeybindsSheet.hpp
    CommandCatalog.cpp
    CommandCatalog.hpp
    CommandPalette.cpp
    CommandPalette.hpp
    StoreCommands.cpp
    StoreCommands.hpp
    CWindow.cpp
    FiberCollectionGenerator.cpp
    FiberCollectionGeneratorDialog.cpp
    FiberCollectionController.cpp
    SurfaceCatalog.cpp
    SurfaceCatalog.hpp
    FiberCollectionController.hpp
    FiberDisplayOptions.hpp
    FiberOverlayColors.hpp
    fibers3d/Fiber3DScene.hpp
    fibers3d/Fiber3DData.cpp
    fibers3d/Fiber3DData.hpp
    fibers3d/Fiber3DCanvas.cpp
    scene3d/Scene3DCanvas.cpp
    scene3d/Scene3DPanel.cpp
    scene3d/Scene3DPanel.hpp
    scene3d/MemoryBudgetInput.hpp
    scene3d/VolumePreview.cpp
    scene3d/VolumePreview.hpp
    fibers3d/Fiber3DCanvas.hpp
    fibers3d/Fiber3DRenderGeometry.hpp
    fibers3d/Fiber3DColor.hpp
    fibers3d/Fiber3DGeometry.hpp
    fibers3d/Fiber3DPanel.cpp
    fibers3d/Fiber3DPanel.hpp
    fibers3d/Fiber3DRibbon.hpp
    fibers3d/Fiber3DRibbon.cpp
    fibers3d/Fiber3DRibbonControls.hpp
    fibers3d/Fiber3DRibbonControls.cpp
    fibers3d/Fiber3DCT.hpp
    fibers3d/Fiber3DCT.cpp
    fibers3d/Fiber3DSlices.hpp
    fibers3d/Fiber3DSlices.cpp
    fibers3d/Fiber3DVolumeRenderer.hpp
    fibers3d/Fiber3DVolumeRenderer.cpp
    fibers3d/Fiber3DSliceControls.hpp
    fibers3d/Fiber3DSliceControls.cpp
    fibers3d/Fiber3DSurfaceMesh.hpp
    fibers3d/Fiber3DSurfaceTexture.cpp
    fibers3d/Fiber3DSurfaceMesh.cpp
    fibers3d/Fiber3DSurfaceProximity.hpp
    fibers3d/Fiber3DSurfaceProximity.cpp
    fibers3d/Fiber3DSurfaceRenderer.hpp
    fibers3d/Fiber3DSurfaceRenderer.cpp
    fibers3d/Fiber3DSurfaceControls.hpp
    fibers3d/Fiber3DSurfaceControls.cpp
    LineAnnotationPolylineIndices.hpp
    CWindowContextMenu.cpp
    StatusDockPanelHost.cpp
    StatusDockPanelHost.hpp
    SessionRecovery.cpp
    SessionRecovery.hpp
    SessionRecoveryDialog.cpp
    SessionRecoveryDialog.hpp
    AxisAlignedSliceController.cpp
    AxisAlignedSliceController.hpp
    LineAnnotationFiberDeletion.hpp
    FiberNameDisplay.cpp
    FiberNameDisplay.hpp
    FiberMapWorkspace.cpp
    FiberMapWorkspace.hpp
    ProjectWorkspace.cpp
    ProjectWorkspace.hpp
    FiberMapRuler.cpp
    FiberMapRuler.hpp
    FiberMapRulerMath.hpp
    FiberLengthDisplay.hpp
    FiberMapGapField.cpp
    FiberMapGapField.hpp
    FiberMapKollesis.cpp
    FiberMapKollesis.hpp
    FiberNetworkLayout.cpp
    FiberMapAutoLink.cpp
    FiberNetworkLayout.hpp
    FiberWindingSolver.cpp
    FiberWindingSolver.hpp
    FiberLineGeometry.cpp
    FiberLineGeometry.hpp
    LineAnnotationController.cpp
    LineAnnotationController.hpp
    LineAnnotationFiberSegments.cpp
    LineAnnotationStructuralEdits.cpp
    LineAnnotationFiberSegments.hpp
    LineAnnotationCsplineOnly.hpp
    LineAnnotationSpanMetrics.hpp
    LineAnnotationDialog.cpp
    LineAnnotationDialog.hpp
    LineAnnotationGeneratedViews.cpp
    LineAnnotationGeneratedViews.hpp
    OpenDataCatalogWindow.cpp
    OpenDataCatalogWindow.hpp
    OpenDataResourceSelection.cpp
    OpenDataLasagna.cpp
    OpenDataLasagna.hpp
    OpenDataResourceSelection.hpp
    OpenDataSampleProject.cpp
    OpenDataSampleProject.hpp
    OpenDataVolumeOrientation.cpp
    OpenDataVolumeOrientation.hpp
    OpenDataNormalGrids.cpp
    OpenDataNormalGrids.hpp
    VolumeRegistrations.cpp
    VolumeRegistrations.hpp
    CommandLaunchError.hpp
    FiberSaveBatchTracker.hpp
    GrowPatchSeedDialog.cpp
    SegmentationCommandHandler.cpp
    SegmentationCommandHandler.hpp
    volume_viewers/annotation_tools/SameWrapAnnotationTool.cpp
    volume_viewers/annotation_tools/SameWrapAnnotationTool.hpp
    volume_viewers/CVolumeViewerView.cpp
    WindowRangeWidget.cpp
    WindowRangeWidget.hpp
    WrapAnnotationWidget.cpp
    WrapAnnotationWidget.hpp
    elements/CollapsibleSettingsGroup.cpp
    elements/CollapsibleSettingsGroup.hpp
    elements/DropdownChecklistButton.cpp
    elements/DropdownChecklistButton.hpp
    elements/JsonProfileEditor.cpp
    elements/JsonProfileEditor.hpp
    elements/SpiralConfigProfileEditor.cpp
    elements/SpiralConfigProfileEditor.hpp
    elements/LabeledControlRow.cpp
    elements/LabeledControlRow.hpp
    elements/VolumeSelector.cpp
    elements/VolumeSelector.hpp
    elements/RangeSlider.cpp
    elements/RangeSlider.hpp
    elements/ViewerStatsBar.cpp
    elements/ViewerStatsBar.hpp
    elements/StatusMessageHistory.cpp
    elements/StatusMessageHistory.hpp
    elements/GrowOnlyLabel.hpp
    elements/PaneBorder.hpp
    elements/DataActivityIndicator.hpp
    elements/SpinBoxFit.hpp
    elements/ViewerSplitGrid.cpp
    elements/ViewerSplitGrid.hpp
    SettingsFilter.cpp
    SettingsFilter.hpp
    SettingsDialog.cpp
    SurfaceTreeWidget.hpp
    SurfaceTreeWidget.cpp
    SeedingBatchTracker.cpp
    SeedingBatchTracker.hpp
    SeedingWidget.cpp
    SeedingWidget.hpp
    VolumePointWrites.cpp
    VolumePointWrites.hpp
    segmentation/SegmentationCommon.hpp
    segmentation/SegmentationWidget.cpp
    segmentation/SegmentationWidget.hpp
    segmentation/panels/SegmentationHeaderRow.cpp
    segmentation/panels/SegmentationHeaderRow.hpp
    segmentation/panels/SegmentationEditingPanel.cpp
    segmentation/panels/SegmentationEditingPanel.hpp
    segmentation/panels/SegmentationGrowthPanel.cpp
    segmentation/panels/SegmentationGrowthPanel.hpp
    segmentation/panels/SegmentationCorrectionsPanel.cpp
    segmentation/panels/SegmentationCorrectionsPanel.hpp
    segmentation/panels/SegmentationCustomParamsPanel.cpp
    segmentation/panels/SegmentationCustomParamsPanel.hpp
    segmentation/panels/SegmentationNeuralTracerPanel.cpp
    segmentation/panels/SegmentationNeuralTracerPanel.hpp
    segmentation/panels/SegmentationManualAddPanel.cpp
    segmentation/panels/SegmentationManualAddPanel.hpp
    segmentation/growth/SegmentationGrowth.cpp
    segmentation/growth/SegmentationGrower.cpp
    segmentation/growth/SegmentationGrower.hpp
    segmentation/tools/SegmentationEditManager.cpp
    segmentation/tools/SegmentationEditManager.hpp
    segmentation/tools/SurfaceMaskBrushTool.cpp
    segmentation/tools/SurfaceMaskBrushTool.hpp
    segmentation/tools/ManualAddTool.cpp
    segmentation/tools/ManualAddTool.hpp
    segmentation/tools/SheetNormalField.hpp
    segmentation/tools/ThinPlateSpline3d.cpp
    segmentation/tools/ThinPlateSpline3d.hpp
    segmentation/tools/SegmentationPushPullTool.cpp
    segmentation/tools/SegmentationPushPullTool.hpp
    segmentation/tools/SegmentationTool.hpp
    segmentation/SurfaceGridEdit.cpp
    segmentation/SurfaceGridEdit.hpp
    segmentation/SegmentationModule_Falloff.cpp
    segmentation/SegmentationModule_Input.cpp
    segmentation/SegmentationModule_Session.cpp
    overlays/SegmentationOverlayController.cpp
    overlays/StoreSurfaceOverlayController.cpp
    overlays/StoreSurfaceOverlayController.hpp
    SurfaceIntersectionStyle.hpp
    overlays/SegmentationOverlayController.hpp
    overlays/PointsOverlayController.cpp
    overlays/PointsOverlayController.hpp
    overlays/RawPointsOverlayController.cpp
    overlays/RawPointsOverlayController.hpp
    overlays/BBoxOverlayController.cpp
    overlays/BBoxOverlayController.hpp
    overlays/PathsOverlayController.cpp
    overlays/PathsOverlayController.hpp
    overlays/VectorOverlayController.cpp
    overlays/VectorOverlayController.hpp
    overlays/PlaneSlicingOverlayController.cpp
    overlays/PlaneSlicingOverlayController.hpp
    overlays/SurfaceRotationOverlayController.cpp
    overlays/SurfaceRotationOverlayController.hpp
    overlays/SurfaceRotationTransform.hpp
    overlays/OverlayBatchItem.cpp
    overlays/OverlayBatchItem.hpp
    overlays/ScreenSpacePointIndex.hpp
    overlays/InkDetectionOverlayController.cpp
    overlays/InkDetectionOverlayController.hpp
    overlays/InkLabelOverlayController.cpp
    overlays/InkLabelOverlayController.hpp
    overlays/VolumeOverlayController.cpp
    overlays/VolumeOverlayController.hpp
    overlays/ViewerOverlayControllerBase.cpp
    overlays/ViewerOverlayControllerBase.hpp
    overlays/SpiralOverlayController.cpp
    overlays/SpiralOverlayController.hpp
    overlays/SpiralFiberOverlayController.cpp
    overlays/SpiralFiberOverlayController.hpp
    ink_labels/InkLabelAssist.cpp
    ink_labels/InkLabelAssist.hpp
    ink_labels/InkLabelController.cpp
    ink_labels/InkLabelController.hpp
    ink_labels/InkLabelImport.cpp
    ink_labels/InkLabelImport.hpp
    ink_labels/InkLabelRaster.cpp
    ink_labels/InkLabelRaster.hpp
    ink_labels/InkLabelStore.cpp
    ink_labels/InkLabelStore.hpp
    InputOrigin.hpp
    SurfacePanelController.cpp
    SurfacePanelController.hpp
    MenuActionController.cpp
    MenuActionController.hpp
    SshPrompts.cpp
    SshPrompts.hpp
    plugins/PluginController.cpp
    plugins/PluginController.hpp
    plugins/PluginManifest.cpp
    plugins/PluginManifest.hpp
    ProjectResources.cpp
    ProjectResources.hpp
    StoreImportController.cpp
    StoreImportController.hpp
    VolumeAttachmentController.cpp
    VolumeAttachmentController.hpp
    UnifiedBrowserDialog.cpp
    UnifiedBrowserDialog.hpp
    segmentation/SegmentationModule.cpp
    segmentation/SurfaceStoreEdit.cpp
    segmentation/SurfaceCorrections.cpp
    segmentation/SurfaceCorrections.hpp
    segmentation/SurfaceStoreEdit.hpp
    segmentation/SegmentationModule.hpp
    segmentation/growth/SegmentationCorrections.cpp
    segmentation/growth/SegmentationCorrections.hpp
    segmentation/SegmentationUndoHistory.hpp
    NeuralTraceServiceManager.cpp
    NeuralTraceServiceManager.hpp
    FiberFollowService.cpp
    FiberFollowService.hpp
    PythonExecutable.cpp
    PythonExecutable.hpp
    SocketRequest.cpp
    SocketRequest.hpp
    LasagnaServiceManager.cpp
    LasagnaServiceManager.hpp
    SpiralArtifactCache.cpp
    SpiralArtifactCache.hpp
    SpiralBrushCursorWidget.cpp
    SpiralBrushCursorWidget.hpp
    SpiralBrushController.cpp
    SpiralBrushController.hpp
    SpiralPclRole.hpp
    SpiralPointPlacementMode.hpp
    SpiralPointCollectionEdit.cpp
    SpiralPointCollectionEdit.hpp
    SpiralPointChain.cpp
    SpiralPointChain.hpp
    SpiralServiceManager.cpp
    SpiralServiceManagerInputs.cpp
    SpiralServiceManager.hpp
    SpiralServiceProfile.hpp
    SpiralSessionSync.hpp
    SpiralProjectInputs.cpp
    SpiralProjectInputs.hpp
    SpiralStoreInputs.cpp
    SpiralStoreInputs.hpp
    SpiralPreviewWindings.cpp
    SpiralPreviewWindings.hpp
    SpiralStoredFits.cpp
    SpiralStoredFits.hpp
    SpiralStoreEdits.cpp
    SpiralStoreEdits.hpp
    SpiralSshTunnel.cpp
    SpiralSshTunnel.hpp
    SpiralDescriptions.cpp
    SpiralDescriptions.hpp
    SpiralPanel.cpp
    SpiralPanel.hpp
    SpiralMinimap.cpp
    SpiralMinimap.hpp
    SpiralWorkspace.cpp
    SpiralWorkspace.hpp
    LasagnaBatchWindow.cpp
    LasagnaBatchWindow.hpp
    segmentation/panels/SegmentationLasagnaPanel.cpp
    segmentation/panels/SegmentationLasagnaPanel.hpp
    ViewerManager.cpp
    ViewerManager.hpp
    viewer_controls/ViewerControlsPanel.cpp
    viewer_controls/ViewerControlsPanel.hpp
    viewer_controls/panels/ViewerCompositePanel.cpp
    viewer_controls/panels/ViewerCompositePanel.hpp
    viewer_controls/panels/InkLabelPanel.cpp
    viewer_controls/panels/InkLabelPanel.hpp
    viewer_controls/panels/ViewerInkDetectionPanel.cpp
    viewer_controls/panels/ViewerInkDetectionPanel.hpp
    viewer_controls/panels/ViewerNavigationPanel.cpp
    viewer_controls/panels/ViewerNavigationPanel.hpp
    viewer_controls/panels/ViewerNormalVisualizationPanel.cpp
    viewer_controls/panels/ViewerNormalVisualizationPanel.hpp
    viewer_controls/panels/VolumeRegistrationsPanel.cpp
    viewer_controls/panels/VolumeRegistrationsPanel.hpp
    viewer_controls/panels/ViewerViewExtrasPanel.cpp
    viewer_controls/panels/ViewerViewExtrasPanel.hpp
    elements/ProgressUtil.cpp
    elements/ProgressUtil.hpp
    CommandLineToolRunner.cpp
    CommandLineToolRunner.hpp
    ToolExecutable.cpp
    ToolExecutable.hpp
    ToolProcess.cpp
    ToolProcess.hpp
    PointCollectionSync.cpp
    PointCollectionSync.hpp
    SessionDrafts.cpp
    SessionDrafts.hpp
    ToolDialogs.cpp
    ToolDialogs.hpp
    ConsoleOutputWidget.cpp
    ConsoleOutputWidget.hpp
    CPointCollectionWidget.cpp
    CFiberWidget.cpp
    CFiberWidget.hpp
    elements/COutlinedTextItem.hpp
    elements/COutlinedTextItem.cpp
    volume_viewers/CChunkedVolumeViewer.cpp
    volume_viewers/CChunkedVolumeViewer.hpp
    volume_viewers/ViewerSampling.cpp
    volume_viewers/ViewerSampling.hpp
    volume_viewers/CameraGizmoWidget.cpp
    volume_viewers/CameraGizmoWidget.hpp
    volume_viewers/VolumetricCompositor.cpp
    volume_viewers/VolumetricCompositor.hpp
    agent_bridge/AgentBridgeServer.cpp
    agent_bridge/AgentBridgeServer.hpp
    agent_bridge/AgentBridgeMethod.cpp
    agent_bridge/AgentBridgeMethod.hpp
    agent_bridge/AgentBridgeMethods_canvas.cpp
    agent_bridge/AgentBridgeMethods_editing.cpp
    agent_bridge/AgentBridgeMethods_editsettings.cpp
    agent_bridge/AgentBridgeMethods_fiber.cpp
    agent_bridge/AgentBridgeMethods_flatten.cpp
    agent_bridge/AgentBridgeMethods_inklabels.cpp
    agent_bridge/AgentBridgeMethods_jobs.cpp
    agent_bridge/AgentBridgeMethods_lasagna.cpp
    agent_bridge/AgentBridgeMethods_points.cpp
    agent_bridge/AgentBridgeMethods_seeding.cpp
    agent_bridge/AgentBridgeMethods_segmentops.cpp
    agent_bridge/AgentBridgeMethods_session.cpp
    agent_bridge/AgentBridgeMethods_stores.cpp
    agent_bridge/AgentBridgeMethods_surfaceops.cpp
    agent_bridge/AgentBridgeMethods_viewer.cpp
    agent_bridge/AgentBridgeMethods_viewerdisplay.cpp
    agent_bridge/AgentBridgeMethods_wrap.cpp
    agent_bridge/AgentBridgeCommandError.hpp
    agent_bridge/AgentBridgeAccessible.cpp
    agent_bridge/AgentBridgeAccessible.hpp
    agent_bridge/AgentBridgeEditSettings.hpp
    agent_bridge/AgentBridgeInput.hpp
    agent_bridge/AgentBridgeInternal.hpp
    agent_bridge/AgentBridgeKeyboard.cpp
    agent_bridge/AgentBridgeKeyboard.hpp
    agent_bridge/AgentBridgeObservation.cpp
    agent_bridge/AgentBridgeObservation.hpp
    agent_bridge/AgentBridgeUi.hpp
    agent_bridge/AgentBridgeWorkspaces.cpp
    agent_bridge/AgentBridgeJobs.cpp
    agent_bridge/AgentBridgeHandlers_catalog.cpp
    agent_bridge/AgentBridgeHandlers_session.cpp
    agent_bridge/AgentBridgeHandlers_stores.cpp
    agent_bridge/AgentBridgeHandlers_editing.cpp
    agent_bridge/AgentBridgeHandlers_editsettings.cpp
    agent_bridge/AgentBridgeHandlers_input.cpp
    agent_bridge/AgentBridgeHandlers_ui.cpp
    agent_bridge/AgentBridgeHandlers_wrap.cpp
    agent_bridge/AgentBridgeHandlers_fiber.cpp
    agent_bridge/AgentBridgeHandlers_seeding.cpp
    agent_bridge/AgentBridgeHandlers_lasagna.cpp
    agent_bridge/AgentBridgeHandlers_flatten.cpp
    agent_bridge/AgentBridgeHandlers_inklabels.cpp
    agent_bridge/AgentBridgeHandlers_points.cpp
    agent_bridge/AgentBridgeHandlers_review.cpp
    agent_bridge/AgentBridgeHandlers_viewer.cpp
    agent_bridge/AgentBridgeHandlers_viewerdisplay.cpp
    agent_bridge/AgentBridgeHandlers_surfaceops.cpp
    agent_bridge/AgentBridgeHandlers_segmentops.cpp
)

if(VC_ENABLE_TSAN OR VC_ENABLE_LSAN OR VC_ENABLE_UBSAN OR VC_ENABLE_ASAN)
    list(APPEND srcs "${CMAKE_SOURCE_DIR}/misc/sanitizer_config.cpp")
endif()


# Everything but main() is one object library, so the app and the benchmarks
# (VC_BUILD_BENCHMARKS) link the same compiled viewer and controller code.
add_library(vc3d_app OBJECT ${srcs} resources.qrc)
add_executable(VC3D VCAppMain.cpp)
target_link_libraries(VC3D PRIVATE vc3d_app)
add_dependencies(VC3D vc_object_convert)
# Its uic headers (ui_*.h) are included by VCAppMain.cpp and the benchmarks too.
target_include_directories(vc3d_app PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/vc3d_app_autogen/include)

if(WIN32)
    # GUI subsystem so double-click launch doesn't open a console window.
    set_target_properties(VC3D PROPERTIES WIN32_EXECUTABLE ON)
    # Embed the app icon (windres compiles the .rc).
    target_sources(VC3D PRIVATE VC3D.rc)
endif()

target_include_directories(vc3d_app
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/core/src
)

# Avahi for mDNS service discovery (Linux only)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(AVAHI IMPORTED_TARGET avahi-client)
    endif()
endif()

if(AVAHI_FOUND)
    target_compile_definitions(vc3d_app PUBLIC VC_HAVE_AVAHI=1)
else()
    target_compile_definitions(vc3d_app PUBLIC VC_HAVE_AVAHI=0)
endif()

find_package(mimalloc QUIET)
if(mimalloc_FOUND)
    target_compile_definitions(vc3d_app PUBLIC VC_HAVE_MIMALLOC=1)
endif()

target_link_libraries(vc3d_app PUBLIC
    # mimalloc first so its symbols win malloc/free resolution.
    $<$<BOOL:${mimalloc_FOUND}>:mimalloc>
    vc_core
    vc_object_store::vc_object_geometry
    vc_fiber_view
    vc_lasagna
    vc_fiber_tracer
    vc_tracer
    Ceres::ceres
    Qt6::Core
    Qt6::Concurrent
    Qt6::Gui
    Qt6::Widgets
    Qt6::Network
    Qt6::OpenGLWidgets
    opencv_ximgproc
    $<$<BOOL:${AVAHI_FOUND}>:PkgConfig::AVAHI>
)

# Headless Manual Add edge extension along the sheet (no GUI). Qt Core only
# because ManualAddTool's headers use it.
add_executable(vc_extend_edge
    cli/vc_extend_edge.cpp
    segmentation/SurfaceGridEdit.cpp
    segmentation/tools/AutoExtend.cpp
    segmentation/tools/ManualAddTool.cpp
    segmentation/tools/ThinPlateSpline3d.cpp)
target_include_directories(vc_extend_edge PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vc_extend_edge PRIVATE vc_core Qt6::Core Boost::program_options)

# Build-tree Qt plugin deployment (MSVC/vcpkg). vcpkg copies the Qt DLLs next to
# the executable but not the plugin tree, so a freshly built VC3D.exe cannot find
# platforms/qwindows.dll and aborts on startup. Copy the plugin folders next to
# VC3D.exe after each link so it runs straight from the build directory without a
# separate windeployqt step. (Packaging/install deployment is handled separately
# in cmake/WindowsPackaging.cmake.)
if(WIN32 AND MSVC)
    set(_vc_qwin_loc "")
    if(TARGET Qt6::QWindowsIntegrationPlugin)
        foreach(_cfg IMPORTED_LOCATION_RELEASE IMPORTED_LOCATION_RELWITHDEBINFO
                     IMPORTED_LOCATION_DEBUG IMPORTED_LOCATION)
            get_target_property(_vc_qwin_loc Qt6::QWindowsIntegrationPlugin ${_cfg})
            if(_vc_qwin_loc)
                break()
            endif()
        endforeach()
    endif()
    if(_vc_qwin_loc)
        # _vc_qwin_loc = <qt>/plugins/platforms/qwindows.dll; go up twice.
        get_filename_component(_vc_qt_plugins "${_vc_qwin_loc}" DIRECTORY)
        get_filename_component(_vc_qt_plugins "${_vc_qt_plugins}" DIRECTORY)
        foreach(_pd platforms styles imageformats iconengines tls generic
                    networkinformation)
            if(EXISTS "${_vc_qt_plugins}/${_pd}")
                add_custom_command(TARGET VC3D POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different
                        "${_vc_qt_plugins}/${_pd}"
                        "$<TARGET_FILE_DIR:VC3D>/${_pd}"
                    COMMENT "Deploying Qt ${_pd} plugins next to VC3D.exe"
                    VERBATIM)
            endif()
        endforeach()
    else()
        message(WARNING
            "Qt platform plugin not located; VC3D.exe may not launch from the "
            "build tree without a manual windeployqt/plugin copy.")
    endif()
endif()

if(VC_USE_PCH)
    # VC3D gets its own PCH = vc_core's common headers + the heavy Qt umbrella
    # headers. Qt stays out of vc_core's shared PCH so the Qt-free CLI apps that
    # REUSE_FROM it don't pay to parse Qt. (Can't REUSE_FROM vc_core and add Qt
    # — a target has one PCH — so build VC3D's directly from the same list.)
    target_precompile_headers(vc3d_app PRIVATE
        ${VC_PCH_HEADERS}
        "$<$<COMPILE_LANGUAGE:CXX>:<QtCore/QtCore>>"
        "$<$<COMPILE_LANGUAGE:CXX>:<QtWidgets/QtWidgets>>"
        "$<$<COMPILE_LANGUAGE:CXX>:<QtConcurrent/QtConcurrent>>")
endif()

# The manager checks this location after the development-tree and explicit
# SPIRAL_SERVICE_PATH candidates.  Install the complete module set because the
# service deliberately reuses the existing fitter rather than duplicating it.
install(DIRECTORY ${CMAKE_SOURCE_DIR}/../spiral-fitting/
    DESTINATION share/volume-cartographer/spiral
    FILES_MATCHING
        PATTERN "*.py"
        PATTERN "*.json"
        PATTERN "tests" EXCLUDE
        PATTERN "__pycache__" EXCLUDE
        PATTERN ".venv" EXCLUDE
        PATTERN "build" EXCLUDE
        PATTERN "dist" EXCLUDE
        PATTERN "_skbuild" EXCLUDE
        PATTERN ".pytest_cache" EXCLUDE
        PATTERN ".mypy_cache" EXCLUDE
        PATTERN ".ruff_cache" EXCLUDE)

set(_vc3d_fiber_format_src
    "${CMAKE_SOURCE_DIR}/../vesuvius/src/vc3d_fiber_format")
if(EXISTS "${_vc3d_fiber_format_src}/__init__.py")
    install(DIRECTORY "${_vc3d_fiber_format_src}"
        DESTINATION share/volume-cartographer/spiral
        FILES_MATCHING
            PATTERN "*.py"
            PATTERN "__pycache__" EXCLUDE)
endif()

if(VC_TESTING)
    set_source_files_properties(LineAnnotationController.cpp SurfacePanelController.cpp VCAppMain.cpp scene3d/Scene3DPanel.cpp PROPERTIES COMPILE_DEFINITIONS VC_TESTING)
    # The in-binary store tests build their fixture volumes with core/test/support.
    target_include_directories(vc3d_app PUBLIC ${PROJECT_SOURCE_DIR}/core/test)
endif()
