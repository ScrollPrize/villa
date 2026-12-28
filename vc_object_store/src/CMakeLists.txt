set(VC_OBJECT_STORE_READER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../../vc_reader" CACHE PATH "vc_reader source checkout")
if(NOT TARGET vc_reader::catalog)
    find_package(vc_reader CONFIG QUIET)
endif()
if(NOT TARGET vc_reader::catalog)
    set(VC_READER_BUILD_PYTHON OFF)
    set(VC_READER_BUILD_READER ${VC_OBJECT_STORE_BUILD_LINKING})
    # This adapter uses CPU normals; an explicit reader CUDA option is still honored.
    if(NOT DEFINED VC_READER_ENABLE_CUDA)
        set(VC_READER_ENABLE_CUDA OFF)
    endif()
    add_subdirectory("${VC_OBJECT_STORE_READER_SOURCE}" "${CMAKE_CURRENT_BINARY_DIR}/reader")
endif()

if(VC_OBJECT_STORE_SHARED)
    set(_vc_store_library_type SHARED)
else()
    set(_vc_store_library_type STATIC)
endif()

# Shared owned geometry and operations; no SQLite, OpenCV or application types.
add_library(vc_geometry ${_vc_store_library_type} geometry/TypedGeometry.cpp geometry/PointMap.cpp geometry/FiberWindingFlow.cpp
    geometry/WindingField.cpp
    geometry/WindingSlab.cpp
    geometry/WindingMap.cpp
    geometry/SheetPairing.cpp
    geometry/FiberCache.cpp
    geometry/FiberCachePoints.cpp
    Npz.cpp)
target_include_directories(vc_geometry PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>" "$<INSTALL_INTERFACE:include>"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
find_package(ZLIB REQUIRED)
target_link_libraries(vc_geometry PUBLIC nlohmann_json::nlohmann_json PRIVATE vc_reader::catalog ZLIB::ZLIB)
if(MINGW AND VC_OBJECT_STORE_SHARED)
    # vc_reader::catalog is a static library that vc_objects links too. A MinGW DLL exports every symbol, also
    # those of the catalog objects it contains; vc_objects then got them from this DLL and from the archive
    # ("multiple definition"). The catalog code here stays private to this DLL.
    target_link_options(vc_geometry PRIVATE "LINKER:--exclude-libs,$<TARGET_FILE_NAME:vc_reader::catalog>")
endif()
target_compile_features(vc_geometry PUBLIC cxx_std_20)
if(VC_OBJECT_STORE_WITH_LEMON)
    # LEMON 1.3.1 uses std::allocator members removed in C++20: keep it in a C++17 unit.
    add_library(vc_winding_lemon STATIC geometry/FiberWindingFlowLemon.cpp)
    set_target_properties(vc_winding_lemon PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_include_directories(vc_winding_lemon SYSTEM PRIVATE ${LEMON_INCLUDE_DIRS})
    target_include_directories(vc_winding_lemon PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(vc_geometry PRIVATE vc_winding_lemon)
    target_compile_definitions(vc_geometry PRIVATE VC_OBJECT_STORE_HAS_LEMON=1)
endif()

if(VC_OBJECT_STORE_WITH_CUDA)
    # The CUDA solve of the local winding field (geometry/WindingField.hpp) and the fiber cache's device copy.
    add_library(vc_winding_field_cuda STATIC geometry/WindingFieldCuda.cu geometry/WindingMapCuda.cu geometry/WindingFieldSelect.cu geometry/FiberCacheCuda.cu geometry/SheetPairingCuda.cu)
    set_target_properties(vc_winding_field_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    target_include_directories(vc_winding_field_cuda PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../include")
    target_link_libraries(vc_winding_field_cuda PRIVATE CUDA::cudart)
    if(VC_OBJECT_STORE_SHARED)
        # Whole archive: the fiber cache's device loader is called only from outside vc_geometry, and the shared
        # library resolves its fiber_cache references itself (CMake allows no cycle through a shared library).
        target_link_libraries(vc_geometry PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,vc_winding_field_cuda>")
    else()
        # The fiber cache's device loader (FiberCacheCuda.cu) reads through vc_geometry's fiber_cache: a static
        # cycle, so static links repeat vc_geometry after this whole archive.
        target_link_libraries(vc_winding_field_cuda PRIVATE vc_geometry)
        # A plain static link (consumers get it as link-only after vc_geometry, and the cycle above repeats
        # vc_geometry after it): a whole archive put FiberCacheCuda.o into every link, also those that never load a
        # fiber cache, and its fiber_cache references then had no vc_geometry after it.
        target_link_libraries(vc_geometry PRIVATE vc_winding_field_cuda)
    endif()
    target_compile_definitions(vc_geometry PRIVATE VC_OBJECT_STORE_HAS_CUDA=1)
endif()

# Primary SQLite object database; no dependency on vc_core or Qt.
add_library(vc_objects ${_vc_store_library_type}
    SqliteRuntime.cpp
    internal/Anchors.cpp
    internal/Ownership.cpp
    Versions.cpp
    Selections.cpp
    Artifacts.cpp
    Commands.cpp
    Wire.cpp
    client/HostedStore.cpp
    internal/Sqlite.cpp
    internal/Schema.cpp
    internal/HistoricalSnapshot.cpp
    internal/RecordSql.cpp
    internal/RecordOverrides.cpp
    internal/EdgeSql.cpp
    internal/EdgeLayout.cpp
    internal/InitialEdges.cpp
    internal/InitialObjects.cpp
    internal/RecordJson.cpp
    geometry/GeometryReference.cpp
    Uuid.cpp
    internal/JsonFields.cpp
    formats/FiberJson.cpp
    Database.cpp
    Provisioning.cpp
    Extensions.cpp
    ExtensionHistory.cpp
    ObjectCollection.cpp
    CollectionSource.cpp
    InitialImport.cpp
    PackedStore.cpp
    PackedCollection.cpp
    StoreConversion.cpp
    imports/AfvSource.cpp
    imports/FiberImportExtension.cpp
    imports/FiberConstraintGraph.cpp
    imports/FiberGraphSolveExtension.cpp
    imports/FiberStripSamples.cpp
    imports/FiberGraphRegion.cpp
    imports/FiberConstraintApprovalExtension.cpp
    imports/FiberScaffoldCacheExtension.cpp
    imports/EdgeTableStore.cpp
    imports/FieldCrossingStore.cpp
    imports/FiberContent.cpp
    imports/FiberApprovalExtension.cpp
    imports/FiberUvExport.cpp
    imports/TrackCrossingStore.cpp
    VolumeTransforms.cpp
    ObjectStoreSession.cpp
    HostedSession.cpp
    StoreReader.cpp
    DraftCheckpoints.cpp
    Project.cpp
    FetchQueue.cpp
    Transactions.cpp
    History.cpp
    Lifecycle.cpp
    Records.cpp
    Metadata.cpp
    SourcePaths.cpp
    TrackDatasets.cpp
    Snapshots.cpp
    Queries.cpp
    Spatial.cpp
    GeometryRegion.cpp
    SurfaceProximity.cpp
    SurfaceDrafts.cpp
    SurfaceTileCache.cpp
    spatial/SurfaceTiles.cpp
    ObjectCopy.cpp
    ObjectSync.cpp
    VolumeUmbilicus.cpp
    UmbilicusFile.cpp
    ToolObjects.cpp
    AttachedDocument.cpp
    SurfaceCreate.cpp
    SurfaceGrid.cpp
    geometry/GeometryViews.cpp
    imports/SourceRelationships.cpp
    geometry/GeometryIngestBatch.cpp
    imports/SourceIdentityIndex.cpp
    geometry/DependencyIndex.cpp
    geometry/SequenceMetadata.cpp
    geometry/SharedGeometry.cpp
    geometry/GeometryEdits.cpp
    geometry/StructuralGeometry.cpp
    geometry/Geometry.cpp
    geometry/GeometryDelta.cpp
    geometry/GeometryReader.cpp
    relationships/Edges.cpp
    relationships/RelationshipInputs.cpp
    relationships/Traversal.cpp
    relationships/EdgeGeometry.cpp
)
target_include_directories(vc_objects PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>" "$<INSTALL_INTERFACE:include>"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
if(TARGET SQLite3::SQLite3)
    target_link_libraries(vc_objects PUBLIC SQLite3::SQLite3)
else()
    target_link_libraries(vc_objects PUBLIC SQLite::SQLite3)
endif()
target_link_libraries(vc_objects PUBLIC vc_geometry vc_reader::catalog nlohmann_json::nlohmann_json PRIVATE OpenSSL::Crypto zstd::libzstd)
target_compile_features(vc_objects PUBLIC cxx_std_20)
add_library(vc_object_store::vc_objects ALIAS vc_objects)
# Offline schema conversion; the runtime library knows only the current schema.
add_library(vc_object_migration STATIC migration/ConvertStore.cpp migration/ConvertSchema21.cpp)
target_include_directories(vc_object_migration PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
# geometry/GeometryInternal.hpp includes <openssl/evp.h>; Homebrew OpenSSL is not on the default include path.
target_link_libraries(vc_object_migration PUBLIC vc_objects PRIVATE OpenSSL::Crypto nlohmann_json::nlohmann_json)
target_compile_features(vc_object_migration PUBLIC cxx_std_20)
add_library(vc_object_store::vc_geometry ALIAS vc_geometry)

# Hosting service: Boost.Beast/Asio stays private to this target.
if(VC_OBJECT_STORE_BUILD_SERVER)
    add_library(vc_object_server STATIC server/Server.cpp)
    target_link_libraries(vc_object_server PUBLIC vc_objects PRIVATE Boost::headers Threads::Threads nlohmann_json::nlohmann_json)
    if(WIN32)
        # Asio sockets on Windows need Winsock and AcceptEx.
        target_link_libraries(vc_object_server PRIVATE ws2_32 mswsock)
    endif()
    target_compile_features(vc_object_server PUBLIC cxx_std_20)
    add_library(vc_object_store::vc_object_server ALIAS vc_object_server)
endif()
# The service runs link_objects requests itself (their detection on its read
# workers), so it links the detectors when they are built; see the end of
# this file.

if(NOT VC_OBJECT_STORE_BUILD_ADAPTERS)
    return()
endif()
find_package(TIFF REQUIRED)
find_package(CURL REQUIRED)
# vc_reader's HTTP client fetches remote sources; its Zarr reader is only needed
# by the relationship detectors.
add_library(vc_resident_geometry ${_vc_store_library_type} spatial/SurfaceIndex.cpp spatial/VertexIndex.cpp)
add_library(vc_object_store::vc_resident_geometry ALIAS vc_resident_geometry)
target_include_directories(vc_resident_geometry PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>" "$<INSTALL_INTERFACE:include>")
target_link_libraries(vc_resident_geometry PUBLIC vc_geometry opencv_core)
target_compile_features(vc_resident_geometry PUBLIC cxx_std_20)
add_library(vc_object_formats ${_vc_store_library_type} Tiff.cpp MemMap.cpp PackedTrackStore.cpp spatial/SurfaceGrid.cpp)
add_library(vc_object_store::vc_object_formats ALIAS vc_object_formats)
target_include_directories(vc_object_formats PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>" "$<INSTALL_INTERFACE:include>" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(vc_object_formats PUBLIC opencv_core TIFF::TIFF vc_geometry PRIVATE nlohmann_json::nlohmann_json)
target_compile_features(vc_object_formats PUBLIC cxx_std_20)
add_library(vc_object_geometry ${_vc_store_library_type} geometry/GeometryIngest.cpp geometry/GeometryExport.cpp geometry/SourceMetadata.cpp
    imports/FiberAxialPriors.cpp
    formats/GeometryInput.cpp formats/FiberInput.cpp formats/SurfaceInput.cpp
    formats/PointCollectionInput.cpp formats/UmbilicusInput.cpp formats/TrackInput.cpp formats/GeometryOutput.cpp formats/RemoteSource.cpp
    catalog/CatalogStore.cpp)
add_library(vc_object_store::vc_object_geometry ALIAS vc_object_geometry)
target_include_directories(vc_object_geometry PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(vc_object_geometry PUBLIC vc_objects PRIVATE vc_object_formats vc_reader::headers CURL::libcurl nlohmann_json::nlohmann_json OpenSSL::Crypto)
if(NOT VC_OBJECT_STORE_BUILD_LINKING)
    return()
endif()
if(NOT TARGET vc_reader::reader)
    message(FATAL_ERROR "Relationship detectors require vc_reader's reader library")
endif()
# The detectors. Only TrackCrossings.cpp uses OpenMP, so the rest is compiled
# once, and each copy of vc_object_links below is built from these objects.
add_library(vc_object_links_objects OBJECT
    CtSheetNormal.cpp geometry/FiberCrossingStream.cpp geometry/FiberCrossingExport.cpp geometry/FiberCrossingSampler.cpp
    linking/LinkCandidates.cpp linking/SurfaceOverlap.cpp linking/FiberSurface.cpp
    linking/TrackTrack.cpp linking/StoredGeometry.cpp linking/LineSurface.cpp
    linking/TrackSurface.cpp linking/PointCollectionSurface.cpp linking/LinkObjects.cpp)
target_include_directories(vc_object_links_objects PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
if(VC_OBJECT_STORE_WITH_CUDA)
    target_sources(vc_object_links_objects PRIVATE geometry/FiberCrossingPools.cu)
    target_compile_definitions(vc_object_links_objects PRIVATE VC_OBJECT_STORE_HAS_CUDA=1)
    set_target_properties(vc_object_links_objects PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
endif()
target_link_libraries(vc_object_links_objects PRIVATE vc_objects vc_object_formats vc_resident_geometry vc_reader::reader opencv_core nlohmann_json::nlohmann_json)
# vc_track_crossings<suffix> and vc_object_links<suffix>, with or without OpenMP.
function(vc_object_store_detectors suffix use_openmp)
    add_library(vc_track_crossings${suffix} STATIC TrackCrossings.cpp)
    target_include_directories(vc_track_crossings${suffix} PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>" "$<INSTALL_INTERFACE:include>")
    if(use_openmp)
        target_link_libraries(vc_track_crossings${suffix} PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_compile_features(vc_track_crossings${suffix} PUBLIC cxx_std_20)
    add_library(vc_object_links${suffix} STATIC $<TARGET_OBJECTS:vc_object_links_objects>)
    target_link_libraries(vc_object_links${suffix} PUBLIC vc_objects PRIVATE vc_track_crossings${suffix} vc_object_formats vc_resident_geometry vc_reader::reader opencv_core nlohmann_json::nlohmann_json)
    if(VC_OBJECT_STORE_WITH_CUDA)
        target_link_libraries(vc_object_links${suffix} PRIVATE CUDA::cudart)
    endif()
endfunction()
# The copy the native tools, the server and the installed package use.
vc_object_store_detectors("" ${VC_OBJECT_STORE_DETECTORS_OPENMP})
# On macOS and Windows the Python module must not link OpenMP (see the top-level
# CMakeLists.txt), so when the native copy does, the module gets a serial one.
if((APPLE OR WIN32) AND VC_OBJECT_STORE_BUILD_PYTHON AND VC_OBJECT_STORE_DETECTORS_OPENMP)
    vc_object_store_detectors(_serial OFF)
endif()

if(TARGET vc_object_server)
    target_link_libraries(vc_object_server PRIVATE vc_object_links)
    target_compile_definitions(vc_object_server PRIVATE VC_OBJECT_SERVER_LINKING=1)
endif()
