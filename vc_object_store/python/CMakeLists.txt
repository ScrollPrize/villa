find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)
# Release modules are stripped; keep the symbol table for profiling with -DVC_OBJECT_STORE_KEEP_SYMBOLS=ON.
option(VC_OBJECT_STORE_KEEP_SYMBOLS "Do not strip the Python module (profiling)" OFF)
set(vc_object_bindings_strip "")
if(VC_OBJECT_STORE_KEEP_SYMBOLS)
  set(vc_object_bindings_strip NOSTRIP)
endif()
nanobind_add_module(vc_object_bindings NOMINSIZE ${vc_object_bindings_strip} objects.cpp)
# Self-contained module: no project shared libraries, so no install RPATH into site-packages.
set_target_properties(vc_object_bindings PROPERTIES OUTPUT_NAME _native LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/vc_object_store"
    INSTALL_RPATH "")
# The serial detectors where they are built (macOS with OpenMP found; see
# src/CMakeLists.txt), so the module never links an OpenMP runtime there.
if(TARGET vc_object_links_serial)
    set(_vc_python_detectors vc_object_links_serial)
else()
    set(_vc_python_detectors vc_object_links)
endif()
target_link_libraries(vc_object_bindings PRIVATE vc_object_geometry ${_vc_python_detectors} opencv_core nlohmann_json::nlohmann_json)
target_include_directories(vc_object_bindings PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
target_compile_features(vc_object_bindings PRIVATE cxx_std_23)
foreach(module __init__.py surfaces.py documents.py locations.py derivation.py selected.py)
    configure_file(vc_object_store/${module} "${CMAKE_CURRENT_BINARY_DIR}/vc_object_store/${module}" COPYONLY)
endforeach()
install(TARGETS vc_object_bindings LIBRARY DESTINATION vc_object_store COMPONENT python)
install(FILES vc_object_store/__init__.py vc_object_store/surfaces.py vc_object_store/documents.py vc_object_store/locations.py vc_object_store/derivation.py vc_object_store/selected.py DESTINATION vc_object_store COMPONENT python)
