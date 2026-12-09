include(GNUInstallDirs)
find_package(Threads REQUIRED)
find_package(Boost REQUIRED)
find_package(concurrentqueue CONFIG REQUIRED)

# Publish the Python-independent headers without maintaining copies. In the build
# tree vc_reader/native is a link to src/cpp, so a source file may include a
# header by either path and #pragma once still sees one file; installs copy them.
file(GLOB_RECURSE _vc_native_headers CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/*.hpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/*.cuh")
list(FILTER _vc_native_headers EXCLUDE REGEX "(^|/)([^/]*_)?bindings\\.hpp$")
set(_vc_native_link "${CMAKE_CURRENT_BINARY_DIR}/include/vc_reader/native")
if(EXISTS "${_vc_native_link}" AND NOT IS_SYMLINK "${_vc_native_link}")
    file(REMOVE_RECURSE "${_vc_native_link}")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/include/vc_reader")
if(NOT EXISTS "${_vc_native_link}")
    file(CREATE_LINK "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp" "${_vc_native_link}" RESULT _vc_native_linked SYMBOLIC)
endif()
foreach(header IN LISTS _vc_native_headers)
    if(NOT IS_SYMLINK "${_vc_native_link}")  # no symbolic links (e.g. Windows without developer mode)
        # Forward to the file in src/cpp: a copy would be a second file to #pragma once.
        # Written only when it changes, and written as it is: file(CONFIGURE) would
        # substitute an @name@ segment of the checkout path.
        set(_vc_forward "#include \"${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/${header}\"\n")
        set(_vc_forwarded "")
        if(EXISTS "${_vc_native_link}/${header}")
            file(READ "${_vc_native_link}/${header}" _vc_forwarded)
        endif()
        if(NOT _vc_forwarded STREQUAL _vc_forward)
            file(WRITE "${_vc_native_link}/${header}" "${_vc_forward}")
        endif()
    endif()
    get_filename_component(directory "${header}" DIRECTORY)
    install(FILES "src/cpp/${header}" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/vc_reader/native/${directory}")
endforeach()
add_library(vc_reader_headers INTERFACE)
add_library(vc_reader::headers ALIAS vc_reader_headers)
set_target_properties(vc_reader_headers PROPERTIES EXPORT_NAME headers)
target_compile_features(vc_reader_headers INTERFACE cxx_std_20)
target_include_directories(vc_reader_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(vc_reader_headers INTERFACE Threads::Threads Boost::headers concurrentqueue::concurrentqueue nlohmann_json::nlohmann_json)
if(MSVC)  # the Microsoft C runtime headers (MSVC, clang-cl) have no <unistd.h>
    target_compile_definitions(vc_reader_headers INTERFACE _CRT_NONSTDC_NO_WARNINGS)  # close, getpid, ...
    target_include_directories(vc_reader_headers INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/msvc>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/vc_reader/native/msvc>)
    install(FILES src/cpp/msvc/unistd.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/vc_reader/native/msvc")
endif()

add_library(vc_reader_thinning STATIC
    src/cpp/thinning/trace.cpp src/cpp/thinning/history.cpp src/cpp/thinning/distance.cpp src/cpp/thinning/skeleton.cpp
    src/cpp/distance/manhattan.cpp src/cpp/components/label.cpp)
add_library(vc_reader::thinning ALIAS vc_reader_thinning)
set_target_properties(vc_reader_thinning PROPERTIES EXPORT_NAME thinning POSITION_INDEPENDENT_CODE ON)
target_link_libraries(vc_reader_thinning PUBLIC vc_reader::headers)
# Keep the history score's float32 operation order fixed across toolchains.
target_compile_options(vc_reader_thinning PRIVATE $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffp-contract=off>)
if(VC_READER_ENABLE_CUDA)
    target_sources(vc_reader_thinning PRIVATE src/cpp/thinning/kernels.cu src/cpp/thinning/trace_cuda.cu src/cpp/distance/kernels.cu src/cpp/components/kernels.cu)
    set_source_files_properties(src/cpp/thinning/trace_cuda.cu PROPERTIES COMPILE_OPTIONS "--fmad=false;--expt-relaxed-constexpr")
    set_target_properties(vc_reader_thinning PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(vc_reader_thinning PUBLIC VC_READER_CUDA=1)
    target_link_libraries(vc_reader_thinning PUBLIC CUDA::cudart)
endif()

# Patch-lattice views: orientations, crop placement, token correspondence and masks.
add_library(vc_reader_views STATIC src/cpp/views/views.cpp src/cpp/views/planner.cpp src/cpp/views/masks.cpp)
add_library(vc_reader::views ALIAS vc_reader_views)
set_target_properties(vc_reader_views PROPERTIES EXPORT_NAME views POSITION_INDEPENDENT_CODE ON)
target_link_libraries(vc_reader_views PUBLIC vc_reader::headers)
if(VC_READER_ENABLE_CUDA)
    target_sources(vc_reader_views PRIVATE src/cpp/views/kernels.cu)
    set_target_properties(vc_reader_views PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(vc_reader_views PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    target_compile_definitions(vc_reader_views PUBLIC VC_READER_CUDA=1)
    target_link_libraries(vc_reader_views PUBLIC CUDA::cudart)
endif()

add_library(vc_reader_transforms INTERFACE)
add_library(vc_reader::transforms ALIAS vc_reader_transforms)
set_target_properties(vc_reader_transforms PROPERTIES EXPORT_NAME transforms)
target_link_libraries(vc_reader_transforms INTERFACE vc_reader::headers vc_reader::thinning)

if(VC_READER_ENABLE_CUDA)
    add_library(vc_reader_transform_cuda STATIC
        src/cpp/transforms/cuda/bias_field.cu
        src/cpp/transforms/cuda/plasma_brightness_contrast.cu
        src/cpp/transforms/cuda/plasma_shadow.cu
        src/cpp/transforms/cuda/illumination.cu
        src/cpp/transforms/cuda/vignetting.cu
        src/cpp/transforms/cuda/random_tone_curve.cu
        src/cpp/transforms/cuda/multiplicative_noise.cu
        src/cpp/transforms/cuda/shot_noise.cu
        src/cpp/transforms/cuda/additive_noise.cu
        src/cpp/transforms/cuda/salt_and_pepper.cu
        src/cpp/transforms/cuda/motion_blur.cu
        src/cpp/transforms/cuda/defocus.cu
        src/cpp/transforms/cuda/zoom_blur.cu
        src/cpp/transforms/cuda/equalize.cu
        src/cpp/transforms/cuda/clahe.cu
        src/cpp/transforms/cuda/histogram_matching.cu
        src/cpp/transforms/cuda/pixel_distribution_adaptation.cu
        src/cpp/transforms/cuda/fourier_domain_adaptation.cu
        src/cpp/transforms/cuda/unsharp_mask.cu
        src/cpp/transforms/cuda/gibbs_ringing.cu
        src/cpp/transforms/cuda/ringing_overshoot.cu
        src/cpp/transforms/cuda/foreground_crop.cu
        src/cpp/transforms/cuda/channel_misalignment.cu
        src/cpp/transforms/cuda/grid_dropout.cu
        src/cpp/transforms/cuda/stripe_masking.cu
        src/cpp/transforms/cuda/foreground_dropout.cu
        src/cpp/transforms/cuda/object_dropout.cu
        src/cpp/transforms/cuda/fourier.cu
        src/cpp/transforms/cuda/dropout_mask.cu
        src/cpp/transforms/cuda/clip_outliers.cu
        src/cpp/transforms/cuda/crop_pad.cu
        src/cpp/transforms/cuda/affine.cu
        src/cpp/transforms/cuda/sheet_compression.cu
        src/cpp/transforms/cuda/strip_geometry.cu
        src/cpp/transforms/cuda/surface_perturb.cu
        src/cpp/transforms/cuda/morphology.cu
        src/cpp/transforms/cuda/remove_components.cu
        src/cpp/transforms/cuda/replace_label.cu
        src/cpp/transforms/cuda/regions.cu
        src/cpp/transforms/cuda/one_hot.cu
        src/cpp/transforms/cuda/mask_image.cu
        src/cpp/transforms/cuda/deep_supervision.cu
        src/cpp/transforms/cuda/to_pseudo_2d.cu
        src/cpp/transforms/cuda/from_pseudo_2d.cu
        src/cpp/transforms/cuda/backend.cu
        src/cpp/transforms/cuda/blank_rectangle.cu
        src/cpp/transforms/cuda/brightness_add.cu
        src/cpp/transforms/cuda/brightness_gradient.cu
        src/cpp/transforms/cuda/brightness_multiply.cu
        src/cpp/transforms/cuda/contrast.cu
        src/cpp/transforms/cuda/directional.cu
        src/cpp/transforms/cuda/elastic.cu
        src/cpp/transforms/cuda/flip.cu
        src/cpp/transforms/cuda/gamma.cu
        src/cpp/transforms/cuda/gaussian_blur.cu
        src/cpp/transforms/cuda/gaussian_noise.cu
        src/cpp/transforms/cuda/geometry.cu
        src/cpp/transforms/cuda/invert.cu
        src/cpp/transforms/cuda/local_contrast.cu
        src/cpp/transforms/cuda/local_field.cu
        src/cpp/transforms/cuda/local_gamma.cu
        src/cpp/transforms/cuda/local_smoothing.cu
        src/cpp/transforms/cuda/low_resolution.cu
        src/cpp/transforms/cuda/median_filter.cu
        src/cpp/transforms/cuda/medial_surface.cu
        src/cpp/transforms/cuda/label_analysis.cu
        src/cpp/transforms/cuda/normalization.cu
        src/cpp/transforms/cuda/oriented_blur.cu
        src/cpp/transforms/cuda/random_binary_operator.cu
        src/cpp/transforms/cuda/resident.cu
        src/cpp/transforms/cuda/rician_noise.cu
        src/cpp/transforms/cuda/rotate90.cu
        src/cpp/transforms/cuda/sharpen.cu
        src/cpp/transforms/cuda/slice_illumination.cu
        src/cpp/transforms/cuda/smear.cu
        src/cpp/transforms/cuda/distance_transform.cu
        src/cpp/transforms/cuda/structure_tensor.cu
        src/cpp/transforms/cuda/ridges.cu
        src/cpp/transforms/cuda/coherence_enhancing_diffusion.cu
        src/cpp/transforms/cuda/statistics.cu
        src/cpp/transforms/cuda/thick_slice.cu
        src/cpp/transforms/cuda/transpose.cu
    )
    add_library(vc_reader::transforms_cuda ALIAS vc_reader_transform_cuda)
    set_target_properties(vc_reader_transform_cuda PROPERTIES EXPORT_NAME transforms_cuda
        POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(vc_reader_transform_cuda PUBLIC VC_READER_CUDA=1)
    target_compile_options(vc_reader_transform_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    target_link_libraries(vc_reader_transform_cuda PUBLIC vc_reader::thinning vc_reader::headers CUDA::cudart CUDA::cufft)
    target_link_libraries(vc_reader_transforms INTERFACE vc_reader::transforms_cuda)
endif()
