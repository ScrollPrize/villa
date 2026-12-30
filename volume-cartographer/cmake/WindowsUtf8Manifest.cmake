# Embed cmake/windows/utf8.manifest (activeCodePage UTF-8) into every
# executable target under a directory, recursively. Windows only: other
# platforms have no use for one (villa#1979).
#
# Without this, std::filesystem::path's narrow-string constructor (and any
# other "ANSI" Win32 text conversion, including the one QString::toStdString()
# round-trips through when it lands in a std::filesystem::path) decodes UTF-8
# bytes using the system's regional code page instead of UTF-8, silently
# mangling any non-ASCII character in a path — e.g. an accented letter in the
# user's profile directory. activeCodePage=UTF-8 (Windows 10 1903+) fixes that
# for the whole process.

function(vc_embed_utf8_manifest directory)
    get_property(targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS targets)
        get_target_property(type ${target} TYPE)
        if(type STREQUAL "EXECUTABLE")
            target_sources(${target} PRIVATE "${VC_UTF8_MANIFEST_RC}")
            # windres writes no depfile; source properties are per directory.
            set_property(SOURCE "${VC_UTF8_MANIFEST_RC}" TARGET_DIRECTORY ${target}
                         PROPERTY OBJECT_DEPENDS "${VC_UTF8_MANIFEST}")
        endif()
    endforeach()
    get_property(subdirectories DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
    foreach(subdirectory IN LISTS subdirectories)
        vc_embed_utf8_manifest("${subdirectory}")
    endforeach()
endfunction()

# CMake's MSVC-like link step runs in two passes (cmake -E vs_link_exe
# --manifests) that always append their own /MANIFEST /MANIFESTFILE: after
# any linker options a target sets, so an explicit /MANIFEST:EMBED here gets
# overridden before lld-link/link.exe ever sees it. Embedding our own
# manifest resource instead, the same way as the MinGW branch below, and
# disabling CMake's pass with /MANIFEST:NO avoids that fight entirely.
function(vc_disable_default_manifest directory)
    get_property(targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS targets)
        get_target_property(type ${target} TYPE)
        if(type STREQUAL "EXECUTABLE")
            target_link_options(${target} PRIVATE "/MANIFEST:NO")
        endif()
    endforeach()
    get_property(subdirectories DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
    foreach(subdirectory IN LISTS subdirectories)
        vc_disable_default_manifest("${subdirectory}")
    endforeach()
endfunction()

if(MINGW OR (WIN32 AND MSVC))
    # The .rc names the manifest by its bare file name, next to it in the
    # build tree: windres opens files through the ANSI code page, so an
    # absolute path into a source tree under a non-ASCII directory would not
    # open. configure_file re-runs CMake when the manifest changes.
    set(VC_UTF8_MANIFEST "${CMAKE_BINARY_DIR}/vc_utf8.manifest")
    configure_file("${CMAKE_SOURCE_DIR}/cmake/windows/utf8.manifest"
                   "${VC_UTF8_MANIFEST}" COPYONLY)
    set(VC_UTF8_MANIFEST_RC "${CMAKE_BINARY_DIR}/vc_utf8_manifest.rc")
    configure_file("${CMAKE_SOURCE_DIR}/cmake/windows/utf8_manifest.rc.in"
                   "${VC_UTF8_MANIFEST_RC}" COPYONLY)
    vc_embed_utf8_manifest("${CMAKE_SOURCE_DIR}")
    if(MSVC)
        vc_disable_default_manifest("${CMAKE_SOURCE_DIR}")
    endif()
endif()
