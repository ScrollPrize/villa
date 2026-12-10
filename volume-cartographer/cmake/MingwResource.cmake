# vc_mingw_compile_resource(<rc> [<file>...])
#
# Compiles <rc>, a resource script in the build tree, into <rc>.obj next to
# it, running windres from that directory and naming only files there. The
# <file>s are the other files the script names, by bare file name, copied
# next to it; a change to one recompiles the object. Add <rc>.obj to an
# executable's sources to link the resource in.
#
# MinGW's windres hands every path on its command line, the .rc and each of
# the target's -I directories, to its preprocessor through the ANSI code
# page. A .rc compiled as an ordinary target source therefore fails when the
# checkout is under a non-ASCII directory (such as a user profile whose name
# has an accented letter): "can't popen ... Bad file descriptor".
function(vc_mingw_compile_resource rc)
    get_filename_component(directory "${rc}" DIRECTORY)
    get_filename_component(name "${rc}" NAME)
    add_custom_command(OUTPUT "${rc}.obj"
        COMMAND "${CMAKE_RC_COMPILER}" -O coff "${name}" "${name}.obj"
        WORKING_DIRECTORY "${directory}"
        DEPENDS "${rc}" ${ARGN}
        COMMENT "Compiling resource ${name}"
        VERBATIM)
endfunction()
