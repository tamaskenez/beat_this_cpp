# Install script (see install.cmake): copies the ExecuTorch shared libraries that
# beat_this_built_library depends on (directly or through each other) to beat_this_dependency_dir.
#
# This is what install(RUNTIME_DEPENDENCY_SET) does, except that it treats every dependency whose
# path contains ".framework/" as a macOS framework and installs (or with no FRAMEWORK
# DESTINATION, fails on) the whole framework directory. With a framework Python, e.g.
# /Library/Frameworks/Python.framework (the GitHub macOS runners), the executorch pip package,
# and so the ExecuTorch libraries, are inside Python.framework.
file(GET_RUNTIME_DEPENDENCIES
        LIBRARIES "${beat_this_built_library}"
        DIRECTORIES "${beat_this_dependency_search_dir}"
        # only ExecuTorch (by name); anything else is a system library
        PRE_INCLUDE_REGEXES "executorch"
        PRE_EXCLUDE_REGEXES ".*"
        RESOLVED_DEPENDENCIES_VAR dependencies
        UNRESOLVED_DEPENDENCIES_VAR unresolved
)
if(unresolved)
    message(FATAL_ERROR "Can't find these libraries that beat_this needs: ${unresolved}")
endif()
file(INSTALL ${dependencies} DESTINATION "${beat_this_dependency_dir}" TYPE SHARED_LIBRARY FOLLOW_SYMLINK_CHAIN)
