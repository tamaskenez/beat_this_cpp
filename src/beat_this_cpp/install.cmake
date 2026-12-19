# Installs the beat_this shared library as a CMake package:
#
#   <prefix>/include/beat_this/   beat_this.h (C API), beat_this.hpp (C++ wrapper), beat_this_export.h
#   <prefix>/bin/                 beat_this.dll and the ExecuTorch DLLs (Windows)
#   <prefix>/lib/                 libbeat_this.{so,dylib} and the ExecuTorch libraries next to it
#                                 (it finds them through its rpath, $ORIGIN / @loader_path, which
#                                 the executorch package adds);
#                                 beat_this.lib (Windows)
#   <prefix>/lib/cmake/beat_this/ the package: find_package(beat_this CONFIG) gives beat_this::beat_this
#   <prefix>/licenses/            the licenses of beat_this_cpp and of the third-party code in the
#                                 libraries (see licenses/README.md); applications must ship them
#
#   cmake --build build --config Release
#   cmake --install build --config Release --prefix <prefix>
#
# The package has no dependencies of its own: ExecuTorch and the internals are linked privately
# (r8brain, pocketfft and fmt statically, ExecuTorch as the shared libraries installed with it), and the
# library exports only the C API. So the Release build also serves Debug consumers, including on
# Windows. The consumer must ship the files of beat_this_RUNTIME_LIBRARIES (set by the package)
# with its application. src/beat_this_cpp/install_test is an example consumer.

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(beat_this_cmake_dir ${CMAKE_INSTALL_LIBDIR}/cmake/beat_this)

install(TARGETS beat_this
        EXPORT beat_this_targets
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        FILE_SET HEADERS DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# The executorch package also links the absolute path of its pip install into the rpath, which
# CMake doesn't remove on install: remove it (and any other absolute rpath), so the installed
# library looks for the ExecuTorch libraries only next to itself and contains no build machine paths.
if(NOT WIN32)
    install(CODE "set(beat_this_installed_library \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:beat_this>\")")
    install(SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/strip_absolute_rpaths.cmake)
endif()

# The shared libraries beat_this needs, found at install time by following its dependencies:
# only those of ExecuTorch. They go next to it: DLLs to bin, .so/.dylib to lib.
if(WIN32)
    set(beat_this_dependency_dir ${CMAKE_INSTALL_BINDIR})
else()
    set(beat_this_dependency_dir ${CMAKE_INSTALL_LIBDIR})
endif()
install(CODE "
    set(beat_this_built_library \"$<TARGET_FILE:beat_this>\")
    set(beat_this_dependency_search_dir \"${EXECUTORCH_RUNTIME_LIBRARY_DIR}\")
    set(beat_this_dependency_dir \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${beat_this_dependency_dir}\")
")
install(SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/install_runtime_dependencies.cmake)

install(DIRECTORY ${PROJECT_SOURCE_DIR}/licenses/ DESTINATION licenses)
install(FILES ${PROJECT_SOURCE_DIR}/LICENSE DESTINATION licenses/beat_this_cpp)

install(EXPORT beat_this_targets
        NAMESPACE beat_this::
        FILE beat_thisTargets.cmake
        DESTINATION ${beat_this_cmake_dir}
)
configure_package_config_file(beat_thisConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/beat_thisConfig.cmake
        INSTALL_DESTINATION ${beat_this_cmake_dir}
        PATH_VARS CMAKE_INSTALL_BINDIR CMAKE_INSTALL_LIBDIR
)
# 0.x: a new minor version may break the API.
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/beat_thisConfigVersion.cmake
        VERSION ${BEAT_THIS_VERSION}
        COMPATIBILITY SameMinorVersion
)
install(FILES
            ${CMAKE_CURRENT_BINARY_DIR}/beat_thisConfig.cmake
            ${CMAKE_CURRENT_BINARY_DIR}/beat_thisConfigVersion.cmake
        DESTINATION ${beat_this_cmake_dir}
)
