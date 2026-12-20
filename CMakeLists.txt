cmake_minimum_required(VERSION 3.31)

# The oldest macOS the libraries run on: that of the ExecuTorch libraries of the pip package
# (macosx_14_0_arm64 wheels). Without it, the build machine's macOS version would be the minimum.
# 1_build_conan.sh builds the dependencies for the same version. Must be set before project().
set(CMAKE_OSX_DEPLOYMENT_TARGET 14.0 CACHE STRING "Minimum macOS version")

project(beat_this_cpp)

# Conan 2.x CMakeDeps creates per-config targets (CONAN_LIB::*_RELEASE/_DEBUG) with only
# IMPORTED_LOCATION_<CONFIG> set. CMake 4.x validates all imported targets at configure
# time, erroring on missing locations for other configs. Setting CMP0111 OLD turns this
# back into a warning — Conan's config files select the correct variant at link time.
cmake_policy(SET CMP0111 OLD)

if(NOT CMAKE_PREFIX_PATH)
    set(CMAKE_PREFIX_PATH ${PROJECT_SOURCE_DIR}/_d)
endif()

set(CMAKE_CXX_STANDARD 20)  # Consumers need only C++17 (beat_this.hpp), see src/beat_this_cpp.
set(CMAKE_CXX_STANDARD_REQUIRED YES)

if(NOT CMAKE_DEBUG_POSTFIX)
    set(CMAKE_DEBUG_POSTFIX _d)
endif()

find_package(GTest REQUIRED CONFIG)
find_package(fmt REQUIRED CONFIG)
find_package(r8brain-free-src REQUIRED CONFIG)
find_package(pocketfft REQUIRED CONFIG)
include(GoogleTest) # gtest_discover_tests()

if(FALSE)
    add_subdirectory(_submodules/executorch)
    set(executorch_libraries executorch executorch::kernels)
else()
    # Locate the executorch pip package with the Python interpreter that has it installed.
    # Prefer the python3/python on PATH (where pip installed it, also on CI after setup-python)
    # over e.g. Xcode's framework Python, which FindPython would otherwise pick first on macOS.
    # Pass -DPython3_EXECUTABLE=... to override.
    set(Python3_FIND_UNVERSIONED_NAMES FIRST)
    set(Python3_FIND_FRAMEWORK LAST)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c
            "import importlib.util as u; s = u.find_spec('executorch'); print(list(s.submodule_search_locations)[0] if s else '')"
        OUTPUT_VARIABLE pip_executorch_install_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
    if(NOT IS_DIRECTORY "${pip_executorch_install_dir}")
        message(FATAL_ERROR "The executorch pip package is not installed for ${Python3_EXECUTABLE}")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${pip_executorch_install_dir}")
    find_package(executorch CONFIG REQUIRED)
    message(STATUS "executorch found in ${executorch_DIR}, version: ${EXECUTORCH_BUILD_VERSION}")
    message(STATUS "EXECUTORCH_RUNTIME_LIBRARY_DIR: ${EXECUTORCH_RUNTIME_LIBRARY_DIR}")
    message(STATUS "EXECUTORCH_RUNTIME_DLLS_EXTRA: ${EXECUTORCH_RUNTIME_DLLS_EXTRA}")
    # The runtime carries only primitive operators: kernels and backends are separate
    # components that register themselves when loaded, so they must be linked explicitly.
    set(executorch_libraries
        executorch::runtime
        executorch::kernels_optimized
        executorch::backend_xnnpack
        $<$<PLATFORM_ID:Darwin>:executorch::backend_coreml>
    )
endif()

# Fails with set_property can not be used on an ALIAS target.
# find_package(onnxruntime REQUIRED)


# Windows has no rpath: copy the DLLs a target links (e.g. those of the executorch pip
# package) next to it, so it runs from the build tree. Call it before gtest_discover_tests(),
# which runs the executable in a later POST_BUILD step.
#
#   copy_runtime_dlls(<target> [<shared library target>...])
#
# $<TARGET_RUNTIME_DLLS> doesn't include the DLLs that a linked shared library target uses
# privately (e.g. beat_this's ExecuTorch DLLs): name such libraries after the target to copy their
# DLLs too. (Tests in the same directory may hide this, if they copy the same DLLs first.)
function(copy_runtime_dlls target)
    if(WIN32)
        set(dlls $<TARGET_RUNTIME_DLLS:${target}>)
        foreach(library IN LISTS ARGN)
            list(APPEND dlls $<TARGET_RUNTIME_DLLS:${library}>)
        endforeach()
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${dlls} $<TARGET_FILE_DIR:${target}>
            COMMAND_EXPAND_LISTS
        )
    endif()
endfunction()

enable_testing()

add_subdirectory(src)
