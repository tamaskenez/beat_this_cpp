set(BEAT_THIS_VERSION 0.1.0)

# Stricter warnings for our own code. Headers of imported packages (ExecuTorch, gtest, r8brain) are
# system headers, so they don't warn. -Wsign-conversion is left out: it only flags signed indices
# into containers here (and GCC leaves it out of -Wconversion for C++). CI builds with
# CMAKE_COMPILE_WARNING_AS_ERROR=ON.
function(beat_this_enable_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion
                -Wno-sign-conversion)  # Clang includes it in -Wconversion, GCC does not
    endif()
endfunction()

# --- beat_this_core: all the pipeline stages, internal (namespace beat_this::internal) ---
# Linked into the beat_this shared library and directly into the unit tests.
add_library(beat_this_core STATIC
        constants.h
        resample.h resample.cpp
        logmel.h logmel.cpp
        chunking.h chunking.cpp
        model.h model.cpp
        postprocess.h postprocess.cpp
        pipeline.h pipeline.cpp
)
beat_this_enable_warnings(beat_this_core)
target_include_directories(beat_this_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# executorch_libraries is set in the top-level CMakeLists.txt.
target_link_libraries(beat_this_core
        PUBLIC ${executorch_libraries}
        PRIVATE r8brain-free-src::r8brain-free-src pocketfft::pocketfft fmt::fmt
)
set_target_properties(beat_this_core PROPERTIES
        POSITION_INDEPENDENT_CODE ON  # it goes into a shared library
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
)

# --- beat_this: the shared library with the C API of include/beat_this/beat_this.h ---
# Only the C functions are exported; ExecuTorch and the C++ internals stay hidden. The C API
# keeps C runtime objects from crossing the library boundary, so a consumer can use a build of
# the library made with another C runtime (on Windows: a Release DLL from a Debug executable).
# include/beat_this/beat_this.hpp is a header-only C++ wrapper over the C API, compiled in the
# consumer.
add_library(beat_this SHARED
        include/beat_this/beat_this.h
        include/beat_this/beat_this.hpp
        c_api.cpp
)
# beat_this_export.h defines BEAT_THIS_API: dllexport/dllimport on Windows, default visibility
# elsewhere. CMake defines beat_this_EXPORTS while building the library itself.
include(GenerateExportHeader)
beat_this_enable_warnings(beat_this)
generate_export_header(beat_this
        EXPORT_MACRO_NAME BEAT_THIS_API
        EXPORT_FILE_NAME ${CMAKE_CURRENT_BINARY_DIR}/include/beat_this/beat_this_export.h
)
# The public headers, installed to include/beat_this. The file set also adds the include
# directories (source and build tree here, <prefix>/include when installed).
target_sources(beat_this PUBLIC FILE_SET HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/include
        FILES
            include/beat_this/beat_this.h
            include/beat_this/beat_this.hpp
            ${CMAKE_CURRENT_BINARY_DIR}/include/beat_this/beat_this_export.h
)
target_compile_features(beat_this PUBLIC cxx_std_17)  # beat_this.hpp; the C header needs only C
target_compile_definitions(beat_this PRIVATE BEAT_THIS_VERSION_STRING="${BEAT_THIS_VERSION}")
target_link_libraries(beat_this PRIVATE beat_this_core)
set_target_properties(beat_this PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
)
# Static dependencies built with default visibility (r8brain and fmt from Conan) would be exported
# too, and could clash with another copy in the application. Export only the C API. (On Windows only
# the __declspec(dllexport) functions are exported anyway.)
if(APPLE)
    target_link_options(beat_this PRIVATE "LINKER:-exported_symbol,_beat_this_*")
elseif(UNIX)
    target_link_options(beat_this PRIVATE "LINKER:--exclude-libs,ALL")
endif()

include(install.cmake)

# --- tests ---
# Reference data written by python/export_executorch.py. Tests that need a missing file skip.
add_library(beat_this_test_data STATIC test_data.h test_data.cpp)
beat_this_enable_warnings(beat_this_test_data)
target_include_directories(beat_this_test_data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(beat_this_test_data PUBLIC
        BEAT_THIS_EXPORT_DIR="${PROJECT_SOURCE_DIR}/_export"
)
target_link_libraries(beat_this_test_data PUBLIC GTest::gtest PRIVATE fmt::fmt)

# Unit tests of the stages, against the internal library.
add_executable(beat_this_core_test
        resample_test.cpp
        logmel_test.cpp
        chunking_test.cpp
        model_test.cpp
        postprocess_test.cpp
        pipeline_test.cpp
)
target_link_libraries(beat_this_core_test PRIVATE
        beat_this_core
        beat_this_test_data
        GTest::gtest_main
)
copy_runtime_dlls(beat_this_core_test)
beat_this_enable_warnings(beat_this_core_test)
gtest_discover_tests(beat_this_core_test)

# End-to-end test through the public API (C++ wrapper -> C API -> shared library).
add_executable(beat_this_api_test api_test.cpp)
target_link_libraries(beat_this_api_test PRIVATE
        beat_this
        beat_this_test_data
        GTest::gtest_main
)
copy_runtime_dlls(beat_this_api_test beat_this)
beat_this_enable_warnings(beat_this_api_test)
gtest_discover_tests(beat_this_api_test)
