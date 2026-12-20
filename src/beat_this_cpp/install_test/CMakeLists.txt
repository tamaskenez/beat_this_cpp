# An application using the installed beat_this package; CI builds it in Debug against the Release
# install (on Windows: a Debug executable with the Release DLL).
#
#   cmake -S src/beat_this_cpp/install_test -B build_consumer -D CMAKE_PREFIX_PATH=<prefix> -D CMAKE_BUILD_TYPE=Debug
#   cmake --build build_consumer --config Debug
#   ctest --test-dir build_consumer -C Debug -V    (BEAT_THIS_TEST_PTE: the .pte to test with)
cmake_minimum_required(VERSION 3.25)
project(beat_this_install_test CXX)

find_package(beat_this 1.0 REQUIRED CONFIG)
message(STATUS "beat_this runtime libraries: ${beat_this_RUNTIME_LIBRARIES}")

add_executable(beat_this_consumer main.cpp)
target_link_libraries(beat_this_consumer PRIVATE beat_this::beat_this)
set_target_properties(beat_this_consumer PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

# Windows has no rpath: the executable needs the DLLs next to it. (On macOS and Linux it finds
# libbeat_this through its build rpath, and libbeat_this finds the ExecuTorch libraries itself.)
if(WIN32)
    add_custom_command(TARGET beat_this_consumer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${beat_this_RUNTIME_LIBRARIES} $<TARGET_FILE_DIR:beat_this_consumer>
    )
endif()

set(BEAT_THIS_TEST_PTE "${CMAKE_CURRENT_SOURCE_DIR}/../../../_export/beat_this_small0_xnnpack.pte"
    CACHE FILEPATH "Model to run the test with")
enable_testing()
add_test(NAME consumer COMMAND beat_this_consumer "${BEAT_THIS_TEST_PTE}")
