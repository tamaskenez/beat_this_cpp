add_executable(01_executorch_helloworld main.cpp)

# executorch_libraries is set in the top-level CMakeLists.txt, for either the in-tree build
# or the pip package.
target_link_libraries(01_executorch_helloworld PRIVATE
        ${executorch_libraries}
        GTest::gtest_main
)

copy_runtime_dlls(01_executorch_helloworld)
gtest_discover_tests(01_executorch_helloworld)
