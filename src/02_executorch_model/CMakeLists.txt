add_executable(02_executorch_model main.cpp npy.cpp)

# executorch::runtime also carries extension::Module and the TensorPtr helpers.
target_link_libraries(02_executorch_model PRIVATE
        ${executorch_libraries}
        GTest::gtest_main
)

# The .pte files and reference data written by python/export_executorch.py.
target_compile_definitions(02_executorch_model PRIVATE
        BEAT_THIS_EXPORT_DIR="${PROJECT_SOURCE_DIR}/_export"
)

copy_runtime_dlls(02_executorch_model)
gtest_discover_tests(02_executorch_model)
