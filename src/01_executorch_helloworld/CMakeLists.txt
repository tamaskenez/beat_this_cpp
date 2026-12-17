add_executable(01_executorch_helloworld main.cpp)
# `executorch` is the core runtime target of the in-tree (add_subdirectory) build,
# `executorch::kernels` the operator libraries configured there (portable ops by default).
target_link_libraries(01_executorch_helloworld PRIVATE executorch executorch::kernels)
# The ExecuTorch headers need C++17; the in-tree targets don't propagate that requirement.
target_compile_features(01_executorch_helloworld PRIVATE cxx_std_17)
