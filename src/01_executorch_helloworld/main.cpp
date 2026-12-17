#include <cstdio>
#include <cstdlib>

#include <gtest/gtest.h>

#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/kernel/operator_registry.h>
#include <executorch/runtime/platform/runtime.h>

namespace et = executorch::runtime;

TEST(executorch_helloworld, T1) {
  // Must be called once before using any other ExecuTorch runtime API.
  et::runtime_init();

  // Kernels register themselves via static initializers; a non-zero count shows
  // that the kernel library was linked in (and not dropped by the linker).
  const auto kernels = et::get_registered_kernels();
  std::printf("Registered kernels: %zu\n", kernels.size());
  for (size_t i = 0; i < kernels.size() && i < 5; ++i) {
    std::printf("  %s\n", kernels[i].name_);
  }
  if (kernels.size() > 5) {
    std::printf("  ...\n");
  }

  const size_t num_backends = et::get_num_registered_backends();
  std::printf("Registered backends: %zu\n", num_backends);
  for (size_t i = 0; i < num_backends; ++i) {
    auto name = et::get_backend_name(i);
    std::printf("  %s\n", name.ok() ? name.get() : "<error>");
  }

  // Check that a kernel can be looked up by name.
  const bool has_add = et::registry_has_op_function("aten::add.out");
  std::printf("aten::add.out available: %s\n", has_add ? "yes" : "no");

  EXPECT_TRUE(has_add);
}
