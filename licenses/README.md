# Licenses

The license of beat_this_cpp is `beat_this_cpp/LICENSE` (MIT). The binaries of an installation
also contain third-party code, whose licenses are in the other folders here. An application that
ships the libraries must ship these notices with them.

| Folder        | Component                                    | License                  | Contained in |
|---------------|----------------------------------------------|--------------------------|--------------|
| `pocketfft`   | [pocketfft](https://gitlab.mpcdf.mpg.de/mtr/pocketfft) (C++ header-only) | BSD-3-Clause | beat_this, executorch_kernels_optimized |
| `r8brain`     | [r8brain-free-src](https://github.com/avaneev/r8brain-free-src) (with Takuya Ooura's FFT, "You may use, copy, modify and distribute this code for any purpose (include commercial use) and without fee") | MIT | beat_this |
| `fmt`         | [{fmt}](https://github.com/fmtlib/fmt) | MIT | beat_this |
| `executorch`  | [ExecuTorch](https://github.com/pytorch/executorch) | BSD-3-Clause | executorch* |
| `flatbuffers` | [FlatBuffers](https://github.com/google/flatbuffers) | Apache-2.0 | executorch |
| `xnnpack`     | [XNNPACK](https://github.com/google/XNNPACK) | BSD-3-Clause | executorch_backend_xnnpack |
| `kleidiai`    | [KleidiAI](https://gitlab.arm.com/kleidi/kleidiai), Copyright 2024 Arm Limited and/or its affiliates | Apache-2.0 | executorch_backend_xnnpack, executorch_kernels_optimized (Arm64 only) |
| `cpuinfo`     | [cpuinfo](https://github.com/pytorch/cpuinfo) | BSD-2-Clause | executorch_backend_xnnpack, executorch_threadpool, executorch_kernels_optimized |
| `pthreadpool` | [pthreadpool](https://github.com/google/pthreadpool) | BSD-2-Clause | executorch_backend_xnnpack, executorch_threadpool |
| `fp16`        | [FP16](https://github.com/Maratyszcza/FP16)  | MIT                      | executorch_backend_xnnpack, executorch_kernels_optimized |
| `fxdiv`       | [FXdiv](https://github.com/Maratyszcza/FXdiv) | MIT                     | executorch_backend_xnnpack |
| `eigen`       | [Eigen](https://gitlab.com/libeigen/eigen) | MPL-2.0 (some files BSD, Apache-2.0, MINPACK; see `COPYING.README`) | executorch_kernels_optimized |

Eigen is used unmodified; its source code is available at https://gitlab.com/libeigen/eigen
(MPL-2.0 section 3.2). The ExecuTorch libraries are those of the `executorch` pip package; their
third-party code was identified from the symbols of the libraries, and the license texts were taken
from the ExecuTorch sources.
