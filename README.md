# beat_this_cpp

A C/C++ library for the neural beat and downbeat tracker
[Beat This!](https://github.com/CPJKU/beat_this). It is a C++ implementation with a C API and a
header-only C++ wrapper, prebuilt for Linux, macOS and Windows.

The original Beat This! consists of PyTorch models and pre- and post-processing in Python.
This repository:

- converts the PyTorch models to `.pte` files that the [ExecuTorch](https://github.com/pytorch/executorch)
  runtime (C++) can load and run,
- implements the Python processing (resampling, log-mel spectrogram, chunking, peak picking) in C++,
- provides it as a shared library with a C API (`beat_this.h`) and a header-only C++17 wrapper
  (`beat_this.hpp`).

It's meant for offline processing in desktop applications: give it the samples of a whole
recording at any sample rate, and it returns the beat and downbeat times in seconds.

```c
beat_this_model* model;
beat_this_model_load_file("beat_this_final0_xnnpack.pte", &model);
beat_this_result* result;
beat_this_analyze(model, samples, num_frames, num_channels, sample_rate, NULL, NULL, &result);
/* beat_this_result_beats(result), beat_this_result_downbeats(result): times in seconds */
beat_this_result_free(result);
beat_this_model_free(model);
```

## Usage

**To use the library, start with the example project:
[beat_this_cpp_example](https://github.com/tamaskenez/beat_this_cpp_example).** It shows what to
download, how to set up a CMake project with it and how to call the API from C and C++.

The [releases](https://github.com/tamaskenez/beat_this_cpp/releases) of this repository come in
two kinds:

- **`models-v*`**: the models as `.pte` files: `final0` (the default, the best results) and
  `small0` (smaller and faster). They don't depend on the platform.
- **`v*`**: the prebuilt shared library for each platform, with the ExecuTorch runtime libraries
  it uses, the headers, a CMake package and the licenses.

A library release can load only `.pte` files of its own format version: use the models release
named in the library release's notes.

Prebuilt platforms:

| Platform     | Requirements                                                       |
|--------------|--------------------------------------------------------------------|
| Linux x64    | glibc 2.34 and libstdc++ of GCC 12 or newer (e.g. Ubuntu 22.04+, Debian 12+, Fedora 36+) |
| macOS arm64  | macOS 14 or newer                                                  |
| Windows x64  | Visual C++ runtime (as for any MSVC-built DLL)                    |

The API is documented in the headers:
[`beat_this.h`](src/beat_this_cpp/include/beat_this/beat_this.h) and
[`beat_this.hpp`](src/beat_this_cpp/include/beat_this/beat_this.hpp).

### Debug builds of your application

Only Release builds of the library are published (the ExecuTorch libraries of its pip package are
Release builds too), but they work in Debug builds of your application as well, including on
Windows. There, a Debug executable and a Release DLL use different C runtimes, which is safe only
if no memory, C++ standard library objects or exceptions cross the DLL boundary. The C API is
designed to meet that rule, and the C++ wrapper is header-only, so it's compiled into your
application with your settings. Both work from Debug code.

### macOS: quarantine

The libraries aren't signed with an Apple Developer ID. Files downloaded with a browser get the
quarantine attribute, and macOS then refuses to load the libraries. The example's download script
uses curl, which doesn't set it. If you downloaded a release with a browser, remove the attribute
from the unpacked folder:

```sh
xattr -dr com.apple.quarantine beat_this-<version>-macos-arm64
```

## Accuracy

The C++ implementation follows the Python one step by step, and its tests compare each step with
the output of the original code. The only intended difference is the resampler: it uses
[r8brain-free-src](https://github.com/avaneev/r8brain-free-src) (MIT) instead of soxr (LGPL), set up
to match soxr's quality. In our comparisons the beat and downbeat times are the same as those of
the Python implementation, except for occasional one-frame (20 ms) differences.

## Building from source

You only need this to work on the library itself. The CI script,
[`.github/workflows/ci.yml`](.github/workflows/ci.yml), runs the same steps on all three platforms.

Requirements:

- CMake 3.31 or newer and a C++23 compiler (GCC 11+, a recent Clang/Xcode or Visual Studio 2022)
- Python 3, for the `executorch` pip package, whose prebuilt C++ libraries the library links, and
  for exporting the models
- [Conan 2](https://conan.io), for the C++ dependencies: r8brain-free-src, pocketfft, {fmt} and
  GoogleTest
- On Windows, Git Bash for the shell scripts

```sh
git clone https://github.com/tamaskenez/beat_this_cpp.git
cd beat_this_cpp
git submodule update --init _submodules/beat_this

# Python packages, versions pinned in python/requirements.txt. Keep this environment active:
# CMake finds the ExecuTorch libraries through it.
python3 -m venv _venv
source _venv/bin/activate          # Windows: source _venv/Scripts/activate
pip install -r python/requirements.txt
pip install --no-deps -e _submodules/beat_this

# Exports the models to _export/ (beat_this_small0_xnnpack.pte, beat_this_final0_xnnpack.pte) and
# writes the reference data the C++ tests compare with. Downloads the checkpoints first.
python python/export_executorch.py

# The C++ dependencies, into _d/
pip install conan && conan profile detect
./1_build_conan.sh

cmake -B build -D CMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release
cmake --install build --config Release --prefix install
```

`install/` then has the same contents as a library release.

To publish releases, run the GitHub workflows manually: `release_models.yml` exports and tests the
models, and `release_library.yml` builds and tests the library on all platforms against a models
release.

## License

beat_this_cpp is MIT licensed, see [LICENSE](LICENSE). The binaries also contain third-party code,
mostly ExecuTorch and its dependencies, under permissive licenses (BSD, MIT, Apache-2.0, and
MPL-2.0 for Eigen). Their notices are in [`licenses/`](licenses/README.md) and are installed with
the library. If you ship the libraries, ship these notices with them. The models are
converted from the Beat This! checkpoints, which are MIT licensed too; that license is included in
the models release.

## Credits

Kudos to the authors of Beat This!, Francesco Foscarin, Jan Schlüter and Gerhard Widmer (Johannes
Kepler University and Linz Institute of Technology, Linz, Austria). If you use the models in
research, please cite their paper,
[*Beat This! Accurate Beat Tracking Without DBN Postprocessing*](https://arxiv.org/abs/2407.21658)
(ISMIR 2024); see [their repository](https://github.com/CPJKU/beat_this) for the BibTeX.
