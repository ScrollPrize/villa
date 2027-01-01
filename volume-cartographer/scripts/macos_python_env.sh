#!/usr/bin/env bash
# Print export statements so a Python bindings build uses Homebrew LLVM
# instead of Apple Clang. Apple Clang dies in FindOpenMP (it reports as
# AppleClang, not Clang) and cannot compile std::jthread even with the
# OpenMP stub. LLVM's ar/ranlib are required: Apple's ranlib cannot read
# ThinLTO objects (`ranlib: Invalid record`).
#
#   eval "$(scripts/macos_python_env.sh)"
#   uv pip install .
#
# From vesuvius/:
#   eval "$(../volume-cartographer/scripts/macos_python_env.sh)"
#   uv sync --extra models
#
# Install formulae first: scripts/build_macos.sh --install-deps --deps-only
# (issue #2728). Do not execute this file in a way that skips eval; the
# parent shell needs the exports.

set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "macos_python_env.sh is for macOS only." >&2
  exit 1
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required. Install it from https://brew.sh/" >&2
  exit 1
fi

brew_prefix="$(brew --prefix)"
llvm_bin="$brew_prefix/opt/llvm/bin"
if [[ ! -x "$llvm_bin/clang++" || ! -x "$llvm_bin/llvm-ar" || ! -x "$llvm_bin/llvm-ranlib" ]]; then
  echo "Homebrew LLVM not found at $llvm_bin." >&2
  echo "From volume-cartographer/: scripts/build_macos.sh --install-deps --deps-only" >&2
  exit 1
fi

if ! command -v xcrun >/dev/null 2>&1; then
  echo "xcrun not found; install Xcode Command Line Tools." >&2
  exit 1
fi
sdkroot="${SDKROOT:-$(xcrun --show-sdk-path)}"

cmake_args=(
  "-DCMAKE_C_COMPILER=$llvm_bin/clang"
  "-DCMAKE_CXX_COMPILER=$llvm_bin/clang++"
  "-DCMAKE_AR=$llvm_bin/llvm-ar"
  "-DCMAKE_RANLIB=$llvm_bin/llvm-ranlib"
  "-DCMAKE_C_COMPILER_AR=$llvm_bin/llvm-ar"
  "-DCMAKE_C_COMPILER_RANLIB=$llvm_bin/llvm-ranlib"
  "-DCMAKE_CXX_COMPILER_AR=$llvm_bin/llvm-ar"
  "-DCMAKE_CXX_COMPILER_RANLIB=$llvm_bin/llvm-ranlib"
  "-DCMAKE_NM=$llvm_bin/llvm-nm"
  "-DCMAKE_STRIP=$llvm_bin/llvm-strip"
  "-DCMAKE_INSTALL_NAME_TOOL=$llvm_bin/llvm-install-name-tool"
  "-DCMAKE_C_FLAGS_INIT=-include float.h"
  "-DCMAKE_CXX_FLAGS_INIT=-include float.h"
  "-DCMAKE_OSX_DEPLOYMENT_TARGET=13.3"
)

eigen_prefix="$(brew --prefix eigen 2>/dev/null || true)"
if [[ -n "$eigen_prefix" && -d "$eigen_prefix/share/eigen3/cmake" ]]; then
  cmake_args+=("-DEigen3_DIR=$eigen_prefix/share/eigen3/cmake")
fi

nlohmann_dir="$brew_prefix/opt/nlohmann-json/share/cmake/nlohmann_json"
if [[ -d "$nlohmann_dir" ]]; then
  cmake_args+=("-Dnlohmann_json_DIR=$nlohmann_dir")
fi

prefix_path="$brew_prefix"
pkg_config_add=""
for keg in qtbase lapack openblas openssl@3 sqlite; do
  if [[ -d "$brew_prefix/opt/$keg" ]]; then
    prefix_path="$brew_prefix/opt/$keg:$prefix_path"
    if [[ "$keg" != "qtbase" && -d "$brew_prefix/opt/$keg/lib/pkgconfig" ]]; then
      pkg_config_add="${pkg_config_add:+$pkg_config_add:}$brew_prefix/opt/$keg/lib/pkgconfig"
    fi
  fi
done

# CMAKE_ARGS is parsed by scikit-build-core with shlex.split(), so each item
# must be shell-quoted individually (e.g. "-DCMAKE_C_FLAGS_INIT=-include float.h"
# and paths containing spaces stay single tokens).
quote() { printf '%q' "$1"; }
cmake_args_str=""
for arg in "${cmake_args[@]}"; do
  cmake_args_str="${cmake_args_str:+$cmake_args_str }$(quote "$arg")"
done

# stdout is eval'd by the parent shell; status goes to stderr.
echo "export HOMEBREW_PREFIX=$(quote "$brew_prefix")"
echo "export SDKROOT=$(quote "$sdkroot")"
echo "export CC=$(quote "$llvm_bin/clang")"
echo "export CXX=$(quote "$llvm_bin/clang++")"
echo "export PATH=$(quote "$llvm_bin:${PATH}")"
echo "export CMAKE_PREFIX_PATH=$(quote "${CMAKE_PREFIX_PATH:+$CMAKE_PREFIX_PATH:}$prefix_path")"
if [[ -n "$pkg_config_add" ]]; then
  echo "export PKG_CONFIG_PATH=$(quote "$pkg_config_add${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}")"
fi
echo "export CMAKE_ARGS=$(quote "$cmake_args_str")"
echo "export CMAKE_OSX_DEPLOYMENT_TARGET=13.3"
echo "macos_python_env: using $llvm_bin/clang++ (not Apple Clang)" >&2
