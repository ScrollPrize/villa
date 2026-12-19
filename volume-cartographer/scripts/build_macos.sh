#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  scripts/build_macos.sh [--install-deps] [--deps-only] [--ccache|--sccache] [--quickbuild] [--build-dir DIR] [--jobs N]

Build VC3D natively on macOS with Homebrew LLVM/Clang.

Options:
  --install-deps   Install missing Homebrew formulae before configuring.
  --deps-only      Install/check formulae, then stop. Use this before a
                   Python bindings build (`uv pip install` / `uv sync`);
                   Apple Clang cannot compile that tree.
  --ccache         Enable ccache (installed when combined with --install-deps).
  --sccache        Enable sccache (installed when combined with --install-deps).
  --quickbuild     Use QuickBuild (O1, PCH, no LTO) for compile checks.
                   Defaults to the preset's RelWithDebInfo for packaging.
  --build-dir DIR  Override the default build directory: build-macos
  --jobs N         Parallel build jobs. Defaults to the host CPU count.
USAGE
}

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script is for macOS only." >&2
  exit 1
fi

# Run from the volume-cartographer source root so `cmake --preset` finds
# CMakePresets.json regardless of caller cwd.
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

install_deps=0
deps_only=0
use_ccache=0
use_sccache=0
quickbuild=0
build_dir="build-macos"
jobs="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-deps)
      install_deps=1
      shift
      ;;
    --deps-only)
      deps_only=1
      shift
      ;;
    --ccache)
      use_ccache=1
      shift
      ;;
    --sccache)
      use_sccache=1
      shift
      ;;
    --quickbuild)
      quickbuild=1
      shift
      ;;
    --build-dir)
      build_dir="${2:?missing value for --build-dir}"
      shift 2
      ;;
    --jobs)
      jobs="${2:?missing value for --jobs}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if (( use_ccache && use_sccache )); then
  echo "--ccache and --sccache are mutually exclusive" >&2
  exit 2
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required. Install it from https://brew.sh/ and rerun this script." >&2
  exit 1
fi

brew_prefix="$(brew --prefix)"
export HOMEBREW_PREFIX="$brew_prefix"
deps_started=$SECONDS
required_formulae=(
  llvm
  # LLVM's Fortran frontend; lives in its own keg (Homebrew's llvm formula
  # deliberately doesn't ship flang). PaStiX enables Fortran for a tiny
  # configure-time check.
  flang
  cmake
  ninja
  pkgconf
  # qtbase includes all linked Qt modules, qmake and macdeployqt. Retain SVG,
  # image-format plugins and translations without pulling in the entire Qt
  # suite (WebEngine, Quick3D, Charts, Virtual Keyboard, etc.).
  qtbase
  qtsvg
  qtimageformats
  qttranslations
  ceres-solver
  eigen
  opencv
  c-blosc
  c-blosc2
  concurrentqueue
  zstd
  lz4
  boost
  libtiff
  libpng
  jpeg-turbo
  curl
  nlohmann-json
  sqlite
  # vc_object_store links OpenSSL::Crypto; keg-only, see prefix loop below.
  openssl@3
  lapack
  # OpenBLAS provides cblas_* with the legacy ILP32 symbol names PaStiX
  # expects. Accelerate.framework's BLAS hides those symbols when linked
  # with -fuse-ld=lld + thin LTO, so we force PaStiX onto OpenBLAS instead.
  openblas
  # OpenMP runtime. CMake links this formula rather than the copy in the llvm
  # keg, because OpenBLAS already loads it and two copies crash the process.
  libomp
  scotch
  hwloc
  # gcc stays in the deps list: OpenBLAS/lapack carry a libgfortran runtime
  # dependency even though we no longer use gfortran as the compiler.
  gcc
)
if (( use_ccache )) && ! command -v ccache >/dev/null 2>&1; then
  required_formulae+=(ccache)
fi
if (( use_sccache )) && ! command -v sccache >/dev/null 2>&1; then
  required_formulae+=(sccache)
fi

missing=()
for formula in "${required_formulae[@]}"; do
  if ! brew list --versions "$formula" >/dev/null 2>&1; then
    missing+=("$formula")
  fi
done

if (( ${#missing[@]} > 0 )); then
  if (( install_deps )); then
    brew install "${missing[@]}"
  else
    echo "Missing Homebrew formulae: ${missing[*]}" >&2
    echo "Install them with:" >&2
    echo "  brew install ${missing[*]}" >&2
    echo "or rerun this script with --install-deps." >&2
    exit 1
  fi
fi
echo "macOS build: Homebrew dependency setup: $((SECONDS - deps_started))s"

llvm_bin="$brew_prefix/opt/llvm/bin"
if [[ ! -x "$llvm_bin/clang++" ]]; then
  echo "Homebrew LLVM compiler not found at $llvm_bin/clang++." >&2
  exit 1
fi
if (( deps_only )); then
  echo "macOS build: --deps-only, skipping configure and ninja."
  echo "For Python bindings, from this directory:"
  echo "  eval \"\$(scripts/macos_python_env.sh)\""
  echo "  uv pip install ."
  echo "Or from vesuvius/: eval the same script, then uv sync --extra models."
  exit 0
fi
# Put llvm_bin first so llvm-strip / llvm-nm / llvm-install-name-tool are found
# without falling back to Apple's /usr/bin/*.
export PATH="$llvm_bin:$PATH"

# Homebrew LLVM's clang++ needs SDKROOT pointing at the active Xcode/CLT SDK
# so its libc++ headers compose correctly with the C SDK headers (otherwise
# Xcode 16's _string.h sees `size_t` in std:: only and fails to compile).
# SDKROOT is the *only* Apple-toolchain dependency we keep — there is no
# Homebrew replacement for the macOS system headers or libSystem.
if command -v xcrun >/dev/null 2>&1; then
  export SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"
fi

extra_cmake_args=()
if (( quickbuild )); then
  extra_cmake_args+=("-DCMAKE_BUILD_TYPE=QuickBuild" "-DVC_QUICKBUILD_OPT_LEVEL=1")
fi
if (( use_ccache )); then
  extra_cmake_args+=("-DVC_USE_CCACHE=ON" "-DVC_USE_SCCACHE=OFF")
  ccache --zero-stats
fi
if (( use_sccache )); then
  extra_cmake_args+=("-DVC_USE_CCACHE=OFF" "-DVC_USE_SCCACHE=ON")
  sccache --zero-stats
fi
# Eigen ships its CMake config under <prefix>/share/eigen3/cmake. Derive
# the prefix via `brew --prefix eigen` so a Homebrew revision bump (eigen
# 3.4.0_1 → 3.4.0_2 → 3.5.x …) doesn't rot the script.
eigen_prefix="$(brew --prefix eigen 2>/dev/null || true)"
if [[ -n "$eigen_prefix" && -d "$eigen_prefix/share/eigen3/cmake" ]]; then
  extra_cmake_args+=("-DEigen3_DIR=$eigen_prefix/share/eigen3/cmake")
fi
if [[ -d "$brew_prefix/opt/nlohmann-json/share/cmake/nlohmann_json" ]]; then
  extra_cmake_args+=("-Dnlohmann_json_DIR=$brew_prefix/opt/nlohmann-json/share/cmake/nlohmann_json")
fi

# lapack and openblas are keg-only on macOS (Accelerate ships LAPACK but not
# LAPACKE, which PaStiX requires; openblas would otherwise be masked by
# Accelerate). openssl@3 is keg-only and needed by vc_object_store. sqlite is
# keg-only too: without it vc_object_store links the system SQLite, which
# cannot open a store read-only once its -wal and -shm files are gone (a
# sealed or copied .vcobj). Make them discoverable by pkg-config and cmake's
# find_package.
for keg in lapack openblas openssl@3 sqlite; do
  if [[ -d "$brew_prefix/opt/$keg" ]]; then
    export PKG_CONFIG_PATH="$brew_prefix/opt/$keg/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    export CMAKE_PREFIX_PATH="$brew_prefix/opt/$keg${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
  fi
done
# Re-find SQLite so build dirs configured before the keg was added drop the
# cached system copy.
extra_cmake_args+=("-USQLite3_INCLUDE_DIR" "-USQLite3_LIBRARY")
# Force PaStiX onto OpenBLAS instead of letting morse_cmake fall back to
# Accelerate.framework — see openblas note in required_formulae above.
extra_cmake_args+=("-DBLA_VENDOR=OpenBLAS")

# PaStiX enables Fortran at configure time even with PASTIX_WITH_FORTRAN=OFF.
# Use LLVM's flang (from the Homebrew flang keg) so the toolchain stays
# clang/flang end-to-end.
flang_bin="$(brew --prefix flang 2>/dev/null || true)/bin/flang"
if [[ -x "$flang_bin" ]]; then
  export FC="$flang_bin"
  extra_cmake_args+=("-DCMAKE_Fortran_COMPILER=$flang_bin")
else
  echo "Homebrew flang not found at $flang_bin (run with --install-deps)" >&2
  exit 1
fi

configure_started=$SECONDS
cmake --preset macos-homebrew-llvm \
  -B "$build_dir" \
  "${extra_cmake_args[@]}"
echo "macOS build: CMake configure: $((SECONDS - configure_started))s"

build_started=$SECONDS
ninja -C "$build_dir" -j "$jobs"
echo "macOS build: Ninja build: $((SECONDS - build_started))s"

if (( use_ccache )); then
  ccache --show-stats
fi
if (( use_sccache )); then
  sccache --show-stats
fi
