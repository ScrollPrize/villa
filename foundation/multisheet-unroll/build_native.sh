#!/usr/bin/env bash
set -euo pipefail

# Build for direct use from this checkout with the same options as a wheel.
# Normal pip and uv installations already run this build through setuptools.
cd "$(dirname "${BASH_SOURCE[0]}")"
exec "${PYTHON:-python3}" setup.py build_ext --inplace "$@"
