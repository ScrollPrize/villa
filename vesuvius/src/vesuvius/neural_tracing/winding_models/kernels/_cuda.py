"""Build small, process-local CUDA libraries on demand, without a Python extension ABI."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def compile_cuda(name: str, source: str, capability: tuple[int, int], *flags: str) -> ctypes.CDLL:
    home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    nvcc = shutil.which(str(Path(home) / "bin/nvcc")) or shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError(f"CUDA {name} requires nvcc. Set CUDA_HOME to the CUDA toolkit directory.")
    with tempfile.TemporaryDirectory(prefix=f"atlas-{name}-") as tmp:
        src, output = Path(tmp) / f"{name}.cu", Path(tmp) / f"{name}.so"
        src.write_text(source)
        cmd = [nvcc, "-O3", "-std=c++17", f"-arch=sm_{capability[0]}{capability[1]}", *flags,
               "-shared", "-Xcompiler=-fPIC", str(src), "-o", str(output)]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode:
            raise RuntimeError(f"CUDA {name} compilation failed: {res.stderr}")
        return ctypes.CDLL(str(output))
