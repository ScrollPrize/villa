"""Optional deterministic rank-local CUDA evaluation of the Atlas native-quad targets.

Workers only bin quads. Each device thread visits a voxel's candidates in the
reference order, first finding the closest sheet and then its nearest rival.
"""
from __future__ import annotations

import ctypes
import functools
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import torch

from ._exact_quad_sdf import _GEOMETRY, _load_native_lib


def pack_quads(side, sheets, *, shell, half):
    """CPU-only packing and stable block lists, safe in DataLoader processes."""
    lib = _load_native_lib()
    if lib is None:
        raise RuntimeError("CUDA quad binning requires the C++17 Atlas helper")
    n = sum(len(sh["quads"]) for sh in sheets)
    packed = np.empty((n, 24), np.float32)
    start = 0
    for sid, sh in enumerate(sheets):
        count = len(sh["quads"])
        a = packed[start:start + count]
        a[:, :12] = sh["quads"].reshape(count, 12)
        a[:, 12:15] = sh["tri1_n"]
        a[:, 15:18] = sh["tri2_n"]
        a[:, 18:21] = sh["centroids"]
        a[:, 21] = sh["radii"]
        a[:, 22] = sid
        a[:, 23] = np.max(np.abs(((sh["quads"] - a[:, None, 18:21]) * a[:, None, 12:15]).sum(-1)), axis=1) + 1e-4
        start += count
    cells = ((side + 3) // 4) ** 2 * ((side + 7) // 8)
    offsets = np.zeros(cells + 1, np.int32)
    args = (side, shell + half + 1e-3, n, packed.ctypes.data, offsets.ctypes.data)
    size = lib.bin_quads(*args, None)
    if size < 0:
        raise OverflowError("Too many Atlas quad candidates")
    ids = np.empty(size, np.int32)
    lib.bin_quads(*args, ids.ctypes.data)
    return tuple(map(torch.from_numpy, (packed, offsets, ids)))


# Use the very same triangle projection and diagonal/tie convention on both backends.
_SOURCE = '#include <cuda_runtime.h>\n#include <math_constants.h>\n' + _GEOMETRY.replace("static inline", "static __device__ inline") + r"""
struct Quad {
    Vec3 a,b,c,d, n1,n2,center;
    float radius, sheet, thickness;
};

__global__ void distances(int side, const Quad* quads, const int* offsets, const int* ids,
                          float shell, float half, float lateral, float near_normal,
                          float* d1, float* d2, bool* facing, signed char* normals,
                          short* nid1, short* nid2) {
    const int z = blockIdx.z * 4 + threadIdx.z;
    const int y = blockIdx.y * 4 + threadIdx.y;
    const int x = blockIdx.x * 8 + threadIdx.x;
    if (z >= side || y >= side || x >= side) return;
    const int cell = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const int start = offsets[cell], end = offsets[cell+1];
    const int i = (z * side + y) * side + x, size = side*side*side;
    const Vec3 p{float(z), float(y), float(x)};
    float first = CUDART_INF_F, second = CUDART_INF_F;
    int owner = -1, other = -1;
    bool face = false;
    Vec3 normal{0,0,0};
    for (int pass = 0; pass < 2; ++pass) {
        if (pass && owner < 0) break;
        for (int j = start; j < end; ++j) {
            const Quad& q = quads[ids[j]];
            const int sid = int(q.sheet);
            if (pass && sid == owner) continue;
            const float limit = pass ? fminf(second, first + half) : fminf(first, shell + 1.e-4f);
            const Vec3 v = sub3(p, q.center);
            const float r = limit + q.radius;
            if (dot3(v,v) >= r*r || fabsf(dot3(v,q.n1)) >= limit + q.thickness) continue;
            Vec3 closest, n;
            const float sq = eval_quad(p,q.a,q.b,q.c,q.d,q.n1,q.n2,closest,n);
            if (sq >= limit*limit) continue;
            const float distance = sqrtf(fmaxf(0.f, sq));
            if (pass) {
                if (distance < second) { second = distance; other = sid; }
                continue;
            }
            if (owner >= 0 && owner != sid && first < second) {
                second = first;
                other = owner;
            }
            first = distance;
            owner = sid;
            const float along = dot3(sub3(p,closest), n);
            face = fmaxf(sq - along*along, 0.f) <= lateral*lateral;
            normal = (face && distance <= near_normal) ? n : Vec3{0,0,0};
        }
    }
    d1[i] = first; d2[i] = second; facing[i] = face;
    nid1[i] = owner; nid2[i] = other;
    normals[i] = __float2int_rn(127.f * normal.z);
    normals[size+i] = __float2int_rn(127.f * normal.y);
    normals[2*size+i] = __float2int_rn(127.f * normal.x);
}

extern "C" int launch(cudaStream_t stream, int side, const Quad* packed, const int* offsets,
                      const int* ids, float shell, float half, float lateral, float near_normal,
                      float* d1, float* d2, bool* facing, signed char* normals, short* nid1, short* nid2) {
    dim3 grid((side+7)/8, (side+3)/4, (side+3)/4);
    distances<<<grid,dim3(8,4,4),0,stream>>>(side,packed,offsets,ids,shell,half,lateral,near_normal,
                                           d1,d2,facing,normals,nid1,nid2);
    return cudaGetLastError();
}
"""


@functools.lru_cache(maxsize=None)
def _kernel(capability):
    home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    nvcc = shutil.which(str(Path(home) / "bin/nvcc")) or shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("CUDA quad targets require nvcc. Set CUDA_HOME or use CPU targets.")
    with tempfile.TemporaryDirectory(prefix="atlas-quads-") as tmp:
        src, output = Path(tmp) / "quads.cu", Path(tmp) / "quads.so"
        src.write_text(_SOURCE)
        cmd = [nvcc, "-O3", "-std=c++17", f"-arch=sm_{capability[0]}{capability[1]}",
               "--fmad=false", "--expt-relaxed-constexpr", "-shared", "-Xcompiler=-fPIC", str(src), "-o", str(output)]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode:
            raise RuntimeError(f"CUDA quad compilation failed: {res.stderr}")
        launch = ctypes.CDLL(str(output)).launch
    ptr = ctypes.c_void_p
    launch.argtypes = [ptr, ctypes.c_int] + [ptr] * 3 + [ctypes.c_float] * 4 + [ptr] * 6
    launch.restype = ctypes.c_int
    return launch


def quad_distances(packed, side, device, *, shell, half, lateral, near_normal):
    """Evaluate on the rank's current stream. No CUDA access from loader workers."""
    if torch.utils.data.get_worker_info() is not None:
        raise RuntimeError("CUDA quad targets must run in the training process")
    with torch.cuda.device(device):
        launch = _kernel(torch.cuda.get_device_capability(device))
        inputs = [t.to(device, non_blocking=True) for t in packed]
        shape = (side,) * 3
        outputs = tuple(torch.empty((3, *shape) if i == 3 else shape, dtype=t, device=device)
                        for i, t in enumerate((torch.float32, torch.float32, torch.bool, torch.int8,
                                               torch.int16, torch.int16)))
        status = launch(torch.cuda.current_stream(device).cuda_stream, side, *(t.data_ptr() for t in inputs),
                        shell, half, lateral, near_normal, *(t.data_ptr() for t in outputs))
        if status:
            raise RuntimeError(f"CUDA quad launch failed with status {status}")
        return outputs
