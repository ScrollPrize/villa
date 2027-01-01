"""Fused Metal 3x3 symmetric eigensolver for vesuvius.structure_tensor on Apple MPS.

Replaces the batched float64 ``torch.linalg.eigh`` loop in ``create_st.py`` when
running on Apple Silicon (MPS), where PyTorch lacks both ``float64`` and
``linalg.eigh``. Each voxel thread executes in registers:

1. Sanitizes non-finite inputs and skips all-zero voxels (matching ``create_st.py``).
2. Normalizes the 3x3 symmetric matrix by max-abs entry for float32 dynamic range.
3. Computes eigenvalues via the trigonometric Smith/Kopp formula, chooses the
   better-separated extreme eigenvalue to compute its eigenvector by max-norm
   row cross-product, and resolves the remaining 2D orthogonal subspace via an
   exact 2x2 Jacobi rotation — guaranteeing machine-precision orthonormality
   even for repeated eigenvalues and isotropic tensors.

Set ``VESUVIUS_ST_METAL=0`` to disable this backend.
"""

from __future__ import annotations

import os

import torch

_GROUP = 256
_LIB = None

_SOURCE = r'''
#include <metal_stdlib>
using namespace metal;

inline float3 safe_norm3(float3 v, float3 fallback) {
    float n2 = dot(v, v);
    if (n2 > 1e-24f) {
        return v * rsqrt(n2);
    }
    return fallback;
}

inline float3 cross_eigvec(float a00, float a01, float a02,
                           float a11, float a12, float a22,
                           float lam) {
    float3 r0 = float3(a00 - lam, a01, a02);
    float3 r1 = float3(a01, a11 - lam, a12);
    float3 r2 = float3(a02, a12, a22 - lam);
    float3 c0 = cross(r0, r1);
    float3 c1 = cross(r0, r2);
    float3 c2 = cross(r1, r2);
    float n0 = dot(c0, c0);
    float n1 = dot(c1, c1);
    float n2 = dot(c2, c2);
    float3 best = c0;
    float best_n = n0;
    if (n1 > best_n) { best = c1; best_n = n1; }
    if (n2 > best_n) { best = c2; best_n = n2; }
    if (best_n > 1e-24f) {
        return best * rsqrt(best_n);
    }
    return float3(0.0f, 0.0f, 1.0f);
}

inline float3 mul_sym3(float a00, float a01, float a02,
                       float a11, float a12, float a22,
                       float3 v) {
    return float3(
        a00 * v.x + a01 * v.y + a02 * v.z,
        a01 * v.x + a11 * v.y + a12 * v.z,
        a02 * v.x + a12 * v.y + a22 * v.z
    );
}

// block: (6, N) contiguous float32 [j00, j01, j02, j11, j12, j22]
// eigvals: (3, N) ascending [w0, w1, w2]
// eigvecs: (9, N) [v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z]
kernel void sym3x3_eigh_f32(device const float* block [[buffer(0)]],
                            device float* eigvals [[buffer(1)]],
                            device float* eigvecs [[buffer(2)]],
                            constant long* ip [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    const long i = long(gid);
    const long N = ip[0];
    if (i >= N) {
        return;
    }

    float a00 = block[0 * N + i];
    float a01 = block[1 * N + i];
    float a02 = block[2 * N + i];
    float a11 = block[3 * N + i];
    float a12 = block[4 * N + i];
    float a22 = block[5 * N + i];

    a00 = isfinite(a00) ? a00 : 0.0f;
    a01 = isfinite(a01) ? a01 : 0.0f;
    a02 = isfinite(a02) ? a02 : 0.0f;
    a11 = isfinite(a11) ? a11 : 0.0f;
    a12 = isfinite(a12) ? a12 : 0.0f;
    a22 = isfinite(a22) ? a22 : 0.0f;

    float scale = max(max(abs(a00), abs(a11)),
                      max(abs(a22), max(abs(a01), max(abs(a02), abs(a12)))));
    if (scale == 0.0f) {
        eigvals[0 * N + i] = 0.0f;
        eigvals[1 * N + i] = 0.0f;
        eigvals[2 * N + i] = 0.0f;
        for (int k = 0; k < 9; ++k) {
            eigvecs[k * N + i] = 0.0f;
        }
        return;
    }

    const float inv_s = 1.0f / scale;
    a00 *= inv_s; a01 *= inv_s; a02 *= inv_s;
    a11 *= inv_s; a12 *= inv_s; a22 *= inv_s;

    const float q = (a00 + a11 + a22) / 3.0f;
    const float b00 = a00 - q;
    const float b11 = a11 - q;
    const float b22 = a22 - q;
    const float p2 = (b00 * b00 + b11 * b11 + b22 * b22
                      + 2.0f * (a01 * a01 + a02 * a02 + a12 * a12)) / 6.0f;
    const float p = sqrt(max(p2, 0.0f));

    float w0, w1, w2;
    float3 v0, v1, v2;

    if (p < 1e-6f) {
        w0 = q; w1 = q; w2 = q;
        v0 = float3(1.0f, 0.0f, 0.0f);
        v1 = float3(0.0f, 1.0f, 0.0f);
        v2 = float3(0.0f, 0.0f, 1.0f);
    } else {
        const float inv_p = 1.0f / p;
        const float c00 = b00 * inv_p;
        const float c11 = b11 * inv_p;
        const float c22 = b22 * inv_p;
        const float c01 = a01 * inv_p;
        const float c02 = a02 * inv_p;
        const float c12 = a12 * inv_p;
        const float det_c = c00 * (c11 * c22 - c12 * c12)
                          - c01 * (c01 * c22 - c12 * c02)
                          + c02 * (c01 * c12 - c11 * c02);
        const float r = clamp(0.5f * det_c, -1.0f, 1.0f);
        const float phi = acos(r) / 3.0f;
        w2 = q + 2.0f * p * cos(phi);
        w0 = q + 2.0f * p * cos(phi + 2.0943951023931953f);
        w1 = 3.0f * q - w0 - w2;

        // Solve the better-separated extreme eigenvector first, then resolve the
        // remaining 2D orthogonal subspace with an exact 2x2 Jacobi rotation.
        const bool pick_largest = (w2 - w1) >= (w1 - w0);
        const float lam_ext = pick_largest ? w2 : w0;
        const float3 v_ext = cross_eigvec(a00, a01, a02, a11, a12, a22, lam_ext);

        float3 ref = (abs(v_ext.x) < 0.9f) ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
        float3 u1 = normalize(cross(v_ext, ref));
        float3 u2 = cross(v_ext, u1);

        float3 au1 = mul_sym3(a00, a01, a02, a11, a12, a22, u1);
        float3 au2 = mul_sym3(a00, a01, a02, a11, a12, a22, u2);
        float m00 = dot(u1, au1);
        float m01 = dot(u1, au2);
        float m11 = dot(u2, au2);

        float theta = 0.5f * atan2(2.0f * m01, m00 - m11);
        float ct = cos(theta);
        float st = sin(theta);
        float3 e_a = safe_norm3(ct * u1 + st * u2, u1);
        float3 e_b = safe_norm3(-st * u1 + ct * u2, u2);
        float lam_a = ct * ct * m00 + 2.0f * ct * st * m01 + st * st * m11;
        float lam_b = st * st * m00 - 2.0f * ct * st * m01 + ct * ct * m11;

        float3 v_hi = (lam_a >= lam_b) ? e_a : e_b;
        float3 v_lo = (lam_a >= lam_b) ? e_b : e_a;
        float lam_hi = max(lam_a, lam_b);
        float lam_lo = min(lam_a, lam_b);

        if (pick_largest) {
            v2 = v_ext;
            v1 = v_hi;
            v0 = v_lo;
            w1 = lam_hi;
            w0 = lam_lo;
            // Recompute w2 from Rayleigh quotient for exact eigenvalue-vector consistency.
            w2 = dot(v2, mul_sym3(a00, a01, a02, a11, a12, a22, v2));
        } else {
            v0 = v_ext;
            v2 = v_hi;
            v1 = v_lo;
            w2 = lam_hi;
            w1 = lam_lo;
            w0 = dot(v0, mul_sym3(a00, a01, a02, a11, a12, a22, v0));
        }
    }

    eigvals[0 * N + i] = w0 * scale;
    eigvals[1 * N + i] = w1 * scale;
    eigvals[2 * N + i] = w2 * scale;

    eigvecs[0 * N + i] = v0.x; eigvecs[1 * N + i] = v0.y; eigvecs[2 * N + i] = v0.z;
    eigvecs[3 * N + i] = v1.x; eigvecs[4 * N + i] = v1.y; eigvecs[5 * N + i] = v1.z;
    eigvecs[6 * N + i] = v2.x; eigvecs[7 * N + i] = v2.y; eigvecs[8 * N + i] = v2.z;
}
'''


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_SOURCE)
    return _LIB


def st_metal_available(block: torch.Tensor) -> bool:
    return (
        torch.backends.mps.is_available()
        and os.environ.get("VESUVIUS_ST_METAL", "1") != "0"
        and block.device.type == "mps"
    )


def compute_eigenvectors_metal(block: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve 3x3 symmetric eigendecomposition for ``block`` ``(6, dz, dy, dx)`` on MPS."""
    if block.ndim != 4 or block.shape[0] != 6:
        raise ValueError(f"Expected (6, dz, dy, dx) tensor, got {tuple(block.shape)}")
    _, dz, dy, dx = block.shape
    N = dz * dy * dx
    block_c = block.to(dtype=torch.float32).reshape(6, N).contiguous()
    eigvals = torch.empty((3, N), dtype=torch.float32, device=block.device)
    eigvecs = torch.empty((9, N), dtype=torch.float32, device=block.device)
    if N > 0:
        _lib().sym3x3_eigh_f32(block_c, eigvals, eigvecs, [N], threads=N, group_size=_GROUP)
    return eigvals.view(3, dz, dy, dx), eigvecs.view(9, dz, dy, dx)
