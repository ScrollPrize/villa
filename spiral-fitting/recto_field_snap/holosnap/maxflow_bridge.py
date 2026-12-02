# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap Contributors
"""MIT-licensed C++20 max-flow / Ishikawa / PAVA bridge with SciPy exact cross-check."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_CPP_SRC = _CSRC_DIR / "maxflow_mit.cpp"
_LIB_CACHE: ctypes.CDLL | None = None
_PRIVATE_FALLBACK_DIR: Path | None = None


def _is_safe_private_dir(path: Path) -> bool:
    """Verify cache directory is a real directory owned by the current user with 0700 mode on POSIX."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return False
    if os.name == "posix":
        if st.st_uid != os.getuid():
            return False
        if (st.st_mode & 0o077) != 0:
            return False
    return True


def _is_safe_shared_lib(lib_path: Path) -> bool:
    """Verify compiled shared library and parent directory are owned by current user and non-writable by others."""
    if not _is_safe_private_dir(lib_path.parent):
        return False
    try:
        st = os.lstat(lib_path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return False
    if os.name == "posix":
        if st.st_uid != os.getuid():
            return False
        if (st.st_mode & 0o022) != 0:
            return False
    return True


def _preferred_cache_root() -> Path:
    env_dir = os.environ.get("RECTO_FIELD_SNAP_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "recto_field_snap"
    return Path.home() / ".cache" / "recto_field_snap"


def _build_cache_dir() -> Path:
    """Return a user-private 0700 build cache directory (`~/.cache/recto_field_snap` or private mkdtemp)."""
    global _PRIVATE_FALLBACK_DIR
    cand = _preferred_cache_root()
    try:
        if not cand.exists():
            cand.parent.mkdir(parents=True, exist_ok=True)
            cand.mkdir(mode=0o700, exist_ok=True)
        if os.name == "posix" and not cand.is_symlink():
            os.chmod(cand, 0o700)
        if _is_safe_private_dir(cand):
            return cand
    except OSError:
        pass

    if _PRIVATE_FALLBACK_DIR is None or not _is_safe_private_dir(_PRIVATE_FALLBACK_DIR):
        _PRIVATE_FALLBACK_DIR = Path(tempfile.mkdtemp(prefix="recto_field_snap_ext_"))
        if os.name == "posix":
            os.chmod(_PRIVATE_FALLBACK_DIR, 0o700)
    return _PRIVATE_FALLBACK_DIR


def _compiler_signature() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "windows":
        flags = "cl:/O2:/std:c++20:/EHsc:/LD"
    else:
        cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++") or "cxx"
        flags = f"{Path(cxx).name}:-O3:-std=c++20:-shared:-fPIC"
    return f"{system}:{machine}:{flags}"


def _extension_content_hash() -> str:
    h = hashlib.sha256()
    h.update(_CPP_SRC.read_bytes())
    h.update(b"\0")
    h.update(_compiler_signature().encode("utf-8"))
    return h.hexdigest()


def _shared_lib_path(cache_dir: Path | None = None) -> Path:
    system = platform.system().lower()
    machine = platform.machine().lower()
    ext = ".dll" if system == "windows" else (".dylib" if system == "darwin" else ".so")
    digest = _extension_content_hash()[:16]
    base_dir = _build_cache_dir() if cache_dir is None else cache_dir
    return base_dir / f"maxflow_mit_{system}_{machine}_{digest}{ext}"


def _find_msvc_vcvars64() -> Path | None:
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        res = subprocess.run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        inst = res.stdout.strip()
        if inst:
            vcvars = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if vcvars.exists():
                return vcvars
    return None


def compile_mit_extension(force: bool = False) -> Path:
    """Compile maxflow_mit.cpp into a user-private 0700 content-addressed native library."""
    build_dir = _build_cache_dir()
    lib_path = _shared_lib_path(cache_dir=build_dir)
    if not force and lib_path.exists() and _is_safe_shared_lib(lib_path):
        return lib_path

    if not _is_safe_private_dir(build_dir):
        build_dir = Path(tempfile.mkdtemp(prefix="recto_field_snap_ext_"))
        if os.name == "posix":
            os.chmod(build_dir, 0o700)
        lib_path = _shared_lib_path(cache_dir=build_dir)

    system = platform.system().lower()
    ext = lib_path.suffix
    tag = f"{os.getpid()}_{uuid4().hex[:8]}"
    tmp_lib = build_dir / f"{lib_path.stem}.tmp.{tag}{ext}"
    tmp_obj = build_dir / f"maxflow_mit_{tag}.obj"
    bat_file = build_dir / f"_build_msvc_{tag}.bat"

    try:
        if system == "windows":
            if shutil.which("cl"):
                cmd = [
                    "cl",
                    "/nologo",
                    "/O2",
                    "/std:c++20",
                    "/EHsc",
                    "/LD",
                    str(_CPP_SRC),
                    f"/Fe:{tmp_lib}",
                    f"/Fo:{tmp_obj}",
                ]
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            else:
                vcvars = _find_msvc_vcvars64()
                if vcvars is None:
                    raise RuntimeError("No MSVC cl.exe or vcvars64.bat found on Windows.")
                bat_file.write_text(
                    f'@echo off\r\n'
                    f'call "{vcvars}" >nul\r\n'
                    f'if errorlevel 1 exit /b 1\r\n'
                    f'cl /nologo /O2 /std:c++20 /EHsc /LD "{_CPP_SRC}" "/Fe:{tmp_lib}" "/Fo:{tmp_obj}"\r\n',
                    encoding="utf-8",
                )
                res = subprocess.run(["cmd.exe", "/c", str(bat_file)], capture_output=True, text=True, check=False)
                if res.returncode != 0:
                    raise RuntimeError(f"MSVC build failed:\n{res.stdout}\n{res.stderr}")
        else:
            cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
            if cxx is None:
                raise RuntimeError("No C++20 compiler (g++/clang++) found.")
            cmd = [cxx, "-O3", "-std=c++20", "-shared", "-fPIC", str(_CPP_SRC), "-o", str(tmp_lib)]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.chmod(tmp_lib, 0o700)

        os.replace(tmp_lib, lib_path)
    finally:
        for junk in (
            tmp_lib,
            tmp_obj,
            bat_file,
            tmp_lib.with_suffix(".exp"),
            tmp_lib.with_suffix(".lib"),
        ):
            try:
                if junk.exists():
                    junk.unlink()
            except OSError:
                pass

    if not _is_safe_shared_lib(lib_path):
        raise PermissionError(f"Refusing to load native extension with unsafe ownership/permissions: {lib_path}")
    return lib_path


def get_mit_lib() -> ctypes.CDLL:
    """Load and bind ctypes signatures for the MIT C++20 extension."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib_path = compile_mit_extension(force=False)
    if not _is_safe_shared_lib(lib_path):
        raise PermissionError(f"Refusing to load native extension with unsafe ownership/permissions: {lib_path}")
    lib = ctypes.CDLL(str(lib_path))

    i32_p = ctypes.POINTER(ctypes.c_int32)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    f64_p = ctypes.POINTER(ctypes.c_double)

    for fn_name in ("holosnap_hlpr_mincut_i64", "holosnap_dinic_maxflow_i64"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            i32_p,
            i32_p,
            i64_p,
            i64_p,
            u8_p,
        ]
        fn.restype = ctypes.c_int64

    ish_fn = lib.holosnap_solve_cylindrical_ishikawa_i64
    ish_fn.argtypes = [
        ctypes.c_int32,  # W
        ctypes.c_int32,  # N_theta
        ctypes.c_int32,  # N_z
        ctypes.c_int32,  # K
        i64_p,           # unary_costs
        i64_p,           # w_theta
        i32_p,           # shift_theta
        i64_p,           # w_seam
        i32_p,           # shift_seam
        i64_p,           # w_z
        i32_p,           # shift_z
        i32_p,           # dk_min_radial
        ctypes.c_int64,  # inf_cap
        ctypes.c_int32,  # use_dinic
        i32_p,           # out_labels
    ]
    ish_fn.restype = ctypes.c_int64

    pava_fn = lib.holosnap_pava_noncrossing_batch_f64
    pava_fn.argtypes = [
        ctypes.c_int64,  # n_rays
        ctypes.c_int32,  # W
        f64_p,           # targets
        f64_p,           # weights
        f64_p,           # min_gaps
        ctypes.c_double, # scalar_d_min
        f64_p,           # out_radii
    ]
    pava_fn.restype = None

    _LIB_CACHE = lib
    return lib


def solve_mincut_graph(
    n_nodes: int,
    source: int,
    sink: int,
    u: np.ndarray,
    v: np.ndarray,
    cap: np.ndarray,
    rev_cap: np.ndarray | None = None,
    backend: Literal["hlpr", "dinic", "scipy"] = "hlpr",
) -> tuple[int, np.ndarray]:
    """Solve exact s-t min-cut on an integer-capacity graph; returns (min_cut_value, in_source_mask)."""
    u_c = np.ascontiguousarray(u, dtype=np.int32)
    v_c = np.ascontiguousarray(v, dtype=np.int32)
    cap_c = np.ascontiguousarray(cap, dtype=np.int64)
    rev_c = (
        np.zeros_like(cap_c)
        if rev_cap is None
        else np.ascontiguousarray(rev_cap, dtype=np.int64)
    )

    if backend == "scipy":
        rows = np.concatenate([u_c, v_c])
        cols = np.concatenate([v_c, u_c])
        # Clamp INF capacities to fit int32 cleanly on Windows LLP64 SciPy Cython kernels
        max_i32_safe = np.int64(1_000_000_000)
        vals = np.minimum(np.concatenate([np.maximum(cap_c, 0), np.maximum(rev_c, 0)]), max_i32_safe)
        keep = (rows != cols) & (vals > 0)
        mat = csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(n_nodes, n_nodes), dtype=np.int64)
        res = maximum_flow(mat, source, sink)
        residual = mat - res.flow
        # BFS from source on residual > 0
        residual_csr = residual.tocsr()
        in_src = np.zeros(n_nodes, dtype=bool)
        in_src[source] = True
        queue = [source]
        qh = 0
        while qh < len(queue):
            curr = queue[qh]
            qh += 1
            start, end = residual_csr.indptr[curr], residual_csr.indptr[curr + 1]
            for pos in range(start, end):
                if residual_csr.data[pos] > 0:
                    nxt = int(residual_csr.indices[pos])
                    if not in_src[nxt]:
                        in_src[nxt] = True
                        queue.append(nxt)
        return int(res.flow_value), in_src

    lib = get_mit_lib()
    out_src = np.zeros(n_nodes, dtype=np.uint8)
    fn = lib.holosnap_hlpr_mincut_i64 if backend == "hlpr" else lib.holosnap_dinic_maxflow_i64
    flow_val = fn(
        int(n_nodes),
        int(source),
        int(sink),
        int(u_c.size),
        u_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cap_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        rev_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return int(flow_val), out_src.astype(bool)


def build_cylindrical_ishikawa_edges_numpy(
    unary_costs: np.ndarray,
    w_theta: np.ndarray | None,
    shift_theta: np.ndarray | None,
    w_seam: np.ndarray | None,
    shift_seam: np.ndarray | None,
    w_z: np.ndarray | None,
    shift_z: np.ndarray | None,
    dk_min_radial: np.ndarray | None,
    inf_cap: int,
) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference vectorized NumPy builder for exact cross-verification with SciPy maximum_flow."""
    W, N_theta, N_z, K = unary_costs.shape
    num_cols = W * N_theta * N_z
    M = K - 1
    source = num_cols * M
    sink = source + 1
    n_nodes = sink + 1

    u_chunks: list[np.ndarray] = []
    v_chunks: list[np.ndarray] = []
    cf_chunks: list[np.ndarray] = []
    cr_chunks: list[np.ndarray] = []

    def push(u_a: np.ndarray, v_a: np.ndarray, cf_a: np.ndarray, cr_a: np.ndarray) -> None:
        if u_a.size == 0:
            return
        u_chunks.append(u_a.astype(np.int32, copy=False).ravel())
        v_chunks.append(v_a.astype(np.int32, copy=False).ravel())
        cf_chunks.append(cf_a.astype(np.int64, copy=False).ravel())
        cr_chunks.append(cr_a.astype(np.int64, copy=False).ravel())

    def col_node_vec(p_arr: np.ndarray, idx_arr: np.ndarray) -> np.ndarray:
        nodes = p_arr * M + (idx_arr - 1)
        nodes = np.where(idx_arr <= 0, source, nodes)
        nodes = np.where(idx_arr >= K, sink, nodes)
        return nodes.astype(np.int32)

    u_flat = unary_costs.reshape(num_cols, K)
    p_all = np.arange(num_cols, dtype=np.int32)
    push(np.full(num_cols, source, dtype=np.int32), p_all * M, u_flat[:, 0], np.zeros(num_cols, dtype=np.int64))
    if M > 1:
        j_idx = np.arange(1, M, dtype=np.int32)[None, :]
        u_chain = p_all[:, None] * M + (j_idx - 1)
        v_chain = p_all[:, None] * M + j_idx
        push(u_chain, v_chain, u_flat[:, 1:M], np.full_like(u_flat[:, 1:M], inf_cap, dtype=np.int64))
    push(p_all * M + (M - 1), np.full(num_cols, sink, dtype=np.int32), u_flat[:, K - 1], np.zeros(num_cols, dtype=np.int64))

    def add_shifted_l1_batch(p_arr: np.ndarray, q_arr: np.ndarray, alpha_arr: np.ndarray, s_arr: np.ndarray) -> None:
        mask = alpha_arr > 0
        if not np.any(mask):
            return
        p_v = p_arr[mask]
        q_v = q_arr[mask]
        a_v = alpha_arr[mask]
        s_v = s_arr[mask]
        m_lo = int(min(1, 1 - int(np.max(s_v))))
        m_hi = int(max(M, M - int(np.min(s_v))))
        for m in range(m_lo, m_hi + 1):
            active = ((m + s_v >= 1) & (m + s_v <= M)) | ((m >= 1) & (m <= M))
            # Exact active range per pair is m in [min(1, 1 - s), max(M, M - s)]
            in_range = (m >= np.minimum(1, 1 - s_v)) & (m <= np.maximum(M, M - s_v))
            if not np.any(in_range):
                continue
            pp = p_v[in_range]
            qq = q_v[in_range]
            aa = a_v[in_range]
            ss = s_v[in_range]
            up = col_node_vec(pp, m + ss)
            uq = col_node_vec(qq, np.full_like(ss, m))
            diff = up != uq
            up, uq, aa = up[diff], uq[diff], aa[diff]
            both_int = (up < source) & (uq < source)
            if np.any(both_int):
                push(up[both_int], uq[both_int], aa[both_int], aa[both_int])
            term = ~both_int
            if np.any(term):
                upt, uqt, aat = up[term], uq[term], aa[term]
                # Orient terminal edges strictly S -> X or X -> T
                u_out = np.where(
                    uqt == source,
                    source,
                    np.where(upt == sink, uqt, upt),
                )
                v_out = np.where(
                    uqt == source,
                    upt,
                    np.where(upt == sink, sink, uqt),
                )
                valid_t = ~((u_out == sink) | (v_out == source) | (u_out == v_out))
                push(u_out[valid_t], v_out[valid_t], aat[valid_t], np.zeros_like(aat[valid_t]))

    grid_p = np.arange(num_cols, dtype=np.int32).reshape(W, N_theta, N_z)
    if N_theta > 1 and w_theta is not None:
        st = np.zeros_like(w_theta, dtype=np.int32) if shift_theta is None else shift_theta
        add_shifted_l1_batch(grid_p[:, :-1, :].ravel(), grid_p[:, 1:, :].ravel(), w_theta.ravel(), st.ravel())

    if W > 1 and w_seam is not None:
        ss = np.zeros_like(w_seam, dtype=np.int32) if shift_seam is None else shift_seam
        add_shifted_l1_batch(grid_p[:-1, -1, :].ravel(), grid_p[1:, 0, :].ravel(), w_seam.ravel(), ss.ravel())

    if N_z > 1 and w_z is not None:
        sz = np.zeros_like(w_z, dtype=np.int32) if shift_z is None else shift_z
        add_shifted_l1_batch(grid_p[:, :, :-1].ravel(), grid_p[:, :, 1:].ravel(), w_z.ravel(), sz.ravel())

    if W > 1 and dk_min_radial is not None:
        p_lo = grid_p[:-1, :, :].ravel()
        p_hi = grid_p[1:, :, :].ravel()
        dk = dk_min_radial.ravel()
        pos_dk = dk > 0
        if np.any(pos_dk):
            dk_p = dk[pos_dk]
            phi_p = p_hi[pos_dk]
            to_snk = dk_p >= K
            if np.any(to_snk):
                n_s = int(np.sum(to_snk))
                push(np.full(n_s, source, dtype=np.int32), np.full(n_s, sink, dtype=np.int32), np.full(n_s, inf_cap, dtype=np.int64), np.zeros(n_s, dtype=np.int64))
            ok_p = ~to_snk
            if np.any(ok_p):
                u_s = np.full(int(np.sum(ok_p)), source, dtype=np.int32)
                v_s = phi_p[ok_p] * M + (dk_p[ok_p] - 1)
                push(u_s, v_s, np.full_like(u_s, inf_cap, dtype=np.int64), np.zeros_like(u_s, dtype=np.int64))

        for j in range(1, M + 1):
            j_up = j + dk
            act = j_up > 0
            if not np.any(act):
                continue
            u_j = p_lo[act] * M + (j - 1)
            ju = j_up[act]
            ph = p_hi[act]
            v_j = np.where(ju >= K, sink, ph * M + (ju - 1))
            push(u_j, v_j, np.full_like(u_j, inf_cap, dtype=np.int64), np.zeros_like(u_j, dtype=np.int64))

    return (
        n_nodes,
        source,
        sink,
        np.concatenate(u_chunks),
        np.concatenate(v_chunks),
        np.concatenate(cf_chunks),
        np.concatenate(cr_chunks),
    )


def solve_cylindrical_ishikawa(
    unary_costs: np.ndarray,
    w_theta: np.ndarray | None = None,
    shift_theta: np.ndarray | None = None,
    w_seam: np.ndarray | None = None,
    shift_seam: np.ndarray | None = None,
    w_z: np.ndarray | None = None,
    shift_z: np.ndarray | None = None,
    dk_min_radial: np.ndarray | None = None,
    inf_cap: int = 1 << 46,
    backend: Literal["hlpr", "dinic", "scipy"] = "hlpr",
) -> tuple[int, np.ndarray]:
    """Solve exact Cylindrical Ishikawa coupled multi-surface min-cut.

    Returns:
        (exact_integer_energy, labels) where labels has shape (W, N_theta, N_z) in {0..K-1}.
    """
    u_c = np.ascontiguousarray(unary_costs, dtype=np.int64)
    W, N_theta, N_z, K = u_c.shape
    if np.any(u_c < 0):
        raise ValueError("unary_costs must be non-negative (shift per-column minimum first).")

    if backend == "scipy":
        n_nodes, src, snk, u_e, v_e, cf_e, cr_e = build_cylindrical_ishikawa_edges_numpy(
            u_c,
            None if w_theta is None else np.asarray(w_theta, dtype=np.int64),
            None if shift_theta is None else np.asarray(shift_theta, dtype=np.int32),
            None if w_seam is None else np.asarray(w_seam, dtype=np.int64),
            None if shift_seam is None else np.asarray(shift_seam, dtype=np.int32),
            None if w_z is None else np.asarray(w_z, dtype=np.int64),
            None if shift_z is None else np.asarray(shift_z, dtype=np.int32),
            None if dk_min_radial is None else np.asarray(dk_min_radial, dtype=np.int32),
            int(inf_cap),
        )
        flow, in_src = solve_mincut_graph(n_nodes, src, snk, u_e, v_e, cf_e, cr_e, backend="scipy")
        M = K - 1
        ind = in_src[: W * N_theta * N_z * M].reshape(W, N_theta, N_z, M)
        labels = np.sum(ind, axis=-1, dtype=np.int32)
        return int(flow), labels

    lib = get_mit_lib()
    i64_p = ctypes.POINTER(ctypes.c_int64)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    def opt_i64(arr: np.ndarray | None) -> tuple[np.ndarray | None, ctypes.POINTER(ctypes.c_int64)]:
        if arr is None:
            return None, ctypes.cast(0, i64_p)
        c_arr = np.ascontiguousarray(arr, dtype=np.int64)
        return c_arr, c_arr.ctypes.data_as(i64_p)

    def opt_i32(arr: np.ndarray | None) -> tuple[np.ndarray | None, ctypes.POINTER(ctypes.c_int32)]:
        if arr is None:
            return None, ctypes.cast(0, i32_p)
        c_arr = np.ascontiguousarray(arr, dtype=np.int32)
        return c_arr, c_arr.ctypes.data_as(i32_p)

    wt_buf, wt_p = opt_i64(w_theta)
    st_buf, st_p = opt_i32(shift_theta)
    ws_buf, ws_p = opt_i64(w_seam)
    ss_buf, ss_p = opt_i32(shift_seam)
    wz_buf, wz_p = opt_i64(w_z)
    sz_buf, sz_p = opt_i32(shift_z)
    dk_buf, dk_p = opt_i32(dk_min_radial)
    # Keep buffer references alive across the ctypes call
    _keep = (wt_buf, st_buf, ws_buf, ss_buf, wz_buf, sz_buf, dk_buf)

    out_labels = np.zeros((W, N_theta, N_z), dtype=np.int32)
    flow = lib.holosnap_solve_cylindrical_ishikawa_i64(
        int(W),
        int(N_theta),
        int(N_z),
        int(K),
        u_c.ctypes.data_as(i64_p),
        wt_p,
        st_p,
        ws_p,
        ss_p,
        wz_p,
        sz_p,
        dk_p,
        int(inf_cap),
        1 if backend == "dinic" else 0,
        out_labels.ctypes.data_as(i32_p),
    )
    return int(flow), out_labels
