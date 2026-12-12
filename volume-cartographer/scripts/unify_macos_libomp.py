#!/usr/bin/env python3
"""Unify PyTorch and Villa native OpenMP runtimes to one loaded libomp.dylib on macOS.

Addresses ScrollPrize/villa#2728 (and follow-up requested in #2839):
- PyTorch's macOS wheel bundles `torch/lib/libomp.dylib` (loaded via `@loader_path/libomp.dylib`).
- Villa's native dependencies (Homebrew OpenBLAS / OpenCV / Ceres / `vc.volume` / `NormalSampler` /
  `vc.fiber_trace`) link Homebrew's `libomp.dylib`.
- Loading both copies in one Python process aborts with `OMP: Error #15`.

This tool verifies Mach-O compatibility versions (`otool -L`), backs up the venv's bundled
`torch/lib/libomp.dylib` (`libomp.dylib.villa-orig`), and replaces it with a symlink to Homebrew's
`libomp.dylib` so macOS dyld resolves both PyTorch and Villa native modules to a single Mach-O
image with `DYLD_LIBRARY_PATH` unset and zero modification to Homebrew or binary signatures.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple


BACKUP_SUFFIX = ".villa-orig"
_COMPAT_RE = re.compile(r"compatibility version\s+([0-9]+(?:\.[0-9]+)*)")


def parse_compat_version(otool_output: str) -> Optional[str]:
    for line in otool_output.splitlines():
        if "libomp" in line:
            m = _COMPAT_RE.search(line)
            if m:
                return m.group(1)
    return None


def get_dylib_compat_version(dylib: Path) -> Optional[str]:
    out = subprocess.check_output(["otool", "-L", str(dylib)], text=True)
    return parse_compat_version(out)


def find_homebrew_libomp(override: Optional[Path] = None) -> Path:
    """Locate Homebrew's `libomp` formula dylib (matching CMakeLists.txt, excluding `llvm` keg).

    Returns the stable `opt/libomp/lib/libomp.dylib` path (not resolved into a versioned
    Cellar directory) so symlinks survive `brew upgrade libomp`.
    """
    if override is not None:
        if not override.exists():
            raise FileNotFoundError(f"Explicit --homebrew-libomp path does not exist: {override}")
        return override

    candidates: List[Path] = []
    brew_prefix = os.environ.get("HOMEBREW_PREFIX")
    if brew_prefix:
        candidates.append(Path(brew_prefix) / "opt/libomp/lib/libomp.dylib")
    candidates.extend([
        Path("/opt/homebrew/opt/libomp/lib/libomp.dylib"),
        Path("/usr/local/opt/libomp/lib/libomp.dylib"),
    ])
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "No Homebrew libomp formula found (expected opt/libomp/lib/libomp.dylib to match "
        "CMakeLists.txt; Homebrew llvm's separate libomp is intentionally not auto-selected). "
        "Run `brew install libomp` or pass --homebrew-libomp explicitly."
    )


def find_torch_libomp(python_exe: Path) -> Path:
    out = subprocess.check_output(
        [
            str(python_exe),
            "-c",
            "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'lib' / 'libomp.dylib')",
        ],
        text=True,
    ).strip()
    p = Path(out)
    if not p.exists() and not p.is_symlink():
        raise FileNotFoundError(f"Expected PyTorch bundled libomp.dylib at {p}")
    return p


def unify_torch_libomp(
    torch_libomp: Path,
    brew_libomp: Path,
    *,
    check_abi: bool = True,
    compat_reader=None,
) -> dict:
    """Reversibly point `torch_libomp` at `brew_libomp` after verifying ABI compatibility.

    Links to `brew_libomp` verbatim (e.g. `/opt/homebrew/opt/libomp/lib/libomp.dylib`)
    instead of pinning a versioned Cellar path, while comparing `.resolve()` inodes for
    dyld deduplication and ABI checks.
    """
    brew_resolved = brew_libomp.resolve()
    if not brew_resolved.exists():
        raise FileNotFoundError(f"Target Homebrew libomp does not exist: {brew_libomp}")

    target_str = str(brew_libomp)
    if (
        torch_libomp.is_symlink()
        and torch_libomp.exists()
        and torch_libomp.resolve() == brew_resolved
        and os.readlink(torch_libomp) == target_str
    ):
        return {
            "action": "already_unified",
            "torch_libomp": str(torch_libomp),
            "target": target_str,
            "resolved_target": str(brew_resolved),
        }

    backup = torch_libomp.with_name(torch_libomp.name + BACKUP_SUFFIX)
    abi_src = backup if (backup.exists() and torch_libomp.is_symlink()) else torch_libomp
    if not abi_src.exists():
        raise FileNotFoundError(
            f"Cannot inspect or back up PyTorch libomp (missing or dangling symlink with no backup): {torch_libomp}"
        )

    if check_abi:
        reader = compat_reader if compat_reader is not None else get_dylib_compat_version
        t_ver = reader(abi_src)
        b_ver = reader(brew_resolved)
        if not t_ver or not b_ver or t_ver.split(".")[0] != b_ver.split(".")[0]:
            raise ValueError(
                f"Incompatible libomp ABI major versions: torch={t_ver!r} vs homebrew={b_ver!r}"
            )

    if not backup.exists():
        src = torch_libomp.resolve() if torch_libomp.is_symlink() else torch_libomp
        shutil.copy2(src, backup)
    if torch_libomp.exists() or torch_libomp.is_symlink():
        torch_libomp.unlink()
    torch_libomp.symlink_to(brew_libomp)
    return {
        "action": "unified",
        "torch_libomp": str(torch_libomp),
        "target": target_str,
        "resolved_target": str(brew_resolved),
        "backup": str(backup),
    }


def restore_torch_libomp(torch_libomp: Path) -> dict:
    """Restore original bundled PyTorch `libomp.dylib` from backup."""
    backup = torch_libomp.with_name(torch_libomp.name + BACKUP_SUFFIX)
    if not backup.exists():
        return {"action": "no_backup", "torch_libomp": str(torch_libomp)}
    if torch_libomp.exists() or torch_libomp.is_symlink():
        torch_libomp.unlink()
    shutil.move(str(backup), str(torch_libomp))
    return {"action": "restored", "torch_libomp": str(torch_libomp)}


def verify_single_libomp_both_orders(python_exe: Path, brew_libomp: Path) -> Tuple[bool, dict]:
    """Verify both import orders load strictly 1 libomp.dylib image via macOS dyld."""
    results = {}
    all_ok = True
    for order in ("torch_then_brew", "brew_then_torch"):
        if order == "torch_then_brew":
            code = f"""
import ctypes, json, torch
x = torch.ones((512, 512), dtype=torch.float32)
s1 = float((x @ x).sum().item())
lib = ctypes.CDLL({str(brew_libomp)!r})
lib.omp_get_max_threads.restype = ctypes.c_int
threads = lib.omp_get_max_threads()
s2 = float((x @ x).sum().item())
dyld = ctypes.CDLL(None)
dyld._dyld_image_count.restype = ctypes.c_uint32
dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
dyld._dyld_get_image_name.restype = ctypes.c_char_p
imgs = [dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
omp = [im for im in imgs if 'libomp' in im]
print(json.dumps({{"s1": s1, "s2": s2, "threads": threads, "libomp_count": len(omp), "libomp_images": omp}}))
"""
        else:
            code = f"""
import ctypes, json
lib = ctypes.CDLL({str(brew_libomp)!r})
lib.omp_get_max_threads.restype = ctypes.c_int
threads = lib.omp_get_max_threads()
import torch
x = torch.ones((512, 512), dtype=torch.float32)
s1 = float((x @ x).sum().item())
dyld = ctypes.CDLL(None)
dyld._dyld_image_count.restype = ctypes.c_uint32
dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
dyld._dyld_get_image_name.restype = ctypes.c_char_p
imgs = [dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
omp = [im for im in imgs if 'libomp' in im]
print(json.dumps({{"s1": s1, "threads": threads, "libomp_count": len(omp), "libomp_images": omp}}))
"""
        env = {k: v for k, v in os.environ.items() if k != "DYLD_LIBRARY_PATH"}
        p = subprocess.run([str(python_exe), "-c", code], capture_output=True, text=True, env=env)
        if p.returncode == 0:
            data = json.loads(p.stdout.strip().splitlines()[-1])
            ok = data.get("libomp_count") == 1
            results[order] = {"returncode": 0, "ok": ok, "data": data}
            all_ok = all_ok and ok
        else:
            results[order] = {"returncode": p.returncode, "ok": False, "stderr": p.stderr.strip()[:400]}
            all_ok = False
    return all_ok, results


def main(argv: Optional[List[str]] = None) -> int:
    if platform.system() != "Darwin":
        raise SystemExit("unify_macos_libomp.py is supported on macOS only.")
    ap = argparse.ArgumentParser(description="Unify PyTorch and Villa libomp.dylib on macOS (#2728).")
    ap.add_argument("--python", type=Path, default=Path(sys.executable))
    ap.add_argument("--homebrew-libomp", type=Path, default=None)
    ap.add_argument("--mode", choices=("check", "apply", "restore", "verify"), default="check")
    args = ap.parse_args(argv)

    brew_libomp = find_homebrew_libomp(args.homebrew_libomp)
    torch_libomp = find_torch_libomp(args.python)
    out = {"torch_libomp": str(torch_libomp), "brew_libomp": str(brew_libomp)}

    if args.mode == "check":
        out["unified"] = (
            torch_libomp.is_symlink()
            and torch_libomp.exists()
            and torch_libomp.resolve() == brew_libomp.resolve()
        )
        out["stable_symlink"] = torch_libomp.is_symlink() and os.readlink(torch_libomp) == str(brew_libomp)
        print(json.dumps(out, indent=2))
        return 0 if (out["unified"] and out["stable_symlink"]) else 1
    if args.mode == "apply":
        out["apply"] = unify_torch_libomp(torch_libomp, brew_libomp)
        ok, verify = verify_single_libomp_both_orders(args.python, brew_libomp)
        out["verify"] = verify
        print(json.dumps(out, indent=2))
        return 0 if ok else 1
    if args.mode == "restore":
        out["restore"] = restore_torch_libomp(torch_libomp)
        print(json.dumps(out, indent=2))
        return 0
    ok, verify = verify_single_libomp_both_orders(args.python, brew_libomp)
    out["verify"] = verify
    print(json.dumps(out, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
