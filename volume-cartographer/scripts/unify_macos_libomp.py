#!/usr/bin/env python3
"""Unify PyTorch and Villa native OpenMP runtimes to one loaded libomp.dylib on macOS.

Addresses ScrollPrize/villa#2728 (and follow-up requested in #2839):
- PyTorch's macOS wheel bundles `torch/lib/libomp.dylib` (loaded via `@loader_path/libomp.dylib`).
- Villa's native dependencies (Homebrew OpenBLAS / OpenCV / Ceres / `vc.volume` / `NormalSampler` /
  `vc.fiber_trace`) link Homebrew's `libomp.dylib`.
- Loading both copies in one Python process aborts with `OMP: Error #15`.

This tool verifies Mach-O compatibility versions (`otool -L`), atomically backs up the venv's
bundled `torch/lib/libomp.dylib` (`libomp.dylib.villa-orig`), and atomically replaces it with an
absolute symlink to Homebrew's `opt/libomp/lib/libomp.dylib` so macOS dyld resolves both PyTorch
and Villa native modules to a single Mach-O image with `DYLD_LIBRARY_PATH` unset and zero
modification to Homebrew or binary signatures.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


BACKUP_SUFFIX = ".villa-orig"
_COMPAT_RE = re.compile(r"compatibility version\s+([0-9]+(?:\.[0-9]+)*)")


def is_libomp_image_path(image_path: str) -> bool:
    """Return True only when the dylib basename itself is `libomp*.dylib` (ignores parent dirs)."""
    base = image_path.rsplit("/", 1)[-1]
    return base.startswith("libomp.") and base.endswith(".dylib")


def parse_compat_version(otool_output: str) -> Optional[str]:
    for line in otool_output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        first_token = stripped.split()[0]
        if is_libomp_image_path(first_token):
            m = _COMPAT_RE.search(line)
            if m:
                return m.group(1)
    return None


def get_dylib_compat_version(dylib: Path) -> Optional[str]:
    out = subprocess.check_output(["otool", "-L", str(dylib)], text=True)
    return parse_compat_version(out)


def _abspath_preserving_symlink(path: Path) -> Path:
    """Return an absolute path without resolving symlinks (preserves Homebrew `opt/` links)."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def _homebrew_prefixes() -> List[Path]:
    prefixes: List[Path] = []
    env_prefix = os.environ.get("HOMEBREW_PREFIX")
    if env_prefix:
        prefixes.append(_abspath_preserving_symlink(Path(env_prefix)))
    for default_prefix in (Path("/opt/homebrew"), Path("/usr/local")):
        if default_prefix not in prefixes:
            prefixes.append(default_prefix)
    return prefixes


def find_homebrew_libomp(override: Optional[Path] = None) -> Path:
    """Locate Homebrew's `libomp` formula dylib (matching CMakeLists.txt, excluding `llvm` keg).

    Returns an absolute, stable `opt/libomp/lib/libomp.dylib` path (not resolved into a versioned
    Cellar directory) so symlinks survive `brew upgrade libomp` and never become relative links
    when interpreted from `torch/lib/`.
    """
    if override is not None:
        abs_override = _abspath_preserving_symlink(override)
        if not abs_override.exists():
            raise FileNotFoundError(f"Explicit --homebrew-libomp path does not exist: {abs_override}")
        parts = abs_override.parts
        if "Cellar" in parts:
            i = len(parts) - 1 - parts[::-1].index("Cellar")
            stable = Path(*parts[:i], "opt", *parts[i + 1 : i + 2], *parts[i + 3 :])
            if len(parts) < i + 4 or not stable.exists() or stable.resolve() != abs_override.resolve():
                raise ValueError(
                    f"--homebrew-libomp {abs_override} is a versioned Cellar path that breaks on "
                    f"`brew upgrade`; pass the formula's stable opt/ path (e.g. {stable}) instead."
                )
            return stable
        return abs_override

    for prefix in _homebrew_prefixes():
        cand = prefix / "opt/libomp/lib/libomp.dylib"
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "No Homebrew libomp formula found (expected opt/libomp/lib/libomp.dylib to match "
        "CMakeLists.txt; Homebrew llvm's separate libomp is intentionally not auto-selected). "
        "Run `brew install libomp` or pass --homebrew-libomp explicitly."
    )


def find_torch_libomp(python_exe: Path) -> Path:
    """Locate `torch/lib/libomp.dylib` via `importlib.util.find_spec` WITHOUT importing `torch`.

    Avoiding `import torch` ensures `restore` and repair work even when `torch/lib/libomp.dylib`
    is a dangling symlink or points to an incompatible/broken dylib.
    """
    finder_code = (
        "import importlib.util, pathlib, sys; "
        "spec = importlib.util.find_spec('torch'); "
        "assert spec is not None and spec.submodule_search_locations, 'torch package not found'; "
        "print(pathlib.Path(list(spec.submodule_search_locations)[0]) / 'lib' / 'libomp.dylib')"
    )
    out = subprocess.check_output([str(python_exe), "-c", finder_code], text=True).strip()
    p = Path(out)
    backup = p.with_name(p.name + BACKUP_SUFFIX)
    if not p.exists() and not p.is_symlink() and not backup.exists():
        raise FileNotFoundError(f"Expected PyTorch bundled libomp.dylib at {p}")
    return p


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy `src` to `dst` via a same-directory temp file and atomic `os.replace`."""
    tmp = dst.parent / f".{dst.name}.villa-tmp-{os.getpid()}-{secrets.token_hex(4)}"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        try:
            if tmp.exists() or tmp.is_symlink():
                tmp.unlink()
        except OSError:
            pass
        raise


def _atomic_symlink(target_str: str, dst: Path) -> None:
    """Atomically install symlink `dst -> target_str` without unlinking `dst` first."""
    tmp = dst.parent / f".{dst.name}.villa-tmp-{os.getpid()}-{secrets.token_hex(4)}"
    try:
        os.symlink(target_str, tmp)
        os.replace(tmp, dst)
    except Exception:
        try:
            if tmp.exists() or tmp.is_symlink():
                tmp.unlink()
        except OSError:
            pass
        raise


def _snapshot_torch_entry(torch_libomp: Path) -> Dict[str, Any]:
    """Capture the exact pre-change state of `torch_libomp` for lossless rollback."""
    backup = torch_libomp.with_name(torch_libomp.name + BACKUP_SUFFIX)
    if torch_libomp.is_symlink():
        kind = "symlink"
        link_target: Optional[str] = os.readlink(torch_libomp)
    elif torch_libomp.exists():
        kind = "file"
        link_target = None
    else:
        kind = "missing"
        link_target = None
    return {
        "kind": kind,
        "link_target": link_target,
        "backup_existed": backup.exists(),
    }


def rollback_torch_libomp(torch_libomp: Path, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Roll back `torch_libomp` to its exact pre-apply state (preserving any prior symlink)."""
    backup = torch_libomp.with_name(torch_libomp.name + BACKUP_SUFFIX)
    kind = snapshot.get("kind")
    if kind == "symlink" and snapshot.get("link_target"):
        _atomic_symlink(str(snapshot["link_target"]), torch_libomp)
        return {
            "action": "rolled_back_symlink",
            "torch_libomp": str(torch_libomp),
            "target": str(snapshot["link_target"]),
        }
    if kind == "file" and backup.exists():
        _atomic_copy_file(backup, torch_libomp)
        try:
            backup.unlink()
        except OSError:
            pass
        return {
            "action": "rolled_back_file",
            "torch_libomp": str(torch_libomp),
        }
    if kind == "missing" and torch_libomp.is_symlink():
        torch_libomp.unlink()
        return {"action": "rolled_back_missing", "torch_libomp": str(torch_libomp)}
    return {"action": "rollback_noop", "torch_libomp": str(torch_libomp)}


def unify_torch_libomp(
    torch_libomp: Path,
    brew_libomp: Path,
    *,
    check_abi: bool = True,
    compat_reader: Optional[Callable[[Path], Optional[str]]] = None,
) -> Dict[str, Any]:
    """Reversibly point `torch_libomp` at `brew_libomp` after verifying ABI compatibility.

    Safety invariants:
    - Normalizes `brew_libomp` to an absolute path while preserving `opt/` symlinks (never
      writes a relative symlink into `torch/lib/` and never pins a versioned Cellar path).
    - When `torch_libomp` is a regular file (including after a `uv`/`pip` wheel upgrade), always
      refreshes `libomp.dylib.villa-orig` from the current wheel before symlinking.
    - Replaces `torch_libomp` atomically via temp symlink + `os.replace`, so a failed symlink
      creation never leaves `torch_libomp` missing or destroys a previously working entry.
    """
    brew_target = _abspath_preserving_symlink(brew_libomp)
    brew_resolved = brew_target.resolve()
    if not brew_resolved.exists():
        raise FileNotFoundError(f"Target Homebrew libomp does not exist: {brew_target}")

    target_str = str(brew_target)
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
    is_live_regular_file = torch_libomp.exists() and not torch_libomp.is_symlink()

    if is_live_regular_file:
        abi_src = torch_libomp
    elif backup.exists():
        abi_src = backup
    elif torch_libomp.exists():
        abi_src = torch_libomp.resolve()
    else:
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

    backup_refreshed = False
    if is_live_regular_file:
        # Always back up the currently installed wheel (refreshes stale backups after wheel upgrades)
        _atomic_copy_file(torch_libomp, backup)
        backup_refreshed = True
    elif not backup.exists():
        _atomic_copy_file(abi_src, backup)
        backup_refreshed = True

    _atomic_symlink(target_str, torch_libomp)
    return {
        "action": "unified",
        "torch_libomp": str(torch_libomp),
        "target": target_str,
        "resolved_target": str(brew_resolved),
        "backup": str(backup),
        "backup_refreshed": backup_refreshed,
    }


def restore_torch_libomp(torch_libomp: Path) -> Dict[str, Any]:
    """Restore bundled PyTorch `libomp.dylib` without clobbering a freshly upgraded wheel.

    - If `torch_libomp` is already a regular file (not a symlink), a wheel upgrade/reinstall has
      already restored a fresh bundled library: preserve it and remove any stale backup.
    - If `torch_libomp` is a symlink (including a dangling link) or missing, atomically restore
      the backed-up bundled library via `os.replace` and clean up the backup file.
    """
    backup = torch_libomp.with_name(torch_libomp.name + BACKUP_SUFFIX)

    if torch_libomp.exists() and not torch_libomp.is_symlink():
        if backup.exists():
            backup.unlink()
            return {
                "action": "preserved_fresh_file",
                "torch_libomp": str(torch_libomp),
                "stale_backup_removed": True,
            }
        return {"action": "already_bundled", "torch_libomp": str(torch_libomp)}

    if not backup.exists():
        return {"action": "no_backup", "torch_libomp": str(torch_libomp)}

    # Copy to temp + atomic replace, then remove backup so an interrupted restore never loses backup
    _atomic_copy_file(backup, torch_libomp)
    backup.unlink()
    return {"action": "restored", "torch_libomp": str(torch_libomp)}


def _find_installed_native_module(python_exe: Path, module_name: str) -> bool:
    """Return True if `module_name` (or its parent package) is installed in `python_exe`."""
    probe_code = (
        "import importlib.util, json, sys; "
        f"name = {module_name!r}; "
        "parts = name.split('.'); "
        "parent_ok = importlib.util.find_spec(parts[0]) is not None; "
        "spec = None; err = None\n"
        "if parent_ok:\n"
        "    try:\n"
        "        spec = importlib.util.find_spec(name)\n"
        "    except Exception as e:\n"
        "        err = repr(e)\n"
        "print(json.dumps({'found': spec is not None or err is not None, 'err': err}))"
    )
    p = subprocess.run([str(python_exe), "-c", probe_code], capture_output=True, text=True)
    if p.returncode != 0 or not p.stdout.strip():
        return False
    try:
        return bool(json.loads(p.stdout.strip().splitlines()[-1]).get("found"))
    except Exception:
        return False


def _find_homebrew_native_dependent_dylib() -> Optional[Path]:
    """Locate a Homebrew native dependency that links Homebrew's `libomp` formula."""
    rel_candidates = (
        "opt/openblas/lib/libopenblas.dylib",
        "opt/opencv/lib/libopencv_core.dylib",
    )
    for prefix in _homebrew_prefixes():
        for rel in rel_candidates:
            cand = prefix / rel
            if cand.exists():
                return cand
    return None


def resolve_native_probe(
    python_exe: Path,
    brew_libomp: Path,
    *,
    native_module: Optional[str] = None,
    native_dylib: Optional[Path] = None,
    allow_direct_dylib_probe: bool = False,
) -> Dict[str, Any]:
    """Resolve the native dependency probe used to verify the combined workflow honestly.

    Priority:
    1. Explicit `--native-dylib` path (e.g. a compiled `.so` or Homebrew `libopenblas.dylib`).
    2. Explicit `--native-module`, which must be installed.
    3. Installed `vc.volume` binding.
    4. Installed Homebrew native dependent (`opt/openblas` or `opt/opencv`), matching the
       library chain (`vc.volume` -> OpenCV/Ceres -> OpenBLAS -> `opt/libomp`).
    5. Fail closed unless `--allow-direct-dylib-probe` is explicitly requested.
    Overrides that disagree with an installed standalone `opt/libomp` formula are always rejected.
    """
    try:
        formula_libomp = find_homebrew_libomp(override=None)
    except FileNotFoundError:
        formula_libomp = None

    if formula_libomp is not None and formula_libomp.resolve() != brew_libomp.resolve():
        return {
            "ok": False,
            "kind": "formula_mismatch",
            "target": str(formula_libomp),
            "error": (
                f"Selected --homebrew-libomp ({brew_libomp}) does not match Homebrew's standalone "
                f"libomp formula ({formula_libomp}) linked by CMakeLists.txt; a native build would "
                "load two distinct libomp runtimes."
            ),
        }

    if native_dylib is not None:
        abs_dep = _abspath_preserving_symlink(native_dylib)
        if not abs_dep.exists():
            return {
                "ok": False,
                "kind": "dylib",
                "target": str(abs_dep),
                "error": f"Explicit --native-dylib does not exist: {abs_dep}",
            }
        return {"ok": True, "kind": "dylib", "target": str(abs_dep)}

    if native_module:
        if _find_installed_native_module(python_exe, native_module):
            return {"ok": True, "kind": "module", "target": native_module}
        return {
            "ok": False,
            "kind": "module",
            "target": native_module,
            "error": f"Explicit --native-module is not installed: {native_module}",
        }

    if _find_installed_native_module(python_exe, "vc.volume"):
        return {"ok": True, "kind": "module", "target": "vc.volume"}

    brew_dep = _find_homebrew_native_dependent_dylib()
    if brew_dep is not None:
        return {"ok": True, "kind": "dylib", "target": str(brew_dep)}

    if allow_direct_dylib_probe:
        return {
            "ok": True,
            "kind": "direct_dylib",
            "target": str(_abspath_preserving_symlink(brew_libomp)),
        }

    return {
        "ok": False,
        "kind": "missing_native_probe",
        "target": None,
        "error": (
            "Cannot verify combined workflow: neither native module 'vc.volume' nor a "
            "Homebrew native OpenMP dependent (openblas/opencv) is installed. Install the Villa "
            "native bindings or Homebrew openblas, pass --native-module / --native-dylib, or pass "
            "--allow-direct-dylib-probe for an isolated libomp-only smoke check."
        ),
    }


def _build_verify_snippet(order: str, probe_kind: str, probe_target: str) -> str:
    if probe_kind == "module":
        load_native = f"""
import importlib
_native_mod = importlib.import_module({probe_target!r})
native_loaded = getattr(_native_mod, '__file__', {probe_target!r})
"""
    elif probe_kind == "dylib":
        load_native = f"""
_native_lib = ctypes.CDLL({probe_target!r})
native_loaded = {probe_target!r}
"""
    else:
        load_native = f"""
_native_lib = ctypes.CDLL({probe_target!r})
_native_lib.omp_get_max_threads.restype = ctypes.c_int
_ = _native_lib.omp_get_max_threads()
native_loaded = {probe_target!r}
"""

    omp_images_fn = """
def _omp_images():
    dyld = ctypes.CDLL(None)
    dyld._dyld_image_count.restype = ctypes.c_uint32
    dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    dyld._dyld_get_image_name.restype = ctypes.c_char_p
    imgs = [dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
    return [im for im in imgs if im.rsplit('/', 1)[-1].startswith('libomp.') and im.endswith('.dylib')]
"""

    dyld_block = """
omp = _omp_images()
print(json.dumps({
    "s1": s1,
    "s2": s2,
    "native_loaded": native_loaded,
    "native_libomp_images": native_omp,
    "libomp_count": len(omp),
    "libomp_images": omp,
}))
"""

    if order == "torch_then_native":
        return (
            "import ctypes, json, torch\n"
            + omp_images_fn
            + "x = torch.ones((512, 512), dtype=torch.float32)\n"
            "s1 = float((x @ x).sum().item())\n"
            + load_native
            + "native_omp = None\n"
            "s2 = float((x @ x).sum().item())\n"
            + dyld_block
        )
    return (
        "import ctypes, json\n"
        + omp_images_fn
        + load_native
        + "native_omp = _omp_images()\n"
        "import torch\n"
        "x = torch.ones((512, 512), dtype=torch.float32)\n"
        "s1 = float((x @ x).sum().item())\n"
        "s2 = s1\n"
        + dyld_block
    )


def verify_single_libomp_both_orders(
    python_exe: Path,
    brew_libomp: Path,
    *,
    native_module: Optional[str] = None,
    native_dylib: Optional[Path] = None,
    allow_direct_dylib_probe: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    """Verify both import orders load strictly 1 libomp.dylib image via macOS dyld."""
    probe = resolve_native_probe(
        python_exe,
        brew_libomp,
        native_module=native_module,
        native_dylib=native_dylib,
        allow_direct_dylib_probe=allow_direct_dylib_probe,
    )
    if not probe["ok"]:
        return False, {"probe": probe, "error": probe["error"]}

    brew_resolved = _abspath_preserving_symlink(brew_libomp).resolve()
    results: Dict[str, Any] = {"probe": probe}
    all_ok = True

    for order in ("torch_then_native", "native_then_torch"):
        code = _build_verify_snippet(order, probe["kind"], str(probe["target"]))
        env = {k: v for k, v in os.environ.items() if k != "DYLD_LIBRARY_PATH"}
        p = subprocess.run([str(python_exe), "-c", code], capture_output=True, text=True, env=env)
        if p.returncode == 0 and p.stdout.strip():
            try:
                data = json.loads(p.stdout.strip().splitlines()[-1])
            except json.JSONDecodeError:
                results[order] = {
                    "returncode": p.returncode,
                    "ok": False,
                    "stdout": p.stdout.strip()[:400],
                    "stderr": p.stderr.strip()[:400],
                }
                all_ok = False
                continue
            omp_images = data.get("libomp_images") or []
            resolved_images = [str(Path(im).resolve()) for im in omp_images]
            ok = (
                data.get("libomp_count") == 1
                and len(resolved_images) == 1
                and resolved_images[0] == str(brew_resolved)
            )
            # The native dependency must itself load the selected runtime, not a serial stub
            if order == "native_then_torch":
                native_images = data.get("native_libomp_images") or []
                ok = ok and [str(Path(im).resolve()) for im in native_images] == [str(brew_resolved)]
            results[order] = {"returncode": 0, "ok": ok, "data": data}
            all_ok = all_ok and ok
        else:
            results[order] = {
                "returncode": p.returncode,
                "ok": False,
                "stderr": p.stderr.strip()[-1200:],
            }
            all_ok = False
    return all_ok, results


def main(argv: Optional[List[str]] = None) -> int:
    if platform.system() != "Darwin":
        raise SystemExit("unify_macos_libomp.py is supported on macOS only.")
    ap = argparse.ArgumentParser(description="Unify PyTorch and Villa libomp.dylib on macOS (#2728).")
    ap.add_argument("--python", type=Path, default=Path(sys.executable))
    ap.add_argument("--homebrew-libomp", type=Path, default=None)
    ap.add_argument("--mode", choices=("check", "apply", "restore", "verify"), default="check")
    ap.add_argument(
        "--native-module",
        type=str,
        default=None,
        help="Villa native Python module to import during verification (default: vc.volume if installed).",
    )
    ap.add_argument(
        "--native-dylib",
        type=Path,
        default=None,
        help="Explicit native dependent dylib to load during verification (e.g. libopenblas.dylib).",
    )
    ap.add_argument(
        "--allow-direct-dylib-probe",
        action="store_true",
        help="Allow fallback to direct libomp dlopen when neither vc.volume nor Homebrew OpenBLAS/OpenCV is installed.",
    )
    args = ap.parse_args(argv)

    torch_libomp = find_torch_libomp(args.python)

    # Restore must work even when Homebrew is missing and torch/lib/libomp.dylib is broken.
    if args.mode == "restore":
        out = {
            "torch_libomp": str(torch_libomp),
            "restore": restore_torch_libomp(torch_libomp),
        }
        print(json.dumps(out, indent=2))
        return 0

    brew_libomp = find_homebrew_libomp(args.homebrew_libomp)
    out: Dict[str, Any] = {"torch_libomp": str(torch_libomp), "brew_libomp": str(brew_libomp)}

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
        snapshot = _snapshot_torch_entry(torch_libomp)
        apply_res = unify_torch_libomp(torch_libomp, brew_libomp)
        out["apply"] = apply_res
        ok = False
        try:
            ok, verify = verify_single_libomp_both_orders(
                args.python,
                brew_libomp,
                native_module=args.native_module,
                native_dylib=args.native_dylib,
                allow_direct_dylib_probe=args.allow_direct_dylib_probe,
            )
            out["verify"] = verify
        finally:
            if not ok and apply_res.get("action") == "unified":
                out["rollback"] = rollback_torch_libomp(torch_libomp, snapshot)
        print(json.dumps(out, indent=2))
        return 0 if ok else 1

    ok, verify = verify_single_libomp_both_orders(
        args.python,
        brew_libomp,
        native_module=args.native_module,
        native_dylib=args.native_dylib,
        allow_direct_dylib_probe=args.allow_direct_dylib_probe,
    )
    out["verify"] = verify
    print(json.dumps(out, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
