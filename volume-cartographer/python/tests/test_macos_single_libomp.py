"""Regression tests for macOS single-libomp unification helper (#2728)."""

from __future__ import annotations

import importlib.util
import platform
from pathlib import Path
import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "unify_macos_libomp.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("unify_macos_libomp", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_compat_version_extracts_major_minor() -> None:
    mod = _load_module()
    sample = (
        "/opt/homebrew/opt/libomp/lib/libomp.dylib:\n"
        "\t/opt/homebrew/opt/libomp/lib/libomp.dylib (compatibility version 5.0.0, current version 5.0.0)\n"
    )
    assert mod.parse_compat_version(sample) == "5.0.0"
    assert mod.parse_compat_version("unrelated output") is None


def test_unify_idempotent_and_restore_byte_identical(tmp_path: Path) -> None:
    mod = _load_module()
    torch_lib = tmp_path / "torch_libomp.dylib"
    brew_lib = tmp_path / "brew_libomp.dylib"
    orig_bytes = b"TORCH-ORIGINAL-BYTES"
    brew_bytes = b"BREW-TARGET-BYTES"
    torch_lib.write_bytes(orig_bytes)
    brew_lib.write_bytes(brew_bytes)

    r1 = mod.unify_torch_libomp(torch_lib, brew_lib, check_abi=True, compat_reader=lambda _p: "5.0.0")
    assert r1["action"] == "unified"
    assert torch_lib.is_symlink()
    assert torch_lib.resolve() == brew_lib.resolve()

    # Second call is idempotent and does not clobber backup
    r2 = mod.unify_torch_libomp(torch_lib, brew_lib, check_abi=True, compat_reader=lambda _p: "5.0.0")
    assert r2["action"] == "already_unified"

    # Restore recovers exact original bytes and removes symlink
    r3 = mod.restore_torch_libomp(torch_lib)
    assert r3["action"] == "restored"
    assert not torch_lib.is_symlink()
    assert torch_lib.read_bytes() == orig_bytes


def test_unify_rejects_abi_major_mismatch(tmp_path: Path) -> None:
    mod = _load_module()
    torch_lib = tmp_path / "torch_libomp.dylib"
    brew_lib = tmp_path / "brew_libomp.dylib"
    torch_lib.write_bytes(b"a")
    brew_lib.write_bytes(b"b")

    def fake_compat(p: Path) -> str:
        return "5.0.0" if p == torch_lib else "6.0.0"

    with pytest.raises(ValueError, match="Incompatible libomp ABI"):
        mod.unify_torch_libomp(torch_lib, brew_lib, check_abi=True, compat_reader=fake_compat)
    # Original file must stay intact on failure
    assert not torch_lib.is_symlink()
    assert torch_lib.read_bytes() == b"a"


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS dyld check only")
def test_macos_homebrew_libomp_symlink_dedup(tmp_path: Path) -> None:
    mod = _load_module()
    try:
        brew_lib = mod.find_homebrew_libomp()
    except FileNotFoundError:
        pytest.skip("Homebrew libomp not installed on this macOS runner")

    # Verify real compat version parses cleanly on Homebrew libomp
    ver = mod.get_dylib_compat_version(brew_lib)
    assert ver is not None and ver.split(".")[0].isdigit()
