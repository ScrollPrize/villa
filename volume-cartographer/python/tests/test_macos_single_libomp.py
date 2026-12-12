"""Regression tests for macOS single-libomp unification helper (#2728)."""

from __future__ import annotations

import importlib.util
import json
import os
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
        "\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1351.0.0)\n"
    )
    assert mod.parse_compat_version(sample) == "5.0.0"
    assert mod.parse_compat_version("unrelated output") is None


def test_find_homebrew_libomp_rejects_llvm_keg_fallback_and_keeps_stable_opt_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_module()
    prefix = tmp_path / "homebrew"
    llvm_lib = prefix / "opt/llvm/lib/libomp.dylib"
    llvm_lib.parent.mkdir(parents=True)
    llvm_lib.write_bytes(b"LLVM-KEG-LIBOMP")

    monkeypatch.setenv("HOMEBREW_PREFIX", str(prefix))
    # Prevent fallback to host /opt/homebrew or /usr/local during isolated test
    real_exists = Path.exists

    def _isolated_exists(self: Path) -> bool:
        if str(self).startswith(("/opt/homebrew/", "/usr/local/")):
            return False
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", _isolated_exists)

    # Must NOT auto-select opt/llvm/lib/libomp.dylib (mismatches CMakeLists.txt libomp formula)
    with pytest.raises(FileNotFoundError, match="brew install libomp"):
        mod.find_homebrew_libomp()

    # Once opt/libomp formula exists (pointing to versioned Cellar), return stable opt/ path
    cellar_lib = prefix / "Cellar/libomp/19.1.7/lib/libomp.dylib"
    cellar_lib.parent.mkdir(parents=True)
    cellar_lib.write_bytes(b"BREW-LIBOMP-19")
    opt_dir = prefix / "opt"
    opt_dir.mkdir(exist_ok=True)
    (opt_dir / "libomp").symlink_to(prefix / "Cellar/libomp/19.1.7")

    found = mod.find_homebrew_libomp()
    assert found == prefix / "opt/libomp/lib/libomp.dylib"
    assert "Cellar" not in str(found)
    assert found.resolve() == cellar_lib.resolve()

    # Explicit override still works for custom libomp paths
    assert mod.find_homebrew_libomp(override=llvm_lib) == llvm_lib


def test_unify_preserves_stable_opt_symlink_across_brew_upgrade(tmp_path: Path) -> None:
    mod = _load_module()
    prefix = tmp_path / "homebrew"
    cellar_v1 = prefix / "Cellar/libomp/19.1.7/lib/libomp.dylib"
    cellar_v2 = prefix / "Cellar/libomp/20.1.0/lib/libomp.dylib"
    cellar_v1.parent.mkdir(parents=True)
    cellar_v2.parent.mkdir(parents=True)
    cellar_v1.write_bytes(b"LIBOMP-V19")
    cellar_v2.write_bytes(b"LIBOMP-V20")

    opt_libomp_dir = prefix / "opt/libomp"
    opt_libomp_dir.parent.mkdir(parents=True)
    opt_libomp_dir.symlink_to(prefix / "Cellar/libomp/19.1.7")
    stable_opt_dylib = opt_libomp_dir / "lib/libomp.dylib"

    torch_lib = tmp_path / "venv/torch/lib/libomp.dylib"
    torch_lib.parent.mkdir(parents=True)
    torch_lib.write_bytes(b"TORCH-ORIG")

    res = mod.unify_torch_libomp(
        torch_lib, stable_opt_dylib, check_abi=True, compat_reader=lambda _p: "5.0.0"
    )
    assert res["action"] == "unified"
    assert os.readlink(torch_lib) == str(stable_opt_dylib)
    assert "Cellar" not in os.readlink(torch_lib)
    assert torch_lib.read_bytes() == b"LIBOMP-V19"

    # Simulate `brew upgrade libomp`: remove v19 Cellar and repoint opt/libomp -> v20
    cellar_v1.unlink()
    opt_libomp_dir.unlink()
    opt_libomp_dir.symlink_to(prefix / "Cellar/libomp/20.1.0")

    # Torch symlink stays intact and automatically resolves to upgraded v20 dylib
    assert torch_lib.exists()
    assert torch_lib.resolve() == cellar_v2.resolve()
    assert torch_lib.read_bytes() == b"LIBOMP-V20"


def test_unify_idempotent_restore_and_dangling_symlink_repair(tmp_path: Path) -> None:
    mod = _load_module()
    torch_lib = tmp_path / "torch_libomp.dylib"
    brew_lib = tmp_path / "brew_libomp.dylib"
    orig_bytes = b"TORCH-ORIGINAL-BYTES"
    brew_bytes = b"BREW-TARGET-BYTES"
    torch_lib.write_bytes(orig_bytes)
    brew_lib.write_bytes(brew_bytes)

    # Restore before unify reports no_backup cleanly
    assert mod.restore_torch_libomp(torch_lib)["action"] == "no_backup"

    r1 = mod.unify_torch_libomp(torch_lib, brew_lib, check_abi=True, compat_reader=lambda _p: "5.0.0")
    assert r1["action"] == "unified"
    assert torch_lib.is_symlink()
    assert os.readlink(torch_lib) == str(brew_lib)

    # Second call is idempotent and does not clobber backup
    r2 = mod.unify_torch_libomp(torch_lib, brew_lib, check_abi=True, compat_reader=lambda _p: "5.0.0")
    assert r2["action"] == "already_unified"

    # Simulate an older broken Cellar symlink with backup present -> unify repairs it cleanly
    torch_lib.unlink()
    torch_lib.symlink_to(tmp_path / "deleted-cellar/libomp.dylib")
    assert torch_lib.is_symlink() and not torch_lib.exists()
    r_repair = mod.unify_torch_libomp(torch_lib, brew_lib, check_abi=True, compat_reader=lambda _p: "5.0.0")
    assert r_repair["action"] == "unified"
    assert os.readlink(torch_lib) == str(brew_lib)
    assert torch_lib.read_bytes() == brew_bytes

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


def test_cli_modes_check_apply_verify_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_module()
    torch_lib = tmp_path / "torch/lib/libomp.dylib"
    brew_lib = tmp_path / "opt/libomp/lib/libomp.dylib"
    torch_lib.parent.mkdir(parents=True)
    brew_lib.parent.mkdir(parents=True)
    torch_lib.write_bytes(b"TORCH-ORIG")
    brew_lib.write_bytes(b"BREW-OPT")

    monkeypatch.setattr(mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(mod, "find_homebrew_libomp", lambda _o=None: brew_lib)
    monkeypatch.setattr(mod, "find_torch_libomp", lambda _py: torch_lib)
    monkeypatch.setattr(mod, "get_dylib_compat_version", lambda _p: "5.0.0")
    monkeypatch.setattr(
        mod,
        "verify_single_libomp_both_orders",
        lambda _py, _b: (
            True,
            {
                "torch_then_brew": {"returncode": 0, "ok": True, "data": {"libomp_count": 1}},
                "brew_then_torch": {"returncode": 0, "ok": True, "data": {"libomp_count": 1}},
            },
        ),
    )

    # check before apply -> exit 1
    assert mod.main(["--mode", "check"]) == 1
    chk_before = json.loads(capsys.readouterr().out)
    assert chk_before["unified"] is False

    # apply -> exit 0, creates stable symlink + backup
    assert mod.main(["--mode", "apply"]) == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["apply"]["action"] == "unified"
    assert applied["apply"]["target"] == str(brew_lib)

    # check after apply -> exit 0
    assert mod.main(["--mode", "check"]) == 0
    chk_after = json.loads(capsys.readouterr().out)
    assert chk_after["unified"] is True
    assert chk_after["stable_symlink"] is True

    # verify -> exit 0
    assert mod.main(["--mode", "verify"]) == 0
    capsys.readouterr()

    # restore -> exit 0, original bytes restored
    assert mod.main(["--mode", "restore"]) == 0
    restored = json.loads(capsys.readouterr().out)
    assert restored["restore"]["action"] == "restored"
    assert not torch_lib.is_symlink()
    assert torch_lib.read_bytes() == b"TORCH-ORIG"

    # Non-macOS fails closed
    monkeypatch.setattr(mod.platform, "system", lambda: "Linux")
    with pytest.raises(SystemExit, match="macOS only"):
        mod.main(["--mode", "check"])


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS dyld check only")
def test_macos_live_otool_and_libomp_formula_resolution() -> None:
    mod = _load_module()
    brew_lib = None
    try:
        brew_lib = mod.find_homebrew_libomp()
    except FileNotFoundError:
        # Expected when only Homebrew llvm (not the `libomp` formula) is installed
        pass

    if brew_lib is not None:
        assert "Cellar" not in str(brew_lib)
        ver = mod.get_dylib_compat_version(brew_lib)
        assert ver is not None and ver.split(".")[0].isdigit()
    else:
        # Exercise real `otool -L` compat parsing against any installed libomp dylib on host
        probe = next(
            (
                p
                for p in (
                    Path("/opt/homebrew/opt/llvm/lib/libomp.dylib"),
                    Path("/usr/local/opt/llvm/lib/libomp.dylib"),
                )
                if p.exists()
            ),
            None,
        )
        if probe is None:
            pytest.skip("Neither Homebrew libomp formula nor llvm libomp installed on this macOS runner")
        ver = mod.get_dylib_compat_version(probe)
        assert ver is not None and ver.split(".")[0].isdigit()
