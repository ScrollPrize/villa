"""Regression tests for macOS single-libomp unification helper (#2728)."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "unify_macos_libomp.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("unify_macos_libomp", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _isolate_host_homebrew(monkeypatch: pytest.MonkeyPatch, fake_prefix: Path) -> None:
    monkeypatch.setenv("HOMEBREW_PREFIX", str(fake_prefix))
    real_exists = Path.exists

    def _isolated_exists(self: Path) -> bool:
        if str(self).startswith(("/opt/homebrew/", "/usr/local/")):
            return False
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", _isolated_exists)


def test_parse_compat_version_extracts_major_minor() -> None:
    mod = _load_module()
    sample = (
        "/opt/homebrew/opt/libomp/lib/libomp.dylib:\n"
        "\t/opt/homebrew/opt/libomp/lib/libomp.dylib (compatibility version 5.0.0, current version 5.0.0)\n"
        "\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1351.0.0)\n"
    )
    assert mod.parse_compat_version(sample) == "5.0.0"
    assert mod.parse_compat_version("unrelated output") is None


def test_libomp_image_matching_ignores_parent_directory_name() -> None:
    mod = _load_module()
    imgs = [
        "/tmp/libomp/venv/lib/python3.14/site-packages/torch/lib/libtorch_cpu.dylib",
        "/tmp/libomp/venv/lib/python3.14/site-packages/torch/lib/libc10.dylib",
        "/tmp/libomp/venv/lib/python3.14/site-packages/numpy/.dylibs/libscipy_openblas64_.dylib",
        "/opt/homebrew/Cellar/libomp/23.1.7/lib/libomp.dylib",
    ]
    matched = [im for im in imgs if mod.is_libomp_image_path(im)]
    assert matched == ["/opt/homebrew/Cellar/libomp/23.1.7/lib/libomp.dylib"]
    assert mod.is_libomp_image_path("@rpath/libomp.dylib") is True
    assert mod.is_libomp_image_path("/opt/homebrew/opt/libomp/lib/libomp.5.dylib") is True
    assert mod.is_libomp_image_path("/tmp/libomp/venv/lib/libtorch.dylib") is False

    # parse_compat_version must also ignore non-libomp dylibs living under a `libomp/` directory
    otool_under_libomp_dir = (
        "/tmp/libomp/venv/lib/libomp.dylib:\n"
        "\t/tmp/libomp/venv/lib/libc10.dylib (compatibility version 1.0.0, current version 1.0.0)\n"
        "\t/opt/homebrew/opt/libomp/lib/libomp.dylib (compatibility version 5.0.0, current version 5.0.0)\n"
    )
    assert mod.parse_compat_version(otool_under_libomp_dir) == "5.0.0"

    # Generated verify snippet must use basename filtering rather than substring `'libomp' in im`
    snippet = mod._build_verify_snippet("torch_then_native", "module", "vc.volume")
    assert "if 'libomp' in im" not in snippet
    assert "im.rsplit('/', 1)[-1].startswith('libomp.') and im.endswith('.dylib')" in snippet


def test_find_homebrew_libomp_rejects_llvm_keg_fallback_and_normalizes_relative_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_module()
    prefix = tmp_path / "homebrew"
    llvm_lib = prefix / "opt/llvm/lib/libomp.dylib"
    llvm_lib.parent.mkdir(parents=True)
    llvm_lib.write_bytes(b"LLVM-KEG-LIBOMP")

    _isolate_host_homebrew(monkeypatch, prefix)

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
    assert found.is_absolute()
    assert "Cellar" not in str(found)
    assert found.resolve() == cellar_lib.resolve()

    # Relative --homebrew-libomp override must become absolute while preserving opt/ symlink
    monkeypatch.chdir(prefix)
    rel_override = Path("opt/libomp/lib/libomp.dylib")
    found_override = mod.find_homebrew_libomp(override=rel_override)
    assert found_override.is_absolute()
    assert found_override == prefix / "opt/libomp/lib/libomp.dylib"
    assert "Cellar" not in str(found_override)

    monkeypatch.delenv("HOMEBREW_PREFIX")
    assert mod.find_homebrew_libomp(override=cellar_lib) == prefix / "opt/libomp/lib/libomp.dylib"
    old_keg = prefix / "Cellar/libomp/19.1.6/lib/libomp.dylib"
    old_keg.parent.mkdir(parents=True)
    old_keg.write_bytes(b"BREW-LIBOMP-OLD")
    with pytest.raises(ValueError, match="opt/libomp/lib/libomp.dylib"):
        mod.find_homebrew_libomp(override=old_keg)


def test_unify_preserves_stable_opt_symlink_across_brew_upgrade_and_relative_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    # Pass a relative path from prefix to ensure unify_torch_libomp never writes a relative symlink
    monkeypatch.chdir(prefix)
    res = mod.unify_torch_libomp(
        torch_lib,
        Path("opt/libomp/lib/libomp.dylib"),
        check_abi=True,
        compat_reader=lambda _p: "5.0.0",
    )
    assert res["action"] == "unified"
    assert Path(os.readlink(torch_lib)).is_absolute()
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

    # Restore before unify reports already_bundled cleanly
    assert mod.restore_torch_libomp(torch_lib)["action"] == "already_bundled"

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


def test_atomic_symlink_failure_preserves_live_file_and_previous_working_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_module()
    torch_lib = tmp_path / "torch_libomp.dylib"
    brew_good = tmp_path / "brew_good.dylib"
    brew_other = tmp_path / "brew_other.dylib"
    torch_lib.write_bytes(b"TORCH-ORIG")
    brew_good.write_bytes(b"BREW-GOOD")
    brew_other.write_bytes(b"BREW-OTHER")

    # 1) Inject symlink creation failure when torch_lib is a regular file -> live file stays intact
    def _fail_symlink(_src: str, _dst: Path) -> None:
        raise OSError("injected symlink failure")

    monkeypatch.setattr(mod.os, "symlink", _fail_symlink)
    with pytest.raises(OSError, match="injected symlink failure"):
        mod.unify_torch_libomp(torch_lib, brew_good, check_abi=True, compat_reader=lambda _p: "5.0.0")
    assert torch_lib.exists() and not torch_lib.is_symlink()
    assert torch_lib.read_bytes() == b"TORCH-ORIG"

    # 2) Restore real symlink, unify to brew_good, then inject failure when switching to brew_other
    monkeypatch.undo()
    mod.unify_torch_libomp(torch_lib, brew_good, check_abi=True, compat_reader=lambda _p: "5.0.0")
    assert torch_lib.is_symlink() and os.readlink(torch_lib) == str(brew_good)

    monkeypatch.setattr(mod.os, "symlink", _fail_symlink)
    with pytest.raises(OSError, match="injected symlink failure"):
        mod.unify_torch_libomp(torch_lib, brew_other, check_abi=True, compat_reader=lambda _p: "5.0.0")
    # Previously working shared-runtime symlink must still be intact!
    assert torch_lib.is_symlink() and os.readlink(torch_lib) == str(brew_good)
    assert torch_lib.read_bytes() == b"BREW-GOOD"


def test_wheel_upgrade_stale_backup_never_clobbers_fresh_wheel(tmp_path: Path) -> None:
    mod = _load_module()
    torch_lib = tmp_path / "torch_libomp.dylib"
    backup = tmp_path / ("torch_libomp.dylib" + mod.BACKUP_SUFFIX)
    brew_lib = tmp_path / "brew_libomp.dylib"
    brew_lib.write_bytes(b"BREW-LIBOMP")

    # Wheel v1 installed & unified
    torch_lib.write_bytes(b"TORCH-WHEEL-V1")
    mod.unify_torch_libomp(torch_lib, brew_lib, check_abi=True, compat_reader=lambda _p: "5.0.0")
    assert backup.read_bytes() == b"TORCH-WHEEL-V1"

    # Simulate `uv`/`pip` upgrade to wheel v2: replaces symlink with fresh regular file, leaving old backup
    torch_lib.unlink()
    torch_lib.write_bytes(b"TORCH-WHEEL-V2")
    assert backup.exists()

    # Case A: immediate `restore` preserves wheel v2 and deletes stale v1 backup
    r_preserve = mod.restore_torch_libomp(torch_lib)
    assert r_preserve["action"] == "preserved_fresh_file"
    assert r_preserve["stale_backup_removed"] is True
    assert not torch_lib.is_symlink()
    assert torch_lib.read_bytes() == b"TORCH-WHEEL-V2"
    assert not backup.exists()

    # Case B: upgrade to wheel v3 with stale v2 backup present, user re-runs `apply`, then `restore`
    mod.unify_torch_libomp(torch_lib, brew_lib, check_abi=True, compat_reader=lambda _p: "5.0.0")
    assert backup.read_bytes() == b"TORCH-WHEEL-V2"
    torch_lib.unlink()
    torch_lib.write_bytes(b"TORCH-WHEEL-V3")

    r_reapply = mod.unify_torch_libomp(torch_lib, brew_lib, check_abi=True, compat_reader=lambda _p: "5.0.0")
    assert r_reapply["action"] == "unified"
    assert r_reapply["backup_refreshed"] is True
    assert backup.read_bytes() == b"TORCH-WHEEL-V3"

    r_restore_v3 = mod.restore_torch_libomp(torch_lib)
    assert r_restore_v3["action"] == "restored"
    assert not torch_lib.is_symlink()
    assert torch_lib.read_bytes() == b"TORCH-WHEEL-V3"


def test_restore_works_with_dangling_link_without_importing_torch_or_homebrew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_module()

    # Build a fake `torch` package that crashes if imported (simulating broken libomp.dylib)
    fake_site = tmp_path / "site"
    fake_torch = fake_site / "torch"
    (fake_torch / "lib").mkdir(parents=True)
    (fake_torch / "__init__.py").write_text(
        "raise RuntimeError('import torch must NOT run during find_torch_libomp/restore')\n"
    )
    torch_lib = fake_torch / "lib" / "libomp.dylib"
    backup = fake_torch / "lib" / ("libomp.dylib" + mod.BACKUP_SUFFIX)
    backup.write_bytes(b"TORCH-ORIGINAL-SAVED")
    torch_lib.symlink_to(tmp_path / "nonexistent-deleted-keg/libomp.dylib")
    assert torch_lib.is_symlink() and not torch_lib.exists()

    # Also ensure Homebrew is completely absent
    empty_prefix = tmp_path / "no-homebrew"
    empty_prefix.mkdir()
    _isolate_host_homebrew(monkeypatch, empty_prefix)
    monkeypatch.setenv("PYTHONPATH", str(fake_site))
    monkeypatch.setattr(mod.platform, "system", lambda: "Darwin")

    # find_torch_libomp must locate the dangling link without importing torch
    located = mod.find_torch_libomp(Path(sys.executable))
    assert located == torch_lib

    # CLI `--mode restore` must succeed without Homebrew and without importing torch
    rc = mod.main(["--python", sys.executable, "--mode", "restore"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["restore"]["action"] == "restored"
    assert not torch_lib.is_symlink()
    assert torch_lib.read_bytes() == b"TORCH-ORIGINAL-SAVED"
    assert not backup.exists()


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


def test_apply_rolls_back_on_failed_verify_for_both_file_and_prior_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_module()
    torch_lib = tmp_path / "torch/lib/libomp.dylib"
    brew_good = tmp_path / "opt/libomp/lib/libomp.dylib"
    brew_bad = tmp_path / "opt/bad/lib/libomp.dylib"
    torch_lib.parent.mkdir(parents=True)
    brew_good.parent.mkdir(parents=True)
    brew_bad.parent.mkdir(parents=True)
    torch_lib.write_bytes(b"TORCH-ORIG")
    brew_good.write_bytes(b"BREW-GOOD")
    brew_bad.write_bytes(b"BREW-BAD")

    monkeypatch.setattr(mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(mod, "find_torch_libomp", lambda _py: torch_lib)
    monkeypatch.setattr(mod, "get_dylib_compat_version", lambda _p: "5.0.0")

    # 1) Failed verification from regular file -> rolls back to regular file and cleans backup
    monkeypatch.setattr(mod, "find_homebrew_libomp", lambda _o=None: brew_bad)
    monkeypatch.setattr(
        mod,
        "verify_single_libomp_both_orders",
        lambda *_a, **_kw: (False, {"error": "simulated native verify failure"}),
    )
    assert mod.main(["--mode", "apply"]) == 1
    out1 = json.loads(capsys.readouterr().out)
    assert out1["rollback"]["action"] == "rolled_back_file"
    assert not torch_lib.is_symlink()
    assert torch_lib.read_bytes() == b"TORCH-ORIG"
    assert not (torch_lib.parent / ("libomp.dylib" + mod.BACKUP_SUFFIX)).exists()

    # 2) Successful apply to brew_good, then failed apply to brew_bad -> restores brew_good symlink
    monkeypatch.setattr(mod, "find_homebrew_libomp", lambda _o=None: brew_good)
    monkeypatch.setattr(
        mod,
        "verify_single_libomp_both_orders",
        lambda *_a, **_kw: (True, {"probe": {"ok": True, "kind": "module", "target": "vc.volume"}}),
    )
    assert mod.main(["--mode", "apply"]) == 0
    capsys.readouterr()
    assert torch_lib.is_symlink() and os.readlink(torch_lib) == str(brew_good)

    monkeypatch.setattr(mod, "find_homebrew_libomp", lambda _o=None: brew_bad)
    monkeypatch.setattr(
        mod,
        "verify_single_libomp_both_orders",
        lambda *_a, **_kw: (False, {"error": "mismatched runtime"}),
    )
    assert mod.main(["--mode", "apply", "--homebrew-libomp", str(brew_bad)]) == 1
    out2 = json.loads(capsys.readouterr().out)
    assert out2["rollback"]["action"] == "rolled_back_symlink"
    assert out2["rollback"]["target"] == str(brew_good)
    assert torch_lib.is_symlink() and os.readlink(torch_lib) == str(brew_good)

    mod.restore_torch_libomp(torch_lib)

    def _interrupt(*_a, **_kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(mod, "verify_single_libomp_both_orders", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        mod.main(["--mode", "apply"])
    assert not torch_lib.is_symlink()
    assert torch_lib.read_bytes() == b"TORCH-ORIG"

    backup = torch_lib.parent / ("libomp.dylib" + mod.BACKUP_SUFFIX)
    torch_lib.rename(backup)
    monkeypatch.setattr(mod, "verify_single_libomp_both_orders", lambda *_a, **_kw: (False, {}))
    assert mod.main(["--mode", "apply"]) == 1
    capsys.readouterr()
    assert not torch_lib.exists() and not torch_lib.is_symlink()
    assert backup.read_bytes() == b"TORCH-ORIG"


def test_native_probe_fail_closed_and_surfaces_binding_load_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_module()
    prefix = tmp_path / "homebrew"
    llvm_lib = prefix / "opt/llvm/lib/libomp.dylib"
    formula_lib = prefix / "opt/libomp/lib/libomp.dylib"
    llvm_lib.parent.mkdir(parents=True)
    formula_lib.parent.mkdir(parents=True)
    llvm_lib.write_bytes(b"LLVM-LIBOMP")
    formula_lib.write_bytes(b"FORMULA-LIBOMP")

    _isolate_host_homebrew(monkeypatch, prefix)

    # 1) Override to llvm while standalone libomp formula exists -> fails closed (formula_mismatch)
    p_mismatch = mod.resolve_native_probe(
        Path(sys.executable),
        llvm_lib,
        native_module="nonexistent_vc_pkg.volume",
        allow_direct_dylib_probe=True,
    )
    assert p_mismatch["ok"] is False
    assert p_mismatch["kind"] == "formula_mismatch"

    p_explicit = mod.resolve_native_probe(
        Path(sys.executable),
        formula_lib,
        native_module="nonexistent_vc_pkg.volume",
        allow_direct_dylib_probe=True,
    )
    assert p_explicit["ok"] is False
    assert p_explicit["kind"] == "module"

    # 2) Matching formula without native bindings or openblas -> fails closed unless explicitly allowed
    find_module = mod._find_installed_native_module
    monkeypatch.setattr(mod, "_find_installed_native_module", lambda *_a: False)
    p_missing = mod.resolve_native_probe(
        Path(sys.executable),
        formula_lib,
        allow_direct_dylib_probe=False,
    )
    assert p_missing["ok"] is False
    assert p_missing["kind"] == "missing_native_probe"

    # 3) When Homebrew openblas is present, verifier selects openblas (not brew_libomp directly)
    openblas_lib = prefix / "opt/openblas/lib/libopenblas.dylib"
    openblas_lib.parent.mkdir(parents=True)
    openblas_lib.write_bytes(b"OPENBLAS")
    p_openblas = mod.resolve_native_probe(Path(sys.executable), formula_lib)
    assert p_openblas == {"ok": True, "kind": "dylib", "target": str(openblas_lib)}
    monkeypatch.setattr(mod, "_find_installed_native_module", find_module)

    # 4) When a broken native module `fake_vc.volume` IS installed, verify surfaces the load failure
    fake_site = tmp_path / "broken_vc_site"
    (fake_site / "fake_vc").mkdir(parents=True)
    (fake_site / "fake_vc" / "__init__.py").write_text("")
    (fake_site / "fake_vc" / "volume.py").write_text(
        "raise ImportError('dlopen(vc_volume.so): missing native symbol')\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(fake_site))
    ok, res = mod.verify_single_libomp_both_orders(
        Path(sys.executable),
        formula_lib,
        native_module="fake_vc.volume",
    )
    assert ok is False
    assert res["probe"] == {"ok": True, "kind": "module", "target": "fake_vc.volume"}
    assert "missing native symbol" in res["native_then_torch"]["stderr"]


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
        lambda *_a, **_kw: (
            True,
            {
                "probe": {"ok": True, "kind": "module", "target": "vc.volume"},
                "torch_then_native": {"returncode": 0, "ok": True, "data": {"libomp_count": 1}},
                "native_then_torch": {"returncode": 0, "ok": True, "data": {"libomp_count": 1}},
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
