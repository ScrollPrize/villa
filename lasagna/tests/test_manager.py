from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import lasagna.manager.cli as manager_cli
from lasagna.manager import catalog
import lasagna.manager.completion as manager_completion
import lasagna.manager.fiberlets as manager_fiberlets
from lasagna.manager.catalog import (
    CatalogCache, get_catalog, index_lasagna_predictions, index_volumes,
    normal_predictions_for_volume, resolve_lasagna_prediction, resolve_volume,
)
from lasagna.manager.cli import (
    COMMANDS, _completion_script, _expand_command, _render_volume_table,
    _resolve_token, _rewrite_contextual_help, main,
)
from lasagna.manager.completion import (
    canonical_executable, contextual_candidates, install_bash_completion, provider_id,
)
from lasagna.manager.config import ManagerConfig, initialize_config, load_config
from lasagna.manager.fiberlets import (
    _resolve_binary, finalize_fiberlet_provenance, launch_fiberlet, resolve_fiberlet_inputs,
    resume_fiberlet,
)
from lasagna.manager.prefetch import (
    build_prefetch_request, execute_prefetch_request, prefetch_volume,
    volume_cache_root,
)
from lasagna.manager.runner import main as runner_main
from lasagna.manager.runs import atomic_json, launch_inference, read_runs, reconcile_runs
from lasagna.manager.snapshots import (
    completion_snapshot_candidates, discover_snapshot_paths, index_snapshots,
    import_snapshot, resolve_snapshot,
)
from lasagna.manager.tmux import Tmux


def configured(tmp_path: Path, *, snapshot_dirs=(), output=True, venv=True) -> ManagerConfig:
    return ManagerConfig(
        snapshot_dirs=tuple(str(path) for path in snapshot_dirs),
        model_dir=str(tmp_path / "models"),
        cache_dir=str(tmp_path / "cache"),
        output_dir=str(tmp_path / "outputs") if output else "",
        venv=str(tmp_path / "venv") if venv else "",
    )


def sample_catalog() -> dict:
    def volume(volume_id: str, long_id: str):
        return {
            "id": volume_id,
            "sample_id": "PHerc0001",
            "long_id": long_id,
            "properties": {
                "shape": [12, 10, 8],
                "pixel_size_um": 2.4,
                "data_format": "uint8",
                "license": {"name": "CC BY-NC 4.0", "url": "https://example/license"},
            },
            "data": [{
                "type": "ome-zarr",
                "origins": [{
                    "path": f"PHerc0001/volumes/{long_id}/",
                    "access_roots": [{"type": "s3", "url": "s3://public", "usage": "public-read"}],
                }],
            }],
        }
    return {
        "samples": {
            "PHerc0001": {
                "sample": {"id": "PHerc0001"},
                "volumes": {
                    "one": volume("20260101000001", "20260101000001-2.4um.zarr"),
                    "two": volume("20260101000002", "20260101000002-2.4um.zarr"),
                },
            }
        },
        "models": {},
    }


def prediction_catalog() -> CatalogCache:
    document = sample_catalog()
    document["samples"]["PHerc0001"]["volumes"]["one"]["properties"]["shape"] = [100, 80, 59]
    document["models"] = {
        "20260419180421": {
            "properties": {
                "architecture": "unet", "task": "lasagna",
                "output_channels": ["cos", "grad_mag", "nx", "ny"],
            },
        },
        "20260801084232": {
            "properties": {
                "architecture": "fiber3d/unet", "task": "lasagna",
                "output_channels": ["presence", "nx", "ny"],
            },
        },
    }
    volume = document["samples"]["PHerc0001"]["volumes"]["one"]
    volume["data"].extend([
        {
            "type": "lasagna", "parameters": {"model_id": "20260419180421", "level": 2},
            "creation_info": {"lasagna_version": 2, "source_to_base": 1.0},
            "origins": [{
                "path": "PHerc0001/representations/predictions/lasagna/normals/",
                "access_roots": [
                    {"type": "s3", "url": "s3://private", "usage": "write"},
                    {"type": "s3", "url": "s3://public", "usage": "PUBLIC-READ"},
                ],
            }],
        },
        {
            "type": "lasagna", "parameters": {"model_id": "20260801084232", "level": 1},
            "origins": [{
                "path": "PHerc0001/representations/predictions/fibers/fibers/",
                "access_roots": [{"type": "s3", "url": "s3://public", "usage": "public-read"}],
            }],
        },
    ])
    return CatalogCache(
        document, {"sha256": "c" * 64, "fetched_at": "2026-08-23T00:00:00Z"},
    )


def test_catalog_indexes_lasagna_prediction_roles_from_exact_models():
    records = index_lasagna_predictions(prediction_catalog())
    normal = normal_predictions_for_volume(
        records, sample_id="PHerc0001", volume_id="20260101000001",
    )
    assert [record.selector for record in normal] == ["atlas:20260419180421@L2"]
    assert normal[0].s3_url == "s3://public/PHerc0001/representations/predictions/lasagna/normals/"
    assert normal[0].artifact_url == (
        "https://public.s3.us-east-1.amazonaws.com/"
        "PHerc0001/representations/predictions/lasagna/normals"
    )
    assert normal[0].lasagna_version == 2
    assert normal[0].source_to_base == 1.0
    fiber = next(record for record in records if record.role == "fiber")
    assert fiber.selector == "atlas:20260801084232@L1"
    assert resolve_lasagna_prediction(
        records, "atlas:20260419", sample_id="PHerc0001",
        volume_id="20260101000001",
    ) == normal[0]


@pytest.mark.parametrize("scheme,region", [("s3", "us-east-1"), ("s3+eu-west-1", "eu-west-1")])
def test_published_normal_discovery_skips_http_root_and_preserves_region(monkeypatch, scheme, region):
    cache = prediction_catalog()
    volume = cache.document["samples"]["PHerc0001"]["volumes"]["one"]
    entry = next(item for item in volume["data"] if item.get("parameters", {}).get("model_id") == "20260419180421")
    entry["origins"][0]["access_roots"] = [
        {"url": "https://example.org", "usage": "public-read"},
        {"url": f"{scheme}://public", "usage": "public-read"},
    ]
    record = next(item for item in index_lasagna_predictions(cache) if item.role == "normal")
    calls = []
    class Listing:
        def __init__(self, location, **kwargs):
            calls.append((location, kwargs))
        def list_page(self, continuation_token=""):
            pages = {
                "": {"objects": [], "children": ["cos.ome.zarr"], "next_continuation_token": "next"},
                "next": {
                    "objects": [{"key": "inference.json"}, {"key": "normal.lasagna.json"}],
                    "children": ["nx.ome.zarr"], "next_continuation_token": "",
                },
            }
            return pages[continuation_token]
    monkeypatch.setattr(manager_fiberlets, "ObjectStore", Listing)
    assert manager_fiberlets._discover_published_manifest(record) == (
        f"https://public.s3.{region}.amazonaws.com/"
        "PHerc0001/representations/predictions/lasagna/normals/normal.lasagna.json")
    assert calls == [(
        f"s3+{region}://public/PHerc0001/representations/predictions/lasagna/normals", {"auth": None},
    )]


@pytest.mark.parametrize("objects,children,result", [
    (["inference.json"], ["run.zarr"], "run.zarr/.zattrs"),
    (["a.lasagna.json"], ["nx.ome.zarr", "ny.ome.zarr"], "a.lasagna.json"),
    (["inference.json"], ["a.zarr", "b.zarr"], "found 0 and 2"),
    (["a.lasagna.json", "b.lasagna.json"], [], "found 2 and 0"),
])
def test_published_normal_discovery_finds_the_embedded_manifest(monkeypatch, objects, children, result):
    record = next(item for item in index_lasagna_predictions(prediction_catalog()) if item.role == "normal")

    class Listing:
        def __init__(self, location, **kwargs):
            pass

        def list_page(self, continuation_token=""):
            return {
                "objects": [{"key": key} for key in objects], "children": children,
                "next_continuation_token": "",
            }

    monkeypatch.setattr(manager_fiberlets, "ObjectStore", Listing)
    if result.startswith("found"):
        with pytest.raises(ValueError, match=result):
            manager_fiberlets._discover_published_manifest(record)
    else:
        assert manager_fiberlets._discover_published_manifest(record) == f"{record.artifact_url}/{result}"


def test_published_normal_rejects_absolute_http_origin_even_with_s3_root():
    cache = prediction_catalog()
    volume = cache.document["samples"]["PHerc0001"]["volumes"]["one"]
    entry = next(item for item in volume["data"] if item.get("parameters", {}).get("model_id") == "20260419180421")
    entry["origins"][0]["path"] = "https://example.org/normals"
    record = next(item for item in index_lasagna_predictions(cache) if item.model_id == "20260419180421")
    assert "no usable S3" in record.validation_error


def test_fiberlet_inventory_streams_numeric_order_and_preserves_digest(tmp_path):
    keys = [(10, 0, 2), (2, 10, 0), (2, 2, 10), (2, 2, 2)]
    for z, y, x in keys:
        path = tmp_path / "fiberlets" / str(z) / str(y) / str(x)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"chunk")
    (tmp_path / "fiberlets" / ".zarray").write_text("{}")
    inventory = manager_fiberlets._fiberlet_inventory(tmp_path)
    assert iter(inventory) is inventory
    assert list(inventory) == sorted(keys)
    # Independent original byte-stream implementation guards wire compatibility.
    canonical = "".join(f"{z}/{y}/{x}\n" for z, y, x in sorted(keys)).encode()
    encoded = bytearray()
    mask = (1 << 64) - 1
    for lane in range(4):
        value = 14695981039346656037 ^ (0x9E3779B97F4A7C15 * (lane + 1) & mask)
        for byte in canonical:
            value = ((value ^ byte) * 1099511628211) & mask
        encoded.extend(value.to_bytes(8, "little"))
    assert manager_fiberlets._fiberlet_inventory_summary(
        manager_fiberlets._fiberlet_inventory(tmp_path)) == (len(keys), "fnv256:" + encoded.hex())


@pytest.mark.parametrize("key", ["01/2/3", "1/2", "1/2/3/4", "1/a/3"])
def test_fiberlet_inventory_rejects_noncanonical_keys(tmp_path, key):
    path = tmp_path / "fiberlets" / key
    path.parent.mkdir(parents=True)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Fiberlet"):
        list(manager_fiberlets._fiberlet_inventory(tmp_path))


def test_fiberlet_inventory_does_not_visit_later_subtrees_before_yielding(tmp_path):
    first = tmp_path / "fiberlets" / "0" / "0" / "0"
    first.parent.mkdir(parents=True)
    first.write_bytes(b"chunk")
    later = tmp_path / "fiberlets" / "1" / "invalid"
    later.parent.mkdir(parents=True)
    later.write_bytes(b"bad")
    inventory = manager_fiberlets._fiberlet_inventory(tmp_path)
    assert next(inventory) == (0, 0, 0)
    with pytest.raises(ValueError, match="invalid chunk key"):
        next(inventory)


def test_fiberlet_inventory_rejects_symlink_directories(tmp_path):
    array = tmp_path / "fiberlets"
    array.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (array / "0").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="invalid chunk key"):
        list(manager_fiberlets._fiberlet_inventory(tmp_path))


def test_config_init_round_trip_and_no_overwrite(tmp_path, monkeypatch):
    path = tmp_path / "cfg" / "config.toml"
    monkeypatch.setenv("LAS_MANAGER_CONFIG", str(path))
    assert initialize_config() == path
    loaded = load_config()
    assert loaded.catalog_max_age_seconds == 3600
    assert loaded.snapshot_dirs == ()
    assert loaded.model_dir == "~/.local/share/las_manager/models"
    assert loaded.atlas_dir == ""
    assert loaded.upload_staging_s3 == ""
    assert loaded.fiberlet_binary == ""
    assert loaded.fiberlet_threads == 32
    assert loaded.fiberlet_params == ()
    assert loaded.params == (
        "--tile-size", "512", "--border", "32", "--overlap", "96",
        "--devices", "all",
    )
    assert loaded.lasagna_params == ("--devices", "all")
    assert loaded.rclone_params == (
        "--s3-provider", "AWS", "--s3-env-auth", "--transfers", "512",
        "--buffer-size", "2M", "--size-only", "--fast-list", "-P",
        "--stats-one-line",
    )
    with pytest.raises(FileExistsError):
        initialize_config()


def test_relative_config_paths_resolve_from_config_location(tmp_path, monkeypatch):
    path = tmp_path / "cfg" / "config.toml"
    path.parent.mkdir()
    path.write_text('cache_dir = "../cache"\nmodel_dir = "../models"\nsnapshot_dirs = ["../runs"]\n', encoding="utf-8")
    monkeypatch.setenv("LAS_MANAGER_CONFIG", str(path))
    loaded = load_config()
    assert loaded.resolved_path("cache_dir") == tmp_path / "cache"
    assert loaded.resolved_snapshot_dirs() == (tmp_path / "models", tmp_path / "runs")


@pytest.mark.parametrize("name", ["params", "lasagna_params"])
def test_config_params_are_string_array(tmp_path, name):
    path = tmp_path / "config.toml"
    path.write_text(f'{name} = ["--devices", 8]\n', encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{name} must be an array of strings"):
        load_config(path)


def test_config_rclone_params_are_string_array(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('rclone_params = ["--transfers", 512]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="rclone_params must be an array of strings"):
        load_config(path)


@pytest.mark.parametrize("value", ["0", "-1", "true", '"128"'])
def test_config_fiberlet_threads_must_be_positive_integer(tmp_path, value):
    path = tmp_path / "config.toml"
    path.write_text(f"fiberlet_threads = {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fiberlet_threads must be a positive integer"):
        load_config(path)


def test_command_unique_prefix_and_ambiguity():
    assert _expand_command(["sn", "l"]) == ["snapshot", "ls"]
    assert _expand_command(["sn", "i"]) == ["snapshot", "import"]
    assert _expand_command(["con", "sh"]) == ["config", "show"]
    with pytest.raises(ValueError, match="ambiguous"):
        _expand_command(["f"])
    assert _expand_command(["fe"]) == ["fetch"]
    assert _expand_command(["fiberl", "ru"]) == ["fiberlet", "run"]
    assert _expand_command(["las-i", "model", "volume"]) == [
        "las-inference", "model", "volume",
    ]
    assert _expand_command(["fiber-i", "model", "volume"]) == [
        "fiber-inference", "model", "volume",
    ]
    assert _expand_command(["completion", "ins"]) == ["completion", "install"]
    with pytest.raises(ValueError, match="ambiguous"):
        _resolve_token("f", ("fetch", "foo"))


def test_completion_script_is_generated_without_config(monkeypatch):
    monkeypatch.setenv("LAS_MANAGER_CONFIG", "/does/not/exist")
    assert "complete -F _las_manager_complete las_manager" in _completion_script("bash")
    assert "compdef _las_manager las_manager" in _completion_script("zsh")
    assert main(["completion", "bash"]) == 0


def test_completion_scripts_cover_registry_and_dynamic_selectors():
    for shell in ("bash", "zsh"):
        script = _completion_script(shell)
        assert "_complete-argv" in script
        if shell == "bash":
            assert '"${COMP_WORDS[@]:1}"' in script
        else:
            assert '"${words[@]:2}"' in script


def _fake_las_manager(path: Path, value: str) -> Path:
    path.parent.mkdir(parents=True)
    identity = provider_id(path)
    path.write_text(
        "#!/bin/bash\n"
        f"if [[ \"$1\" == _completion-provider-id ]]; then echo {identity}; exit 0; fi\n"
        f"if [[ \"$1\" == _complete-argv ]]; then printf '%s\\tprovider\\n' {value}; exit 0; fi\n"
        "exit 2\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def test_completion_install_dispatches_to_path_selected_venv(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    first = _fake_las_manager(tmp_path / "venv-a" / "bin" / "las_manager", "alpha-volume")
    second = _fake_las_manager(tmp_path / "venv-b" / "bin" / "las_manager", "beta-volume")
    for executable in (first, second):
        identity = provider_id(executable)
        provider = _completion_script(
            "bash", command=str(executable),
            function_name=f"_las_manager_complete_{identity}", register=False,
        )
        loader = install_bash_completion(executable, provider)

    registry = json.loads(
        (tmp_path / "data/las_manager/completions/bash/providers.json").read_text(encoding="utf-8")
    )
    assert set(registry.values()) == {str(first), str(second)}
    subprocess.run(["bash", "-n", str(loader)], check=True)

    script = f'''source {loader!s}
PATH={first.parent}
COMP_WORDS=(las_manager volume prefetch "")
COMP_CWORD=3
_las_manager_completion_dispatch
printf 'first=%s\\n' "${{COMPREPLY[*]}}"
PATH={second.parent}
COMP_WORDS=(las_manager volume prefetch "")
COMP_CWORD=3
_las_manager_completion_dispatch
printf 'second=%s\\n' "${{COMPREPLY[*]}}"
'''
    completed = subprocess.run(["bash", "-c", script], check=True, text=True, capture_output=True)
    assert completed.stdout.splitlines() == ["first=alpha-volume", "second=beta-volume"]

    before = loader.read_bytes()
    identity = provider_id(first)
    install_bash_completion(
        first,
        _completion_script(
            "bash", command=str(first),
            function_name=f"_las_manager_complete_{identity}", register=False,
        ),
    )
    assert loader.read_bytes() == before


def test_completion_executable_identity_canonicalizes_symlinks(tmp_path):
    target = tmp_path / "implementation"
    target.write_text("#!/bin/sh\n", encoding="utf-8")
    target.chmod(0o755)
    link = tmp_path / "bin" / "las_manager"
    link.parent.mkdir()
    link.symlink_to(target)
    assert canonical_executable(str(link)) == target.resolve()
    assert provider_id(link) == provider_id(target)


def test_completion_install_cli_defaults_to_bash(tmp_path, monkeypatch, capsys):
    executable = _fake_las_manager(tmp_path / "venv" / "bin" / "las_manager", "value")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(sys, "argv", [str(executable)])
    assert main(["completion", "ins"]) == 0
    loader = tmp_path / "data/bash-completion/completions/las_manager"
    assert loader.is_file()
    assert str(loader) in capsys.readouterr().out


def test_catalog_index_preserves_identity_and_selectors():
    document = sample_catalog()
    raw = json.dumps(document, separators=(",", ":")).encode()
    cache = CatalogCache(document, {"sha256": hashlib.sha256(raw).hexdigest(), "fetched_at": "now"})
    records = index_volumes(cache)
    assert len(records) == 2
    first = records[0]
    assert first.selector == "PHerc0001/20260101000001-2.4um.zarr"
    assert first.s3_url == "s3://public/PHerc0001/volumes/20260101000001-2.4um.zarr/"
    assert first.license["name"] == "CC BY-NC 4.0"
    assert first.catalog_metadata["sha256"] == first.catalog_sha256
    assert first.raw["data"][0]["origins"] == list(first.origins)
    assert resolve_volume(records, first.selector) == first
    assert resolve_volume(records, "20260101000001") == first
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_volume(records, "2026")


def test_catalog_index_tolerates_explicit_null_shape():
    document = sample_catalog()
    first_sample = next(iter(document["samples"].values()))
    first_volume = next(iter(first_sample["volumes"].values()))
    first_volume["properties"]["shape"] = None
    cache = CatalogCache(document, {"sha256": "digest", "fetched_at": "now"})
    records = index_volumes(cache)
    assert records[0].shape == ()


def test_null_shape_volume_renders_unknown():
    document = sample_catalog()
    first_sample = next(iter(document["samples"].values()))
    next(iter(first_sample["volumes"].values()))["properties"]["shape"] = None
    record = index_volumes(CatalogCache(document, {"sha256": "digest"}))[0]
    table = _render_volume_table([record], configured(Path("/tmp")))
    assert "SHAPE" in table
    assert "  -  " in table


def test_volume_table_groups_sorts_and_marks_branches(tmp_path):
    records = index_volumes(CatalogCache(sample_catalog(), {"sha256": "digest"}))
    singleton = replace(
        records[0], sample_id="PHerc0002", volume_id="20260101000003",
        long_id="20260101000003-2.4um.zarr",
    )
    table = _render_volume_table([records[1], singleton, records[0]], configured(tmp_path))
    lines = table.splitlines()
    assert lines[0].split() == [
        "SCROLL", "VOLUME", "SHAPE", "VOXEL", "FORMAT", "PREFETCHED", "ORIGINS",
    ]
    assert len(lines[1]) == len(lines[0])
    assert set(lines[1]) <= {"-", " "}
    assert lines[2].startswith("PHerc0001  20260101000001-2.4um.zarr")
    assert lines[3].startswith("└─         20260101000002-2.4um.zarr")
    assert lines[4].startswith("PHerc0002  20260101000003-2.4um.zarr")
    assert table.count("PHerc0001") == 1
    assert all(line.split()[-2:] == ["-", "s3"] for line in lines[2:])
    volume_column = lines[0].index("VOLUME")
    assert all(line.index("2026") == volume_column for line in lines[2:])
    assert lines[3].index("─") == 1
    assert all("    12x   10x    8" in line for line in lines[2:])


def test_volume_table_prefetched_scales_require_chunk_data(tmp_path):
    config = configured(tmp_path)
    record = index_volumes(CatalogCache(sample_catalog(), {"sha256": "digest"}))[0]
    root = volume_cache_root(config, record)
    for level in (2, 10, 3):
        group = root / str(level)
        group.mkdir(parents=True)
        (group / ".zarray").write_text("{}", encoding="utf-8")
    (root / "2" / "0.0.0").write_bytes(b"chunk")
    (root / "3" / "0.0.0.missing").write_bytes(b"")
    nested = root / "10" / "0" / "0"
    nested.mkdir(parents=True)
    (nested / "0").write_bytes(b"chunk")
    table = _render_volume_table([record], config)
    row = table.splitlines()[2]
    assert "  2,10        " in row
    assert "3" not in row.split("2,10", 1)[1].split("s3", 1)[0]


def test_volume_table_empty_and_ascii_fallback(tmp_path):
    config = configured(tmp_path)
    empty = _render_volume_table([], config, unicode_tree=False)
    assert len(empty.splitlines()) == 2
    records = index_volumes(CatalogCache(sample_catalog(), {"sha256": "digest"}))
    ascii_table = _render_volume_table(records, config, unicode_tree=False)
    assert "\\-" in ascii_table
    assert "20260101000001-2.4um.zarr" in ascii_table
    assert "└" not in ascii_table


def test_contextual_help_uses_longest_understood_prefix():
    assert _rewrite_contextual_help(["help"]) == ["--help"]
    assert _rewrite_contextual_help(["vol", "help"]) == ["volume", "--help"]
    assert _rewrite_contextual_help(["vol", "pre", "help"]) == ["volume", "prefetch", "--help"]
    assert _rewrite_contextual_help(["volume", "nonsense", "help"]) == ["volume", "--help"]
    assert _rewrite_contextual_help(["volume", "prefetch", "anything", "help"]) == ["volume", "prefetch", "--help"]
    forwarded = ["inference", "run", "snap", "vol", "2", "--", "help"]
    assert _rewrite_contextual_help(forwarded) == forwarded
    with pytest.raises(ValueError, match="unknown command"):
        _rewrite_contextual_help(["nonsense", "help"])


def test_contextual_help_prints_selected_parser_without_config(monkeypatch, capsys):
    monkeypatch.setenv("LAS_MANAGER_CONFIG", "/does/not/exist")
    with pytest.raises(SystemExit) as exit_info:
        main(["vol", "pre", "ignored-positional", "help"])
    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert "usage: las_manager volume prefetch" in output
    assert "--connections" in output


def test_contextual_completion_commands_options_and_values(tmp_path, monkeypatch):
    from lasagna.manager import completion

    config = configured(tmp_path)
    catalog_cache = CatalogCache(sample_catalog(), {"sha256": "digest"})
    records = index_volumes(catalog_cache)
    monkeypatch.setattr(completion, "_volume_records", lambda _config: records)
    monkeypatch.setattr(completion, "_cached_catalog", lambda _config: catalog_cache)
    values = lambda words: [value for value, _description in contextual_candidates(config, words)]
    assert "volume" in values(["vol"])
    assert values(["vol", "pr"]) == ["prefetch"]
    assert records[0].selector in values(["vol", "pre", ""])
    assert values(["volume", "ls", "--backend=f"]) == []
    assert values(["snapshot", "ls", "--backend", "f"]) == ["fiber3d"]
    assert values(["snapshot", "ls", "--backend=f"]) == ["--backend=fiber3d"]
    assert "--model-identifier" in values(["snapshot", "import", "checkpoint.pt", "--"])
    assert "--sample" in values(["volume", "ls", "--"])
    assert "PHerc0001" in values(["volume", "ls", "--sample", ""])
    assert "--format=uint8" in values(["volume", "ls", "--format="])
    assert values(["inference", "run", "snap", "vol", "2", "--", "anything"]) == []


def test_hidden_contextual_completion_transports_option_tokens(monkeypatch, capsys):
    monkeypatch.setenv("LAS_MANAGER_CONFIG", "/does/not/exist")
    assert main(["_complete-argv", "snapshot", "ls", "--backend", "f"]) == 0
    assert capsys.readouterr().out.splitlines() == ["fiber3d\toption value"]


def test_contextual_completion_discovers_only_local_scales(tmp_path, monkeypatch):
    from lasagna.manager import completion
    from lasagna.manager.prefetch import volume_cache_root

    config = configured(tmp_path)
    record = index_volumes(CatalogCache(sample_catalog(), {"sha256": "digest"}))[0]
    monkeypatch.setattr(completion, "_volume_records", lambda _config: [record])
    words = ["volume", "prefetch", record.selector, ""]
    assert contextual_candidates(config, words) == []
    root = volume_cache_root(config, record)
    root.mkdir(parents=True)
    (root / ".zattrs").write_text(
        json.dumps({"multiscales": [{"datasets": [{"path": "0"}, {"path": "2"}]}]}),
        encoding="utf-8",
    )
    level = root / "1"
    level.mkdir()
    (level / ".zarray").write_text("{}", encoding="utf-8")
    assert [value for value, _ in contextual_candidates(config, words)] == ["0", "1", "2"]


class FakeHeaders(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class FakeResponse:
    def __init__(self, body: bytes):
        self.body = body
        self.headers = FakeHeaders({"ETag": '"v1"', "Last-Modified": "today"})

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def test_catalog_refresh_cache_and_offline_fallback(tmp_path, monkeypatch):
    config = configured(tmp_path)
    body = json.dumps(sample_catalog()).encode()
    monkeypatch.setattr(catalog, "urlopen", lambda request, timeout: FakeResponse(body))
    fetched = get_catalog(config, force_refresh=True, now=100.0)
    assert fetched.metadata["etag"] == '"v1"'
    assert len(index_volumes(fetched)) == 2
    monkeypatch.setattr(catalog, "urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("offline")))
    fallback = get_catalog(config, force_refresh=True, now=200.0)
    assert fallback.warning and "offline" in fallback.warning
    assert fallback.metadata["sha256"] == fetched.metadata["sha256"]


def test_catalog_never_networks_when_completion_style_cached_only(tmp_path, monkeypatch):
    config = configured(tmp_path)
    body = json.dumps(sample_catalog()).encode()
    monkeypatch.setattr(catalog, "urlopen", lambda request, timeout: FakeResponse(body))
    get_catalog(config, force_refresh=True, now=100.0)
    monkeypatch.setattr(catalog, "urlopen", lambda *_args, **_kwargs: pytest.fail("network used"))
    assert get_catalog(config, allow_network=False, now=999999.0).document["samples"]


def test_snapshot_roots_metadata_cache_and_selector(tmp_path):
    torch = pytest.importorskip("torch")
    runs = tmp_path / "runs"
    snapshot_dir = runs / "run-a" / "snapshots"
    snapshot_dir.mkdir(parents=True)
    checkpoint = snapshot_dir / "best.pt"
    torch.save({
        "model": {"weight": torch.ones(1)},
        "step": 42,
        "metric": 0.25,
        "metric_name": "test/loss_total",
        "config": {
            "patch_shape_zyx": [128, 128, 128],
            "model_3d": {"direction_branch_count": 2, "output_channels": 14},
            "training": {"mixed_precision": "bf16"},
            "atlas_model_id": "20260806120000",
        },
    }, checkpoint)
    assert discover_snapshot_paths((runs,)) == [("run-a", checkpoint.resolve())]
    config = configured(tmp_path, snapshot_dirs=(runs, snapshot_dir, runs / "run-a"))
    records = index_snapshots(config)
    assert len(records) == 1
    record = records[0]
    assert record.selector == "fiber3d/run-a/best.pt"
    assert record.step == 42
    assert record.patch_shape == (128, 128, 128)
    assert record.option_count == 2
    assert record.precision_policy == "bf16"
    assert record.task == "lasagna"
    assert record.atlas_model_id == "20260806120000"
    assert resolve_snapshot(records, "run-a/b") == record
    checkpoint.unlink()
    assert index_snapshots(config, cached_only=True) == []


def test_snapshot_completion_rescans_uncached_files_without_loading_them(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    snapshots = runs / "new-run" / "snapshots"
    snapshots.mkdir(parents=True)
    checkpoint = snapshots / "best.pt"
    checkpoint.write_bytes(b"not a checkpoint; completion must not load it")
    config = configured(tmp_path, snapshot_dirs=(runs,))

    assert completion_snapshot_candidates(config) == [
        ("new-run/best.pt", "unindexed snapshot"),
    ]
    assert not (tmp_path / "cache" / "snapshots" / "index.json").exists()
    values = [
        value for value, _description
        in contextual_candidates(config, ["inference", "run", "new"])
    ]
    assert values == ["new-run/best.pt"]


def test_snapshot_import_copies_bytes_and_binds_identifier_by_sha256(tmp_path):
    torch = pytest.importorskip("torch")
    source = tmp_path / "training" / "run-a" / "snapshots" / "best.pt"
    source.parent.mkdir(parents=True)
    torch.save({
        "model": {"weight": torch.ones(1)},
        "config": {"model_3d": {"output_channels": 4}},
    }, source)
    config = configured(tmp_path, snapshot_dirs=(tmp_path / "training",))

    record = import_snapshot(
        config, source, model_identifier="scrollprize/lasagna-fiber",
    )

    destination = tmp_path / "models" / "run-a" / "snapshots" / "best.pt"
    sidecar = destination.with_name("best.pt.identity.json")
    assert destination.read_bytes() == source.read_bytes()
    assert record.path == str(destination.resolve())
    assert record.model_identifier == "scrollprize/lasagna-fiber"
    assert record.sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert json.loads(sidecar.read_text()) == {
        "schema_version": 1,
        "sha256": record.sha256,
        "model_identifier": "scrollprize/lasagna-fiber",
    }
    # Identity projection is independent of the cached checkpoint metadata,
    # and the managed copy wins over its byte-identical configured source.
    indexed = index_snapshots(config)
    assert len(indexed) == 1
    assert indexed[0].path == str(destination.resolve())
    assert indexed[0].model_identifier == "scrollprize/lasagna-fiber"


def test_snapshot_import_rejects_identifier_conflict(tmp_path):
    torch = pytest.importorskip("torch")
    source = tmp_path / "run-a" / "snapshots" / "best.pt"
    source.parent.mkdir(parents=True)
    torch.save({"model": {"weight": torch.ones(1)}, "config": {}}, source)
    config = configured(tmp_path)
    import_snapshot(config, source, model_identifier="owner/model-a")

    with pytest.raises(ValueError, match="conflicts with existing sidecar"):
        import_snapshot(config, source, model_identifier="owner/model-b")


def test_lasagna_snapshot_discovery_is_namespaced_and_extracts_metadata(tmp_path):
    torch = pytest.importorskip("torch")
    snapshots = tmp_path / "runs" / "las-run" / "snapshots"
    snapshots.mkdir(parents=True)
    checkpoint = snapshots / "model_best.pt"
    torch.save({
        "state_dict": {"shared_encoder.stages.0.weight": torch.ones(1)},
        "patch_size": 256,
        "norm_type": "group",
        "upsample_mode": "trilinear",
        "precision": "fp16",
        "val_loss": 0.125,
        "atlas_model_id": "20260806123000",
    }, checkpoint)
    config = configured(tmp_path, snapshot_dirs=(tmp_path / "runs",))
    record = index_snapshots(config)[0]
    assert record.backend == "lasagna"
    assert record.selector == "lasagna/las-run/model_best.pt"
    assert record.patch_shape == (256, 256, 256)
    assert record.architecture == "lasagna_3d"
    assert record.metric_name == "validation/loss"
    assert record.metric_value == 0.125
    assert record.precision_policy == "fp16"
    assert record.atlas_model_id == "20260806123000"


def test_snapshot_identity_is_enriched_from_exact_atlas_checkpoint_hash(tmp_path):
    torch = pytest.importorskip("torch")
    run_name = "20260419_180421_conthr_1e-5_warp_2um_noss_dist"
    snapshots = tmp_path / "runs" / run_name / "snapshots"
    snapshots.mkdir(parents=True)
    checkpoint = snapshots / "model_current.pt"
    torch.save({
        "state_dict": {"shared_encoder.stages.0.weight": torch.ones(1)},
        "patch_size": 192,
        "precision": "bf16",
    }, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    atlas = tmp_path / "atlas"
    model_path = atlas / "data" / "models" / "lasagna" / "unet" / "model.json"
    model_path.parent.mkdir(parents=True)
    model_path.write_text(json.dumps({
        "id": "20260419180421",
        "creation": {"date": "2026-04-19T18:04:21Z", "process": "model_training"},
        "properties": {
            "architecture": "unet", "task": "lasagna",
            "model_identifier": "scrollprize/lasagna",
            "snapshot_sha256": digest,
        },
    }), encoding="utf-8")
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    config = replace(
        configured(tmp_path, snapshot_dirs=(tmp_path / "runs",)),
        atlas_dir=str(atlas),
    )

    record = index_snapshots(config)[0]
    assert record.atlas_model_id == "20260419180421"
    assert record.model_creation_utc == "2026-04-19T18:04:21Z"
    assert record.model_identifier == "scrollprize/lasagna"
    assert [value for value, _ in contextual_candidates(
        config, ["las-inference", ""],
    )] == [record.selector]
    assert contextual_candidates(config, ["fiber-inference", ""]) == []

    volume = index_volumes(CatalogCache(
        sample_catalog(), {"sha256": "digest", "fetched_at": "now"},
    ))[0]
    run_dir = launch_inference(
        config, record, volume, 2,
        original_argv=["inference", "run"], tmux=FakeTmux(),
    )
    context = json.loads((run_dir / "provenance_context.json").read_text())
    assert context["model"]["atlas_model_id"] == "20260419180421"
    assert context["model"]["model_identifier"] == "scrollprize/lasagna"
    assert context["model"]["sha256"] == digest
    assert context["model"]["snapshot"] == f"{run_name}/snapshots/model_current.pt"


def test_cli_config_init_and_volume_list(tmp_path, monkeypatch, capsys):
    config_path = tmp_path / "config.toml"
    monkeypatch.setenv("LAS_MANAGER_CONFIG", str(config_path))
    assert main(["con", "init"]) == 0
    text = config_path.read_text(encoding="utf-8").replace('cache_dir = ""', f'cache_dir = "{tmp_path / "cache"}"')
    config_path.write_text(text, encoding="utf-8")
    config = load_config()
    body = json.dumps(sample_catalog()).encode()
    monkeypatch.setattr(catalog, "urlopen", lambda request, timeout: FakeResponse(body))
    get_catalog(config, force_refresh=True)
    assert main(["vol", "l", "--sample", "PHerc0001"]) == 0
    output = capsys.readouterr().out
    assert "SCROLL" in output
    assert output.count("PHerc0001") == 1
    assert "└─" in output
    assert "20260101000002-2.4um.zarr" in output
    assert main(["volume", "ls", "--sample", "PHerc0001", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [item["long_id"] for item in payload] == [
        "20260101000001-2.4um.zarr", "20260101000002-2.4um.zarr",
    ]


def test_prefetch_fills_the_vc_reader_cache_of_the_requested_level(tmp_path, monkeypatch):
    from vc_reader._reader import PrefillStatus
    from vc_reader.reader import ZarrReader

    config = configured(tmp_path)
    record = index_volumes(CatalogCache(sample_catalog(), {"sha256": "digest"}))[0]
    opened = []

    class FakeReader:
        def prefill(self, *, progress=None):
            progress(3, 3)
            return SimpleNamespace(
                status=PrefillStatus.Completed, message="", total_chunks=3,
                fetched_chunks=2, empty_chunks=1, error_chunks=0,
            )

        def close(self):
            opened.append("closed")

    monkeypatch.setattr(
        ZarrReader, "open",
        classmethod(lambda cls, location, **kwargs: opened.append((location, kwargs)) or FakeReader()),
    )
    result = prefetch_volume(config, record, 2, connections=17)
    assert result == volume_cache_root(config, record) / "2"
    assert result == tmp_path / "cache" / "volumes" / "s3" / "public" / "PHerc0001" / "volumes" / record.long_id / "2"
    assert opened == [
        (f"{record.s3_url.rstrip('/')}/2", {"cache_dir": str(tmp_path / "cache" / "volumes"), "connections": 17, "auth": None}),
        "closed",
    ]


class FakeTmux:
    def __init__(self, sessions=()):
        self.sessions = set(sessions)
        self.created = []

    def has_session(self, session):
        return session in self.sessions

    def create(self, session, window, argv, *, run_uuid):
        self.sessions.add(session)
        self.created.append((session, window, list(argv), run_uuid))
        return "@99"

    def has_window(self, window_id):
        return window_id == "@99"

    def window_matches(self, window_id, run_uuid):
        return window_id == "@99"


def _compact_manifest(channels: list[str]) -> dict:
    return {
        "version": 3, "source_to_base": 1.0, "base_shape_zyx": [100, 80, 60],
        "validity_channel": "chunks", "grad_mag_encode_scale": 1000.0, "grad_mag_factor": 0.25,
        "provenance": "../inference.json",
        "groups": {"sd2": {"zarr": "sd2/2", "scaledown": 2, "channels": channels}},
    }


def _completed_prediction_run(
    config: ManagerConfig, *, name: str, kind: str, channels: list[str],
    sample_id: str = "PHerc0001", volume_id: str = "20260101000001", compact: bool = False,
) -> Path:
    run_dir = Path(config.output_dir) / name
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True)
    manifest = artifacts / f"{name}.lasagna.json"
    if compact:
        manifest = artifacts / f"{name}.zarr" / ".zattrs"
        manifest.parent.mkdir()
        manifest.write_text(json.dumps({"lasagna": _compact_manifest(channels)}), encoding="utf-8")
    else:
        manifest.write_text(json.dumps({
            "version": 2,
            "source_to_base": 1.0,
            "base_shape_zyx": [100, 80, 60],
            "groups": {
                channel: {
                    "zarr": f"{channel}.ome.zarr/2",
                    "scaledown": 2,
                    "channels": [channel],
                }
                for channel in channels
            },
        }), encoding="utf-8")
    atomic_json(artifacts / "inference.json", {
        "schema_version": 1,
        "artifact_kind": kind,
        "status": "completed",
        "run_uuid": f"{name}-uuid",
        "source": {
            "sample_id": sample_id,
            "volume_id": volume_id,
            "license": {"name": "CC BY-NC 4.0"},
            "requested_group": 1,
        },
        "source_scale": {
            "requested_group": 1,
            "base_shape_zyx": [100, 80, 60],
            "source_to_base_factor": 2,
        },
        "inference": {"crop_xyzwhd_base": None},
        "model": {
            "atlas_model_id": f"{name}-model", "run": f"{name}-training",
            "snapshot": f"{name}-training/snapshots/best.pt",
            "sha256": "a" * 64,
        },
        "artifacts": [{"kind": "manifest", "path": manifest.relative_to(artifacts).as_posix()}],
    })
    atomic_json(run_dir / "metadata.json", {
        "run_uuid": f"{name}-uuid", "run_name": name,
        "job_kind": "inference", "active_lifecycle_phase": "inference",
        "artifact_kind": kind, "status": "completed",
        "created_at": "2026-08-23T00:00:00Z",
        "artifacts": {
            "root": "artifacts", "provenance": "artifacts/inference.json",
        },
        "lifecycle": {"inference": "completed"},
    })
    return run_dir


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("kind", ["fiber3d-prediction", "lasagna"])
def test_fiberlet_inputs_check_declared_zarr_levels(tmp_path, compact, kind):
    config = configured(tmp_path)
    fiber = _completed_prediction_run(
        config, name="fiber", kind="fiber3d-prediction", channels=["presence", "nx", "ny"], compact=compact,
    )
    normal = _completed_prediction_run(
        config, name="normal", kind="lasagna", channels=["grad_mag", "nx", "ny"], compact=compact,
    )
    run = fiber if kind == "fiber3d-prediction" else normal
    path = run / "artifacts" / "inference.json"
    provenance = json.loads(path.read_text())
    group = f"{run.name}.zarr/sd2" if compact else "nx.ome.zarr"
    metadata = path.parent / group / "2" / ".zarray"
    metadata.parent.mkdir(parents=True)
    metadata.write_bytes(b"{}")
    level = {"level": 2, "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest()}
    provenance["artifacts"].append({
        "kind": "ome-zarr-resolution-group" if compact else "ome-zarr-channel",
        "path": group, "levels": [level],
    })
    atomic_json(path, provenance)
    resolve_fiberlet_inputs(config, "fiber", "normal")

    metadata.write_bytes(b"{}\n")
    error = rf"input run '{run.name}'.*level metadata SHA-256 mismatch: .*2/\.zarray"
    with pytest.raises(ValueError, match=error):
        resolve_fiberlet_inputs(config, "fiber", "normal")

    del level["metadata_sha256"]
    atomic_json(path, provenance)
    resolve_fiberlet_inputs(config, "fiber", "normal")
    metadata.unlink()
    with pytest.raises(ValueError, match=r"level metadata must be a file: .*2/\.zarray"):
        resolve_fiberlet_inputs(config, "fiber", "normal")


@pytest.mark.parametrize("broken", ["partial", "legacy", "missing", "extra"])
def test_published_fiberlet_inventory_rejects_incomplete_output(tmp_path, broken):
    dataset = tmp_path / "published.zarr"
    array = dataset / "fiberlets"
    array.mkdir(parents=True)
    attrs = {
        "vc_format": "fiberlet_dataset", "format_version": 3,
        "dataset_kind": "published", "build_state": "complete",
        "expected_chunk_count": 0,
        "expected_chunk_digest": manager_fiberlets._fiberlet_inventory_digest([]),
    }
    atomic_json(dataset / ".zgroup", {"zarr_format": 2})
    atomic_json(array / ".zarray", {
        "zarr_format": 2, "dtype": "|O", "dimension_separator": "/",
    })
    if broken == "partial":
        attrs["build_state"] = "partial"
    elif broken == "legacy":
        attrs.update(format_version=2, dataset_kind="combined")
    elif broken == "missing":
        attrs["expected_chunk_count"] = 1
    else:
        (array / "0" / "0").mkdir(parents=True)
        (array / "0" / "0" / "0").write_bytes(b"extra")
    atomic_json(dataset / ".zattrs", attrs)
    with pytest.raises(ValueError):
        manager_fiberlets.validate_published_fiberlet_dataset(dataset)


def _fiberlet_resume_inputs(tmp_path, *, compact=False):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    binary = tmp_path / "vc_fiberlets"
    binary.touch(mode=0o755)
    config = replace(configured(tmp_path), fiberlet_binary=str(binary))
    fiber = _completed_prediction_run(
        config, name="fiber", kind="fiber3d-prediction", channels=["presence", "nx", "ny"], compact=compact,
    )
    normal = _completed_prediction_run(
        config, name="normal", kind="lasagna", channels=["grad_mag", "nx", "ny"], compact=compact,
    )
    return config, fiber, normal


@pytest.mark.parametrize("source,compact", [("fiber", False), ("normal", True)])
@pytest.mark.parametrize("refresh", ["regenerate", "omit", "unhashed"])
def test_fiberlet_resume_checks_original_level_metadata(tmp_path, source, compact, refresh):
    config, fiber, normal = _fiberlet_resume_inputs(tmp_path, compact=compact)
    path = (fiber if source == "fiber" else normal) / "artifacts" / "inference.json"
    provenance = json.loads(path.read_text())
    group = f"{source}.zarr/sd2" if compact else "nx.ome.zarr"
    metadata = path.parent / group / "2" / ".zarray"
    metadata.parent.mkdir(parents=True)
    level = {"level": 2}
    provenance["artifacts"].append({
        "kind": "ome-zarr-resolution-group" if compact else "ome-zarr-channel",
        "path": group, "levels": [level],
    })

    def write_level(width):
        shape = [50, 40, width]
        metadata.write_text(json.dumps({"shape": [3, *shape] if compact else shape, "dtype": "|u1"}))
        if refresh != "unhashed":
            level["metadata_sha256"] = hashlib.sha256(metadata.read_bytes()).hexdigest()
        atomic_json(path, provenance)

    write_level(30)
    run = launch_fiberlet(
        config, "fiber", "normal", original_argv=["fiberlet", "run", "fiber", "normal"],
        extra_args=(), tmux=FakeTmux(),
    )
    assert "input_levels_sha256" not in (run / "source_context.json").read_text()
    state = run / "metadata.json"
    record = json.loads(state.read_text())
    record["status"] = record["lifecycle"]["fiberlet_preprocess"] = "interrupted"
    atomic_json(state, record)
    before = state.read_bytes()
    write_level(29)
    if refresh == "omit":
        provenance["artifacts"][-1].pop("levels")
        atomic_json(path, provenance)
    tmux = FakeTmux()
    with pytest.raises(ValueError, match="level metadata changed"):
        resume_fiberlet(config, record["run_name"], tmux=tmux)
    assert not tmux.created
    assert state.read_bytes() == before

    # Earlier jobs still use the original manifest checks.
    record["private"].pop("input_levels_sha256")
    atomic_json(state, record)
    assert resume_fiberlet(config, record["run_name"], tmux=tmux) == run


def _interrupted_fiberlet(tmp_path, *, compact=False):
    config, _, _ = _fiberlet_resume_inputs(tmp_path, compact=compact)
    run = launch_fiberlet(
        config, "fiber", "normal", original_argv=["fiberlet", "run", "fiber", "normal"],
        extra_args=(), tmux=FakeTmux(),
    )
    state = run / "metadata.json"
    record = json.loads(state.read_text())
    record["status"] = record["lifecycle"]["fiberlet_preprocess"] = "interrupted"
    atomic_json(state, record)
    return config, run, record


@pytest.mark.parametrize("change", [
    "missing", "broken", "volume", "record", "fiber", "normal", "redirect", "duplicate",
])
def test_fiberlet_resume_validates_native_source_context(tmp_path, change):
    config, run, record = _interrupted_fiberlet(tmp_path)
    state = run / "metadata.json"
    context = run / "source_context.json"
    command = run / "command.json"
    if change == "record":
        record["source"]["volume_id"] = "other"
        atomic_json(state, record)
    elif change == "missing":
        context.unlink()
    elif change == "broken":
        context.write_text("{")
    elif change in ("redirect", "duplicate"):
        doc = json.loads(command.read_text())
        argv = doc["resolved_argv"]
        if change == "redirect":
            argv[argv.index("--source-context") + 1] = str(run / "other.json")
        else:
            argv.extend(["--source-context", str(run / "other.json")])
        atomic_json(command, doc)
    else:
        sources = json.loads(context.read_text())
        if change == "volume":
            sources["source_volume"]["volume_id"] = "other"
        else:
            sources[f"{change}_prediction"]["run_uuid"] = "other"
        atomic_json(context, sources)

    before = state.read_bytes(), command.read_bytes()
    tmux = FakeTmux()
    with pytest.raises(ValueError, match="source[ -](context|volume)"):
        resume_fiberlet(config, record["run_name"], tmux=tmux)
    assert not tmux.created
    assert (state.read_bytes(), command.read_bytes()) == before


@pytest.mark.parametrize("change", [
    "replaced", "other_directory", "wrong_format", "missing", "repeated", "inline", "truncated", "wrong_command",
])
def test_fiberlet_resume_rejects_stale_manifest_arguments(tmp_path, change):
    config, run, record = _interrupted_fiberlet(tmp_path, compact=change == "other_directory")
    state = run / "metadata.json"
    command = run / "command.json"
    doc = json.loads(command.read_text())
    argv = doc["resolved_argv"]
    index = argv.index("--normal-manifest")
    if change == "replaced":
        # The inventory now finds the original bytes at a different location.
        original = Path(argv[2])
        source = original.parent / "inference.json"
        inventory = json.loads(source.read_text())
        moved = original.rename(original.with_name("moved.lasagna.json"))
        original.write_text("{}")
        inventory["artifacts"][0]["path"] = moved.name
        atomic_json(source, inventory)
    elif change == "other_directory":
        (run / ".zattrs").symlink_to(argv[index + 1])
        argv[index + 1] = ".zattrs"
    elif change == "wrong_format":
        alias = Path(argv[index + 1]).with_name(".zattrs")
        alias.symlink_to(argv[index + 1])
        argv[index + 1] = str(alias)
    elif change == "inline":
        argv.append("--normal-manifest=other.json")
    elif change == "missing":
        del argv[index:index + 2]
    elif change == "repeated":
        argv.extend(argv[index:index + 2])
    elif change == "truncated":
        del argv[index:index + 2]
        argv.append("--normal-manifest")
    else:
        argv[1] = "paths"
    atomic_json(command, doc)
    before = state.read_bytes(), command.read_bytes()
    tmux = FakeTmux()
    with pytest.raises(ValueError, match="manifest|Fiberlet command"):
        resume_fiberlet(config, record["run_name"], tmux=tmux)
    assert not tmux.created
    assert (state.read_bytes(), command.read_bytes()) == before


def test_fiberlet_resume_accepts_relative_store_alias(tmp_path):
    config, run, record = _interrupted_fiberlet(tmp_path, compact=True)
    command = run / "command.json"
    doc = json.loads(command.read_text())
    argv = doc["resolved_argv"]
    index = argv.index("--normal-manifest") + 1
    (run / "alias.zarr").symlink_to(Path(argv[index]).parent, target_is_directory=True)
    argv[index] = "alias.zarr"
    atomic_json(command, doc)
    assert resume_fiberlet(config, record["run_name"], tmux=FakeTmux()) == run
    assert json.loads(command.read_text()) == doc


@pytest.mark.parametrize("change", ["upgrade", "removed", "redirect", "argument", "inserted", "output", "cache"])
def test_fiberlet_resume_checks_recorded_processor(tmp_path, change):
    config, run, record = _interrupted_fiberlet(tmp_path)
    command = run / "command.json"
    doc = json.loads(command.read_text())
    argv = doc["resolved_argv"]
    if change == "upgrade":
        Path(argv[0]).write_text("different build")
    elif change == "removed":
        Path(argv[0]).unlink()
    elif change == "redirect":
        argv[0] = str(tmp_path / "another-binary")
    elif change == "argument":
        argv[-1] = "9"
    elif change == "inserted":
        argv[4:4] = ["--cell-size", "16"]
    elif change == "output":
        argv[3] = str(run / "somewhere-else.zarr")
    else:
        argv[argv.index("--anchor-cache") + 1] = str(run / "another-cache.zarr")
    atomic_json(command, doc)
    state = run / "metadata.json"
    before = state.read_bytes(), command.read_bytes()
    tmux = FakeTmux()
    with pytest.raises(ValueError, match="Fiberlet (command|executable)"):
        resume_fiberlet(config, record["run_name"], tmux=tmux)
    assert not tmux.created
    assert (state.read_bytes(), command.read_bytes()) == before


def test_fiberlet_resume_keeps_original_processor_after_config_change(tmp_path):
    config, run, record = _interrupted_fiberlet(tmp_path)
    command = run / "command.json"
    before = json.loads(command.read_text())
    config = replace(config, fiberlet_binary=str(tmp_path / "missing"), fiberlet_threads=3)
    assert resume_fiberlet(config, record["run_name"], tmux=FakeTmux()) == run
    assert json.loads(command.read_text()) == before


@pytest.mark.parametrize("change", ["binary", "arguments"])
def test_fiberlet_runner_rechecks_processor_before_start(tmp_path, monkeypatch, change):
    config, run, record = _interrupted_fiberlet(tmp_path)
    resume_fiberlet(config, record["run_name"], tmux=FakeTmux())
    command = run / "command.json"
    doc = json.loads(command.read_text())
    if change == "binary":
        Path(doc["resolved_argv"][0]).write_text("replacement build")
    else:
        doc["resolved_argv"][-1] = "9"
        atomic_json(command, doc)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("started changed processor"))
    with pytest.raises(ValueError, match="Fiberlet (executable|command)"):
        runner_main([str(run)])
    failed = json.loads((run / "metadata.json").read_text())
    assert failed["status"] == failed["lifecycle"]["fiberlet_preprocess"] == "failed"
    assert "Fiberlet" in (run / "run.log").read_text()
    assert not (run / "artifacts" / "fiberlets.json").exists()


def test_fiberlet_launch_uses_shared_runner_and_portable_source_identity(tmp_path):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    binary = tmp_path / "bin" / "vc_fiberlets"
    binary.parent.mkdir()
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    config = replace(
        configured(tmp_path), fiberlet_binary=str(binary),
        fiberlet_threads=32,
    )
    _completed_prediction_run(
        config, name="fiber-source", kind="fiber3d-prediction",
        channels=["presence", "nx", "ny"],
    )
    _completed_prediction_run(
        config, name="normal-source", kind="lasagna", channels=["grad_mag", "nx", "ny"],
    )
    fake = FakeTmux()
    run_dir = launch_fiberlet(
        config, "fiber-source", "normal-source",
        original_argv=["fiberlet", "run", "fiber-source", "normal-source"],
        extra_args=("--threads", "8"), tmux=fake,
    )
    record = json.loads((run_dir / "metadata.json").read_text())
    command = json.loads((run_dir / "command.json").read_text())
    context = json.loads((run_dir / "source_context.json").read_text())
    assert record["job_kind"] == "fiberlet"
    assert record["active_lifecycle_phase"] == "fiberlet_preprocess"
    assert fake.created[0][2][1:3] == ["-m", "lasagna.manager.runner"]
    assert command["resolved_argv"][:2] == [str(binary), "preprocess-volume"]
    assert command["resolved_argv"][-4:] == ["--threads", "32", "--threads", "8"]
    assert str(run_dir / "cache") in command["resolved_argv"][command["resolved_argv"].index("--anchor-cache") + 1]
    assert str(run_dir / "cache") in command["resolved_argv"][command["resolved_argv"].index("--fiberlet-cache") + 1]
    assert str(run_dir / "cache") not in json.dumps(context)
    assert "manifest_path" not in json.dumps(context)
    assert context["source_volume"] == {
        "sample_id": "PHerc0001", "volume_id": "20260101000001",
        "base_shape_zyx": [100, 80, 60],
    }
    dataset = run_dir / "artifacts" / f"{record['run_name']}.fiberlets.zarr"
    dataset.mkdir()
    atomic_json(dataset / ".zattrs", {
        "vc_format": "fiberlet_dataset", "dataset_kind": "published",
        "format_version": 3, "build_state": "complete",
        "expected_chunk_count": 0,
        "expected_chunk_digest": manager_fiberlets._fiberlet_inventory_digest([]),
        "dataset_fingerprint": "b" * 64,
        "algorithm_fingerprint": "fnv1a64:0123456789abcdef",
        "processing": {"contract_version": 2},
        "sources": {
            "source_volume": {
                "sample_id": "PHerc0001",
                "volume_id": "20260101000001",
                "base_shape_zyx": [100, 80, 60],
            },
            **{
                name: {
                    "run_uuid": dependency["run_uuid"],
                    "manifest_sha256": dependency["manifest_sha256"],
                }
                for name, dependency in record["dependencies"].items()
            },
        },
    })
    (dataset / ".zgroup").write_text("{}", encoding="utf-8")
    array = dataset / "fiberlets" / ".zarray"
    array.parent.mkdir()
    atomic_json(array, {
        "zarr_format": 2, "dtype": "|O", "dimension_separator": "/",
    })
    finalize_fiberlet_provenance(run_dir, record)
    portable = json.loads((run_dir / "artifacts" / "fiberlets.json").read_text())
    assert portable["artifact_kind"] == "fiberlets"
    assert portable["artifacts"] == [{
        "kind": "fiberlet-zarr", "path": f"{record['run_name']}.fiberlets.zarr",
        "metadata_sha256": hashlib.sha256((dataset / ".zattrs").read_bytes()).hexdigest(),
    }]
    assert str(tmp_path) not in json.dumps(portable)

    record.update(status="interrupted", ended_at="2026-08-23T01:00:00Z")
    record["lifecycle"]["fiberlet_preprocess"] = "interrupted"
    atomic_json(run_dir / "metadata.json", record)
    # Reformatting the native context does not change the input identities.
    (run_dir / "source_context.json").write_text(json.dumps(context))
    resumed_tmux = FakeTmux()
    assert resume_fiberlet(config, record["run_name"], tmux=resumed_tmux) == run_dir
    resumed_command = json.loads((run_dir / "command.json").read_text())
    assert resumed_command == command
    assert resumed_tmux.created[0][2][1:3] == ["-m", "lasagna.manager.runner"]


def test_fiberlet_launch_auto_resolves_and_caches_published_normals(
    tmp_path, monkeypatch,
):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    binary = tmp_path / "bin" / "vc_fiberlets"
    binary.parent.mkdir()
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    config = replace(configured(tmp_path), fiberlet_binary=str(binary))
    _completed_prediction_run(
        config, name="fiber-source", kind="fiber3d-prediction",
        channels=["presence", "nx", "ny"],
    )
    manifest_bytes = json.dumps({
        "version": 2, "source_to_base": 1.0,
        "base_shape_zyx": [100, 80, 60],
        "groups": {
            channel: {
                "zarr": f"{channel}.ome.zarr/4", "scaledown": 4,
                "channels": [channel],
            }
            for channel in ("grad_mag", "nx", "ny")
        },
    }).encode()
    monkeypatch.setattr(
        manager_fiberlets, "_discover_published_manifest",
        lambda record: record.artifact_url + "/normals.lasagna.json",
    )
    descriptor_bytes = json.dumps({
        "zarr_format": 2, "shape": [7, 5, 4], "chunks": [64, 64, 64],
        "dtype": "|u1", "compressor": None, "fill_value": 0,
        "filters": None, "order": "C",
    }).encode()
    monkeypatch.setattr(
        manager_fiberlets, "_remote_bytes",
        lambda url: descriptor_bytes if url.endswith("/.zarray") else manifest_bytes,
    )
    fake = FakeTmux()
    run_dir = launch_fiberlet(
        config, "fiber-source", original_argv=["fiberlet", "run", "fiber-source"],
        tmux=fake, catalog_cache=prediction_catalog(),
    )
    record = json.loads((run_dir / "metadata.json").read_text())
    command = json.loads((run_dir / "command.json").read_text())
    normal = record["dependencies"]["normal_prediction"]
    assert normal["dependency_kind"] == "atlas"
    assert "run_uuid" not in normal
    assert normal["model_id"] == "20260419180421"
    assert normal["requested_group"] == 2
    assert normal["manifest_url"].endswith("/normals.lasagna.json")
    normal_path = Path(command["resolved_argv"][command["resolved_argv"].index("--normal-manifest") + 1])
    assert normal_path.is_file()
    marker = json.loads((normal_path.parent / "lasagna-remote.json").read_text())
    assert marker == {
        "anonymous": True,
        "artifact_url": (
            "https://public.s3.us-east-1.amazonaws.com/"
            "PHerc0001/representations/predictions/lasagna/normals"
        ),
        "base_shape_zyx": [100, 80, 59],
        "lasagna_version": 2,
        "manifest_file": "normals.lasagna.json",
        "model_id": "20260419180421",
        "sample_id": "PHerc0001",
        "source_coordinate_level": 2,
        "source_to_base": 1.0,
        "version": 1,
        "volume_id": "20260101000001",
    }
    assert normal_path.parent.parts[-5:-1] == (
        "open_data", "lasagna", "PHerc0001", "20260101000001",
    )
    assert normal_path.parent.name == "27d9b3140a5e2d02"
    assert "--remote-cache-dir" not in command["resolved_argv"]

    marker["anonymous"] = False
    marker["source_coordinate_level"] = 99
    atomic_json(normal_path.parent / "lasagna-remote.json", marker)
    atlas_record = normal_predictions_for_volume(
        index_lasagna_predictions(prediction_catalog()),
        sample_id="PHerc0001", volume_id="20260101000001",
    )[0]
    manager_fiberlets._published_dependency(config, atlas_record)
    upgraded = json.loads((normal_path.parent / "lasagna-remote.json").read_text())
    assert upgraded["anonymous"] is True
    assert upgraded["source_coordinate_level"] == 2

    atomic_json(normal_path.parent / "lasagna-remote.json", {})
    with pytest.raises(ValueError, match="does not match catalogue identity"):
        manager_fiberlets._published_dependency(config, atlas_record)
    atomic_json(normal_path.parent / "lasagna-remote.json", upgraded)

    record.update(status="interrupted", ended_at="2026-08-23T01:00:00Z")
    record["lifecycle"]["fiberlet_preprocess"] = "interrupted"
    atomic_json(run_dir / "metadata.json", record)
    # A second cache may contain identical bytes while the recorded command
    # still uses the first cache and its remote marker.
    relocated = replace(config, cache_dir=str(tmp_path / "other-cache"))
    tmux = FakeTmux()
    with pytest.raises(ValueError, match="recorded manifest"):
        resume_fiberlet(relocated, record["run_name"], tmux=tmux)
    assert not tmux.created
    assert json.loads((run_dir / "metadata.json").read_text()) == record
    assert resume_fiberlet(config, record["run_name"], tmux=FakeTmux()) == run_dir


def test_fiberlet_inputs_accept_compact_runs(tmp_path):
    config = configured(tmp_path)
    for name, kind, channels in (
        ("fiber-source", "fiber3d-prediction", ["presence", "nx", "ny", "width"]),
        ("normal-source", "lasagna", ["grad_mag", "nx", "ny"]),
    ):
        _completed_prediction_run(config, name=name, kind=kind, channels=channels, compact=True)
    fiber, normal = resolve_fiberlet_inputs(config, "fiber-source", "normal-source")
    assert fiber["manifest"]["version"] == normal["manifest"]["version"] == 3
    assert fiber["manifest_path"].parts[-2:] == ("fiber-source.zarr", ".zattrs")

    attrs = json.loads(normal["manifest_path"].read_text())
    attrs["lasagna"]["groups"]["sd2"]["zarr"] = "elsewhere"
    normal["manifest_path"].write_text(json.dumps(attrs))
    with pytest.raises(ValueError, match="invalid v3 resolution group"):
        resolve_fiberlet_inputs(config, "fiber-source", "normal-source")


@pytest.mark.parametrize("shape,chunks,error", [
    ([3, 25, 20, 15], [3, 64, 64, 64], None),
    ([2, 25, 20, 15], [2, 64, 64, 64], "whole chunks"),
    ([3, 25, 20, 15], [1, 64, 64, 64], "whole chunks"),
    ([25, 20, 15], [64, 64, 64], "valid 4D"),
])
def test_published_compact_normal_caches_beside_its_marker(tmp_path, monkeypatch, shape, chunks, error):
    config = configured(tmp_path)
    cache = prediction_catalog()
    entry = next(
        item for item in cache.document["samples"]["PHerc0001"]["volumes"]["one"]["data"]
        if item.get("parameters", {}).get("model_id") == "20260419180421"
    )
    entry["creation_info"] = {}
    record = next(item for item in index_lasagna_predictions(cache) if item.role == "normal")
    base = record.artifact_url + "/run.zarr"
    served = {
        base + "/.zattrs": json.dumps({"lasagna": _compact_manifest(["grad_mag", "nx", "ny"])}).encode(),
        base + "/sd2/2/.zarray": json.dumps({"shape": shape, "chunks": chunks, "dtype": "|u1"}).encode(),
    }
    requests = []
    monkeypatch.setattr(manager_fiberlets, "_discover_published_manifest", lambda record: base + "/.zattrs")
    monkeypatch.setattr(manager_fiberlets, "_remote_bytes", lambda url: requests.append(url) or served[url])
    if error is not None:
        with pytest.raises(ValueError, match=error):
            manager_fiberlets._published_dependency(config, record)
        return
    normal = manager_fiberlets._published_dependency(config, record)
    assert normal["manifest"]["version"] == 3
    path = normal["manifest_path"]
    assert path.parts[-2:] == ("run.zarr", ".zattrs") and path.is_file()
    marker = json.loads((path.parents[1] / "lasagna-remote.json").read_text())
    assert marker["manifest_file"] == "run.zarr/.zattrs"
    assert marker["artifact_url"] == record.artifact_url
    assert sorted(requests) == sorted(served)
    assert manager_fiberlets._published_dependency(config, record) == normal
    assert len(requests) == len(served)

    # Linking just the store leaves its Atlas marker behind.
    alias = tmp_path / "run.zarr"
    alias.symlink_to(path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="recorded manifest"):
        manager_fiberlets._check_manifest_argument(tmp_path, alias.name, normal)
    manager_fiberlets._check_manifest_argument(tmp_path, str(path), normal)


def test_fiberlet_auto_normal_reports_missing_publication(tmp_path):
    config = configured(tmp_path)
    _completed_prediction_run(
        config, name="fiber-source", kind="fiber3d-prediction",
        channels=["presence", "nx", "ny"],
    )
    empty = CatalogCache(sample_catalog(), {"sha256": "d" * 64})
    with pytest.raises(ValueError, match="no published regular Lasagna normal.*grad_mag/nx/ny"):
        resolve_fiberlet_inputs(config, "fiber-source", catalog_cache=empty)


def test_fiberlet_completion_includes_cached_published_normal(tmp_path, monkeypatch):
    config = configured(tmp_path)
    _completed_prediction_run(
        config, name="fiber-source", kind="fiber3d-prediction",
        channels=["presence", "nx", "ny"],
    )
    monkeypatch.setattr(
        manager_completion, "_cached_catalog", lambda _config: prediction_catalog(),
    )
    candidates = dict(contextual_candidates(
        config, ["fiberlet", "run", "fiber-source", ""],
    ))
    assert candidates["atlas:20260419180421@L2"].startswith("published normals")


def test_fiberlet_binary_prefers_configured_venv_install(tmp_path, monkeypatch):
    binary = tmp_path / "venv" / "bin" / "vc_fiberlets"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", "")

    assert _resolve_binary(configured(tmp_path)) == binary.resolve()


def test_fiberlet_inputs_reject_different_source_volumes(tmp_path):
    config = configured(tmp_path)
    _completed_prediction_run(
        config, name="fiber-source", kind="fiber3d-prediction",
        channels=["presence", "nx", "ny"],
    )
    _completed_prediction_run(
        config, name="normal-source", kind="lasagna", channels=["grad_mag", "nx", "ny"],
        volume_id="other",
    )
    with pytest.raises(ValueError, match="same source volume_id"):
        resolve_fiberlet_inputs(config, "fiber-source", "normal-source")


def test_fiberlet_completion_filters_inputs_by_role(tmp_path):
    config = configured(tmp_path)
    _completed_prediction_run(
        config, name="fiber-source", kind="fiber3d-prediction",
        channels=["presence", "nx", "ny"],
    )
    _completed_prediction_run(
        config, name="normal-source", kind="lasagna", channels=["grad_mag", "nx", "ny"],
    )
    first = [value for value, _ in contextual_candidates(config, ["fiberlet", "run", ""])]
    second = [
        value for value, _ in contextual_candidates(
            config, ["fiberlet", "run", "fiber-source", ""],
        )
    ]
    assert first == ["fiber-source"]
    assert second == ["normal-source"]


def test_fiberlet_launch_rejects_manager_owned_native_options(tmp_path):
    binary = tmp_path / "vc_fiberlets"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    config = replace(configured(tmp_path), fiberlet_binary=str(binary))
    _completed_prediction_run(
        config, name="fiber-source", kind="fiber3d-prediction",
        channels=["presence", "nx", "ny"],
    )
    _completed_prediction_run(
        config, name="normal-source", kind="lasagna", channels=["grad_mag", "nx", "ny"],
    )
    with pytest.raises(ValueError, match="manager-owned.*--anchor-cache"):
        launch_fiberlet(
            config, "fiber-source", "normal-source",
            original_argv=["fiberlet", "run"],
            extra_args=("--anchor-cache=/tmp/not-manager-owned",),
            tmux=FakeTmux(),
        )


def _snapshot_and_config(tmp_path: Path):
    torch = pytest.importorskip("torch")
    snapshots = tmp_path / "runs" / "run one" / "snapshots"
    snapshots.mkdir(parents=True)
    checkpoint = snapshots / "best model.pt"
    torch.save({
        "model": {"w": torch.ones(1)}, "step": 8,
        "model_identifier": "test-owner/test-model",
        "config": {"patch_shape_zyx": [64, 64, 64]},
    }, checkpoint)
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    config = configured(tmp_path, snapshot_dirs=(tmp_path / "runs",))
    return config, index_snapshots(config)[0]


def test_launch_refuses_snapshot_without_model_identifier(tmp_path):
    config, snapshot = _snapshot_and_config(tmp_path)
    snapshot = replace(snapshot, model_identifier=None)
    volume = index_volumes(CatalogCache(
        sample_catalog(), {"sha256": "digest", "fetched_at": "now"},
    ))[0]
    with pytest.raises(ValueError, match="snapshot import.*model-identifier"):
        launch_inference(
            config, snapshot, volume, 1,
            original_argv=["inference", "run"], tmux=FakeTmux(),
        )
    assert not (tmp_path / "outputs").exists()


def test_launch_writes_backend_neutral_record_and_argv(tmp_path):
    config, snapshot = _snapshot_and_config(tmp_path)
    volume = index_volumes(CatalogCache(sample_catalog(), {"sha256": "digest", "fetched_at": "now"}))[0]
    fake = FakeTmux()
    run_dir = launch_inference(
        config, snapshot, volume, 2,
        original_argv=["inference", "run", snapshot.selector, volume.selector, "2"],
        extra_args=["--devices", "all"], tmux=fake,
    )
    metadata = json.loads((run_dir / "metadata.json").read_text())
    command = json.loads((run_dir / "command.json").read_text())
    assert metadata["status"] == "created"
    assert metadata["lifecycle"] == {
        "prefetch": "pending", "inference": "created", "staging_upload": "not_started",
        "atlas_ingest": "not_started", "atlas_publication": "not_started",
    }
    assert command["prefetch"]["location"] == f"{volume.s3_url.rstrip('/')}/2"
    assert command["prefetch"]["connections"] == 64
    assert command["prefetch"]["cache_dir"] == str(tmp_path / "cache" / "volumes")
    assert metadata["source"]["scale"] == 2
    assert metadata["artifacts"]["manifest"].startswith("artifacts/")
    assert command["resolved_argv"][-2:] == ["--devices", "all"]
    assert any(value.endswith("best model.pt") for value in command["resolved_argv"])
    assert not any(value.endswith("fiber_config.json") for value in command["resolved_argv"])
    assert "--provenance-context" in command["resolved_argv"]
    argv = command["resolved_argv"]
    assert argv[argv.index("--input") + 1] == f"{volume.s3_url.rstrip('/')}/2"
    assert argv[argv.index("--input-disk-cache-dir") + 1] == str(tmp_path / "cache" / "volumes")
    assert metadata["source"]["location"] == f"{volume.s3_url.rstrip('/')}/2"
    context = json.loads((run_dir / "provenance_context.json").read_text())
    assert context["run_uuid"] == metadata["run_uuid"]
    assert context["source"]["requested_group"] == 2
    assert "path" not in context["model"]
    assert context["model"]["snapshot"] == "run one/snapshots/best model.pt"
    assert context["model"]["architecture"] == "fiber3d/unet"
    assert fake.created[0][2][1:3] == ["-m", "lasagna.manager.runner"]
    assert run_dir.name.startswith(f"{volume.sample_id}-{volume.volume_id}-las-sd2-")
    assert snapshot.run not in run_dir.name
    assert metadata["source"]["volume"]["selector"] == volume.selector
    assert metadata["tmux_window_name"].startswith(f"inf-{volume.sample_id}-")
    assert fake.created[0][1] == metadata["tmux_window_name"]


def test_run_config_params_precede_explicit_backend_overrides(tmp_path):
    config, snapshot = _snapshot_and_config(tmp_path)
    config = replace(config, params=("--tile-size", "512", "--devices", "all"))
    volume = index_volumes(CatalogCache(sample_catalog(), {"sha256": "digest"}))[0]
    run_dir = launch_inference(
        config, snapshot, volume, 1, original_argv=["inference", "run"],
        extra_args=("--tile-size", "256", "--devices", "cuda:1"), tmux=FakeTmux(),
    )
    argv = json.loads((run_dir / "command.json").read_text())["resolved_argv"]
    assert argv[-6:] == [
        "--tile-size", "512",
        "--tile-size", "256", "--devices", "cuda:1",
    ]

    second = launch_inference(
        config, snapshot, volume, 1, original_argv=["inference", "run"],
        extra_args=("--device", "cuda:1"), tmux=FakeTmux(),
    )
    argv = json.loads((second / "command.json").read_text())["resolved_argv"]
    assert "--devices" not in argv
    assert argv[-2:] == ["--device", "cuda:1"]


@pytest.mark.parametrize("backend", ["fiber3d", "lasagna"])
def test_no_prefetch_leaves_fetching_to_the_backend(tmp_path, backend):
    config, fiber_snapshot = _snapshot_and_config(tmp_path)
    snapshot = fiber_snapshot
    if backend == "lasagna":
        snapshot = fiber_snapshot.__class__(**{
            **fiber_snapshot.__dict__,
            "backend": "lasagna",
            "selector": "lasagna/run one/best model.pt",
            "architecture": "lasagna_3d",
        })
    volume = index_volumes(CatalogCache(sample_catalog(), {"sha256": "digest"}))[0]
    run_dir = launch_inference(
        config, snapshot, volume, 1, original_argv=["inference", "run"],
        prefetch=False, input_connections=321, tmux=FakeTmux(),
    )
    command = json.loads((run_dir / "command.json").read_text())
    metadata = json.loads((run_dir / "metadata.json").read_text())
    argv = command["resolved_argv"]
    assert argv[argv.index("--input-connections") + 1] == "321"
    assert "--input-disk-cache-gib" not in argv
    assert command["prefetch"] is None
    assert metadata["lifecycle"]["prefetch"] == "skipped"
    assert not volume_cache_root(config, volume).exists()


@pytest.mark.parametrize("backend", ["fiber3d", "lasagna"])
def test_bounded_input_cache_skips_prefetch_and_records_backend_options(tmp_path, backend):
    config, fiber_snapshot = _snapshot_and_config(tmp_path)
    snapshot = fiber_snapshot
    if backend == "lasagna":
        snapshot = fiber_snapshot.__class__(**{
            **fiber_snapshot.__dict__, "backend": "lasagna",
            "selector": "lasagna/run one/best model.pt", "architecture": "lasagna_3d",
        })
    volume = index_volumes(CatalogCache(sample_catalog(), {"sha256": "digest"}))[0]
    run_dir = launch_inference(
        config, snapshot, volume, 1, original_argv=["inference", "run"],
        prefetch=False, input_disk_cache_gib=12.5,
        read_ahead_tiles=4321, input_connections=123, tmux=FakeTmux(),
    )
    command = json.loads((run_dir / "command.json").read_text())
    metadata = json.loads((run_dir / "metadata.json").read_text())
    argv = command["resolved_argv"]
    assert command["prefetch"] is None
    assert argv[argv.index("--input-disk-cache-gib") + 1] == "12.5"
    assert argv[argv.index("--read-ahead-tiles") + 1] == "4321"
    assert argv[argv.index("--input-connections") + 1] == "123"
    assert metadata["input"] == {
        "disk_cache_dir": str(tmp_path / "cache" / "volumes"), "disk_cache_gib": 12.5,
        "connections": 123, "read_ahead_tiles": 4321,
    }


def test_bounded_input_cache_rejects_the_prefetch_phase(tmp_path):
    config, snapshot = _snapshot_and_config(tmp_path)
    volume = index_volumes(CatalogCache(sample_catalog(), {"sha256": "digest"}))[0]
    with pytest.raises(ValueError, match="mutually exclusive"):
        launch_inference(
            config, snapshot, volume, 1, original_argv=["inference", "run"],
            prefetch=True, input_disk_cache_gib=1.0, tmux=FakeTmux(),
        )
    assert not volume_cache_root(config, volume).exists()


def test_lasagna_launch_reuses_shared_run_and_tmux_workflow(tmp_path):
    config, fiber_snapshot = _snapshot_and_config(tmp_path)
    snapshot = fiber_snapshot.__class__(**{
        **fiber_snapshot.__dict__,
        "backend": "lasagna",
        "selector": "lasagna/run one/best model.pt",
        "architecture": "lasagna_3d",
    })
    volume = index_volumes(CatalogCache(sample_catalog(), {"sha256": "digest", "fetched_at": "now"}))[0]
    fake = FakeTmux()
    run_dir = launch_inference(
        config, snapshot, volume, 1,
        original_argv=["inference", "run", snapshot.selector, volume.selector, "1"],
        tmux=fake,
    )
    metadata = json.loads((run_dir / "metadata.json").read_text())
    command = json.loads((run_dir / "command.json").read_text())["resolved_argv"]
    assert metadata["backend"] == "lasagna"
    assert metadata["artifact_kind"] == "lasagna"
    assert metadata["lifecycle"]["atlas_ingest"] == "not_started"
    assert command[1:4] == ["-m", "preprocess_cos_omezarr", "predict3d"]
    assert command[command.index("--input") + 1].endswith("/1")
    assert "--provenance-context" in command
    assert "--input-disk-cache-dir" in command
    assert command[-2:] == ["--devices", "all"]
    assert "--tile-size" not in command
    assert "--border" not in command
    assert "--overlap" not in command
    assert fake.created[0][2][1:3] == ["-m", "lasagna.manager.runner"]


def test_inference_run_returns_after_detached_launch_without_foreground_prefetch(
    tmp_path, monkeypatch, capsys,
):
    config, snapshot = _snapshot_and_config(tmp_path)
    cache = CatalogCache(sample_catalog(), {"sha256": "digest", "fetched_at": "now"})
    volume = index_volumes(cache)[0]
    calls = []
    monkeypatch.setattr(manager_cli, "load_config", lambda: config)
    monkeypatch.setattr(manager_cli, "get_catalog", lambda _config: cache)
    monkeypatch.setattr(manager_cli, "index_snapshots", lambda _config: [snapshot])
    monkeypatch.setattr(
        manager_cli, "prefetch_volume",
        lambda *_args, **_kwargs: pytest.fail("prefetch ran in the manager process"),
    )

    def fake_launch(*args, **kwargs):
        calls.append((args, kwargs))
        return tmp_path / "reserved-run"

    monkeypatch.setattr(manager_cli, "launch_inference", fake_launch)
    assert main([
        "inference", "run", snapshot.selector, volume.selector,
        "--input-connections", "511",
    ]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "reserved-run")
    assert calls[0][1]["prefetch"] is True
    assert calls[0][1]["input_connections"] == 511
    assert calls[0][0][3] == 2
    assert main([
        "inference", "run", snapshot.selector, volume.selector, "2",
        "--no-prefetch", "--input-connections", "333",
    ]) == 0
    capsys.readouterr()
    assert calls[1][1]["prefetch"] is False
    assert calls[1][1]["input_connections"] == 333
    assert main([
        "inference", "run", snapshot.selector, volume.selector, "2",
        "--input-disk-cache-gib", "2.5", "--read-ahead-tiles", "9",
    ]) == 0
    capsys.readouterr()
    assert calls[2][1]["prefetch"] is False
    assert calls[2][1]["input_disk_cache_gib"] == 2.5
    assert calls[2][1]["read_ahead_tiles"] == 9


def test_backend_alias_commands_require_snapshot_and_force_backend(
    tmp_path, monkeypatch, capsys,
):
    config, fiber_snapshot = _snapshot_and_config(tmp_path)
    lasagna_snapshot = fiber_snapshot.__class__(**{
        **fiber_snapshot.__dict__,
        "backend": "lasagna",
        "selector": "lasagna/run one/best model.pt",
        "architecture": "lasagna_3d",
    })
    cache = CatalogCache(sample_catalog(), {"sha256": "digest", "fetched_at": "now"})
    volume = index_volumes(cache)[0]
    calls = []
    monkeypatch.setattr(manager_cli, "load_config", lambda: config)
    monkeypatch.setattr(manager_cli, "get_catalog", lambda _config: cache)
    monkeypatch.setattr(
        manager_cli, "index_snapshots", lambda _config: [fiber_snapshot, lasagna_snapshot],
    )

    def fake_launch(_config, snapshot, _volume, scale, **kwargs):
        calls.append((snapshot.backend, scale, kwargs))
        return tmp_path / f"{snapshot.backend}-run"

    monkeypatch.setattr(manager_cli, "launch_inference", fake_launch)
    assert main([
        "las-inference", lasagna_snapshot.selector, volume.selector,
    ]) == 0
    assert calls[-1][:2] == ("lasagna", 2)
    assert main([
        "fiber-inference", fiber_snapshot.selector, volume.selector, "1",
    ]) == 0
    assert calls[-1][:2] == ("fiber3d", 1)
    capsys.readouterr()

    with pytest.raises(SystemExit):
        manager_cli._parser().parse_args(["las-inference", volume.selector])


def test_reconcile_marks_dead_running_record_interrupted(tmp_path):
    config = configured(tmp_path)
    run_dir = Path(config.output_dir) / "dead"
    record = {
        "run_name": "dead", "run_uuid": "uuid", "status": "running",
        "pid": 99999999, "process_start_time": "1", "tmux_session": "las-dead",
        "lifecycle": {"inference": "running"}, "created_at": "2026-01-01T00:00:00Z",
    }
    atomic_json(run_dir / "metadata.json", record)
    reconciled = reconcile_runs(config, FakeTmux())
    assert reconciled[0][1]["status"] == "interrupted"
    assert reconciled[0][1]["lifecycle"]["inference"] == "interrupted"


def test_runner_captures_log_and_failed_exit(tmp_path):
    run_dir = tmp_path / "run with spaces"
    atomic_json(run_dir / "metadata.json", {
        "status": "created", "lifecycle": {"inference": "created"},
        "started_at": None, "ended_at": None,
    })
    atomic_json(run_dir / "command.json", {
        "resolved_argv": [sys.executable, "-c", "print('hello runner'); raise SystemExit(7)"]
    })
    assert runner_main([str(run_dir)]) == 7
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "failed"
    assert metadata["exit_code"] == 7
    assert "hello runner" in (run_dir / "run.log").read_text()


def test_runner_tees_inference_output_to_log_and_terminal(tmp_path, capfd):
    run_dir = tmp_path / "tee-output"
    atomic_json(run_dir / "metadata.json", {
        "status": "created", "lifecycle": {"inference": "created"},
        "started_at": None, "ended_at": None,
    })
    atomic_json(run_dir / "command.json", {
        "resolved_argv": [
            sys.executable, "-c",
            "import sys; sys.stdout.write('progress\\r42%'); sys.stdout.flush(); raise SystemExit(3)",
        ],
    })
    assert runner_main([str(run_dir)]) == 3
    assert b"progress\r42%" in (run_dir / "run.log").read_bytes()
    assert "progress\r42%" in capfd.readouterr().out


def test_runner_prefetches_before_inference_and_preserves_options(tmp_path, monkeypatch, capfd):
    run_dir = tmp_path / "detached"
    marker = run_dir / "prefetched"
    provenance = run_dir / "artifacts" / "inference.json"
    atomic_json(run_dir / "metadata.json", {
        "status": "created", "lifecycle": {"prefetch": "pending", "inference": "created"},
        "started_at": None, "ended_at": None,
        "artifacts": {"provenance": "artifacts/inference.json", "inventory": []},
    })
    request = {
        "version": 2, "location": "s3://bucket/volume.zarr/3",
        "cache_dir": str(run_dir / "cache"), "cached_level": str(run_dir / "cache" / "s3" / "bucket" / "volume.zarr" / "3"),
        "connections": 511,
    }

    def fake_prefetch(value):
        assert value == request
        print("prefetch stdout progress", flush=True)
        print("prefetch stderr progress", file=sys.stderr, flush=True)
        marker.write_text("ready", encoding="utf-8")
        return Path(value["cached_level"])

    script = (
        "from pathlib import Path; import json; "
        f"assert Path({str(marker)!r}).is_file(); "
        f"p=Path({str(provenance)!r}); p.parent.mkdir(parents=True, exist_ok=True); "
        "p.write_text(json.dumps({'status':'completed','artifacts':[]}))"
    )
    atomic_json(run_dir / "command.json", {
        "resolved_argv": [sys.executable, "-c", script], "prefetch": request,
    })
    monkeypatch.setattr("lasagna.manager.runner.execute_prefetch_request", fake_prefetch)

    assert runner_main([str(run_dir)]) == 0
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "completed"
    assert metadata["lifecycle"]["prefetch"] == "completed"
    assert metadata["prefetch"]["error"] is None
    log = (run_dir / "run.log").read_text()
    assert "prefetch stdout progress" in log
    assert "prefetch stderr progress" in log
    assert "prefetch completed" in log
    captured = capfd.readouterr()
    assert "prefetch stdout progress" in captured.out
    assert "prefetch stderr progress" in captured.err


def test_runner_prefetch_failure_never_starts_inference(tmp_path, monkeypatch):
    run_dir = tmp_path / "prefetch-failure"
    marker = run_dir / "inference-started"
    atomic_json(run_dir / "metadata.json", {
        "status": "created", "lifecycle": {"prefetch": "pending", "inference": "created"},
        "started_at": None, "ended_at": None,
    })
    atomic_json(run_dir / "command.json", {
        "resolved_argv": [sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"],
        "prefetch": {"version": 1},
    })
    monkeypatch.setattr(
        "lasagna.manager.runner.execute_prefetch_request",
        lambda _request: (_ for _ in ()).throw(RuntimeError("download exploded")),
    )

    assert runner_main([str(run_dir)]) == 1
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "failed"
    assert metadata["lifecycle"]["prefetch"] == "failed"
    assert metadata["lifecycle"]["inference"] == "created"
    assert "download exploded" in metadata["prefetch"]["error"]
    assert not marker.exists()


def test_runner_copies_direct_inference_inventory(tmp_path):
    run_dir = tmp_path / "complete"
    atomic_json(run_dir / "metadata.json", {
        "status": "created", "lifecycle": {"inference": "created"},
        "started_at": None, "ended_at": None,
        "artifacts": {"provenance": "artifacts/inference.json", "inventory": []},
    })
    atomic_json(run_dir / "command.json", {
        "resolved_argv": [sys.executable, "-c", "raise SystemExit(0)"]
    })
    atomic_json(run_dir / "artifacts" / "inference.json", {
        "status": "completed", "artifacts": [{"kind": "manifest", "path": "x.json"}],
        "inference": {"input": {
            "remote": True, "disk_cache_gib": 10240.0,
            "final_stats": {"fetched_chunks": 12},
        }},
    })

    assert runner_main([str(run_dir)]) == 0
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "completed"
    assert metadata["artifacts"]["inventory"] == [{"kind": "manifest", "path": "x.json"}]
    assert metadata["input"]["final_stats"]["fetched_chunks"] == 12


def test_runner_rejects_zero_exit_without_completed_provenance(tmp_path):
    run_dir = tmp_path / "missing-provenance"
    atomic_json(run_dir / "metadata.json", {
        "status": "created", "lifecycle": {"inference": "created"},
        "started_at": None, "ended_at": None,
        "artifacts": {"provenance": "artifacts/inference.json", "inventory": []},
    })
    atomic_json(run_dir / "command.json", {
        "resolved_argv": [sys.executable, "-c", "raise SystemExit(0)"]
    })

    assert runner_main([str(run_dir)]) == 1
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "failed"
    assert metadata["exit_code"] == 1
    assert metadata["lifecycle"]["inference"] == "failed"
    assert "was not created" in metadata["completion_error"]


def test_tmux_inside_links_adjacent_without_renaming_source(monkeypatch):
    calls = []
    linked = False
    tmux = Tmux("fake-tmux")

    class Result:
        def __init__(self, stdout=""):
            self.stdout = stdout
            self.returncode = 0

    def fake_run(args, **kwargs):
        nonlocal linked
        calls.append(args)
        if "link-window" in args:
            linked = True
        if "show-options" in args:
            return Result("run-uuid\n")
        if "list-windows" in args:
            suffix = "main\t5\t@9\n" if linked else ""
            return Result("las-example\t0\t@9\n" + suffix)
        if "display-message" in args and "#{session_name}" in args:
            return Result("main\n")
        if "display-message" in args and "#{window_index}" in args:
            return Result("4\n")
        if "display-message" in args:
            return Result("@9\n")
        return Result()

    monkeypatch.setattr("lasagna.manager.tmux.subprocess.run", fake_run)
    assert tmux.attach(
        "las-example", window_id="@9", run_uuid="run-uuid",
        environ={"TMUX": "yes"},
    ) == "@9"
    assert ["fake-tmux", "link-window", "-a", "-s", "@9", "-t", "main:4"] in calls
    assert ["fake-tmux", "select-window", "-t", "main:5"] in calls
    assert not any("rename-window" in call for call in calls)


def test_tmux_create_atomically_captures_and_tags_window(monkeypatch):
    calls = []
    tmux = Tmux("fake-tmux")

    class Result:
        def __init__(self, stdout="", returncode=0):
            self.stdout = stdout
            self.returncode = returncode

    def fake_run(args, **kwargs):
        calls.append(args)
        if "has-session" in args:
            return Result(returncode=1)
        if "new-session" in args:
            return Result("@42\n")
        return Result()

    monkeypatch.setattr("lasagna.manager.tmux.subprocess.run", fake_run)
    assert tmux.create("las-run", "inference", ["python", "run.py"], run_uuid="uuid") == "@42"
    assert [
        "fake-tmux", "new-session", "-d", "-P", "-F", "#{window_id}",
        "-s", "las-run", "-n", "inference", "python", "run.py",
    ] in calls
    assert [
        "fake-tmux", "set-option", "-w", "-t", "@42",
        "@las_manager_run_uuid", "uuid",
    ] in calls
