"""Offline tests for `check_open_data.py`: a fixture catalogue and a fake bucket."""

from __future__ import annotations

import gzip
import http.client
import json
import urllib.error
import urllib.parse

import pytest

import check_open_data as checker

SAMPLE = "PHerc1667"
SURFACE_DIR = f"{SAMPLE}/segments/20251212185248-w029_20251212185248662_flatboi/surface-volumes"
ORPHAN_SAMPLE = "PHerc0500P2"


def attrs(scale: float, *, unit: str | None = "micrometer",
          source_group: int | bool | None = None, z_scale: float | None = None,
          slice_step: float | None = None, multiscales: bool = True) -> bytes:
    """A surface volume's `.zattrs`, shaped the way `vc_render_tifxyz` writes it."""
    def axis(name: str) -> dict[str, object]:
        entry: dict[str, object] = {"name": name, "type": "space"}
        if unit:
            entry["unit"] = unit
        return entry

    z_value = scale if z_scale is None else z_scale
    payload: dict[str, object] = {
        "canvas_size": [33560, 40566],
        "num_slices": 116,
        "slice_step": 1.0 if slice_step is None else slice_step,
        "note_axes_order": "ZYX (slice, row, col)",
        "multiscales": [{
            "name": "render",
            "axes": [axis("z"), axis("y"), axis("x")],
            "datasets": [{
                "path": "0",
                "coordinateTransformations": [
                    {"type": "scale", "scale": [z_value, scale, scale]},
                    {"type": "translation", "translation": [0.0, 0.0, 0.0]},
                ],
            }],
            "metadata": {"downsampling_method": "mean"},
        }],
    }
    if not multiscales:
        del payload["multiscales"]
    if source_group is not None:
        payload["source_group"] = source_group
    return json.dumps(payload).encode()


def catalogue_bytes(*, surface_paths: tuple[str, ...] = (), volume_paths: tuple[str, ...] = (),
                    sample: str = SAMPLE) -> bytes:
    """`metadata.json` as a bucket object, for tests that run the CLI."""
    return json.dumps(
        catalogue(surface_paths=surface_paths, volume_paths=volume_paths, sample=sample)).encode()


def catalogue(*, surface_paths: tuple[str, ...] = (), volume_paths: tuple[str, ...] = (),
              sample: str = SAMPLE) -> dict:
    """A `metadata.json` shaped like the real one, holding only the read fields."""
    segments = {
        f"segment{index}": {"data": [{"type": "tifxyz-flattened", "origins": [{"path": path}]}]}
        for index, path in enumerate(surface_paths)
    }
    volumes = {
        f"volume{index}": {"data": [{"type": "ome-zarr", "origins": [{"path": path}]}]}
        for index, path in enumerate(volume_paths)
    }
    return {"samples": {sample: {"volumes": volumes, "segments": segments}}}


class FakeStore:
    def __init__(self, *, objects: dict[str, bytes] | None = None,
                 folders: dict[str, tuple[str, ...]] | None = None) -> None:
        self.objects = dict(objects or {})
        self.folders_by_prefix = dict(folders or {})
        self.reads: list[str] = []

    def read(self, key: str) -> bytes:
        self.reads.append(key)
        if key not in self.objects:
            raise checker.BucketError(f"missing {key}")
        return self.objects[key]

    def folders(self, prefix: str) -> tuple[str, ...]:
        return tuple(self.folders_by_prefix.get(prefix, ()))


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def read(self) -> bytes:
        return self.body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


def listing(*prefixes: str, token: str | None = None) -> bytes:
    """A list-objects-v2 page with the given common prefixes."""
    folders = "".join(
        f"<CommonPrefixes><Prefix>{prefix}</Prefix></CommonPrefixes>" for prefix in prefixes)
    next_token = f"<NextContinuationToken>{token}</NextContinuationToken>" if token else ""
    return (
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"{folders}{next_token}</ListBucketResult>"
    ).encode()


@pytest.mark.parametrize(("path", "expected"), [
    (f"{SURFACE_DIR}/1.129um-0.22m-59keV-volume-20260323082859-L1-t2.zarr/",
     checker.SurfaceName(1.129, 1)),
    (f"{SURFACE_DIR}/2.258um-0.22m-59keV-volume-20260323082859.zarr/",
     checker.SurfaceName(2.258, 0)),
    (f"{SURFACE_DIR}/4.516um-x-volume-1-L2-t2.zarr/", checker.SurfaceName(4.516, 2)),
    (f"{SURFACE_DIR}/4.516um-x-volume-1-L10.zarr/", checker.SurfaceName(4.516, 10)),
])
def test_parse_surface_name_reads_pixel_size_and_level(path, expected):
    assert checker.parse_surface_name(path) == expected


@pytest.mark.parametrize("path", [
    "PHerc1667/segments/s/surface-volumes/1.129um-x.zarr/",
    "PHerc1667/segments/s/surface-volumes/1.129um-x-volume-1.vcd3d.zarr/",
    "PHerc1667/segments/s/mesh/intermediate/tifxyz_flattened/",
])
def test_parse_surface_name_ignores_other_folders(path):
    assert checker.parse_surface_name(path) is None


def test_orphan_volume_folder_is_reported():
    kept = f"{ORPHAN_SAMPLE}/volumes/20250821110041-0.550um-masked.zarr/"
    orphan = f"{ORPHAN_SAMPLE}/volumes/20250821110041-0.500um-masked.zarr/"
    document = catalogue(sample=ORPHAN_SAMPLE, volume_paths=(kept,))
    store = FakeStore(folders={f"{ORPHAN_SAMPLE}/volumes/": (kept, orphan)})

    findings = checker.check_orphans(document, store)

    assert [finding.as_dict() for finding in findings] == [{
        "check": "orphan", "subject": orphan,
        "detail": "no metadata.json data entry points at this volume folder",
    }]


def test_referenced_volume_folder_is_not_reported():
    kept = f"{ORPHAN_SAMPLE}/volumes/20250821110041-0.550um-masked.zarr/"
    document = catalogue(sample=ORPHAN_SAMPLE, volume_paths=(kept,))
    store = FakeStore(folders={f"{ORPHAN_SAMPLE}/volumes/": (kept,)})

    assert checker.check_orphans(document, store) == []


def test_orphan_check_accepts_a_relative_origin_path():
    folder = f"{ORPHAN_SAMPLE}/volumes/20250821110041-0.550um-masked.zarr/"
    document = catalogue(
        sample=ORPHAN_SAMPLE, volume_paths=("volumes/20250821110041-0.550um-masked.zarr/",))
    store = FakeStore(folders={f"{ORPHAN_SAMPLE}/volumes/": (folder,)})

    assert checker.check_orphans(document, store) == []


def test_orphan_folder_catalogued_only_under_another_sample_is_reported():
    folder = f"{ORPHAN_SAMPLE}/volumes/20250821110041-0.550um-masked.zarr/"
    document = catalogue(sample=ORPHAN_SAMPLE)
    other = catalogue(sample="PHerc0999", volume_paths=(folder,))
    document["samples"]["PHerc0999"] = other["samples"]["PHerc0999"]
    store = FakeStore(folders={f"{ORPHAN_SAMPLE}/volumes/": (folder,)})

    findings = checker.check_orphans(document, store)

    assert [finding.subject for finding in findings] == [folder]


def test_another_samples_full_key_does_not_cover_a_folder_here():
    folder = f"{ORPHAN_SAMPLE}/volumes/v.zarr/"
    foreign = f"{SAMPLE}/volumes/v.zarr/"
    # Both samples are in the catalogue, so `foreign` is read as the key it is.
    document = catalogue(sample=ORPHAN_SAMPLE, volume_paths=(foreign,))
    document["samples"][SAMPLE] = catalogue(sample=SAMPLE)["samples"][SAMPLE]
    store = FakeStore(folders={f"{ORPHAN_SAMPLE}/volumes/": (folder,)})

    findings = checker.check_orphans(document, store)

    assert [finding.subject for finding in findings] == [folder]


def test_a_url_origin_is_matched_by_its_key():
    name = f"{ORPHAN_SAMPLE}/volumes/20250821110041-0.550um-masked.zarr/"
    document = catalogue(
        sample=ORPHAN_SAMPLE,
        volume_paths=(f"{checker.DEFAULT_BUCKET}/{name}",),
    )
    store = FakeStore(folders={f"{ORPHAN_SAMPLE}/volumes/": (name,)})

    assert checker.check_orphans(document, store) == []


def test_a_url_under_an_uncatalogued_sample_covers_only_its_own_key():
    folder = f"{ORPHAN_SAMPLE}/volumes/v.zarr/"
    # PHerc0999 has no catalogue entry, so it cannot be recognised as a sample name;
    # the URL's path is still a bucket key and must not become `PHerc0500P2/PHerc0999/...`.
    document = catalogue(
        sample=ORPHAN_SAMPLE,
        volume_paths=(f"{checker.DEFAULT_BUCKET}/PHerc0999/volumes/v.zarr/",),
    )
    store = FakeStore(folders={f"{ORPHAN_SAMPLE}/volumes/": (folder,)})

    findings = checker.check_orphans(document, store)

    assert [finding.subject for finding in findings] == [folder]


def test_a_url_under_an_uncatalogued_sample_is_audited_at_its_key():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/".replace(SAMPLE, "PHerc0999", 1)
    document = catalogue(surface_paths=(f"s3://vesuvius-challenge-open-data/{path}",))
    store = FakeStore(objects={path + ".zattrs": attrs(4.516, source_group=1)})

    findings, coverage = checker.check_surface_volumes(document, store)

    assert [finding.check for finding in findings] == ["scale"]
    assert (coverage["scale"].total, coverage["scale"].checked) == (1, 1)
    assert store.reads == [path + ".zattrs"]


def _roots(document: dict, sample: str, group: str = "volumes") -> list:
    records = document["samples"][sample][group]
    return records[next(iter(records))]["data"][0]["origins"][0]


def test_an_origin_with_only_a_private_root_does_not_cover_a_folder_here():
    folder = f"{ORPHAN_SAMPLE}/volumes/20250821110041-0.550um-masked.zarr/"
    document = catalogue(sample=ORPHAN_SAMPLE, volume_paths=(folder,))
    _roots(document, ORPHAN_SAMPLE)["access_roots"] = [
        {"type": "s3", "url": "s3://vesuvius-challenge-open-data", "usage": "private-s3"}]
    store = FakeStore(folders={f"{ORPHAN_SAMPLE}/volumes/": (folder,)})

    findings = checker.check_orphans(document, store)

    assert [finding.subject for finding in findings] == [folder]


def test_an_origin_with_a_public_root_still_covers_its_folder():
    folder = f"{ORPHAN_SAMPLE}/volumes/20250821110041-0.550um-masked.zarr/"
    document = catalogue(sample=ORPHAN_SAMPLE, volume_paths=(folder,))
    _roots(document, ORPHAN_SAMPLE)["access_roots"] = [
        {"type": "s3", "url": "s3://private-root", "usage": "internal"},
        {"type": "s3", "url": "s3://vesuvius-challenge-open-data", "usage": "public-read"},
    ]
    store = FakeStore(folders={f"{ORPHAN_SAMPLE}/volumes/": (folder,)})

    assert checker.check_orphans(document, store) == []


def test_a_path_style_bucket_url_matches_s3_roots():
    folder = f"{ORPHAN_SAMPLE}/volumes/v.zarr/"
    document = catalogue(sample=ORPHAN_SAMPLE, volume_paths=(folder,))
    _roots(document, ORPHAN_SAMPLE)["access_roots"] = [
        {"type": "s3", "url": "s3://vesuvius-challenge-open-data", "usage": "public-read"}]
    store = FakeStore(folders={f"{ORPHAN_SAMPLE}/volumes/": (folder,)})
    bucket = "https://s3.us-east-1.amazonaws.com/vesuvius-challenge-open-data"

    assert checker.check_orphans(document, store, bucket=bucket) == []


def test_an_origin_on_the_canonical_channel_covers_no_folder_here():
    folder = f"{ORPHAN_SAMPLE}/volumes/v.zarr/"
    surface = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    canonical = [{"type": "https", "url": "https://data.aws.ash2txt.org", "usage": "public-read"}]
    document = catalogue(sample=ORPHAN_SAMPLE, volume_paths=(f"samples/{folder}",))
    _roots(document, ORPHAN_SAMPLE)["access_roots"] = canonical
    segments = catalogue(surface_paths=(f"samples/{surface}",))
    _roots(segments, SAMPLE, "segments")["access_roots"] = canonical
    store = FakeStore(folders={f"{ORPHAN_SAMPLE}/volumes/": (folder,)})

    assert [finding.subject for finding in checker.check_orphans(document, store)] == [folder]
    assert checker.surface_volume_paths(segments) == ()


def test_in_plane_scale_that_matches_the_folder_name_is_clean():
    path = f"{SURFACE_DIR}/1.129um-0.22m-59keV-volume-20260323082859-L1-t2.zarr/"
    store = FakeStore(objects={
        "metadata.json": catalogue_bytes(surface_paths=(path,)),
        path + ".zattrs": attrs(2.258, source_group=1),
    })

    findings, coverage = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert findings == []
    assert coverage == {"scale": checker.Coverage(1, 1), "level": checker.Coverage(1, 1)}


def test_doubled_in_plane_scale_is_reported():
    path = f"{SURFACE_DIR}/1.129um-0.22m-59keV-volume-20260323082859-L1-t2.zarr/"
    store = FakeStore(objects={path + ".zattrs": attrs(4.516, source_group=1)})

    findings, _ = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert [(finding.check, finding.subject) for finding in findings] == [("scale", path)]
    assert findings[0].detail == "declared 4.516 um, folder name implies 2.258 um (1.129 um x 2^1)"


def test_z_spacing_is_not_read_as_the_pixel_size():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(objects={path + ".zattrs": attrs(2.258, z_scale=4.516, slice_step=2.0)})

    findings, _ = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert findings == []


def test_nanometer_scale_is_compared_in_micrometres():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(objects={path + ".zattrs": attrs(2258.0, unit="nanometer")})

    findings, _ = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert findings == []


def test_unknown_unit_is_reported_instead_of_compared():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(objects={path + ".zattrs": attrs(2.258, unit="furlong")})

    findings, _ = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert [(finding.check, finding.detail) for finding in findings] == [
        ("scale",
         "declared 2.258 with unit 'furlong', which cannot be compared with the folder name")]


def test_scale_tolerance_allows_a_folder_name_rounded_to_three_decimals():
    path = f"{SURFACE_DIR}/7.91um-x-volume-1.zarr/"
    store = FakeStore(objects={path + ".zattrs": attrs(7.9105)})

    findings, _ = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert findings == []


def test_unitless_relative_pyramid_is_accepted():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(objects={path + ".zattrs": attrs(1.0, unit=None)})

    findings, coverage = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert findings == []
    assert coverage["scale"] == checker.Coverage(1, 1)


def test_unitless_absolute_scale_is_reported():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(objects={path + ".zattrs": attrs(4.516, unit=None)})

    findings, _ = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert [(finding.check, finding.subject) for finding in findings] == [("scale", path)]
    assert "no axis unit" in findings[0].detail


def test_source_group_disagreeing_with_the_name_is_reported():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(objects={path + ".zattrs": attrs(2.258, source_group=2)})

    findings, _ = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert [(finding.check, finding.detail) for finding in findings] == [
        ("level", "source_group is 2 but the folder name says -L1")]


def test_boolean_source_group_is_ignored():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(objects={path + ".zattrs": attrs(2.258, source_group=True)})

    findings, _ = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert findings == []


def test_level_is_compared_when_the_scale_metadata_is_absent():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(objects={
        path + ".zattrs": attrs(2.258, source_group=2, multiscales=False)})

    findings, coverage = checker.check_surface_volumes(
        catalogue(surface_paths=(path,)), store, checks=("level",))

    assert [(finding.check, finding.detail) for finding in findings] == [
        ("level", "source_group is 2 but the folder name says -L1")]
    assert coverage == {"level": checker.Coverage(1, 1)}


def test_level_check_reports_without_scale_metadata_on_the_command_line(capsys):
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(objects={
        "metadata.json": catalogue_bytes(surface_paths=(path,)),
        path + ".zattrs": attrs(2.258, source_group=2, multiscales=False),
    })

    assert checker.main(["--check", "level"], store=store) == 1

    assert "-L1" in capsys.readouterr().out


def test_level_is_compared_when_the_scale_cannot_be_read():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    broken = attrs(2.258, source_group=2)
    broken = json.dumps({**json.loads(broken), "multiscales": "not a list"}).encode()
    store = FakeStore(objects={path + ".zattrs": broken})

    findings, coverage = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert [(finding.check, finding.subject) for finding in findings] == [("level", path)]
    assert coverage["level"].checked == 1
    assert coverage["scale"].skipped_paths == (path,)


def test_a_volume_with_nothing_to_compare_is_skipped():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(objects={
        path + ".zattrs": attrs(2.258, multiscales=False)})

    findings, coverage = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    assert findings == []
    assert coverage == {
        "scale": checker.Coverage(1, 0, (path,)), "level": checker.Coverage(1, 0, (path,))}


def test_unreadable_attributes_are_skipped_not_reported():
    present = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    missing = f"{SURFACE_DIR}/1.129um-x-volume-2-L1.zarr/"
    broken = f"{SURFACE_DIR}/1.129um-x-volume-3-L1.zarr/"
    store = FakeStore(objects={
        present + ".zattrs": attrs(2.258),
        broken + ".zattrs": b"{not json",
    })
    document = catalogue(surface_paths=(present, missing, broken))

    findings, coverage = checker.check_surface_volumes(document, store)

    assert findings == []
    assert (coverage["scale"].total, coverage["scale"].checked) == (3, 1)
    assert set(coverage["scale"].skipped_paths) == {missing, broken}
    assert sorted(store.reads) == sorted(path + ".zattrs" for path in (present, missing, broken))


def test_only_the_requested_check_runs(capsys):
    kept = f"{ORPHAN_SAMPLE}/volumes/20250821110041-0.550um-masked.zarr/"
    store = FakeStore(
        objects={"metadata.json": catalogue_bytes(volume_paths=(kept,), sample=ORPHAN_SAMPLE)},
        folders={f"{ORPHAN_SAMPLE}/volumes/": (kept,)},
    )

    assert checker.main(["--check", "orphan"], store=store) == 0

    assert store.reads == ["metadata.json"]
    assert capsys.readouterr().out.endswith("0 finding(s)\n")


def test_orphan_check_does_not_read_surface_attributes():
    surface = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    kept = f"{SAMPLE}/volumes/20250821110041-0.550um-masked.zarr/"
    store = FakeStore(
        objects={"metadata.json": catalogue_bytes(
            surface_paths=(surface,), volume_paths=(kept,))},
        folders={f"{SAMPLE}/volumes/": (kept,)},
    )

    assert checker.main(["--check", "orphan"], store=store) == 0

    assert store.reads == ["metadata.json"]


def test_level_check_alone_ignores_a_scale_mismatch(capsys):
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(
        objects={"metadata.json": catalogue_bytes(surface_paths=(path,)),
                 path + ".zattrs": attrs(4.516, source_group=1)})

    assert checker.main(["--check", "level"], store=store) == 0
    assert "0 finding(s)" in capsys.readouterr().out


def test_scale_check_alone_ignores_a_level_mismatch(capsys):
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(
        objects={"metadata.json": catalogue_bytes(surface_paths=(path,)),
                 path + ".zattrs": attrs(2.258, source_group=2)})

    assert checker.main(["--check", "scale"], store=store) == 0
    assert "0 finding(s)" in capsys.readouterr().out


def test_audit_sorts_findings_from_every_check():
    surface = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    kept = f"{SAMPLE}/volumes/20250821110041-0.550um-masked.zarr/"
    orphan = f"{SAMPLE}/volumes/20250821110041-0.500um-masked.zarr/"
    document = catalogue(surface_paths=(surface,), volume_paths=(kept,))
    store = FakeStore(
        objects={surface + ".zattrs": attrs(4.516, source_group=2)},
        folders={f"{SAMPLE}/volumes/": (kept, orphan)},
    )

    report = checker.audit(document, store)

    assert [(finding.check, finding.subject) for finding in report.findings] == [
        ("level", surface), ("orphan", orphan), ("scale", surface)]


def test_local_catalogue_file_is_read(tmp_path, capsys):
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(catalogue()))
    store = FakeStore(folders={f"{SAMPLE}/volumes/": ()})

    assert checker.main(["--catalog", str(path), "--check", "orphan", "--json"], store=store) == 0

    assert json.loads(capsys.readouterr().out)["findings"] == []
    assert store.reads == []


def test_default_catalogue_does_not_pick_up_a_local_file(tmp_path, monkeypatch, capsys):
    (tmp_path / "metadata.json").write_text(json.dumps(catalogue()))
    monkeypatch.chdir(tmp_path)
    store = FakeStore(
        objects={"metadata.json": catalogue_bytes()},
        folders={f"{SAMPLE}/volumes/": ()},
    )

    assert checker.main(["--check", "orphan", "--json"], store=store) == 0

    assert store.reads == ["metadata.json"]
    assert json.loads(capsys.readouterr().out)["surface_volumes"] == {}


def test_a_truncated_local_catalogue_exits_two(tmp_path, capsys):
    path = tmp_path / "metadata.json"
    path.write_bytes(gzip.compress(json.dumps(catalogue()).encode())[:20])

    assert checker.main(["--catalog", str(path)], store=FakeStore()) == 2

    assert "cannot read the catalogue" in capsys.readouterr().err


def test_non_surface_origins_are_not_audited():
    document = catalogue(
        surface_paths=(f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/",),
        volume_paths=(f"{SAMPLE}/volumes/1.129um-masked.zarr/",),
    )
    document["samples"][SAMPLE]["segments"]["segment0"]["data"].append({
        "type": "surface-prediction-zarr",
        "origins": [{"path": f"{SAMPLE}/representations/predictions/surfaces/x.zarr/"}],
    })

    assert checker.surface_volume_paths(document) == (f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/",)


def test_catalogue_that_is_not_a_catalogue_exits_two(capsys):
    store = FakeStore(objects={"metadata.json": b'{"models": {}}'})

    assert checker.main([], store=store) == 2

    assert "is not a Vesuvius catalogue" in capsys.readouterr().err


def test_transient_bucket_failure_stops_the_run_instead_of_skipping(capsys):
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"

    class FlakyStore(FakeStore):
        def read(self, key: str) -> bytes:
            if key.endswith(".zattrs"):
                raise checker.TransientBucketError(f"reset while reading {key}")
            return super().read(key)

    store = FlakyStore(objects={"metadata.json": catalogue_bytes(surface_paths=(path,))})

    assert checker.main([], store=store) == 2

    assert "bucket request failed" in capsys.readouterr().err


def test_a_run_that_checked_nothing_exits_two(capsys):
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    store = FakeStore(objects={"metadata.json": catalogue_bytes(surface_paths=(path,))})

    assert checker.main([], store=store) == 2

    captured = capsys.readouterr()
    assert "scale: 0/1 surface volumes checked, 1 skipped" in captured.err
    assert "no surface volume could be compared" in captured.err


def test_a_check_with_no_surface_volume_to_compare_exits_two(capsys):
    store = FakeStore(objects={"metadata.json": catalogue_bytes()})

    assert checker.main(["--check", "scale", "--json"], store=store) == 2

    assert json.loads(capsys.readouterr().out)["surface_volumes"] == {
        "scale": {"total": 0, "checked": 0, "skipped": 0, "skipped_paths": []}}


def test_http_store_follows_continuation_tokens(monkeypatch):
    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        token = (query.get("continuation-token") or [None])[0]
        if token is None:
            return FakeResponse(listing("a/", token="t1"))
        return FakeResponse(listing("b/"))

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)

    assert checker.HttpStore().folders("x/") == ("a/", "b/")


def test_http_store_does_not_retry_a_client_error(monkeypatch):
    calls = []

    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(checker.BucketError) as caught:
        checker.HttpStore().read("missing.zattrs")

    assert not isinstance(caught.value, checker.TransientBucketError)
    assert len(calls) == 1


def test_http_store_retries_server_errors(monkeypatch):
    calls = []
    sleeps = []

    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        calls.append(url)
        raise urllib.error.HTTPError(url, 503, "Slow Down", {}, None)

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(checker.time, "sleep", sleeps.append)

    with pytest.raises(checker.TransientBucketError):
        checker.HttpStore(attempts=3).read("key")

    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]


def test_http_store_retries_a_throttled_request(monkeypatch):
    calls = []
    sleeps = []

    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        calls.append(url)
        raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(checker.time, "sleep", sleeps.append)

    with pytest.raises(checker.TransientBucketError):
        checker.HttpStore(attempts=2).read("key")

    assert len(calls) == 2


def test_a_non_object_transformation_is_unreadable_metadata():
    path = f"{SURFACE_DIR}/1.129um-x-volume-1-L1.zarr/"
    payload = json.loads(attrs(2.258, source_group=1))
    payload["multiscales"][0]["datasets"][0]["coordinateTransformations"] = [None]
    store = FakeStore(objects={path + ".zattrs": json.dumps(payload).encode()})

    findings, coverage = checker.check_surface_volumes(catalogue(surface_paths=(path,)), store)

    # The scale cannot be read from that entry, so only the level is compared.
    assert findings == []
    assert (coverage["scale"].checked, coverage["level"].checked) == (0, 1)
    assert checker.declared_scale(payload) is None


@pytest.mark.parametrize("axes", [{"z": {}, "y": {}, "x": {}}, {"x": {}}, {}])
def test_object_shaped_axes_are_unreadable_metadata(axes):
    payload = json.loads(attrs(1.0, unit=None))
    payload["multiscales"][0]["axes"] = axes

    assert checker.declared_scale(payload) is None


def test_http_store_decompresses_a_gzip_body(monkeypatch):
    body = gzip.compress(b'{"a": 1}')
    monkeypatch.setattr(
        checker.urllib.request, "urlopen",
        lambda url, timeout=None: FakeResponse(body))

    assert checker.HttpStore().read("x") == b'{"a": 1}'


def test_a_corrupt_deflate_stream_is_unreadable_metadata(monkeypatch):
    body = b"\x1f\x8b" + b"garbage that is not a deflate stream"
    monkeypatch.setattr(
        checker.urllib.request, "urlopen",
        lambda url, timeout=None: FakeResponse(body))

    with pytest.raises(checker.BucketError) as caught:
        checker.HttpStore().read("x.zattrs")

    assert not isinstance(caught.value, checker.TransientBucketError)


def test_a_short_read_is_transient(monkeypatch):
    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        raise http.client.IncompleteRead(b"")

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(checker.time, "sleep", lambda seconds: None)

    with pytest.raises(checker.TransientBucketError):
        checker.HttpStore(attempts=2).read("key")
