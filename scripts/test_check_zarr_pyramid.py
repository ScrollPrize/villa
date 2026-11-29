"""Offline tests for `check_zarr_pyramid.py`: fixture pyramids in a fake store."""

from __future__ import annotations

import gzip
import importlib.util
import json
import urllib.error
import urllib.parse

import check_zarr_pyramid as checker
import pytest

# The store of issue #2092: level 5 has no z chunk 2 although level 4 stores
# surface in the last two slices of chunk 4.
ISSUE_2092 = "PHerc1299/representations/predictions/surfaces/20260309130042-surface-m7-L2.zarr"
needs_numpy = pytest.mark.skipif(
    importlib.util.find_spec("numpy") is None, reason="--verify decodes chunks with numpy")
needs_numcodecs = pytest.mark.skipif(
    importlib.util.find_spec("numcodecs") is None,
    reason="--verify reverses a filter chain with numcodecs")
RENDER_ROOT = "PHerc1667/segments/20240304141531-w013/surface-volumes/1.129um-volume-1-L1.zarr"


def zarray(
    shape: tuple[int, ...], chunks: tuple[int, ...], *, fill_value: int = 0,
    filters: list[dict[str, object]] | None = None, separator: str = "/",
) -> bytes:
    """A Zarr v2 array header, shaped the way `vc_render_tifxyz` writes it."""
    return json.dumps({
        "zarr_format": 2,
        "shape": list(shape),
        "chunks": list(chunks),
        "dtype": "|u1",
        "compressor": None,
        "fill_value": fill_value,
        "order": "C",
        "filters": filters,
        "dimension_separator": separator,
    }).encode()


def zattrs(paths: list[str], *, factors: tuple[float, float, float] = (1.0, 2.0, 2.0)) -> bytes:
    """The group's `.zattrs`, declaring one multiscale dataset per level."""
    datasets = []
    factor = [1.0, 1.0, 1.0]
    for path in paths:
        datasets.append({
            "path": path,
            "coordinateTransformations": [
                {"type": "scale", "scale": [4.516 * value for value in factor]}],
        })
        factor = [value * step for value, step in zip(factor, factors, strict=True)]
    return json.dumps({"multiscales": [{
        "version": "0.4",
        "name": "render",
        "axes": [{"name": "z", "type": "space"}, {"name": "y", "type": "space"},
                 {"name": "x", "type": "space"}],
        "datasets": datasets,
    }]}).encode()


class FakeStore:
    def __init__(self, *, objects: dict[str, bytes] | None = None) -> None:
        self.objects = dict(objects or {})
        self.reads: list[str] = []
        self.listings: list[tuple[str, int | None]] = []

    def read(self, key: str) -> bytes:
        self.reads.append(key)
        if key not in self.objects:
            raise checker.StoreError(f"missing {key}")
        return self.objects[key]

    def children(self, prefix: str) -> tuple[str, ...]:
        found = set()
        for key in self.objects:
            if not key.startswith(prefix):
                continue
            head = key[len(prefix):].split("/", 1)[0]
            if head and "/" in key[len(prefix):]:
                found.add(prefix + head + "/")
        return tuple(sorted(found))

    def keys(self, prefix: str, limit: int | None = None) -> tuple[str, ...]:
        self.listings.append((prefix, limit))
        found = tuple(sorted(key for key in self.objects if key.startswith(prefix)))
        return found if limit is None else found[:limit]


def build(
    objects: dict[str, bytes], root: str, levels: list[tuple[tuple[int, ...], tuple[int, ...],
                                                              list[tuple[int, ...]]]],
    *, paths: list[str] | None = None, attrs: bytes | None = None,
    separators: tuple[str, ...] | None = None,
) -> dict[str, bytes]:
    """A pyramid: one `.zarray` and the given chunk keys per level."""
    names = paths or [str(index) for index in range(len(levels))]
    objects[checker.join_key(root, ".zattrs")] = attrs if attrs is not None else zattrs(names)
    for index, (path, (shape, chunks, indices)) in enumerate(
            zip(names, levels, strict=True)):
        separator = separators[index] if separators else "/"
        objects[checker.join_key(root, path, ".zarray")] = zarray(
            shape, chunks, separator=separator)
        for chunk in indices:
            key = separator.join(str(value) for value in chunk)
            objects[checker.join_key(root, path, key)] = b"chunk"
    return objects


def last_two_slices_store() -> FakeStore:
    """Issue #2092: level 4 stores chunks 4/0/0 and 4/1/0, level 5 stops at z = 1."""
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [(4, 0, 0), (4, 1, 0)]),
        ((385, 161, 161), (192, 192, 192), [(0, 0, 0), (1, 0, 0)]),
    ])
    return FakeStore(objects=objects)


def test_issue_2092_gap_is_reported_at_the_coarse_chunk():
    result = checker.audit_pyramid(last_two_slices_store(), ISSUE_2092)

    assert [finding.check for finding in result.findings] == ["gap"]
    finding = result.findings[0]
    assert finding.subject == f"{ISSUE_2092}/1/2/0/0"
    assert "level 1 stores no chunk here" in finding.detail
    assert "2 below it (0/4/0/0, 0/4/1/0)" in finding.detail
    assert result.levels == 2
    assert result.chunks == 4


def test_the_missing_chunk_is_named_once_for_every_child_under_it():
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [
            (4, z, x) for z in range(2) for x in range(2)]),
        ((385, 161, 161), (192, 192, 192), [(0, 0, 0), (1, 0, 0)]),
    ])

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092)

    assert len(result.findings) == 1
    assert "4 below it" in result.findings[0].detail
    assert "and 2 more" in result.findings[0].detail


def test_a_complete_pyramid_reports_nothing():
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [(4, 0, 0), (4, 1, 0)]),
        ((385, 161, 161), (192, 192, 192), [(0, 0, 0), (1, 0, 0), (2, 0, 0)]),
    ])

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092)

    assert result.findings == []
    assert result.skipped is None


def test_z_is_not_downgraded_when_the_render_leaves_it_alone():
    # vc_render_tifxyz reduces y and x only: z stays 116 at every level.
    objects = build({}, RENDER_ROOT, [
        ((116, 1024, 1024), (116, 128, 128), [(0, 7, 7)]),
        ((116, 512, 512), (116, 128, 128), [(0, 3, 3)]),
    ])

    result = checker.audit_pyramid(FakeStore(objects=objects), RENDER_ROOT)

    assert result.findings == []


def test_z_is_kept_when_only_y_and_x_are_reduced():
    # The same render with the coarse chunk of the last y/x block absent: the
    # parent differs in y and x but not in z.
    objects = build({}, RENDER_ROOT, [
        ((116, 1024, 1024), (116, 128, 128), [(0, 7, 7)]),
        ((116, 512, 512), (116, 128, 128), [(0, 0, 3)]),
    ])

    result = checker.audit_pyramid(FakeStore(objects=objects), RENDER_ROOT)

    assert [finding.subject for finding in result.findings] == [f"{RENDER_ROOT}/1/0/3/3"]


def test_z_halving_uses_the_shape_ratio():
    # Writers that halve z as well map z = 4 to z = 2, which is #2092.
    store = last_two_slices_store()

    checker.audit_pyramid(store, ISSUE_2092)

    assert f"{ISSUE_2092}/1/2/0/0" in [finding.subject for finding in
                                       checker.audit_pyramid(store, ISSUE_2092).findings]


def test_a_pyramid_with_no_chunks_at_all_is_reported_as_empty():
    objects = build({}, "PHerc0814/segments/s/surface-volumes/1.129um-volume-1-L1.zarr", [
        ((116, 1940, 4620), (116, 128, 128), []),
        ((116, 970, 2310), (116, 128, 128), []),
        ((116, 485, 1155), (116, 128, 128), []),
    ])
    root = "PHerc0814/segments/s/surface-volumes/1.129um-volume-1-L1.zarr"

    result = checker.audit_pyramid(FakeStore(objects=objects), root)

    assert [finding.check for finding in result.findings] == ["empty"]
    assert "none of its 3 levels stores a chunk" in result.findings[0].detail


def test_an_empty_level_beside_a_stored_one_is_not_reported():
    # A sparse pyramid legitimately leaves a level with no chunk where its
    # values round down to the fill value; only a wholly empty store is a defect.
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [(0, 3, 3)]),
        ((385, 161, 161), (192, 192, 192), []),
    ])

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092)

    assert result.findings == []
    assert result.chunks == 1


def test_the_empty_check_alone_does_not_need_a_level_pair():
    store = last_two_slices_store()

    result = checker.audit_pyramid(store, ISSUE_2092, checks=("empty",))

    assert result.findings == []
    assert result.compared == 0
    assert result.skipped is None


def test_empty_is_not_reported_when_the_check_is_off():
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), []),
        ((385, 161, 161), (192, 192, 192), []),
    ])

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092, checks=("gap",))

    assert result.findings == []


def test_levels_fall_back_to_integer_folders_without_multiscales():
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [(4, 0, 0)]),
        ((385, 161, 161), (192, 192, 192), []),
    ])
    del objects[checker.join_key(ISSUE_2092, ".zattrs")]
    objects[checker.join_key(ISSUE_2092, "notes")] = b"not a level"

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092)

    assert [finding.subject for finding in result.findings] == [f"{ISSUE_2092}/1/2/0/0"]
    assert result.levels == 2


def test_multiscales_paths_are_kept_in_their_declared_order():
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [(4, 0, 0)]),
        ((385, 161, 161), (192, 192, 192), []),
    ], paths=["fine", "coarse"], attrs=zattrs(["fine", "coarse"]))

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092)

    assert [finding.subject for finding in result.findings] == [f"{ISSUE_2092}/coarse/2/0/0"]


def test_chunk_keys_with_a_dot_separator_are_read():
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [(4, 0, 0)]),
        ((385, 161, 161), (192, 192, 192), [(0, 0, 0)]),
    ])
    del objects[checker.join_key(ISSUE_2092, "0", "4/0/0")]
    objects[checker.join_key(ISSUE_2092, "0", "4.0.0")] = b"chunk"

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092)

    assert [finding.subject for finding in result.findings] == [f"{ISSUE_2092}/1/2/0/0"]


def test_levels_that_are_not_one_pyramid_step_apart_are_not_compared():
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [(4, 0, 0)]),
        ((300, 161, 161), (192, 192, 192), []),
    ])

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092)

    assert result.findings == []
    assert result.compared == 0
    assert result.skipped == "no two adjacent levels are one pyramid step apart"


def small_pyramid(child_payload: bytes) -> FakeStore:
    """Two levels of 4x4x4 chunks: one stored child under a missing parent."""
    objects = build({}, ISSUE_2092, [
        ((8, 8, 8), (4, 4, 4), [(1, 0, 0)]),
        ((4, 4, 4), (4, 4, 4), []),
    ])
    objects[checker.join_key(ISSUE_2092, "0", "1/0/0")] = child_payload
    return FakeStore(objects=objects)


@needs_numpy
def test_verify_reports_a_gap_whose_finer_chunk_holds_data():
    payload = bytes([255]) + bytes(63)
    store = small_pyramid(payload)

    result = checker.audit_pyramid(store, ISSUE_2092, verify=True)

    assert [finding.subject for finding in result.findings] == [f"{ISSUE_2092}/1/0/0/0"]
    assert "0/1/0/0 holds 1 non-fill voxels under it" in result.findings[0].detail
    assert result.explained == 0


@needs_numpy
def test_verify_explains_a_gap_whose_finer_chunk_is_all_fill_value():
    store = small_pyramid(bytes(64))

    result = checker.audit_pyramid(store, ISSUE_2092, verify=True)

    assert result.findings == []
    assert result.explained == 1
    assert result.skipped is None


@needs_numpy
def test_verify_reads_the_next_child_when_the_first_is_empty():
    objects = build({}, ISSUE_2092, [
        ((8, 8, 8), (4, 4, 4), [(0, 0, 0), (1, 0, 0)]),
        ((4, 4, 4), (4, 4, 4), []),
    ])
    objects[checker.join_key(ISSUE_2092, "0", "0/0/0")] = bytes(64)
    objects[checker.join_key(ISSUE_2092, "0", "1/0/0")] = bytes([255]) + bytes(63)
    store = FakeStore(objects=objects)

    result = checker.audit_pyramid(store, ISSUE_2092, verify=True)

    assert len(result.findings) == 1
    assert result.explained == 0


@needs_numpy
def test_cli_verify_prints_how_many_candidates_it_explained(capsys):
    store = small_pyramid(bytes(64))

    assert checker.main([ISSUE_2092, "--verify"], store=store) == 0

    captured = capsys.readouterr()
    assert "0 finding(s)" in captured.out
    assert "1 candidate gaps explained" in captured.err


def test_a_pyramid_without_a_readable_header_is_skipped():
    result = checker.audit_pyramid(FakeStore(), ISSUE_2092)

    assert result.skipped == "no Zarr v2 level with a readable .zarray"
    assert result.findings == []


def test_a_level_over_the_listing_limit_leaves_its_pairs_unchecked():
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [(0, 0, 0), (0, 0, 1), (0, 0, 2)]),
        ((385, 161, 161), (192, 192, 192), [(0, 0, 0)]),
    ])
    store = FakeStore(objects=objects)

    result = checker.audit_pyramid(store, ISSUE_2092, max_chunks=2)

    assert result.unlisted == ("0",)
    assert result.compared == 0
    assert result.findings == []
    assert result.skipped == "no two levels were listed within 2 objects (raise --max-chunks)"


def test_a_dense_fine_level_still_lets_the_coarse_pairs_be_checked():
    # Level 0 over the budget must not hide the gap between levels 1 and 2.
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [(0, 0, 0), (0, 0, 1), (0, 0, 2)]),
        ((385, 161, 161), (192, 192, 192), [(2, 0, 0)]),
        ((193, 81, 81), (192, 192, 192), [(0, 0, 0)]),
    ])
    store = FakeStore(objects=objects)

    result = checker.audit_pyramid(store, ISSUE_2092, max_chunks=3)

    assert result.unlisted == ("0",)
    assert result.compared == 1
    assert [finding.subject for finding in result.findings] == [f"{ISSUE_2092}/2/1/0/0"]
    assert result.skipped is None


def test_a_sweep_finds_every_zarr_folder_below_a_key():
    objects = build({}, "PHerc0139/representations/predictions/surfaces/a.zarr", [
        ((100, 100, 100), (64, 64, 64), [])])
    build(objects, "PHerc0139/representations/predictions/surfaces/nested/b.zarr", [
        ((100, 100, 100), (64, 64, 64), [])])
    objects["PHerc0139/representations/predictions/surfaces/a.normal-grids/x.dat"] = b"x"
    store = FakeStore(objects=objects)

    report = checker.audit(
        [checker.Location(store, "PHerc0139/representations/predictions/surfaces")])

    assert [result.root for result in report.results] == [
        "PHerc0139/representations/predictions/surfaces/a.zarr",
        "PHerc0139/representations/predictions/surfaces/nested/b.zarr",
    ]
    assert report.checked == 2


def test_cli_reports_a_gap_and_exits_one(capsys):
    store = last_two_slices_store()

    assert checker.main([ISSUE_2092], store=store) == 1

    captured = capsys.readouterr()
    assert f"gap    {ISSUE_2092}/1/2/0/0" in captured.out
    assert "1 finding(s)" in captured.out
    assert "1/1 pyramids checked, 0 skipped; 2 levels, 4 chunks listed" in captured.err


def test_cli_json_carries_findings_and_coverage(capsys):
    store = last_two_slices_store()

    assert checker.main([ISSUE_2092, "--json"], store=store) == 1

    report = json.loads(capsys.readouterr().out)
    assert report["findings"][0]["check"] == "gap"
    assert report["pyramids"] == {
        "total": 1, "checked": 1, "skipped": 0, "skipped_reasons": [],
        "levels": 2, "chunks": 4, "compared_pairs": 1, "explained_candidates": 0,
        "unlisted_levels": [], "unreadable_levels": [],
    }


def test_cli_exits_two_when_there_is_no_pyramid(capsys):
    assert checker.main([ISSUE_2092], store=FakeStore()) == 2

    assert "no pyramid could be read" in capsys.readouterr().err


def test_cli_requires_a_location():
    with pytest.raises(SystemExit):
        checker.main([])


def test_local_store_reads_a_directory(tmp_path):
    root = tmp_path / "store.zarr"
    (root / "0").mkdir(parents=True)
    (root / "1").mkdir()
    (root / ".zattrs").write_bytes(zattrs(["0", "1"]))
    (root / "0" / ".zarray").write_bytes(zarray((770, 322, 322), (192, 192, 192)))
    (root / "1" / ".zarray").write_bytes(zarray((385, 161, 161), (192, 192, 192)))
    (root / "0" / "4").mkdir()
    (root / "0" / "4" / "0").mkdir()
    (root / "0" / "4" / "0" / "0").write_bytes(b"chunk")

    result = checker.audit_pyramid(checker.LocalStore(str(root)), "")

    assert [finding.subject for finding in result.findings] == ["1/2/0/0"]


@needs_numpy
def test_verify_keeps_a_gap_whose_finer_chunk_cannot_be_decoded():
    store = small_pyramid(b"not a chunk")

    result = checker.audit_pyramid(store, ISSUE_2092, verify=True)

    assert len(result.findings) == 1
    assert "could not be decoded" in result.findings[0].detail
    assert result.explained == 0


def test_a_local_pyramid_folder_without_the_zarr_suffix_is_checked(tmp_path, capsys):
    root = tmp_path / "pyramid"
    (root / "0").mkdir(parents=True)
    (root / "1").mkdir()
    (root / ".zattrs").write_bytes(zattrs(["0", "1"]))
    (root / "0" / ".zarray").write_bytes(zarray((8, 8, 8), (4, 4, 4)))
    (root / "1" / ".zarray").write_bytes(zarray((4, 4, 4), (4, 4, 4)))
    (root / "0" / "1").mkdir()
    (root / "0" / "1" / "0").mkdir()
    (root / "0" / "1" / "0" / "0").write_bytes(b"chunk")

    assert checker.main([str(root)]) == 1

    assert "1 finding(s)" in capsys.readouterr().out


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def read(self) -> bytes:
        return self.body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


def content_page(*keys: str, token: str | None = None) -> bytes:
    """A list-objects-v2 page of object keys."""
    contents = "".join(f"<Contents><Key>{key}</Key></Contents>" for key in keys)
    next_token = f"<NextContinuationToken>{token}</NextContinuationToken>" if token else ""
    return (
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"{contents}{next_token}</ListBucketResult>"
    ).encode()


def prefix_page(*prefixes: str) -> bytes:
    folders = "".join(
        f"<CommonPrefixes><Prefix>{prefix}</Prefix></CommonPrefixes>" for prefix in prefixes)
    return (
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"{folders}</ListBucketResult>"
    ).encode()


def test_http_store_follows_continuation_tokens_when_listing_keys(monkeypatch):
    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        if (query.get("continuation-token") or [None])[0] is None:
            return FakeResponse(content_page("a/0/0/0", token="t1"))
        return FakeResponse(content_page("a/0/0/1"))

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)

    assert checker.HttpStore().keys("a/") == ("a/0/0/0", "a/0/0/1")


def test_http_store_stops_listing_keys_at_the_limit(monkeypatch):
    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        return FakeResponse(content_page("a/0/0/0", "a/0/0/1", token="t1"))

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)

    assert checker.HttpStore().keys("a/", 1) == ("a/0/0/0",)


def test_http_store_lists_child_folders(monkeypatch):
    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        return FakeResponse(prefix_page("a/0/", "a/1/"))

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)

    assert checker.HttpStore().children("a/") == ("a/0/", "a/1/")


def test_http_store_does_not_retry_a_client_error(monkeypatch):
    calls = []

    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(checker.StoreError) as caught:
        checker.HttpStore().read("missing/.zarray")

    assert not isinstance(caught.value, checker.TransientStoreError)
    assert len(calls) == 1


def test_http_store_retries_a_throttled_request(monkeypatch):
    calls = []
    sleeps = []

    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        calls.append(url)
        raise urllib.error.HTTPError(url, 429, "Throttled", {}, None)

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(checker.time, "sleep", sleeps.append)

    with pytest.raises(checker.TransientStoreError):
        checker.HttpStore(attempts=3).read("key")

    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]


@pytest.mark.parametrize(("value", "prefix"), [
    ("s3://vesuvius-challenge-open-data/a/b.zarr", "a/b.zarr"),
    ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/a/b.zarr/", "a/b.zarr"),
    ("s3://vesuvius-challenge-open-data/", ""),
    ("s3://vesuvius-challenge-open-data", ""),
])
def test_parse_location_splits_a_bucket_key(value, prefix):
    location = checker.parse_location(value)

    assert isinstance(location.store, checker.HttpStore)
    assert location.prefix == prefix


def test_parse_location_keeps_a_local_path():
    location = checker.parse_location("local/store.zarr")

    assert isinstance(location.store, checker.LocalStore)
    assert location.prefix == ""


@pytest.mark.parametrize(("fine", "coarse", "expected"), [
    ((770, 322, 322), (385, 161, 161), (2, 2, 2)),
    ((116, 1024, 1024), (116, 512, 512), (1, 2, 2)),
    ((65, 1024, 1024), (33, 512, 512), (2, 2, 2)),
    ((100, 100, 100), (100, 100, 200), None),
    ((100, 100, 100), (100, 100), None),
])
def test_level_factor_reads_the_step_from_the_shapes(fine, coarse, expected):
    factors = checker.level_factor(
        checker.Level("0", fine, (1,) * len(fine)),
        checker.Level("1", coarse, (1,) * len(coarse)))

    assert factors == expected


# --- Edge cases found in review -------------------------------------------------


class FlakyStore(FakeStore):
    """A store whose reads of one key keep failing, as a throttled bucket does."""

    def __init__(self, *, failing: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.failing = failing

    def read(self, key: str) -> bytes:
        if key.endswith(self.failing):
            raise checker.TransientStoreError(f"request failed after 4 attempts: {key}")
        return super().read(key)


def test_a_level_header_that_keeps_failing_is_not_a_missing_level(capsys):
    # Dropping level 1 would compare level 0 with level 2 and report that pair.
    objects = build({}, ISSUE_2092, [
        ((8, 8, 8), (4, 4, 4), [(1, 0, 0)]),
        ((4, 4, 4), (4, 4, 4), [(0, 0, 0)]),
        ((2, 2, 2), (4, 4, 4), []),
    ])
    store = FlakyStore(objects=objects, failing="/1/.zarray")

    with pytest.raises(checker.TransientStoreError):
        checker.audit_pyramid(store, ISSUE_2092)
    assert checker.main([ISSUE_2092], store=store) == 2
    assert "cannot read " in capsys.readouterr().err


def test_a_fine_chunk_that_spans_two_coarse_chunks_checks_both():
    # Fine chunk 1 covers z 192..383, i.e. coarse z 96..191: coarse chunks 0 and 1.
    objects = build({}, ISSUE_2092, [
        ((768, 64, 64), (192, 64, 64), [(1, 0, 0)]),
        ((384, 32, 32), (128, 32, 32), [(0, 0, 0)]),
    ])

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092)

    assert [finding.subject for finding in result.findings] == [f"{ISSUE_2092}/1/1/0/0"]


@needs_numpy
def test_verify_reads_only_the_part_of_a_straddling_chunk_under_the_gap():
    import numpy

    objects = build({}, ISSUE_2092, [
        ((768, 4, 4), (192, 4, 4), [(1, 0, 0)]),
        ((384, 2, 2), (128, 4, 4), [(0, 0, 0)]),
    ])
    chunk = numpy.zeros((192, 4, 4), numpy.uint8)
    chunk[10] = 255  # z 202 -> coarse 101, inside the stored coarse chunk 0
    objects[checker.join_key(ISSUE_2092, "0", "1/0/0")] = chunk.tobytes()

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092, verify=True)

    assert result.findings == []
    assert result.explained == 1


@needs_numpy
@pytest.mark.parametrize("z_chunk", [1, 3])
def test_verify_does_not_explain_data_in_a_chunk_not_divisible_by_the_factor(z_chunk):
    # Trimming to a multiple of the factor used to drop the last slice, or all of it.
    import numpy

    objects = build({}, ISSUE_2092, [
        ((4 * z_chunk, 4, 4), (z_chunk, 4, 4), [(1, 0, 0)]),
        ((2 * z_chunk, 2, 2), (z_chunk, 4, 4), []),
    ])
    chunk = numpy.zeros((z_chunk, 4, 4), numpy.uint8)
    chunk[-1] = 255
    objects[checker.join_key(ISSUE_2092, "0", "1/0/0")] = chunk.tobytes()

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092, verify=True)

    assert len(result.findings) == 1
    assert result.explained == 0


@needs_numpy
def test_verify_compares_against_the_declared_fill_value():
    store = small_pyramid(bytes([255]) * 64)
    for path, shape in (("0", (8, 8, 8)), ("1", (4, 4, 4))):
        store.objects[checker.join_key(ISSUE_2092, path, ".zarray")] = zarray(
            shape, (4, 4, 4), fill_value=255)

    result = checker.audit_pyramid(store, ISSUE_2092, verify=True)

    assert result.findings == []
    assert result.explained == 1


@needs_numpy
def test_verify_ignores_the_padding_past_the_end_of_the_array():
    import numpy

    objects = build({}, ISSUE_2092, [
        ((6, 4, 4), (4, 4, 4), [(1, 0, 0)]),
        ((3, 2, 2), (4, 4, 4), []),
    ])
    chunk = numpy.zeros((4, 4, 4), numpy.uint8)
    chunk[3] = 7  # z = 7 lies past the shape of 6
    objects[checker.join_key(ISSUE_2092, "0", "1/0/0")] = chunk.tobytes()

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092, verify=True)

    assert result.findings == []


@needs_numpy
@pytest.mark.parametrize("compressor", [
    {"id": "zlib", "level": 1},
    {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1},
])
def test_verify_keeps_a_gap_when_the_codec_rejects_the_chunk(compressor):
    pytest.importorskip("numcodecs")
    store = small_pyramid(b"x" * 40)
    store.objects[checker.join_key(ISSUE_2092, "0", ".zarray")] = json.dumps({
        **json.loads(zarray((8, 8, 8), (4, 4, 4))), "compressor": compressor}).encode()

    result = checker.audit_pyramid(store, ISSUE_2092, verify=True)

    assert len(result.findings) == 1
    assert "could not be decoded" in result.findings[0].detail


def test_http_store_leaves_a_gzip_compressed_chunk_to_its_codec(monkeypatch):
    body = gzip.compress(b"chunk payload")

    monkeypatch.setattr(
        checker.urllib.request, "urlopen", lambda url, timeout=None: FakeResponse(body))

    assert checker.HttpStore().read("a.zarr/0/1/0/0") == body
    assert checker.HttpStore().read("a.zarr/0/.zarray") == b"chunk payload"


def test_http_store_quotes_the_key(monkeypatch):
    urls = []

    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        urls.append(url)
        return FakeResponse(b"{}")

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)

    checker.HttpStore("https://b").read("a b/1.129µm.zarr/.zattrs")

    assert urls == ["https://b/a%20b/1.129%C2%B5m.zarr/.zattrs"]


def test_only_the_first_multiscale_is_read():
    attrs = json.dumps({"multiscales": [
        {"datasets": [{"path": "0"}, {"path": "1"}]},
        {"datasets": [{"path": "labels/0"}]},
    ]}).encode()
    objects = build({}, ISSUE_2092, [
        ((8, 8, 8), (4, 4, 4), []), ((4, 4, 4), (4, 4, 4), []), ((8, 8, 8), (4, 4, 4), []),
    ], paths=["0", "1", "labels/0"], attrs=attrs)

    assert checker.level_paths(FakeStore(objects=objects), ISSUE_2092) == ("0", "1")


def test_levels_of_the_same_shape_are_not_compared():
    objects = build({}, ISSUE_2092, [
        ((8, 8, 8), (4, 4, 4), [(1, 0, 0)]),
        ((8, 8, 8), (4, 4, 4), []),
    ])

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092)

    assert result.findings == []
    assert result.skipped == "no two adjacent levels are one pyramid step apart"


def test_a_sweep_from_the_bucket_root_finds_every_pyramid():
    objects = build({}, "PHerc0139/representations/a.zarr", [((8, 8, 8), (4, 4, 4), [])])

    report = checker.audit([checker.Location(FakeStore(objects=objects), "")])

    assert [result.root for result in report.results] == ["PHerc0139/representations/a.zarr"]


def test_a_sweep_descends_through_digit_named_folders_that_are_not_levels():
    root = "PHerc0332/segments/20231005123336/surface.zarr"
    objects = build({}, root, [
        ((8, 8, 8), (4, 4, 4), [(1, 0, 0)]),
        ((4, 4, 4), (4, 4, 4), []),
    ])

    report = checker.audit([checker.Location(FakeStore(objects=objects), "PHerc0332/segments")])

    assert [result.root for result in report.results] == [root]
    assert len(report.findings) == 1


def test_the_empty_check_alone_lists_only_a_few_keys_per_level():
    store = last_two_slices_store()

    checker.audit_pyramid(store, ISSUE_2092, checks=("empty",))

    assert all(limit is not None for _, limit in store.listings)


def test_cli_exits_two_on_an_unexpected_error(capsys):
    class Broken(FakeStore):
        def keys(self, prefix: str, limit: int | None = None) -> tuple[str, ...]:
            raise RuntimeError("bug")

    assert checker.main([ISSUE_2092], store=Broken(objects=last_two_slices_store().objects)) == 2
    assert "RuntimeError: bug" in capsys.readouterr().err


class FailingStore(FakeStore):
    """A fake bucket whose listings under `failing` answer 403."""

    def __init__(self, *, objects: dict[str, bytes], failing: str) -> None:
        super().__init__(objects=objects)
        self.failing = failing

    def keys(self, prefix: str, limit: int | None = None) -> tuple[str, ...]:
        if prefix.startswith(self.failing):
            raise checker.StoreError(f"HTTP 403 for the listing of {prefix}")
        return super().keys(prefix, limit)


def test_one_store_that_cannot_be_listed_does_not_stop_the_sweep(capsys):
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [(4, 0, 0)]),
        ((385, 161, 161), (192, 192, 192), []),
    ])
    other = "PHerc0001/representations/predictions/surfaces/b.zarr"
    build(objects, other, [((8, 8, 8), (4, 4, 4), [])])
    store = FailingStore(objects=objects, failing="PHerc0001/")

    report = checker.audit([checker.Location(store, "")])

    assert [result.root for result in report.results] == [other, ISSUE_2092]
    assert report.checked == 1
    assert report.skipped == 1
    assert report.failures == [(other, f"HTTP 403 for the listing of {other}/0/")]
    assert [finding.subject for finding in report.findings] == [f"{ISSUE_2092}/1/2/0/0"]
    # The other store's gap is still printed, and the exit code says the audit is incomplete.
    assert checker.main([""], store=store) == 2
    assert "1 finding(s)" in capsys.readouterr().out


def test_the_declared_fill_value_reaches_the_level():
    objects = build({}, ISSUE_2092, [
        ((8, 8, 8), (4, 4, 4), [(1, 0, 0)]),
        ((4, 4, 4), (4, 4, 4), []),
    ])
    objects[checker.join_key(ISSUE_2092, "0", ".zarray")] = zarray(
        (8, 8, 8), (4, 4, 4), fill_value=7)

    level = checker.read_level(FakeStore(objects=objects), ISSUE_2092, "0")

    assert level is not None
    assert level.fill_value == 7


@needs_numpy
def test_decode_chunk_follows_a_fortran_order_header():
    import numpy

    array = numpy.arange(8, dtype="u1").reshape((2, 2, 2))

    decoded = checker.decode_chunk(
        array.tobytes(order="F"), checker.Level("0", (2, 2, 2), (2, 2, 2), order="F"))

    assert numpy.array_equal(decoded, array)


def test_a_fortran_order_header_becomes_the_level_order():
    objects = build({}, ISSUE_2092, [
        ((8, 8, 8), (4, 4, 4), []),
        ((4, 4, 4), (4, 4, 4), []),
    ])
    objects[checker.join_key(ISSUE_2092, "0", ".zarray")] = json.dumps({
        **json.loads(zarray((8, 8, 8), (4, 4, 4))), "order": "F"}).encode()

    level = checker.read_level(FakeStore(objects=objects), ISSUE_2092, "0")

    assert level is not None
    assert level.order == "F"


def test_the_empty_check_alone_does_not_skip_a_single_level_store():
    objects = build({}, ISSUE_2092, [((770, 322, 322), (192, 192, 192), [])])

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092, checks=("empty",))

    assert [finding.check for finding in result.findings] == ["empty"]
    assert result.skipped is None


# --- Review round two: declared levels, filters, separators, escaped URLs -------


@pytest.mark.parametrize("header", [None, b"not json", b"[]"])
def test_a_declared_level_whose_header_cannot_be_read_fails_the_audit(header, capsys):
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), [(4, 0, 0)]),
        ((385, 161, 161), (192, 192, 192), [(0, 0, 0)]),
        ((193, 81, 81), (192, 192, 192), []),
    ])
    if header is None:
        del objects[checker.join_key(ISSUE_2092, "1", ".zarray")]
    else:
        objects[checker.join_key(ISSUE_2092, "1", ".zarray")] = header
    store = FakeStore(objects=objects)

    result = checker.audit_pyramid(store, ISSUE_2092)

    # Levels 0 and 2 are not neighbours: the pair across level 1 is not compared,
    # so the pyramid cannot be certified clean by comparing them directly.
    assert result.unreadable == ("1",)
    assert result.compared == 0
    assert result.findings == []
    assert "level 1 has no readable .zarray" in (result.skipped or "")

    report = checker.audit([checker.Location(store, ISSUE_2092)])
    assert report.failures == [(ISSUE_2092, "level 1 has no readable .zarray")]
    assert checker.main([ISSUE_2092], store=store) == 2
    assert f"cannot read {ISSUE_2092}: level 1 has no readable .zarray" in capsys.readouterr().err


def test_an_unreadable_level_does_not_let_the_store_count_as_empty():
    # Level 0 lists no chunk and level 1 cannot be listed at all, so "every read
    # returns the fill value" is not something this audit can claim.
    objects = build({}, ISSUE_2092, [
        ((8, 8, 8), (4, 4, 4), []),
        ((4, 4, 4), (4, 4, 4), []),
    ])
    del objects[checker.join_key(ISSUE_2092, "1", ".zarray")]

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092)

    assert result.findings == []
    assert result.unreadable == ("1",)


def test_the_declared_separator_and_filters_reach_the_level():
    objects = build({}, ISSUE_2092, [
        ((8, 8, 8), (4, 4, 4), []),
        ((4, 4, 4), (4, 4, 4), []),
    ], separators=(".", "/"))
    objects[checker.join_key(ISSUE_2092, "0", ".zarray")] = zarray(
        (8, 8, 8), (4, 4, 4), filters=[{"id": "fixedscaleoffset", "offset": 0.0}],
        separator=".")
    store = FakeStore(objects=objects)

    level = checker.read_level(store, ISSUE_2092, "0")

    assert level is not None
    assert level.separator == "."
    assert level.filters == ({"id": "fixedscaleoffset", "offset": 0.0},)
    plain = checker.read_level(store, ISSUE_2092, "1")
    assert plain is not None
    assert plain.separator == "/"
    assert plain.filters == ()


def test_a_gap_in_a_dot_separated_level_is_named_with_its_separator():
    objects = build({}, ISSUE_2092, [
        ((770, 322, 322), (192, 192, 192), []),
        ((385, 161, 161), (192, 192, 192), []),
    ], separators=(".", "."))
    objects[checker.join_key(ISSUE_2092, "0", "4.0.0")] = b"chunk"

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092)

    assert [finding.subject for finding in result.findings] == [f"{ISSUE_2092}/1/2.0.0"]
    assert "(0/4.0.0)" in result.findings[0].detail


@needs_numpy
def test_verify_reads_a_finer_chunk_named_with_a_dot_separator():
    objects = build({}, ISSUE_2092, [
        ((8, 8, 8), (4, 4, 4), []),
        ((4, 4, 4), (4, 4, 4), []),
    ], separators=(".", "."))
    objects[checker.join_key(ISSUE_2092, "0", "1.0.0")] = bytes(64)

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092, verify=True)

    assert result.findings == []
    assert result.explained == 1


@needs_numcodecs
def test_verify_reverses_a_declared_filter_before_counting_voxels():
    import numcodecs
    import numpy

    objects = build({}, ISSUE_2092, [
        ((8,), (8,), []),
        ((4,), (2,), []),
    ])
    objects[checker.join_key(ISSUE_2092, "0", ".zarray")] = zarray(
        (8,), (8,), filters=[{"id": "delta", "dtype": "|u1"}])
    # 255 everywhere is stored as 255 followed by seven zeros under Delta, which a
    # decoder that ignored the filter would read as fill value under parent 1.
    payload = numcodecs.Delta(dtype="|u1").encode(numpy.full((8,), 255, dtype="u1"))
    assert payload.tolist() == [255, 0, 0, 0, 0, 0, 0, 0]
    objects[checker.join_key(ISSUE_2092, "0", "0")] = payload.tobytes()

    result = checker.audit_pyramid(FakeStore(objects=objects), ISSUE_2092, verify=True)

    assert [finding.subject for finding in result.findings] == [
        f"{ISSUE_2092}/1/0", f"{ISSUE_2092}/1/1"]
    assert result.explained == 0


@needs_numcodecs
def test_verify_keeps_a_gap_whose_chunk_uses_a_filter_it_cannot_reverse():
    store = small_pyramid(bytes(64))
    store.objects[checker.join_key(ISSUE_2092, "0", ".zarray")] = zarray(
        (8, 8, 8), (4, 4, 4), filters=[{"id": "no-such-filter"}])

    result = checker.audit_pyramid(store, ISSUE_2092, verify=True)

    assert len(result.findings) == 1
    assert "uses a filter the checker cannot reverse" in result.findings[0].detail
    assert result.explained == 0


def test_parse_location_decodes_a_percent_encoded_https_path():
    location = checker.parse_location(
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
        "a%20b/1.129%C2%B5m.zarr/")

    assert isinstance(location.store, checker.HttpStore)
    assert location.store.base == (
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/")
    assert location.prefix == "a b/1.129µm.zarr"


def test_a_decoded_url_path_is_quoted_once_when_a_key_is_read(monkeypatch):
    urls = []

    def fake_urlopen(url: str, timeout: float | None = None) -> FakeResponse:
        urls.append(url)
        return FakeResponse(b"{}")

    monkeypatch.setattr(checker.urllib.request, "urlopen", fake_urlopen)
    location = checker.parse_location("https://b.s3.amazonaws.com/a%20b.zarr/")

    location.store.read(checker.join_key(location.prefix, ".zattrs"))

    assert urls == ["https://b.s3.amazonaws.com/a%20b.zarr/.zattrs"]
