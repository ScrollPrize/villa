from __future__ import annotations

import sys
import time
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from vc_reader.reader import ZarrWriter, open_zarr
from vesuvius.models.run import inference
from vesuvius.models.run.blending import InMemoryBlender, merge_inference_outputs, part_z_range, patches_in_z_range
from vesuvius.models.run.finalize_outputs import FinalizeConfig
from vesuvius.models.run.inference import Inferer, build_parser
from vesuvius.models.run.patch_writer import BoundedPatchWriter

PATCH = (16, 16, 16)
VOLUME = (40, 36, 44)  # not a multiple of the patch or chunk size, so edge chunks are partial


def _patches(num_classes):
    """Overlapping patch logits on a stride-8 grid, as predict would produce them (float16)."""
    rng = np.random.default_rng(0)
    starts = [range(0, v - p + 1, 8) for v, p in zip(VOLUME, PATCH)]
    coords = np.array([(z, y, x) for z in starts[0] for y in starts[1] for x in starts[2]], dtype=np.int32)
    logits = rng.normal(0.0, 3.0, (len(coords), num_classes, *PATCH)).astype(np.float16)
    logits[3] = 0  # an empty patch: skipped by blending, adds no weight
    return coords, logits


def _write_parts(parent: Path, coords, logits, volume=VOLUME):
    """The two stores vesuvius.predict writes for one part."""
    store = ZarrWriter.create(parent / "logits_part_0.zarr", shape=logits.shape,
                              chunks=(1, logits.shape[1], *PATCH), dtype=np.float16, skip_empty=True)
    store[:] = logits
    store.attrs["patch_size"] = list(PATCH)
    store.attrs["original_volume_shape"] = list(volume)
    coords_store = ZarrWriter.create(parent / "coordinates_part_0.zarr", shape=coords.shape,
                                     chunks=coords.shape, dtype=np.int32)
    coords_store[:] = coords


def _read(path):
    return np.asarray(open_zarr(str(path))[:])


@pytest.mark.parametrize(
    ("num_classes", "finalize_config", "through_writer"),
    [
        (2, FinalizeConfig(mode="binary"), False),
        (2, FinalizeConfig(mode="binary", threshold=0.3), False),
        (3, FinalizeConfig(mode="multiclass"), False),
        (2, None, False),  # blended float16 logits, as blend_logits writes them
        (2, FinalizeConfig(mode="binary"), True),  # the way predict feeds it: one writer thread
    ],
)
def test_in_memory_blend_matches_blend_and_finalize(tmp_path: Path, num_classes, finalize_config,
                                                    through_writer) -> None:
    coords, logits = _patches(num_classes)
    parent = tmp_path / "parts"
    parent.mkdir()
    _write_parts(parent, coords, logits)

    staged = tmp_path / "staged.zarr"
    merge_inference_outputs(str(parent), str(staged), chunk_size=(12, 12, 12), num_workers=1,
                            verbose=False, finalize_config=finalize_config)

    blender = InMemoryBlender(coords, PATCH, num_classes, VOLUME)
    in_memory = tmp_path / "in_memory.zarr"
    blender.prepare_output(str(in_memory), chunk_size=(12, 12, 12),
                           finalize_config=finalize_config, verbose=False)
    if through_writer:
        with BoundedPatchWriter(blender, max_workers=1, max_inflight=4) as writer:
            for index, patch in enumerate(logits):
                writer.submit(index, patch)
    else:
        for index, patch in enumerate(logits):
            blender.add(index, patch)
    blender.write(verbose=False)

    assert blender.patches_skipped_empty == 1
    expected, actual = _read(staged), _read(in_memory)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


def test_in_memory_blend_covers_only_the_patch_extent(tmp_path: Path) -> None:
    coords = np.array([(8, 8, 8)], dtype=np.int32)
    origin, shape = InMemoryBlender.extent(coords, PATCH, VOLUME)
    assert origin == (8, 8, 8) and shape == PATCH
    assert InMemoryBlender.required_bytes(coords, PATCH, 2, VOLUME) == 3 * 4 * 16 ** 3

    blender = InMemoryBlender(coords, PATCH, 2, VOLUME)
    out = tmp_path / "out.zarr"
    blender.prepare_output(str(out), finalize_config=FinalizeConfig(mode="binary"), verbose=False)
    blender.add(0, np.ones((2, *PATCH), dtype=np.float16))
    blender.write(verbose=False)
    result = _read(out)
    assert result.shape == (1, *VOLUME)
    assert result[0, 8:24, 8:24, 8:24].min() > 0
    # Only the 16^3 output chunks the patch touches are written; the rest stay at the fill value.
    assert not result[0, 32:].any() and not result[0, :, 32:].any() and not result[0, :, :, 32:].any()


def _required_args(tmp_path: Path) -> list[str]:
    return ["--model_path", str(tmp_path / "model.pth"), "--input_dir", "https://example.org/volume.zarr",
            "--output_dir", str(tmp_path / "out")]


def test_blend_in_memory_is_off_by_default(tmp_path: Path) -> None:
    args = build_parser().parse_args(_required_args(tmp_path))
    assert args.blend_in_memory is None


def test_main_passes_in_memory_blend_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured = {}
    output = str(tmp_path / "blended.zarr")

    class FakeInferer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def infer(self):
            return output, None

    monkeypatch.setattr(inference, "Inferer", FakeInferer)
    monkeypatch.setattr(sys, "argv", [
        "vesuvius.predict", *_required_args(tmp_path), "--device", "cpu",
        "--blend-in-memory", output, "--threshold", "--threshold_value", "0.3",
        "--blend_chunk_size", "128,128,128", "--blend_compression_level", "3",
    ])

    assert inference.main() == 0
    config = captured["in_memory_blend"]
    assert config["output_path"] == output
    assert config["chunk_size"] == (128, 128, 128)
    assert config["compression_level"] == 3
    assert config["sigma_scale"] == 8.0
    assert config["finalize_config"].mode == "binary"
    assert config["finalize_config"].threshold == 0.3


def test_main_says_that_a_failed_blend_is_incomplete(monkeypatch, tmp_path: Path, capsys) -> None:
    output = str(tmp_path / "blended.zarr")
    monkeypatch.setattr(inference, "Inferer", lambda **kwargs: SimpleNamespace(infer=lambda: None))
    monkeypatch.setattr(sys, "argv", ["vesuvius.predict", *_required_args(tmp_path), "--blend_in_memory", output])
    assert inference.main() == 1
    assert f"{output} is incomplete" in capsys.readouterr().out


def test_main_passes_parts_with_blend_in_memory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured = {}
    output = str(tmp_path / "blended.zarr")

    class FakeInferer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def infer(self):
            return output, None

    monkeypatch.setattr(inference, "Inferer", FakeInferer)
    monkeypatch.setattr(sys, "argv", [
        "vesuvius.predict", *_required_args(tmp_path), "--device", "cpu",
        "--blend_in_memory", output, "--num_parts", "3", "--part_id", "1",
        "--blend_run_id", "test-run", "--blend_wait_timeout", "1800",
    ])
    assert inference.main() == 0
    assert captured["num_parts"] == 3 and captured["part_id"] == 1
    assert captured["in_memory_blend"]["output_path"] == output
    assert captured["in_memory_blend"]["run_id"] == "test-run"
    assert captured["in_memory_blend"]["wait_timeout"] == 1800


def _blend_in_parts(coords, logits, num_classes, num_parts, out, chunk, finalize_config):
    """Run each part the way predict does: its own patch selection, its own slab, one shared output."""
    slabs, blenders = [], []
    for part in range(num_parts):  # part 0 first: it creates the output the others write into
        z_range = part_z_range(coords, PATCH, VOLUME, chunk[0], num_parts, part)
        keep = patches_in_z_range(coords, PATCH[0], z_range)
        blender = InMemoryBlender(coords[keep], PATCH, num_classes, VOLUME, z_range=z_range)
        blender.prepare_output(str(out), chunk_size=chunk, finalize_config=finalize_config, verbose=False,
                               create=part == 0, part_id=part, run_id="test-run")
        for local, index in enumerate(keep):
            blender.add(local, logits[index])
        slabs.append(z_range)
        blenders.append(blender)
    # Part 0 finishing last must not erase any of the earlier writes.
    for blender in reversed(blenders):
        blender.write(verbose=False)
    return slabs


@pytest.mark.parametrize("num_parts", [2, 3, 4])
@pytest.mark.parametrize("finalize_config", [FinalizeConfig(mode="binary"), None])
def test_split_in_memory_blend_matches_blend_and_finalize(tmp_path: Path, num_parts, finalize_config) -> None:
    coords, logits = _patches(2)
    parent = tmp_path / "parts"
    parent.mkdir()
    _write_parts(parent, coords, logits)
    staged = tmp_path / "staged.zarr"
    merge_inference_outputs(str(parent), str(staged), chunk_size=(12, 12, 12), num_workers=1,
                            verbose=False, finalize_config=finalize_config)

    split = tmp_path / "split.zarr"
    slabs = _blend_in_parts(coords, logits, 2, num_parts, split, (12, 12, 12), finalize_config)

    # Chunk-aligned, disjoint slabs that together cover every chunk row the patches reach.
    assert all(z0 % 12 == 0 for z0, _ in slabs)
    assert [z1 for _, z1 in slabs[:-1]] == [z0 for z0, _ in slabs[1:]]
    assert slabs[0][0] == 0 and slabs[-1][1] == VOLUME[0]
    expected, actual = _read(staged), _read(split)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


def test_part_slabs_follow_the_covered_extent() -> None:
    # Patches only in Z 24..56 of a 100-slice volume (a --bbox run): the parts split those chunk rows.
    coords = np.array([(z, 0, 0) for z in (24, 32, 40)], dtype=np.int64)
    slabs = [part_z_range(coords, PATCH, (100, 16, 16), 8, 4, part) for part in range(4)]
    assert slabs == [(24, 32), (32, 40), (40, 48), (48, 56)]
    # The patch starting at 24 reaches into the second slab, so that part runs it too.
    assert list(patches_in_z_range(coords, PATCH[0], slabs[1])) == [0, 1]


def test_write_rejects_a_slab_that_cuts_a_chunk(tmp_path: Path) -> None:
    coords, logits = _patches(2)
    blender = InMemoryBlender(coords, PATCH, 2, VOLUME, z_range=(0, 20))
    with pytest.raises(ValueError, match="aligned"):
        blender.prepare_output(str(tmp_path / "out.zarr"), chunk_size=(12, 12, 12), verbose=False)


def test_inferer_runs_the_patches_that_reach_its_slab() -> None:
    class Dataset:
        input_shape = (64, 16, 16)
        all_positions = [(z, 0, 0) for z in (0, 8, 16, 24, 32, 40, 48)]
        non_empty_mask = np.array([True, False, True, True, True, False, True])

    inferer = Inferer.__new__(Inferer)
    inferer.in_memory_blend = {"output_path": "unused", "chunk_size": None}
    inferer.num_parts, inferer.part_id, inferer.verbose = 2, 1, False
    inferer.patch_size = PATCH
    inferer.dataset = Dataset()
    inferer._select_blend_part_patches()

    assert inferer._blend_z_range == (32, 64)
    assert inferer.dataset.all_positions == [(24, 0, 0), (32, 0, 0), (40, 0, 0), (48, 0, 0)]
    assert inferer.dataset.non_empty_mask.tolist() == [True, True, False, True]


@pytest.mark.parametrize("empty", [False, True])
def test_inferer_prepares_blend_output_before_processing(tmp_path, monkeypatch, empty):
    inferer = Inferer.__new__(Inferer)
    inferer.verbose = False
    inferer.in_memory_blend = {"output_path": str(tmp_path / "out.zarr")}
    inferer.num_classes, inferer.patch_size = 2, PATCH
    inferer.part_id = 0
    inferer.is_multi_task, inferer.target_info = False, None
    inferer.blender = None
    inferer.patch_start_coords_list = [] if empty else [(0, 0, 0)]
    inferer.num_total_patches = len(inferer.patch_start_coords_list)
    monkeypatch.setattr(inferer, "_load_model", lambda: None)
    monkeypatch.setattr(inferer, "_create_dataset_and_loader", lambda: None)
    monkeypatch.setattr(inferer, "_original_volume_shape", lambda: VOLUME)
    processed = []

    def process():
        assert _read(inferer.in_memory_blend["output_path"]).shape == (2, *VOLUME)
        inferer.blender.add(0, np.ones((2, *PATCH), dtype=np.float16))
        processed.append(True)

    monkeypatch.setattr(inferer, "_process_batches", process)
    inferer._run_inference()
    assert bool(processed) == (not empty)
    assert _read(inferer.in_memory_blend["output_path"]).any() == (not empty)


@pytest.mark.parametrize("existing_run", [None, "old-run"])
def test_blend_part_waits_for_this_runs_initialization(tmp_path, monkeypatch, existing_run):
    from vc_reader.reader import ObjectStore
    from vesuvius.utils.io import zarr_utils

    coords, _ = _patches(2)
    output = str(tmp_path / "out.zarr")
    creator = InMemoryBlender(coords, PATCH, 2, VOLUME, z_range=(0, 24))
    worker = InMemoryBlender(coords, PATCH, 2, VOLUME, z_range=(24, 40))
    if existing_run is not None:
        creator.prepare_output(output, chunk_size=(12, 12, 12), run_id=existing_run, verbose=False)
    waited = []

    def finish_initializing(seconds):
        # Even an existing array with a readiness marker must not release the new run.
        assert ObjectStore(output).read(zarr_utils._ZARR_RUN_MARKER) != b"new-run"
        waited.append(seconds)
        creator.prepare_output(output, chunk_size=(12, 12, 12), run_id="new-run", verbose=False)

    monkeypatch.setattr(zarr_utils.time, "sleep", finish_initializing)
    worker.prepare_output(output, chunk_size=(12, 12, 12), create=False, part_id=1,
                          run_id="new-run", wait_timeout=1800, verbose=False)
    assert waited == [5]
    assert ObjectStore(output).read(zarr_utils._ZARR_RUN_MARKER) == b"new-run"


def test_blend_ready_marker_is_published_after_creation(tmp_path, monkeypatch):
    from vc_reader.reader import ObjectStore
    from vesuvius.models.run import blending
    from vesuvius.utils.io import zarr_utils

    output = str(tmp_path / "out.zarr")
    # An empty part 0 still initializes the shared output and releases the other parts.
    blender = InMemoryBlender([], PATCH, 2, VOLUME, z_range=(0, 0))
    create = blending.create_blend_output

    def create_before_publishing(*args, **kwargs):
        result = create(*args, **kwargs)
        assert zarr_utils.zarr_array_exists(output)
        assert ObjectStore(output).read(zarr_utils._ZARR_RUN_MARKER) is None
        return result

    monkeypatch.setattr(blending, "create_blend_output", create_before_publishing)
    blender.prepare_output(output, run_id="new-run", verbose=False)
    assert ObjectStore(output).read(zarr_utils._ZARR_RUN_MARKER) == b"new-run"


def test_failed_blend_creation_does_not_publish_ready(tmp_path, monkeypatch):
    from vc_reader.reader import ObjectStore
    from vesuvius.models.run import blending
    from vesuvius.utils.io import zarr_utils

    output = str(tmp_path / "out.zarr")
    blender = InMemoryBlender([], PATCH, 2, VOLUME, z_range=(0, 0))

    def fail(*args, **kwargs):
        raise OSError("creation failed")

    monkeypatch.setattr(blending, "create_blend_output", fail)
    with pytest.raises(OSError, match="creation failed"):
        blender.prepare_output(output, run_id="new-run", verbose=False)
    assert ObjectStore(output).read(zarr_utils._ZARR_RUN_MARKER) is None


@pytest.mark.parametrize("run_id", [None, "", " "])
def test_split_inferer_requires_run_id(tmp_path, run_id):
    with pytest.raises(ValueError, match="blend_run_id"):
        Inferer(model_path=str(tmp_path / "model.pth"), input_dir="https://example.org/volume.zarr",
                output_dir=str(tmp_path / "out"), device="cpu", num_parts=2,
                in_memory_blend={"output_path": str(tmp_path / "blended.zarr"), "run_id": run_id})


@pytest.mark.parametrize("extra_args", [[], ["--blend_run_id", " "],
                                        ["--blend_run_id", "new", "--blend_wait_timeout", "0"],
                                        ["--blend_run_id", "new", "--blend_wait_timeout", "-1"]])
def test_main_rejects_invalid_blend_initialization(monkeypatch, tmp_path, extra_args):
    monkeypatch.setattr(sys, "argv", [
        "vesuvius.predict", *_required_args(tmp_path), "--device", "cpu", "--num_parts", "2",
        "--blend_in_memory", str(tmp_path / "out.zarr"), *extra_args,
    ])
    with pytest.raises(SystemExit) as exc:
        inference.main()
    assert exc.value.code == 2


def _blend_both_ways(tmp_path, coords, logits, volume, chunk, finalize_config):
    """The output of the staged blend and of the in-memory one, and the blender's peak bytes."""
    parent = tmp_path / "parts"
    parent.mkdir()
    num_classes = logits.shape[1]
    _write_parts(parent, coords, logits, volume)
    staged = tmp_path / "staged.zarr"
    merge_inference_outputs(str(parent), str(staged), chunk_size=chunk, num_workers=1, verbose=False,
                            finalize_config=finalize_config)
    blender = InMemoryBlender(coords, PATCH, num_classes, volume)
    out = tmp_path / "in_memory.zarr"
    blender.prepare_output(str(out), chunk_size=chunk, finalize_config=finalize_config, verbose=False)
    peak = 0
    for index, patch in enumerate(logits):
        blender.add(index, patch)
        held = [array for sums in blender._sums.values() for array in sums]
        held += [values for values, _, _ in blender._finished.values()]
        peak = max(peak, sum(array.nbytes for array in held))
    blender.write(verbose=False)
    assert not blender._sums and not blender._finished
    return _read(staged), _read(out), peak


@pytest.mark.parametrize("chunk", [None, (8, 8, 8), (16, 24, 8), (12, 12, 12)])
@pytest.mark.parametrize(
    ("num_classes", "finalize_config"),
    [
        (1, FinalizeConfig(mode="binary")),  # a voxel no patch covered is 0.5 here, not background
        (2, FinalizeConfig(mode="binary")),
        (3, FinalizeConfig(mode="multiclass")),
        (3, FinalizeConfig(mode="multiclass", threshold=0.5)),
        (4, FinalizeConfig(mode="binary", is_multi_task=True, target_info={
            "ink": {"start_channel": 0, "end_channel": 2}, "sheet": {"start_channel": 2, "end_channel": 4}})),
        (2, None),
    ],
)
def test_blending_by_blocks_matches_blend_and_finalize(tmp_path: Path, num_classes, finalize_config, chunk) -> None:
    # Most patches are empty, so chunks end up covered in part or not at all, and some are uniform.
    coords, logits = _patches(num_classes)
    rng = np.random.default_rng(1)
    logits[rng.random(len(logits)) < 0.8] = 0
    logits[-1] = 1.5
    expected, actual, _ = _blend_both_ways(tmp_path, coords, logits, VOLUME, chunk, finalize_config)
    assert expected.any()
    np.testing.assert_array_equal(actual, expected)


def test_memory_follows_the_window_not_the_volume(tmp_path: Path) -> None:
    volume = (128, 40, 40)
    coords = np.array([(z, y, x) for z in range(0, 113, 8) for y in range(0, 25, 8) for x in range(0, 25, 8)])
    logits = np.random.default_rng(0).normal(0.0, 3.0, (len(coords), 2, *PATCH)).astype(np.float16)
    expected, actual, peak = _blend_both_ways(tmp_path, coords, logits, volume, None, FinalizeConfig(mode="binary"))
    np.testing.assert_array_equal(actual, expected)
    whole_region = 3 * 4 * int(np.prod(volume))
    assert peak <= InMemoryBlender.required_bytes(coords, PATCH, 2, volume) < whole_region / 4


def test_patches_may_be_left_out_but_not_come_late(tmp_path: Path) -> None:
    coords, logits = _patches(2)
    blender = InMemoryBlender(coords, PATCH, 2, VOLUME)
    with pytest.raises(RuntimeError, match="prepare_output"):
        blender.add(0, logits[0])
    blender.prepare_output(str(tmp_path / "out.zarr"), verbose=False)
    blender.add(len(coords) - 1, logits[-1])
    with pytest.raises(ValueError, match="index order"):
        blender.add(0, logits[0])


def test_memory_bound_holds_when_patches_are_left_out(tmp_path: Path) -> None:
    volume = (64, 16, 16)
    coords = np.array([(z, 0, 0) for z in range(0, 49, 8)])
    blender = InMemoryBlender(coords, PATCH, 2, volume)
    blender.prepare_output(str(tmp_path / "out.zarr"), verbose=False)
    held = []
    accumulate = blender._accumulate

    def measured(*args):
        accumulate(*args)
        held.append(sum(array.nbytes for sums in blender._sums.values() for array in sums)
                    + sum(values.nbytes for values, _, _ in blender._finished.values()))

    blender._accumulate = measured
    for index in (0, 4):
        blender.add(index, np.ones((2, *PATCH), dtype=np.float16))
    assert max(held) <= InMemoryBlender.required_bytes(coords, PATCH, 2, volume)


def test_chunks_without_weight_are_not_written(tmp_path: Path) -> None:
    # A narrow Gaussian is exactly 0 near the patch border, also where the logits are not finite.
    out = tmp_path / "out.zarr"
    blender = InMemoryBlender([(0, 0, 0)], PATCH, 2, PATCH, sigma_scale=100)
    blender.prepare_output(str(out), chunk_size=(4, 4, 4), verbose=False)
    blender.add(0, np.full((2, *PATCH), np.nan, dtype=np.float16))
    blender.write(verbose=False)
    assert not (out / "0.0.0.0").exists() and (out / "0.2.2.2").exists()


@pytest.mark.parametrize("stage", ["_accumulate", "_finish"])
def test_a_failed_patch_stops_queued_patches(tmp_path: Path, monkeypatch, stage) -> None:
    coords, logits = _patches(2)
    out = tmp_path / "out.zarr"
    blender = InMemoryBlender(coords, PATCH, 2, VOLUME)
    blender.prepare_output(str(out), finalize_config=FinalizeConfig(mode="binary"), verbose=False)

    step = getattr(blender, stage)

    def fail(*args):
        step(*args)
        raise MemoryError

    with monkeypatch.context() as patched, pytest.raises(MemoryError):
        patched.setattr(blender, stage, fail)
        for index, patch in enumerate(logits):
            blender.add(index, patch)
    written = _read(out)
    with pytest.raises(RuntimeError, match="earlier error"):
        blender.add(len(coords) - 1, logits[-1])
    with pytest.raises(RuntimeError, match="earlier error"):
        blender.write(verbose=False)
    np.testing.assert_array_equal(_read(out), written)


@pytest.mark.parametrize("flush", [False, True])
def test_a_failed_write_waits_for_other_chunks(tmp_path: Path, monkeypatch, flush) -> None:
    coords = [(0, 0, 0)] * (2 if flush else 1)
    blender = InMemoryBlender(coords, PATCH, 1, PATCH)
    blender.prepare_output(str(tmp_path / "out.zarr"), chunk_size=(8, 16, 16), num_workers=2, verbose=False)
    started, finished = Event(), Event()

    def write(store, key, data):
        if key[1].start == 0:
            assert started.wait(5)
            raise OSError("disk full")
        started.set()
        time.sleep(0.05)
        finished.set()

    monkeypatch.setattr(ZarrWriter, "__setitem__", write)
    with pytest.raises(OSError, match="disk full"):
        blender.add(0, np.ones((1, *PATCH), dtype=np.float16))
        blender.write(verbose=False)
    assert finished.is_set()
