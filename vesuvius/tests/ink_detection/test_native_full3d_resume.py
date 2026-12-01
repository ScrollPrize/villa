"""--resume for native full-3D inference: interrupted runs end bit-identical to uninterrupted ones."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vc_reader.reader import ZarrReader, ZarrWriter

from vesuvius.ink_detection.config import NormalizationConfig
from vesuvius.ink_detection.inference import infer_full3d_tifxyz as native
from vesuvius.ink_detection.inference import resume_journal

SHAPE = (24, 12, 12)
CHUNKS = (4, 4, 4)


class SimulatedCrash(RuntimeError):
    pass


class TinyInk(torch.nn.Module):
    """Deterministic 3D model; logits are far below zero wherever the CT is empty."""

    def __init__(self, crash_after_calls: int | None = None):
        super().__init__()
        generator = torch.Generator().manual_seed(7)
        self.conv = torch.nn.Conv3d(1, 1, 3, padding=1)
        with torch.no_grad():
            self.conv.weight.copy_(torch.randn(self.conv.weight.shape, generator=generator) * 0.05)
            self.conv.bias.fill_(-0.3)
        self.calls = 0
        self.crash_after_calls = crash_after_calls

    def forward(self, images):
        self.calls += 1
        if self.crash_after_calls is not None and self.calls > self.crash_after_calls:
            raise SimulatedCrash("simulated interruption")
        logits = self.conv(images[:, :1])
        return torch.where(images[:, :1] > 0, logits, torch.full_like(logits, -60.0))


def _volume(tmp_path: Path) -> Path:
    rng = np.random.default_rng(3)
    data = rng.integers(1, 255, size=SHAPE, dtype=np.uint8)
    data[:, :, 8:] = 0  # the x >= 8 chunks predict all zeros, so they are never stored
    path = tmp_path / "input.zarr"
    writer = ZarrWriter.create(path, shape=SHAPE, chunks=CHUNKS, dtype="uint8")
    writer[...] = data
    return path


def _plan(volume_path: Path) -> native.NativePlan:
    return native.build_native_plan(
        volume_path=str(volume_path),
        array_shape_zyx=SHAPE,
        chunk_shape_zyx=CHUNKS,
        x=np.array([1.0, 10.0]),
        y=np.array([1.0, 10.0]),
        z=np.array([1.0, 22.0]),
        valid=np.array([True, True]),
        patch_size_zyx=(6, 6, 6),
        overlap=0.5,
        chunk_halo=2,
        write_region="expanded",
        max_target_chunks=None,
    )


@pytest.fixture
def setup(tmp_path, monkeypatch):
    volume_path = _volume(tmp_path)
    plan = _plan(volume_path)
    config = SimpleNamespace(
        data=SimpleNamespace(
            mode="full_3d",
            normalization=NormalizationConfig.from_value("none"),
            volume_auth_json=None,
            volume_cache_dir=None,
            volume_cache_max_gb=None,
        )
    )
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"weights-v1")
    tifxyz = tmp_path / "surface"
    tifxyz.mkdir()
    (tifxyz / "meta.json").write_text("{}")
    monkeypatch.setattr(native, "_plan_from_args", lambda args: (plan, object(), config))
    monkeypatch.setattr(
        native,
        "_open_shared_volume",
        lambda path, resolution, *, cache_dir, cache_max_gb: ZarrReader.open(volume_path),
    )
    state = SimpleNamespace(model=TinyInk(), loads=0)

    def load_model(payload, config, args):
        state.loads += 1
        return native.NativeModelBundle(model=state.model, device=torch.device("cpu"), amp_dtype=None)

    monkeypatch.setattr(native, "_load_native_model", load_model)

    def make_args(output: str, **overrides):
        values = dict(
            plan_only=False,
            checkpoint=checkpoint,
            tifxyz_dir=tifxyz,
            output_zarr=tmp_path / output / "pred.zarr",
            resolution="0",
            overwrite=False,
            resume=True,
            blend_mode="gaussian",
            tta=False,
            tta_batch_size=None,
            batch_size=1,
            gpu_ids=[],
            num_workers=0,
            prefetch_factor=2,
            cache_dir=None,
            cache_max_gb=None,
            downsample_workers=1,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    return SimpleNamespace(plan=plan, state=state, make_args=make_args, checkpoint=checkpoint, tmp=tmp_path)


def _files(output: Path) -> dict[str, bytes]:
    """Every stored file of the pyramid (the journal excluded), keyed by relative path."""

    return {
        path.relative_to(output).as_posix(): path.read_bytes()
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != resume_journal.JOURNAL_NAME
    }


def _reference(setup, **overrides) -> dict[str, bytes]:
    args = setup.make_args("reference.zarr", resume=False, **overrides)
    setup.state.model = TinyInk()
    assert native.run_command(args) == 0
    return _files(args.output_zarr)


def _crash_then_resume(setup, output: str, crash_after_calls: int, **overrides):
    args = setup.make_args(output, **overrides)
    setup.state.model = TinyInk(crash_after_calls=crash_after_calls)
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    setup.state.model = TinyInk()
    assert native.run_command(args) == 0
    return args


def test_plan_has_empty_and_shared_chunks(setup):
    plan = setup.plan
    assert len(plan.target_chunks) == 54 and len(plan.patches) == 63
    assert max(plan.contribution_counts.values()) > 1


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("blend_mode", ["gaussian", "constant"])
@pytest.mark.parametrize("crash_fraction", [0.0, 0.5, 0.8])
def test_interrupted_and_resumed_run_is_bit_identical(setup, batch_size, blend_mode, crash_fraction):
    reference = _reference(setup, batch_size=batch_size, blend_mode=blend_mode)
    total_batches = -(-len(setup.plan.patches) // batch_size)
    crash_after_calls = int(crash_fraction * total_batches)
    args = _crash_then_resume(
        setup, "resumed.zarr", crash_after_calls, batch_size=batch_size, blend_mode=blend_mode
    )
    assert _files(args.output_zarr) == reference
    journal = resume_journal.read_journal(args.output_zarr / resume_journal.JOURNAL_NAME)
    assert len(journal.chunks) == len(setup.plan.target_chunks) and journal.levels_done
    if crash_fraction >= 0.5:
        # chunks finished before the crash are kept, so the resume predicts less
        assert setup.state.model.calls < total_batches


def test_tta_resume_is_bit_identical(setup):
    reference = _reference(setup, tta=True, tta_batch_size=2)
    args = _crash_then_resume(setup, "tta.zarr", 3, tta=True, tta_batch_size=2)
    assert _files(args.output_zarr) == reference


def test_uninterrupted_resume_run_matches_plain_run_and_plain_run_writes_no_journal(setup):
    reference = _reference(setup)
    assert not (setup.tmp / "reference.zarr" / "pred.zarr" / resume_journal.JOURNAL_NAME).exists()
    args = setup.make_args("journalled.zarr")
    setup.state.model = TinyInk()
    assert native.run_command(args) == 0
    assert _files(args.output_zarr) == reference
    state = resume_journal.read_journal(args.output_zarr / resume_journal.JOURNAL_NAME)
    assert len(state.chunks) == 54 and state.levels_done and state.torn_lines == 0
    # empty chunks are journalled although nothing is stored for them
    stored = {tuple(c) for c in ZarrWriter.open(args.output_zarr / "0").stored_chunks()}
    assert len(stored) < 54 and set(state.chunks) > stored


def test_completed_output_resumes_without_loading_the_model(setup):
    args = setup.make_args("done.zarr")
    assert native.run_command(args) == 0
    before = _files(args.output_zarr)
    loads = setup.state.loads
    assert native.run_command(args) == 0
    assert setup.state.loads == loads
    assert _files(args.output_zarr) == before


def test_damaged_missing_and_torn_records_are_detected_and_recomputed(setup, caplog):
    reference = _reference(setup)
    args = setup.make_args("damaged.zarr")
    setup.state.model = TinyInk()
    assert native.run_command(args) == 0
    level0 = args.output_zarr / "0"
    stored = sorted(p for p in level0.rglob("*") if p.is_file() and not p.name.startswith("."))
    stored[0].write_bytes(stored[0].read_bytes()[:5])  # truncated chunk file
    stored[1].unlink()  # lost chunk file
    with open(args.output_zarr / resume_journal.JOURNAL_NAME, "ab") as handle:
        handle.write(b'{"t":"chunk","c":[0,0')  # torn last line
    setup.state.model = TinyInk()
    caplog.set_level("INFO")
    assert native.run_command(args) == 0
    assert "2 damaged" in caplog.text and "1 torn journal lines" in caplog.text
    assert _files(args.output_zarr) == reference
    # a later resume parses the journal cleanly: the torn line did not swallow new records
    state = resume_journal.read_journal(args.output_zarr / resume_journal.JOURNAL_NAME)
    assert state.torn_lines == 1 and len(state.chunks) == 54 and state.levels_done


def test_crash_between_chunk_write_and_journal_line(setup, monkeypatch, caplog):
    reference = _reference(setup)
    args = setup.make_args("unjournalled.zarr")
    real_chunk = resume_journal.JournalWriter.chunk
    calls = {"n": 0}

    def crash_on_third(self, chunk, digest):
        calls["n"] += 1
        if calls["n"] == 3:
            raise SimulatedCrash("killed after the chunk write, before its journal line")
        real_chunk(self, chunk, digest)

    monkeypatch.setattr(resume_journal.JournalWriter, "chunk", crash_on_third)
    setup.state.model = TinyInk()
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    monkeypatch.setattr(resume_journal.JournalWriter, "chunk", real_chunk)
    setup.state.model = TinyInk()
    caplog.set_level("INFO")
    assert native.run_command(args) == 0
    assert _files(args.output_zarr) == reference


def test_crash_during_pyramid_recovers_without_the_model(setup, monkeypatch):
    reference = _reference(setup)
    args = setup.make_args("pyramid.zarr")
    real_build = native.build_downsample_levels

    def crash(*a, **k):
        raise SimulatedCrash("killed while building the pyramid")

    monkeypatch.setattr(native, "build_downsample_levels", crash)
    setup.state.model = TinyInk()
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    monkeypatch.setattr(native, "build_downsample_levels", real_build)
    loads = setup.state.loads
    assert native.run_command(args) == 0
    assert setup.state.loads == loads  # every chunk verified: no model, no GPU needed
    assert _files(args.output_zarr) == reference


def _snapshot(output: Path) -> dict[str, bytes]:
    return {p.relative_to(output).as_posix(): p.read_bytes() for p in output.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "change",
    [
        {"blend_mode": "constant"},
        {"tta": True},
        {"batch_size": 2},
        {"resolution": "1"},
    ],
)
def test_changed_settings_are_refused_without_touching_the_output(setup, change):
    args = setup.make_args("refuse.zarr")
    setup.state.model = TinyInk(crash_after_calls=4)
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    before = _snapshot(args.output_zarr)
    changed = setup.make_args("refuse.zarr", **change)
    with pytest.raises(resume_journal.ResumeRefused) as refused:
        native.run_command(changed)
    assert next(iter(change)) in str(refused.value)
    assert _snapshot(args.output_zarr) == before


def test_changed_checkpoint_or_surface_content_is_refused(setup):
    args = setup.make_args("inputs.zarr")
    setup.state.model = TinyInk(crash_after_calls=4)
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    before = _snapshot(args.output_zarr)
    setup.checkpoint.write_bytes(b"weights-v2")
    with pytest.raises(resume_journal.ResumeRefused, match="checkpoint_sha256"):
        native.run_command(args)
    setup.checkpoint.write_bytes(b"weights-v1")
    (args.tifxyz_dir / "meta.json").write_text('{"changed": true}')
    with pytest.raises(resume_journal.ResumeRefused, match="tifxyz_sha256"):
        native.run_command(args)
    assert _snapshot(args.output_zarr) == before


def test_changed_runtime_is_refused_before_anything_is_removed(setup):
    args = setup.make_args("runtime.zarr")
    setup.state.model = TinyInk(crash_after_calls=4)
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    journal = args.output_zarr / resume_journal.JOURNAL_NAME
    lines = journal.read_bytes().splitlines(keepends=True)
    header = json.loads(lines[0])
    header["runtime"] = {"device": "cuda", "amp_dtype": "torch.float16"}
    journal.write_bytes((json.dumps(header) + "\n").encode() + b"".join(lines[1:]))
    before = _snapshot(args.output_zarr)
    setup.state.model = TinyInk()
    with pytest.raises(resume_journal.ResumeRefused, match="runtime|computed with"):
        native.run_command(args)
    assert _snapshot(args.output_zarr) == before


def test_output_without_journal_is_refused(setup):
    plain = setup.make_args("plain.zarr", resume=False)
    assert native.run_command(plain) == 0
    before = _snapshot(plain.output_zarr)
    with pytest.raises(resume_journal.ResumeRefused, match="no resume journal"):
        native.run_command(setup.make_args("plain.zarr"))
    assert _snapshot(plain.output_zarr) == before


def test_torn_header_restarts_cleanly(setup):
    reference = _reference(setup)
    args = setup.make_args("torn_header.zarr")
    native.create_output_zarr(args.output_zarr, shape_zyx=SHAPE, chunks_zyx=CHUNKS)
    (args.output_zarr / resume_journal.JOURNAL_NAME).write_bytes(b'{"t":"hea')
    setup.state.model = TinyInk()
    assert native.run_command(args) == 0
    assert _files(args.output_zarr) == reference


def test_interrupted_start_is_resumed(setup, monkeypatch):
    reference = _reference(setup)
    args = setup.make_args("interrupted_start.zarr")
    create = resume_journal.JournalWriter.create

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(resume_journal.JournalWriter, "create", interrupt)
    with pytest.raises(KeyboardInterrupt):
        native.run_command(args)
    monkeypatch.setattr(resume_journal.JournalWriter, "create", create)
    setup.state.model = TinyInk()
    assert native.run_command(args) == 0
    assert _files(args.output_zarr) == reference


def test_resume_and_overwrite_cannot_be_combined(tmp_path):
    with pytest.raises(SystemExit):
        native.parse_args([str(tmp_path), str(tmp_path / "m.ckpt"), str(tmp_path / "o.zarr"), "--resume", "--overwrite", "--no-compile"])
    with pytest.raises(SystemExit):
        native.parse_args([str(tmp_path), str(tmp_path / "m.ckpt"), str(tmp_path / "o.zarr"), "--resume"])
    args = native.parse_args([str(tmp_path), str(tmp_path / "m.ckpt"), str(tmp_path / "o.zarr"), "--resume", "--no-compile"])
    assert args.resume and not args.overwrite


def test_resume_subset_keeps_whole_original_batches(setup):
    plan = setup.plan
    remaining = {max(plan.target_chunks)}
    for size in (1, 2, 5):
        subset = native.resume_patch_subset(plan, remaining, size)
        assert subset and len(subset) % size == 0 or subset[-1] == plan.patches[-1]
        batches = [tuple(plan.patches[i : i + size]) for i in range(0, len(plan.patches), size)]
        chunks_of_subset = [tuple(subset[i : i + size]) for i in range(0, len(subset), size)]
        assert all(batch in batches for batch in chunks_of_subset)
    assert native.resume_patch_subset(plan, set(), 3) == []


def test_corrupted_header_never_deletes_existing_predictions(setup):
    args = setup.make_args("corrupt_header.zarr")
    setup.state.model = TinyInk(crash_after_calls=40)
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    journal = args.output_zarr / resume_journal.JOURNAL_NAME
    lines = journal.read_bytes().splitlines(keepends=True)
    journal.write_bytes(b"#garbage#\n" + b"".join(lines[1:]))
    before = _snapshot(args.output_zarr)
    assert any(name.startswith("0/") for name in before)
    setup.state.model = TinyInk()
    with pytest.raises(resume_journal.ResumeRefused, match="header"):
        native.run_command(args)
    assert _snapshot(args.output_zarr) == before


def test_damaged_lower_levels_of_a_completed_output_are_rebuilt(setup):
    reference = _reference(setup)
    args = setup.make_args("levels.zarr")
    assert native.run_command(args) == 0
    level1 = sorted(p for p in (args.output_zarr / "1").rglob("*") if p.is_file() and not p.name.startswith("."))
    level2 = sorted(p for p in (args.output_zarr / "2").rglob("*") if p.is_file() and not p.name.startswith("."))
    level1[0].write_bytes(b"\x00garbage")
    level2[0].unlink()
    # a stale chunk where the correct one is empty
    array1 = ZarrWriter.open(args.output_zarr / "1")
    stored = set(array1.stored_chunks())
    grid = [range(-(-s // c)) for s, c in zip(array1.shape, array1.chunks)]
    empty = next(i for i in __import__("itertools").product(*grid) if i not in stored)
    stale = args.output_zarr / "1" / "/".join(map(str, empty))
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(level1[1].read_bytes())
    loads = setup.state.loads
    assert native.run_command(args) == 0
    assert setup.state.loads == loads
    assert _files(args.output_zarr) == reference


def test_a_second_process_on_the_same_output_is_refused(setup, tmp_path):
    import subprocess
    import sys

    args = setup.make_args("locked.zarr")
    lock = args.output_zarr.with_name(args.output_zarr.name + ".resume.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time; from vesuvius.ink_detection.inference import resume_journal as r\n"
            "with r.exclusive_lock(sys.argv[1]):\n    print('held', flush=True); time.sleep(60)",
            str(lock),
        ],
        stdout=subprocess.PIPE,
        text=True,
        env={**__import__("os").environ, "PYTHONPATH": __import__("os").pathsep.join(sys.path)},
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(resume_journal.ResumeRefused, match="locked"):
            native.run_command(args)
        assert not args.output_zarr.exists()  # refused before anything was created
    finally:
        holder.kill()
        holder.wait()
    # The lock dies with its holder; Windows may take a moment to release it.
    import time

    for _ in range(40):
        try:
            assert native.run_command(args) == 0
            break
        except resume_journal.ResumeRefused:
            time.sleep(0.25)
    else:
        pytest.fail("the lock outlived its killed holder")


def test_changed_volume_content_at_the_same_path_is_refused(setup):
    args = setup.make_args("volume.zarr")
    setup.state.model = TinyInk(crash_after_calls=40)
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    before = _snapshot(args.output_zarr)
    volume = ZarrWriter.open(Path(setup.plan.volume_path))
    volume[0:4, 0:4, 0:4] = 7
    setup.state.model = TinyInk()
    with pytest.raises(resume_journal.ResumeRefused, match="volume_sample_sha256"):
        native.run_command(args)
    assert _snapshot(args.output_zarr) == before


@pytest.mark.parametrize("key", ["torch", "accelerator", "code:ink_detection/inference/infer_full3d_tifxyz.py"])
def test_changed_software_or_hardware_is_refused(setup, key):
    args = setup.make_args("environment.zarr")
    setup.state.model = TinyInk(crash_after_calls=40)
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    journal = args.output_zarr / resume_journal.JOURNAL_NAME
    lines = journal.read_bytes().splitlines(keepends=True)
    header = json.loads(lines[0])
    assert key in header["runtime"]
    header["runtime"][key] = "recorded-elsewhere"
    journal.write_bytes((json.dumps(header) + "\n").encode() + b"".join(lines[1:]))
    before = _snapshot(args.output_zarr)
    setup.state.model = TinyInk()
    with pytest.raises(resume_journal.ResumeRefused, match=key.replace(".", r"\.")):
        native.run_command(args)
    assert _snapshot(args.output_zarr) == before


def _hold_lock(lock):
    import os
    import subprocess
    import sys

    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time; from vesuvius.ink_detection.inference import resume_journal as r\n"
            "with r.exclusive_lock(sys.argv[1]):\n    print('held', flush=True); time.sleep(60)",
            str(lock),
        ],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert holder.stdout.readline().strip() == "held"
    return holder


def test_plain_overwrite_cannot_destroy_an_active_resumable_run(setup):
    args = setup.make_args("active.zarr")
    setup.state.model = TinyInk(crash_after_calls=40)
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    before = _snapshot(args.output_zarr)
    holder = _hold_lock(args.output_zarr.with_name(args.output_zarr.name + ".resume.lock"))
    try:
        plain = setup.make_args("active.zarr", resume=False, overwrite=True)
        setup.state.model = TinyInk()
        with pytest.raises(resume_journal.ResumeRefused, match="locked"):
            native.run_command(plain)
        assert _snapshot(args.output_zarr) == before
    finally:
        holder.kill()
        holder.wait()


def test_resume_cannot_take_over_a_plain_run(setup):
    plain = setup.make_args("plain_active.zarr", resume=False)
    setup.state.model = TinyInk(crash_after_calls=40)
    with pytest.raises(SimulatedCrash):  # a plain run, stopped part-way: no journal
        native.run_command(plain)
    before = _snapshot(plain.output_zarr)
    setup.state.model = TinyInk()
    with pytest.raises(resume_journal.ResumeRefused, match="no resume journal"):
        native.run_command(setup.make_args("plain_active.zarr"))
    assert _snapshot(plain.output_zarr) == before


def test_plain_run_without_overwrite_cannot_touch_a_resumable_output(setup):
    args = setup.make_args("resumable.zarr")
    setup.state.model = TinyInk(crash_after_calls=40)
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    before = _snapshot(args.output_zarr)
    setup.state.model = TinyInk()
    with pytest.raises(FileExistsError):
        native.run_command(setup.make_args("resumable.zarr", resume=False))
    assert _snapshot(args.output_zarr) == before


def test_volume_path_is_recorded_without_credentials():
    assert (
        native._without_credentials("https://user:pw@host:8080/v.zarr/?token=secret#f")
        == "https://host:8080/v.zarr/"
    )


@pytest.mark.parametrize("overwrite", [False, True])
def test_plain_run_checks_for_an_output_only_under_the_lock(setup, overwrite):
    # A resumable run that holds the lock but has not yet published its output must not be
    # raced: the plain run's existence check and creation happen under the same lock.
    args = setup.make_args("racing.zarr", resume=False, overwrite=overwrite)
    args.output_zarr.parent.mkdir(parents=True)
    holder = _hold_lock(args.output_zarr.with_name(args.output_zarr.name + ".resume.lock"))
    try:
        setup.state.model = TinyInk()
        with pytest.raises(resume_journal.ResumeRefused, match="locked"):
            native.run_command(args)
        assert not args.output_zarr.exists()
    finally:
        holder.kill()
        holder.wait()


def test_interrupted_start_leaves_no_output_and_no_staging_directory(setup, monkeypatch):
    args = setup.make_args("start_cleanup.zarr")

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(resume_journal.JournalWriter, "create", interrupt)
    with pytest.raises(KeyboardInterrupt):
        native.run_command(args)
    assert not args.output_zarr.exists()
    assert [p.name for p in args.output_zarr.parent.iterdir()] == [args.output_zarr.name + ".resume.lock"]


def test_label_arrays_beside_the_surface_do_not_block_resume(setup):
    reference = _reference(setup)
    args = setup.make_args("labels.zarr")
    setup.state.model = TinyInk(crash_after_calls=20)
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    # Label work beside the coordinates (not read by inference) changes after the interruption.
    labels = args.tifxyz_dir / "labels" / "ink.zarr"
    labels.mkdir(parents=True)
    (labels / "0.0").write_bytes(b"label-v2")
    (args.tifxyz_dir / "mask.tif").write_bytes(b"mask-v2")
    setup.state.model = TinyInk()
    assert native.run_command(args) == 0
    assert _files(args.output_zarr) == reference


URL = "https://reader:hunter2@example.org:8443/scroll/volume.zarr/?token=s3cr3t-token#frag"


def test_volume_credentials_stay_out_of_the_journal_and_its_diagnostics(setup, monkeypatch):
    url_plan = _plan(URL)
    config = SimpleNamespace(data=SimpleNamespace(
        mode="full_3d", normalization=NormalizationConfig.from_value("none"),
        volume_auth_json=None, volume_cache_dir=None, volume_cache_max_gb=None))
    monkeypatch.setattr(native, "_plan_from_args", lambda args: (url_plan, object(), config))
    args = setup.make_args("credentials.zarr")
    setup.state.model = TinyInk(crash_after_calls=20)
    with pytest.raises(SimulatedCrash):
        native.run_command(args)
    journal = (args.output_zarr / resume_journal.JOURNAL_NAME).read_text()
    assert "hunter2" not in journal and "s3cr3t" not in journal and "reader@" not in journal
    assert "https://example.org:8443/scroll/volume.zarr/" in journal
    # A different volume location is refused, and the message names it without secrets.
    other = _plan("https://reader:other-pw@other.example.org/volume.zarr?token=other-token")
    monkeypatch.setattr(native, "_plan_from_args", lambda args: (other, object(), config))
    with pytest.raises(resume_journal.ResumeRefused, match="volume_path") as refused:
        native.run_command(args)
    message = str(refused.value)
    assert "other-pw" not in message and "other-token" not in message and "hunter2" not in message


def test_runtime_record_names_every_selected_gpu(monkeypatch):
    names = {0: "GPU-A", 1: "GPU-B"}
    monkeypatch.setattr(native.torch.cuda, "get_device_name", lambda gpu: names[int(getattr(gpu, "index", gpu) or 0)])
    monkeypatch.setattr(native.torch.backends.cudnn, "version", lambda: 1)
    bundle = native.NativeModelBundle(model=None, device=torch.device("cuda", 0), amp_dtype=None)
    first = native._runtime_record(bundle, [0, 1])
    assert first["accelerator"] == "GPU-A, GPU-B"
    names[1] = "GPU-C"  # the second selected device changes
    assert native._runtime_record(bundle, [0, 1])["accelerator"] != first["accelerator"]
    assert native._runtime_record(bundle, [])["accelerator"] == "GPU-A"
