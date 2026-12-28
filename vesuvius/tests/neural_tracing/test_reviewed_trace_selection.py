import json
from pathlib import Path

import pytest
import torch

from vesuvius.neural_tracing.fiber_trace_3d.reviewed_trace_selection import (
    BEST_FILENAME,
    LAST_BEST_FILENAME,
    METRIC_NAME,
    benchmark_identity,
    finalize_attempt,
    freeze_raw_checkpoint,
    freeze_trace_checkpoint,
    reconcile_completed_attempts,
    select_attempt,
    sha256_file,
    write_benchmark_identity,
    write_completion,
)


def _snapshot(path: Path, *, step: int, samples: int, value: float,
              ema: bool = False) -> None:
    payload = {
        "model": {"weight": torch.tensor([value])},
        "step": step,
        "samples_seen": samples,
        "metric": value,
        "metric_name": "test/loss_total",
    }
    if ema:
        payload.update(snapshot_kind="ema", ema_metadata={"decay": 0.999})
    torch.save(payload, path)


def _attempt(tmp_path: Path, name: str, *, step: int, restarts: int,
             identity_salt: str = "same", weights: str = 'raw',
             retained_percent: float | None = None) -> Path:
    output = tmp_path / name
    output.mkdir()
    source = tmp_path / f"source-{name}.pt"
    _snapshot(source, step=step, samples=step * 128, value=float(step), ema=weights != 'raw')
    frozen = output / f"evaluated_{weights}.pt"
    digest = freeze_trace_checkpoint(source, frozen, step=step, samples_seen=step * 128, weights=weights)
    template = tmp_path / f"template-{identity_salt}.json"
    template.write_text(json.dumps({"salt": identity_salt}))
    split = tmp_path / f"split-{identity_salt}"
    split.mkdir(exist_ok=True)
    (split / "manifest.json").write_text(json.dumps({"salt": identity_salt}))
    native = tmp_path / f"native-{identity_salt}"
    native.write_bytes(identity_salt.encode())
    runner = tmp_path / f"runner-{identity_salt}.py"
    runner.write_text(identity_salt)
    job = {
        "step": step,
        "samples_seen": step * 128,
        "checkpoint": str(frozen),
        "checkpoint_sha256": digest,
        "output_root": str(output),
        "template": str(template),
        "split_root": str(split),
        "native_binary": str(native),
        "runner": str(runner),
    }
    if weights != 'raw':
        job['weights'] = weights
    workload = {
        "checkpoint": str(frozen),
        "checkpoint_sha256": digest,
        "output_root": str(output),
        "split_root": str(split),
        "devices": "0",
        "pilot_devices": "0",
        "native_binary": str(native),
        "evaluation": {"mode": identity_salt},
    }
    metrics = {
        "restarts_forward": restarts,
        "restarts_reverse": 0,
        "restarts_combined": restarts,
        "samples_seen": step * 128,
    }
    if retained_percent is not None:
        metrics["retained_percent"] = retained_percent
    (output / "job.json").write_text(json.dumps(job))
    (output / "workload.json").write_text(json.dumps(workload))
    (output / "training_metrics.json").write_text(json.dumps(metrics))
    identity = write_benchmark_identity(output, job, workload)
    write_completion(output, metrics=metrics, checkpoint_sha256=digest, identity=identity)
    return output


def test_restart_selected_raw_checkpoint_strictly_improves_and_ties_hold(tmp_path):
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    dense_best = snapshots / "best.pt"
    ema_best = snapshots / "best_ema_0p99.pt"
    dense_best.write_bytes(b"dense-best")
    ema_best.write_bytes(b"ema-best")

    first = select_attempt(_attempt(tmp_path, "first", step=10, restarts=7), snapshots)
    assert first["updated"] and first["selected"]
    best = torch.load(snapshots / BEST_FILENAME, map_location="cpu", weights_only=True)
    assert best["metric"] == 7
    assert best["metric_name"] == METRIC_NAME
    assert best["step"] == 10

    tie = select_attempt(_attempt(tmp_path, "tie", step=11, restarts=7), snapshots)
    assert not tie["updated"] and not tie["selected"]
    assert tie['latest_updated']
    assert torch.load(snapshots / BEST_FILENAME, weights_only=True)['step'] == 10
    assert torch.load(snapshots / LAST_BEST_FILENAME, weights_only=True)['step'] == 11
    worse = select_attempt(_attempt(tmp_path, "worse", step=12, restarts=9), snapshots)
    assert not worse["updated"] and not worse["selected"]
    better = select_attempt(_attempt(tmp_path, "better", step=13, restarts=4), snapshots)
    assert better["updated"] and better["selected"]
    best = torch.load(snapshots / BEST_FILENAME, map_location="cpu", weights_only=True)
    assert best["metric"] == 4 and best["step"] == 13
    assert torch.load(snapshots / LAST_BEST_FILENAME, weights_only=True)['step'] == 13
    assert dense_best.read_bytes() == b"dense-best"
    assert ema_best.read_bytes() == b"ema-best"


def test_restart_selection_saves_exact_evaluated_ema999_first_and_last(tmp_path):
    snapshots = tmp_path / 'snapshots'
    first = _attempt(tmp_path, 'first-ema', step=10, restarts=3, weights='ema_0p999')
    selected = select_attempt(first, snapshots)
    digest = sha256_file(first / 'evaluated_ema_0p999.pt')
    assert selected['candidate_checkpoint_sha256'] == digest
    tie = _attempt(tmp_path, 'later-ema', step=20, restarts=3, weights='ema_0p999')
    finalize_attempt(tie, snapshots)
    assert not (tie / 'evaluated_ema_0p999.pt').exists()
    for name, step in ((BEST_FILENAME, 10), (LAST_BEST_FILENAME, 20)):
        payload = torch.load(snapshots / name, weights_only=True)
        assert payload['snapshot_kind'] == 'ema'
        assert payload['ema_metadata']['decay'] == .999
        assert payload['step'] == step and payload['metric'] == 3
        assert payload['reviewed_trace_selection']['weights'] == 'ema_0p999'
        torch.testing.assert_close(payload['model']['weight'], torch.tensor([float(step)]))


def test_trace_freeze_rejects_wrong_ema_decay_and_stale_step(tmp_path):
    source = tmp_path / 'ema.pt'
    _snapshot(source, step=10, samples=1280, value=1., ema=True)
    with pytest.raises(ValueError, match='step mismatch'):
        freeze_trace_checkpoint(source, tmp_path / 'out.pt', step=11, samples_seen=1280, weights='ema_0p999')
    payload = torch.load(source, weights_only=True)
    payload['ema_metadata']['decay'] = .99
    torch.save(payload, source)
    with pytest.raises(ValueError, match='EMA999 weights'):
        freeze_trace_checkpoint(source, tmp_path / 'out.pt', step=10, samples_seen=1280, weights='ema_0p999')


def test_selection_does_not_mix_raw_and_ema_restart_scores(tmp_path):
    snapshots = tmp_path / "snapshots"
    select_attempt(_attempt(tmp_path, "raw", step=10, restarts=3), snapshots)
    candidate = _attempt(tmp_path, "ema", step=20, restarts=0, weights="ema_0p999")
    with pytest.raises(ValueError, match="benchmark identity changed"):
        select_attempt(candidate, snapshots)
    assert torch.load(snapshots / BEST_FILENAME, weights_only=True)["step"] == 10


def test_callable_benchmark_identity_without_external_runner(tmp_path):
    attempt = _attempt(tmp_path, "callable", step=10, restarts=3)
    job = json.loads((attempt / "job.json").read_text())
    workload = json.loads((attempt / "workload.json").read_text())
    job.pop("runner")
    identity = benchmark_identity(job, workload)
    from vesuvius.neural_tracing.fiber_trace_3d import reviewed_trace_selection
    module_path = Path(reviewed_trace_selection.__file__).with_name("training_trace_benchmark.py")
    assert identity["runner_sha256"] == sha256_file(module_path)


def test_raw_freeze_rejects_ema_weights(tmp_path):
    source = tmp_path / "ema.pt"
    _snapshot(source, step=10, samples=1280, value=1.0, ema=True)
    with pytest.raises(ValueError, match="raw model weights"):
        freeze_raw_checkpoint(source, tmp_path / "raw.pt", step=10, samples_seen=1280)


def test_latest_tie_does_not_regress_and_legacy_marker_seeds(tmp_path):
    snapshots = tmp_path / 'snapshots'
    first = _attempt(tmp_path, 'first', step=10, restarts=0)
    select_attempt(first, snapshots)
    select_attempt(_attempt(tmp_path, 'later', step=20, restarts=0), snapshots)
    select_attempt(_attempt(tmp_path, 'older', step=15, restarts=0), snapshots)
    same_step = _attempt(tmp_path, 'same-step', step=20, restarts=0)
    assert not select_attempt(same_step, snapshots)['latest_updated']
    assert torch.load(snapshots / LAST_BEST_FILENAME, weights_only=True)['step'] == 20
    assert torch.load(snapshots / BEST_FILENAME, weights_only=True)['step'] == 10
    (snapshots / LAST_BEST_FILENAME).unlink()
    (first / 'evaluated_raw.pt').unlink()
    select_attempt(first, snapshots)
    assert torch.load(snapshots / LAST_BEST_FILENAME, weights_only=True)['step'] == 10


def test_older_strict_improvement_replaces_both(tmp_path):
    snapshots = tmp_path / 'snapshots'
    select_attempt(_attempt(tmp_path, 'later', step=20, restarts=3), snapshots)
    select_attempt(_attempt(tmp_path, 'better', step=10, restarts=0), snapshots)
    for name in (BEST_FILENAME, LAST_BEST_FILENAME):
        assert torch.load(snapshots / name, weights_only=True)['step'] == 10


def test_recovery_between_first_and_latest_save(tmp_path, monkeypatch):
    from vesuvius.neural_tracing.fiber_trace_3d import reviewed_trace_selection as module
    snapshots = tmp_path / 'snapshots'
    select_attempt(_attempt(tmp_path, 'old', step=10, restarts=3), snapshots)
    better = _attempt(tmp_path, 'better', step=20, restarts=0)
    save = module._save_checkpoint
    def interrupted(path, payload):
        if path.name == LAST_BEST_FILENAME:
            raise RuntimeError('simulated crash')
        save(path, payload)
    monkeypatch.setattr(module, '_save_checkpoint', interrupted)
    with pytest.raises(RuntimeError, match='simulated crash'):
        select_attempt(better, snapshots)
    monkeypatch.setattr(module, '_save_checkpoint', save)
    finalize_attempt(better, snapshots)
    for name in (BEST_FILENAME, LAST_BEST_FILENAME):
        assert torch.load(snapshots / name, weights_only=True)['step'] == 20


def test_selection_is_idempotent_and_finalize_removes_transient_checkpoint(tmp_path):
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    attempt = _attempt(tmp_path, "attempt", step=5, restarts=3)
    first = select_attempt(attempt, snapshots)
    second = select_attempt(attempt, snapshots)
    assert second == first
    metrics, selection, output = finalize_attempt(attempt, snapshots)
    assert output == attempt and metrics["restarts_combined"] == 3
    assert selection == first
    assert not (attempt / "evaluated_raw.pt").exists()


def test_older_selection_record_remains_valid_after_later_improvement(tmp_path):
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    older = _attempt(tmp_path, "older", step=5, restarts=6)
    recorded = select_attempt(older, snapshots)
    select_attempt(_attempt(tmp_path, "newer", step=6, restarts=2), snapshots)
    assert select_attempt(older, snapshots) == recorded


def test_selection_rejects_corrupt_completed_record(tmp_path):
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    attempt = _attempt(tmp_path, "attempt", step=5, restarts=3)
    select_attempt(attempt, snapshots)
    record = json.loads((attempt / "checkpoint_selection.json").read_text())
    record["best_restarts_combined"] = 999
    (attempt / "checkpoint_selection.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="disagrees"):
        select_attempt(attempt, snapshots)


def test_reconcile_promotes_completed_attempt_after_interrupted_finalization(tmp_path):
    run = tmp_path / "run"
    root = run / "reviewed_trace_test"
    root.mkdir(parents=True)
    attempt = _attempt(root, ".step_00000009.attempt-1-1", step=9, restarts=2)
    snapshots = run / "snapshots"
    snapshots.mkdir()
    paths = reconcile_completed_attempts(run, snapshots)
    canonical = root / "step_00000009"
    assert paths == [canonical]
    assert canonical.is_dir()
    assert (canonical / "checkpoint_selection.json").is_file()
    assert not (canonical / "evaluated_raw.pt").exists()
    assert (snapshots / BEST_FILENAME).is_file()


def test_reconcile_ignores_incomplete_and_revoked_attempts(tmp_path):
    run = tmp_path / "run"
    root = run / "reviewed_trace_test"
    root.mkdir(parents=True)
    incomplete = root / ".step_00000007.attempt-1-1"
    incomplete.mkdir()
    revoked = _attempt(root, ".step_00000008.attempt-1-1", step=8, restarts=1)
    revoked.rename(root / f"{revoked.name}.revoked")
    snapshots = run / "snapshots"
    snapshots.mkdir()

    assert reconcile_completed_attempts(run, snapshots) == []
    assert not (snapshots / BEST_FILENAME).exists()
    assert incomplete.is_dir()


def test_selection_rejects_benchmark_identity_change(tmp_path):
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    select_attempt(_attempt(tmp_path, "first", step=1, restarts=5,
                            identity_salt="one"), snapshots)
    with pytest.raises(ValueError, match="benchmark identity changed"):
        select_attempt(_attempt(tmp_path, "second", step=2, restarts=4,
                                identity_salt="two"), snapshots)


@pytest.mark.parametrize("value", [True, -1, 1.5, float("inf"), float("nan")])
def test_completion_rejects_invalid_restart_metric(tmp_path, value):
    with pytest.raises(ValueError, match="nonnegative integer"):
        write_completion(
            tmp_path,
            metrics={"restarts_combined": value, "samples_seen": 1},
            checkpoint_sha256="a" * 64,
            identity={"sha256": "b" * 64},
        )


def test_selection_rejects_checkpoint_mutation_and_ema_source(tmp_path):
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    attempt = _attempt(tmp_path, "mutated", step=3, restarts=1)
    with (attempt / "evaluated_raw.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        select_attempt(attempt, snapshots)

    source = tmp_path / "ema.pt"
    _snapshot(source, step=1, samples=128, value=1.0, ema=True)
    with pytest.raises(ValueError, match="raw model weights"):
        freeze_raw_checkpoint(source, tmp_path / "ema-frozen.pt", step=1, samples_seen=128)


def test_benchmark_identity_ignores_checkpoint_and_output_but_not_workload(tmp_path):
    attempt = _attempt(tmp_path, "identity", step=1, restarts=1)
    job = json.loads((attempt / "job.json").read_text())
    workload = json.loads((attempt / "workload.json").read_text())
    original = benchmark_identity(job, workload)
    workload.update(checkpoint="elsewhere", checkpoint_sha256="0" * 64,
                    output_root="elsewhere", devices="0,1")
    assert benchmark_identity(job, workload) == original
    workload["evaluation"]["mode"] = "changed"
    assert benchmark_identity(job, workload) != original


def test_selection_scales_restarts_by_retained_length(tmp_path):
    snapshots = tmp_path / "snapshots"
    first = _attempt(tmp_path, "first", step=0, restarts=0, retained_percent=0.0)
    _, initial, _ = finalize_attempt(first, snapshots)
    assert initial["updated"] and initial["best_selection_score"] == float("inf")
    assert select_attempt(first, snapshots) == initial

    empty = select_attempt(_attempt(tmp_path, "empty", step=1, restarts=0, retained_percent=1.0), snapshots)
    assert empty["updated"] and empty["candidate_selection_score"] == pytest.approx(100.0)
    real = select_attempt(_attempt(tmp_path, "real", step=2, restarts=3, retained_percent=80.0), snapshots)
    assert real["updated"] and real["best_step"] == 2
    assert real["best_selection_score"] == pytest.approx(5.0) and real["best_restarts_combined"] == 3
    thin = select_attempt(_attempt(tmp_path, "thin", step=3, restarts=0, retained_percent=10.0), snapshots)
    assert not thin["updated"] and thin["best_step"] == 2
    nothing = select_attempt(_attempt(tmp_path, "nothing", step=4, restarts=0, retained_percent=0.0), snapshots)
    assert not nothing["updated"] and nothing["candidate_selection_score"] == float("inf")


@pytest.mark.parametrize("first, last, winner", [(1.1, 2.8, 2), (2.8, 1.1, 1)])
def test_resume_restart_only_tie(tmp_path, monkeypatch, first, last, winner):
    from vesuvius.neural_tracing.fiber_trace_3d import reviewed_trace_selection as module

    snapshots = tmp_path / "snapshots"
    root = tmp_path / "reviewed_trace_test"
    root.mkdir()
    older = _attempt(root, "step_00000001", step=1, restarts=0, retained_percent=first)
    newer = _attempt(root, ".step_00000002.attempt-1", step=2, restarts=0, retained_percent=last)
    with monkeypatch.context() as legacy:
        legacy.setattr(module, "selection_score", lambda metrics: metrics["restarts_combined"])
        finalize_attempt(older, snapshots)
        record = select_attempt(newer, snapshots)
    del record["candidate_selection_score"], record["best_selection_score"]
    (newer / "checkpoint_selection.json").write_text(json.dumps(record))

    canonical = root / "step_00000002"
    assert reconcile_completed_attempts(tmp_path, snapshots) == [canonical]
    assert select_attempt(canonical, snapshots) == record
    attempt = _attempt(root, "third", step=3, restarts=0, retained_percent=2.0)
    assert select_attempt(attempt, snapshots)["best_step"] == winner
    for name in (BEST_FILENAME, LAST_BEST_FILENAME):
        assert torch.load(snapshots / name, weights_only=True)["step"] == winner
