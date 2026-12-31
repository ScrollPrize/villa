"""Default CPU supervisor entry point for cooperative Fiber training.

The manager grants metadata reservations; only gated child processes initialize
CUDA. This module does not create a second training algorithm.
"""

from dataclasses import dataclass
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from copy import deepcopy
import json
import os
import signal
import time

from .cooperative_resources import MemoryCalibration
from .training_state import checkpoint_sources, config_fingerprint
from .training_trace_benchmark import run_job


@dataclass(frozen=True)
class LaunchSettings:
    socket: str
    request: dict
    calibration: MemoryCalibration | None
    batch_size: int
    max_steps: int
    workers: int
    slots: int
    initial: int
    queue_depth: int

    @property
    def disconnect_grace_seconds(self):
        return None if self.calibration is None and self.request['exclusive'] else 60


def launch_settings(raw, *, socket=None):
    """Validate without querying a GPU or opening any dataset."""
    training = raw.get("training", {})
    settings = training.get("cooperative", {})
    if not isinstance(settings, dict):
        raise ValueError("training.cooperative must be an object")
    unknown = set(settings) - {"socket", "request", "memory_calibration", "input_queue_depth", "priority",
                               "startup_calibration", "startup_inventory", "startup_calibration_scope"}
    if unknown:
        raise ValueError(f"unknown cooperative settings: {sorted(unknown)}")
    from villa_gpu_manager.paths import default_socket_path
    if socket is None:
        socket = settings["socket"] if "socket" in settings else default_socket_path()
    if not isinstance(socket, str) or not socket:
        raise ValueError("cooperative training requires a filesystem socket path")
    request = settings.get("request")
    if not isinstance(request, dict):
        raise ValueError("cooperative training requires a complete resource request")
    observation = settings.get("memory_calibration", {})
    from .cooperative_setup import validate_calibration
    startup = settings.get("startup_calibration", False)
    calibration = None if startup else validate_calibration(raw, observation)

    def positive(value, name):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return value

    batch = positive(training.get("optimizer_global_batch_size"), "optimizer_global_batch_size")
    max_steps = positive(training.get("max_steps"), "max_steps")
    workers = positive(training.get("sample_pipeline_workers"), "sample_pipeline_workers")
    slots = positive(training.get("sample_pipeline_slots", 512), "sample_pipeline_slots")
    initial = positive(training.get("sample_pipeline_initial_in_flight", 16), "sample_pipeline_initial_in_flight")
    queue_depth = positive(settings.get("input_queue_depth", 2), "input_queue_depth")
    if slots < batch:
        raise ValueError("sample_pipeline_slots must fit one effective batch")
    workers = min(workers, positive(request.get("max_cpu_cores"), "max_cpu_cores"))
    positive(request.get("max_gpus"), "max_gpus")
    # world_size in calibration rows is provenance. The measured per-device
    # budgets (including reserve) determine microbatch size on every replica.
    if calibration is not None and calibration.microbatch_for(positive(request.get("min_vram_bytes_per_gpu"), "min_vram_bytes_per_gpu")) < 1:
        raise ValueError("minimum VRAM request cannot fit a measured microbatch")
    if training.get("sync_batchnorm", False) or training.get("ddp_broadcast_buffers", False):
        raise ValueError("cooperative training requires sync_batchnorm=false and ddp_broadcast_buffers=false")
    if training.get("profile_replay_batch") or training.get("profile_replay_cpu_batch"):
        raise ValueError("cooperative training does not accept synthetic replay input")
    if str(training.get("device", "auto")).split(":")[0] not in ("auto", "cuda"):
        raise ValueError("cooperative training requires CUDA, not a CPU training config")
    return LaunchSettings(str(Path(socket).expanduser()), dict(request), calibration,
                          batch, max_steps, workers, slots, min(initial, slots), queue_depth)


def run_cooperative_training(config_path, *, socket=None, resume_checkpoint=None,
                             test_hang_diagnostics=False):
    import torch
    from villa_gpu_manager.client import Client
    from villa_gpu_manager.supervisor import Supervisor
    from villa_gpu_manager.stop_guard import StopGuard
    from .cooperative_cohort import FiberCohort
    from .cooperative_logging import WriterHub
    from .cooperative_maintenance import MaintenanceMailbox
    from .sample_broker import CanonicalSampleBroker
    from .loader import load_config
    from .train import _load_raw_config, _make_summary_writer, _training_cuda_value_augmentation

    if torch.cuda.is_initialized():
        raise RuntimeError("cooperative supervisor must start before CUDA initialization")
    config_path = Path(config_path).resolve()
    raw = _load_raw_config(config_path)
    original_raw = deepcopy(raw)
    from .cooperative_setup import prepare_settings
    raw = prepare_settings(config_path, raw, socket=socket)
    settings = launch_settings(raw, socket=socket)
    fingerprint = config_fingerprint(raw)
    training = raw.get("training", {})
    resume, _initialize_from = checkpoint_sources(raw, resume_checkpoint)
    start_step = 0
    if resume is not None:
        # Same trusted checkpoint assumption as the ordinary trainer. Do not
        # construct a model/optimizer (or CUDA context) in the CPU supervisor.
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        start_step = int(checkpoint["step"])
        del checkpoint
    if not 0 <= start_step < settings.max_steps:
        raise ValueError("resume step must precede max_steps")
    from .run_layout import resolve_run_date
    overrides = {
        "bounded_gradient_accumulation": True, "sync_batchnorm": False,
        "ddp_broadcast_buffers": False,
        "device": "cuda:0",
        "sample_axis_logging": True,
        "run_datestr": resolve_run_date(raw),
        "test_hang_diagnostics_enabled": bool(test_hang_diagnostics or training.get("test_hang_diagnostics_enabled", False)),
    }
    from .train import _resolve_run_layout
    from .reviewed_trace_selection import reconcile_completed_attempts
    run_dir, snapshot_dir = _resolve_run_layout(
        raw, date_str_override=overrides["run_datestr"]
    )
    reconciled = reconcile_completed_attempts(run_dir, snapshot_dir)
    for path in reconciled:
        print(f"fiber cooperative: reconciled completed reviewed trace {path}", flush=True)
    broker = None
    startup = None
    startup_complete = False
    startup_run_done = False
    if settings.calibration is None:
        from .memory_calibration import StartupMemoryCalibration
        target = min(int(raw.get("batch_size", training.get("batch_size", 16))),
                     max(1, settings.batch_size // settings.request["max_gpus"]))
        group_size = 2 if raw.get("embedding", {}).get("paired_patches", False) else 1
        target = max(group_size, target // group_size * group_size)
        startup = StartupMemoryCalibration(fingerprint, target_microbatch=target, sample_group_size=group_size)
        overrides["evaluation_microbatch_size"] = group_size
    elif any(row.get("evaluation_microbatch_size") == 1
             for row in training["cooperative"]["memory_calibration"]["observations"]):
        overrides["evaluation_microbatch_size"] = 1
    elif raw.get("embedding", {}).get("paired_patches", False):
        overrides["evaluation_microbatch_size"] = 2
    hub = WriterHub(_make_summary_writer)
    maintenance_mailbox = MaintenanceMailbox()

    def observe_startup(rows, progress):
        nonlocal startup_complete, startup_run_done
        startup.observe(rows, progress)
        if not startup.ready:
            return
        measured_size = startup.microbatch_size
        next_size = startup.complete_size(supervisor.grant)
        print(f"fiber cooperative: measured real startup microbatch={measured_size} "
              f"step={progress['step']} next_microbatch={next_size}", flush=True)
        if next_size is not None and not progress["done"]:
            supervisor.restart_cohort()
        else:
            from .memory_calibration import calibration_report_path
            report = startup.report()
            target = calibration_report_path(config_path, original_raw)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(target)
            print(f"fiber cooperative: measured memory profile saved={target}", flush=True)
            startup_complete = True
            startup_run_done = bool(progress["done"])
            supervisor.stop("startup calibrated")

    def cohort_factory(grant, state):
        nonlocal broker
        if config_fingerprint(_load_raw_config(config_path)) != fingerprint:
            raise ValueError("training config changed while the cooperative task was running")
        if broker is None:
            broker = CanonicalSampleBroker.create(
                config_path=config_path, loader_config=load_config(config_path),
                start_step=start_step, max_steps=settings.max_steps,
                effective_batch_size=settings.batch_size, workers=settings.workers,
                slot_count=settings.slots, initial_in_flight=settings.initial,
                sample_index_limit=training.get("max_sample_index", 0),
                defer_cuda_value_augmentation=_training_cuda_value_augmentation(training),
                training_overrides=overrides,
                on_process_start=stop_guard.register,
            )
        cohort = FiberCohort(config_path=config_path, grant=grant, state=state, broker=broker,
            calibration=settings.calibration, queue_depth=settings.queue_depth,
            writer_factory=hub.proxy_factory, resume_checkpoint=resume, training_overrides=overrides,
            calibration_observations=training["cooperative"].get("memory_calibration", {}).get("observations", ()),
            startup_microbatch_size=startup.microbatch_size if startup is not None else None,
            startup_reserve_bytes=startup.reserve_bytes if startup is not None else 4 * 1024**3,
            on_startup_observation=observe_startup if startup is not None else None,
            on_process_start=stop_guard.register,
            maintenance_mailbox=maintenance_mailbox)
        return cohort

    client = Client(settings.socket)
    supervisor = Supervisor(client, label=str(training.get("run_name", config_path.stem)),
        request=settings.request, cohort_factory=cohort_factory, dispose_state=lambda state: state.close(),
        pausable=startup is None, adaptable=startup is None,
        disconnect_grace_seconds=settings.disconnect_grace_seconds)
    interrupted = False
    stop_guard = StopGuard()

    def stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True
        stop_guard.stop()
        supervisor.stop("interrupted")

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    last_status = None
    maintenance_future = None
    maintenance_thread = None
    maintenance_cancel = None
    maintenance_owner = None
    maintenance_token = None
    maintenance_attempt = None
    maintenance_attempt_index = 0

    def grant_key(grant):
        return (
            int(grant["cpu_cores"]),
            tuple(sorted((str(gpu), int(vram)) for gpu, vram in grant["gpus"].items())),
        )

    def applied_ownership_token():
        task = client.task
        if (not supervisor.connected or supervisor.cohort is None
                or supervisor.status != "running" or not isinstance(task, dict)
                or task.get("phase") != "applied"):
            return None
        return client.epoch, supervisor.generation, grant_key(supervisor.grant)

    def owner_is_current():
        return (
            maintenance_owner is not None
            and supervisor.cohort is maintenance_owner
            and maintenance_owner.maintenance_ready
            and maintenance_token == (
                client.epoch, supervisor.generation, grant_key(supervisor.grant)
            )
        )

    def start_reviewed_trace(request, token):
        nonlocal maintenance_future, maintenance_thread, maintenance_cancel
        nonlocal maintenance_owner, maintenance_token, maintenance_attempt
        nonlocal maintenance_attempt_index
        from .train import _reviewed_trace_test_config
        from .reviewed_trace_selection import freeze_trace_checkpoint
        trace = _reviewed_trace_test_config(training)
        if trace is None:
            raise RuntimeError("reviewed trace boundary has no configured test")
        step = int(request["step"])
        weights = trace.get("weights", "ema_0p999")
        checkpoint = snapshot_dir / ("current.pt" if weights == "raw" else "current_ema_0p999.pt")
        if not checkpoint.is_file():
            raise RuntimeError(f"reviewed trace checkpoint is missing: {checkpoint}")
        root = run_dir / "reviewed_trace_test"
        output = root / f"step_{step:08d}"
        if output.exists():
            raise RuntimeError(f"reviewed trace result already exists: {output}")
        maintenance_attempt_index += 1
        attempt = root / f".step_{step:08d}.attempt-{os.getpid()}-{maintenance_attempt_index}"
        attempt.mkdir(parents=True, exist_ok=False)
        frozen = attempt / f"evaluated_{weights}.pt"
        checkpoint_sha256 = freeze_trace_checkpoint(
            checkpoint, frozen, step=step,
            samples_seen=int(request["samples_seen"]), weights=weights,
        )
        job = {
            "step": step,
            "samples_seen": int(request["samples_seen"]),
            "checkpoint": str(frozen),
            "checkpoint_sha256": checkpoint_sha256,
            "weights": weights,
            "presence_cutoff": trace.get("presence_cutoff", .25),
            "output_root": str(attempt),
            "template": str(Path(trace["template"]).expanduser().resolve()),
            "split_root": str(Path(trace["split_root"]).expanduser().resolve()),
            "native_binary": str(Path(trace["native_binary"]).expanduser().resolve()),
            "devices": ",".join(str(index) for index in range(len(supervisor.grant["gpus"]))),
            "gpu_grant": dict(sorted(supervisor.grant["gpus"].items())),
            # This process remains inside the existing manager task's process
            # tree and uses its unchanged grant. It must not register a second
            # overlapping task.
            "inherited_manager_grant": True,
        }
        job_path = attempt / "job.json"
        job_path.write_text(json.dumps(job, indent=2) + "\n")
        from concurrent.futures import Future
        import threading
        maintenance_cancel = threading.Event()
        maintenance_future = Future()
        maintenance_owner = supervisor.cohort
        maintenance_token = token
        maintenance_attempt = attempt
        maintenance_mailbox.begin_attempt(request, token)
        factory = maintenance_owner.resident_worker_factory(maintenance_cancel)
        future = maintenance_future
        def evaluate():
            try:
                future.set_result(run_job(job_path, worker_factory=factory,
                                          cancel_event=maintenance_cancel,
                                          on_process_start=stop_guard.register))
            except BaseException as error:
                future.set_exception(error)
        maintenance_thread = threading.Thread(target=evaluate, name="training-trace")
        maintenance_thread.start()
        print(f"fiber cooperative: resident reviewed trace started step={step} "
              f"weights={weights} presence_cutoff={job['presence_cutoff']} "
              f"output={attempt} generation={token[1]}", flush=True)

    def finish_reviewed_trace(request):
        nonlocal maintenance_future, maintenance_attempt, maintenance_owner, maintenance_token
        from .reviewed_trace_selection import finalize_attempt
        maintenance_future.result()
        maintenance_thread.join()
        output = maintenance_attempt
        canonical = output.parent / f"step_{int(request['step']):08d}"
        metrics, selection, output = finalize_attempt(output, snapshot_dir, canonical=canonical)
        if hub.writer is not None:
            for key in ("restarts_forward", "restarts_reverse", "restarts_combined",
                        "reference_mm_forward", "reference_mm_reverse", "reference_mm_combined",
                        "implied_mean_mm_forward", "implied_mean_mm_reverse",
                        "implied_mean_mm_combined", "wall_seconds"):
                hub.writer.add_scalar(f"reviewed_trace/{key}", metrics[key], int(request["samples_seen"]))
            for key, value in metrics.items():
                if key.startswith('retained_'):
                    hub.writer.add_scalar(f'reviewed_trace/{key}', value, int(request['samples_seen']))
            hub.writer.add_scalar("reviewed_trace/selection_score",
                                  selection["candidate_selection_score"], int(request["samples_seen"]))
            hub.writer.flush()
        print(f"fiber cooperative: reviewed trace complete step={request['step']} "
              f"combined_restarts={metrics['restarts_combined']} "
              f"selection_score={selection['candidate_selection_score']:.3f} "
              f"best_reviewed_trace={selection['best_restarts_combined']} "
              f"best_selection_score={selection['best_selection_score']:.3f} "
              f"selected={selection['selected']}", flush=True)
        maintenance_mailbox.end_attempt(maintenance_token)
        maintenance_mailbox.complete(request)
        maintenance_owner.finish_maintenance()
        maintenance_future = maintenance_attempt = maintenance_owner = maintenance_token = None

    def cancel_reviewed_trace(reason):
        nonlocal maintenance_future, maintenance_attempt, maintenance_owner, maintenance_token
        if maintenance_future is None:
            return
        maintenance_cancel.set()
        if not maintenance_future.done():
            return
        maintenance_thread.join()
        # The callable's finally block has joined all tile workers and cleaned
        # prediction buffers before ownership can be released.
        try:
            maintenance_future.result()
        except BaseException as error:
            print(f"fiber cooperative: cancelled trace: {type(error).__name__}: {error}", flush=True)
        if maintenance_attempt is not None and maintenance_attempt.exists():
            for name in ("evaluated_raw.pt", "evaluated_ema_0p999.pt"):
                (maintenance_attempt / name).unlink(missing_ok=True)
            maintenance_attempt.rename(maintenance_attempt.with_name(
                maintenance_attempt.name + f".revoked-{time.time_ns()}"))
        maintenance_mailbox.end_attempt(maintenance_token)
        maintenance_owner.finish_maintenance()
        maintenance_future = maintenance_attempt = maintenance_owner = maintenance_token = None
        print(f"fiber cooperative: reviewed trace deferred reason={reason}; request remains pending", flush=True)
    try:
        while True:
            stop_guard.check()
            if supervisor.error is None:
                try:
                    hub.poll()
                except Exception as error:
                    supervisor.fail(error)
            supervisor.tick()
            request = maintenance_mailbox.request
            if maintenance_future is not None:
                if not owner_is_current() or maintenance_cancel.is_set():
                    cancel_reviewed_trace("manager allocation changed")
                elif maintenance_future.done():
                    finish_reviewed_trace(request)
            request = maintenance_mailbox.request
            if (request is not None and maintenance_future is None
                    and supervisor.cohort is not None):
                supervisor.cohort.begin_maintenance()
                token = applied_ownership_token()
                if supervisor.cohort.maintenance_ready and token is not None:
                    start_reviewed_trace(request, token)
            status = (supervisor.status, supervisor.generation)
            if status != last_status:
                reason = (client.task or {}).get("reason")
                print(f"fiber cooperative: task={client.task_id} phase={status[0]} generation={status[1]} "
                      f"allocation={supervisor.grant} reason={reason}", flush=True)
                last_status = status
            if supervisor.finished:
                if startup_complete and not startup_run_done and not interrupted and supervisor.error is None:
                    if supervisor.cohort is not None:
                        raise RuntimeError("startup workers must join before adaptive registration")
                    # Protocol v1 capabilities are immutable. Retain this real
                    # run's RAM state and broker, finish the exclusive task,
                    # then register adaptive ownership as the same training run.
                    state = supervisor.state
                    next_raw = deepcopy(original_raw)
                    next_raw.setdefault("training", {}).setdefault("cooperative", {})["memory_calibration"] = startup.report()
                    raw = prepare_settings(config_path, next_raw, socket=socket)
                    settings = launch_settings(raw, socket=socket)
                    training = raw["training"]
                    startup = None
                    startup_complete = False
                    client = Client(settings.socket)
                    next_supervisor = Supervisor(client, label=str(training.get("run_name", config_path.stem)),
                        request=settings.request, cohort_factory=cohort_factory, state=state,
                        dispose_state=lambda value: value.close(), disconnect_grace_seconds=60)
                    supervisor.state = None
                    supervisor = next_supervisor
                    last_status = None
                    print("fiber cooperative: startup workers joined; registering adaptive continuation of the same run", flush=True)
                else:
                    break
            time.sleep(0.005)
        if supervisor.error is not None:
            raise RuntimeError("cooperative training failed") from supervisor.error
        if interrupted:
            raise KeyboardInterrupt
    finally:
        # Fatal parent-side errors must not strand owned compute children. No
        # release is claimed until actual joins have succeeded.
        # Execute every cleanup even if a writer/queue close raises. Register
        # in reverse order: workers must join before their CPU resources close.
        if not stop_guard.stopping:
            stop_guard.stop()
        if maintenance_future is not None:
            maintenance_cancel.set()
            if supervisor.cohort is not None:
                supervisor.cohort.gpu.abort()
            maintenance_thread.join()
            cancel_reviewed_trace("training supervisor stopping")
        with ExitStack() as cleanup:
            cleanup.callback(stop_guard.close)
            for sig, handler in previous.items():
                cleanup.callback(signal.signal, sig, handler)
            if supervisor.state is not None:
                cleanup.callback(supervisor.state.close)
            cleanup.callback(client.close)
            cleanup.callback(hub.close)
            if broker is not None:
                cleanup.callback(broker.close)
            if supervisor.cohort is not None:
                cleanup.callback(supervisor.cohort.abort)
