import io
import sys
import threading

from runners import run_sweep


def test_child_command_forwards_optional_wandb_group(tmp_path):
    args = run_sweep.build_parser().parse_args([
        "--inputs", str(tmp_path / "spiral-inputs.json"),
        "--object-store", str(tmp_path / "inputs.vcobj"),
        "--ink-volume", str(tmp_path / "ink"),
        "--output", str(tmp_path / "output"),
        "--config-folder", str(tmp_path / "configs"),
        "--sweep-config", str(tmp_path / "sweep.json"),
        "--wandb-group", "experiment",
        "--object-store-author", "sweeper",
    ])

    command = run_sweep.child_command(
        args, "baseline", tmp_path / "baseline.json", (0,))

    assert command[command.index("--wandb-group") + 1] == "experiment"
    assert command[command.index("--object-store") + 1] == str(tmp_path / "inputs.vcobj")
    assert command[command.index("--object-store-author") + 1] == "sweeper"


def test_sweep_parser_supports_opt_in_overwrite(tmp_path):
    args = run_sweep.build_parser().parse_args([
        "--inputs", str(tmp_path / "spiral-inputs.json"),
        "--object-store", str(tmp_path / "inputs.vcobj"),
        "--ink-volume", str(tmp_path / "ink"),
        "--config-folder", str(tmp_path / "configs"),
        "--sweep-config", str(tmp_path / "sweep.json"),
        "--overwrite",
    ])

    assert args.overwrite is True


def test_relay_logs_everything_and_echoes_only_live_fit_updates():
    source = io.StringIO(
        "loading configuration\n"
        "PROGRESS Optimizing — 200/1,000 iterations (20.0%) — 4.0 it/s\n"
        "step 200: loss = 12.5, patch = 3.0\n"
        "rendering output\n"
    )
    log = io.StringIO()
    console = io.StringIO()

    run_sweep._relay_child_output(
        source, log, "baseline", console, threading.Lock())

    assert log.getvalue() == (
        "loading configuration\n"
        "PROGRESS Optimizing — 200/1,000 iterations (20.0%) — 4.0 it/s\n"
        "step 200: loss = 12.5, patch = 3.0\n"
        "rendering output\n"
    )
    assert console.getvalue() == (
        "[baseline] PROGRESS Optimizing — 200/1,000 iterations (20.0%) — 4.0 it/s\n"
        "[baseline] step 200: loss = 12.5, patch = 3.0\n"
    )


def test_relay_keeps_the_log_when_the_console_cannot_encode_the_line(tmp_path):
    source = io.StringIO("PROGRESS Optimizing → 1/2 iterations\n")
    log_path = tmp_path / "child.log"
    # cp1252 cannot encode the arrow, like a Windows console redirected to a
    # file; the live echo is best effort, the log is not.
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")

    with log_path.open("w", encoding="utf-8") as log:
        run_sweep._relay_child_output(
            source, log, "baseline", console, threading.Lock())

    assert log_path.read_text(encoding="utf-8") == (
        "PROGRESS Optimizing → 1/2 iterations\n"
    )


def test_started_child_is_unbuffered_and_final_output_is_drained(tmp_path):
    log_path = tmp_path / "child.log"
    console = io.StringIO()
    command = [
        sys.executable,
        "-c",
        "import os; "
        # The arrow is outside the Windows ANSI code page, so the child must be
        # told to write UTF-8 and the log must be able to store it.
        "print('PROGRESS Optimizing → 1/2 iterations'); "
        "print('step 200: loss = 1.0'); "
        "print('unbuffered=' + os.environ.get('PYTHONUNBUFFERED', ''))",
    ]

    with log_path.open("a", encoding="utf-8") as log:
        process, relay = run_sweep._start_child(
            command, log, "trial", console, threading.Lock())
        assert process.wait(timeout=10) == 0
        relay.join(timeout=10)
        assert not relay.is_alive()

    assert log_path.read_text(encoding="utf-8").splitlines() == [
        "PROGRESS Optimizing → 1/2 iterations",
        "step 200: loss = 1.0",
        "unbuffered=1",
    ]
    assert console.getvalue().splitlines() == [
        "[trial] PROGRESS Optimizing → 1/2 iterations",
        "[trial] step 200: loss = 1.0",
    ]
