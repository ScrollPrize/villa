"""Where a pair stands, and moving it on: the stages, their state, and their jobs.

State is never stored as such; it is read off the files, as make does. Every automatic stage
leaves a stamp, `work/stages/<stage>.json`, naming the digests of what it ran on -- the
outputs of the stages it needs, and its parameters -- and the digests of what it wrote. A
stage is

    done      its stamp says it finished, and what it ran on has not changed since
    stale     it finished, but on inputs that have changed since (new answers, more patches)
    running   a job holds its lock and is alive
    failed    its last job failed; the stamp keeps the error and the log
    ready     everything it needs is done, and it is automatic
    waiting   everything it needs is done, and a person is next
    blocked   something it needs, or runs after, is not done

A human stage is done when its answers say so (see `Stage.complete`); its digest is the
digest of its `identity` -- what the person decided, and nothing else: the answers, not the
notes beside them, the pictures they were shown, or when. So a new answer makes everything
after it stale, and a rerun of scoring picks it up, while a note does not. The event log
keeps all of it, for provenance; identity is only what the stages after it rest on.

    <pair>/                  the record (see record.py), shared
    <pair>/work/stages/      stamps and logs
    <pair>/work/...          everything a stage writes that can be recomputed
"""

import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import record as rec

DONE, STALE, RUNNING, FAILED, READY, WAITING, BLOCKED = (
    "done", "stale", "running", "failed", "ready", "waiting", "blocked")


@dataclass
class Stage:
    name: str
    title: str
    needs: tuple = ()
    # Stages that must be done before this one runs, though it does not rest on their output:
    # a change to them never makes it stale.
    after: tuple = ()
    # Automatic: `run(pair, params)` does the work and returns the paths it wrote, relative
    # to the pair. Human: None, and `complete(pair, params)` says whether the answers suffice.
    run: Optional[Callable] = None
    complete: Optional[Callable] = None
    # A human stage's output for the stages after it: `identity(pipeline)`, JSON-able.
    identity: Optional[Callable] = None
    params: dict = field(default_factory=dict)

    @property
    def human(self):
        return self.run is None


def digest_files(directory, paths):
    """One digest over files, in order; a missing file counts as empty, by name."""
    hasher = hashlib.sha256()
    for path in paths:
        hasher.update(str(path).encode() + b"\0")
        target = Path(directory) / path
        if target.is_file():
            hasher.update(target.read_bytes())
        hasher.update(b"\1")
    return hasher.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def code_version():
    """The commit the code runs from, and whether the tree differs from it."""
    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=here,
                                    capture_output=True, text=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


class Pipeline:
    """The stages of one pair, over its folder."""

    def __init__(self, directory, stages, params=None, *, params_file=None):
        self.directory = Path(directory)
        self.record = rec.Record(self.directory)
        self.stages = {stage.name: stage for stage in stages}
        self.order = [stage.name for stage in stages]
        for stage in stages:
            for need in stage.needs:
                if self.order.index(need) >= self.order.index(stage.name):
                    raise ValueError(f"{stage.name} needs {need}, which must come before it")
        self.params = params or {}
        self.params_file = params_file
        self._reload_params()

    # ---------------------------------------------------------------------- the files

    def work(self, *parts):
        return self.directory.joinpath("work", *parts)

    def stamp_path(self, name):
        return self.work("stages", f"{name}.json")

    def stamp(self, name):
        path = self.stamp_path(name)
        return json.loads(path.read_text()) if path.exists() else None

    def _write_stamp(self, name, stamp):
        path = self.stamp_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        scratch = path.with_name(path.name + ".tmp")
        scratch.write_text(json.dumps(stamp, indent=1) + "\n")
        os.replace(scratch, path)

    def lock_path(self, name):
        return self.work("stages", f"{name}.lock")

    def log_path(self, name):
        return self.work("stages", f"{name}.log")

    def _reload_params(self):
        if self.params_file is not None:
            self.params = self.record.read(self.params_file) if self.record.exists(self.params_file) else {}
            self.params.pop("schema", None)

    def stage_params(self, name):
        return self.stages[name].params | self.params.get(name, {})

    # ---------------------------------------------------------------------- the state

    def output_digest(self, name):
        """What a stage's dependents ran on: its outputs, or a human stage's answers."""
        stage = self.stages[name]
        if stage.human:
            return digest_json(stage.identity(self))
        stamp = self.stamp(name)
        return None if stamp is None else stamp.get("output_digest")

    def inputs(self, name):
        return {"needs": {need: self.output_digest(need) for need in self.stages[name].needs},
                "params": digest_json(self.stage_params(name))}

    def running(self, name):
        lock = self.lock_path(name)
        if not lock.exists():
            return False
        try:
            os.kill(int(lock.read_text().split()[0]), 0)
            return True
        except (ValueError, ProcessLookupError, PermissionError, IndexError):
            return False

    def state(self, name, _memo=None):
        memo = {} if _memo is None else _memo
        if name in memo:
            return memo[name]
        stage = self.stages[name]
        needs_done = all(self.state(need, memo) == DONE for need in stage.needs)
        if stage.human:
            result = (BLOCKED if not needs_done else
                      DONE if stage.complete(self, self.stage_params(name)) else WAITING)
        elif self.running(name):
            result = RUNNING
        else:
            stamp = self.stamp(name)
            if stamp and stamp.get("status") == "failed" and stamp.get("inputs") == self.inputs(name):
                result = FAILED
            elif stamp and stamp.get("status") == "ok":
                # A result whose own inputs still match waits, too, while a stage before it
                # runs again: what it rests on is about to change.
                result = (BLOCKED if not needs_done else
                          DONE if stamp.get("inputs") == self.inputs(name) else STALE)
            else:
                result = READY if needs_done else BLOCKED
            if result in (READY, STALE) and any(self.state(other, memo) != DONE for other in stage.after):
                result = BLOCKED
        memo[name] = result
        return result

    def states(self):
        memo = {}
        return {name: self.state(name, memo) for name in self.order}

    # ----------------------------------------------------------------------- the jobs

    def run_stage(self, name):
        """Run one automatic stage here and now, under its lock; stamp the result."""
        stage = self.stages[name]
        if stage.human:
            raise ValueError(f"{name} is a person's stage")
        lock = self.lock_path(name)
        lock.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if self.running(name):
                raise RuntimeError(f"{name} is already running")
            lock.unlink()
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(descriptor, f"{os.getpid()}\n".encode())
        os.close(descriptor)
        inputs, params = self.inputs(name), self.stage_params(name)
        stamp = {"stage": name, "inputs": inputs, "params": params, "code": code_version(),
                 "started": rec.now()}
        self.record.log("job-started", stage=name, params=params)
        try:
            written = list(stage.run(self, params) or [])
            stamp |= {"status": "ok", "finished": rec.now(), "outputs": written,
                      "output_digest": digest_files(self.directory, written)}
            self.record.log("job-finished", stage=name, outputs=written)
        except Exception as error:   # noqa: BLE001 - a stage's failure is recorded, not raised
            stamp |= {"status": "failed", "finished": rec.now(),
                      "error": f"{type(error).__name__}: {error}",
                      "traceback": traceback.format_exc()}
            self.record.log("job-failed", stage=name, error=stamp["error"])
        finally:
            self._write_stamp(name, stamp)
            lock.unlink(missing_ok=True)
        return stamp

    def start(self, name, command):
        """Start a stage as a background job: `command` (a list) is run with its output going
        to the stage's log, detached from the caller."""
        log = self.log_path(name)
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as handle:
            handle.write(f"\n--- {rec.now()} {' '.join(command)}\n")
            handle.flush()
            return subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True,
                                    cwd=Path(__file__).resolve().parent.parent)

    def advance(self, launch):
        """Start every ready or stale automatic stage; `launch(name)` starts one. Returns the
        states before, and the stages started."""
        states = self.states()
        started = [name for name in self.order
                   if states[name] in (READY, STALE) and not self.stages[name].human]
        for name in started:
            launch(name)
        return states, started

    def run_through(self, launch, poll_s=1.0):
        """Run stages until a person is next, everything is done or a stage failed, and return
        the states then. `launch(name)` starts one and returns its process; the process must
        not start the stages after it, which is done here. A stage that failed on what it needs
        now is not tried again, and the ones beside it run to their end."""
        jobs = {}
        while True:
            finished = [name for name, job in jobs.items() if job.poll() is not None]
            self._reload_params()
            for name in finished:
                if jobs.pop(name).returncode and self.state(name) != FAILED:
                    raise RuntimeError(f"the job of {name} ended without a result; see {self.log_path(name)}")
            states = self.states()
            for name in self.order:
                if name not in jobs and not self.stages[name].human and states[name] in (READY, STALE):
                    jobs[name] = launch(name)
            if not jobs and RUNNING not in states.values():
                return states
            time.sleep(poll_s)

    def adopt_needs(self, name, reason):
        """After a change to what a stage needs (not to what it does), take its finished
        result as resting on the new needs, instead of running it again. Only the needs
        change: its parameters must match, and a stage whose new needs are not all done is
        left alone. The old stamp is kept beside, and the change is logged with `reason`."""
        stamp = self.stamp(name)
        if not stamp or stamp.get("status") != "ok":
            raise ValueError(f"{name} has no finished result to keep")
        inputs = self.inputs(name)
        if stamp["inputs"]["params"] != inputs["params"]:
            raise ValueError(f"{name} ran with other parameters; run it again instead")
        if not all(self.state(need) == DONE for need in self.stages[name].needs):
            raise ValueError(f"what {name} needs is not done yet")
        if stamp["inputs"] == inputs:
            return False
        history = self.work("stages", "history")
        history.mkdir(parents=True, exist_ok=True)
        (history / f"{name}.{rec.now().replace(':', '')}.json").write_text(json.dumps(stamp, indent=1) + "\n")
        self._write_stamp(name, stamp | {"inputs": inputs, "adopted": {"at": rec.now(), "reason": reason,
                                                                        "needs_were": stamp["inputs"]["needs"]}})
        self.record.log("needs-adopted", stage=name, reason=reason, were=stamp["inputs"]["needs"],
                        now=inputs["needs"])
        return True

    def redo(self, name):
        """Make a stage and everything after it that depends on it run again. Its stamp is
        kept beside, so what it was is not lost."""
        affected = self.downstream(name)
        for stage in affected:
            stamp = self.stamp_path(stage)
            if stamp.exists():
                history = self.work("stages", "history")
                history.mkdir(parents=True, exist_ok=True)
                os.replace(stamp, history / f"{stage}.{rec.now().replace(':', '')}.json")
        self.record.log("redo", stage=name, affected=affected)
        return affected

    def downstream(self, name):
        found = [name]
        for other in self.order:
            if any(need in found for need in self.stages[other].needs) and other not in found:
                found.append(other)
        return [stage for stage in found if not self.stages[stage].human]


def main_job(pipeline, name):
    """Entry point of a background job: run the stage, exit 1 if it failed."""
    stamp = pipeline.run_stage(name)
    if stamp["status"] != "ok":
        print(stamp.get("traceback", stamp.get("error")), file=sys.stderr)
        return 1
    return 0
