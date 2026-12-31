"""POSIX subprocess isolation with bounded pipes, cancellation and process cleanup.

Only Runner constructs executable commands. execute is the mechanism, accepting a
trusted argument vector; it is never exposed through HTTP. Polling blocks in the
selector and has a 50 ms cancellation observation bound, excluding OS scheduling.
"""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import psutil

from signal_foundry.boundary import MAX_EVIDENCE_BYTES, MAX_REQUEST_BYTES, FoundryError

_REAP_SECONDS = 2.0
_EXIT_GRACE_SECONDS = 0.05


def _exited(pid: int) -> bool:
    """Observe termination without freeing the leader's process group ID."""
    if hasattr(os, "waitid"):
        event = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        return event is not None and event.si_pid == pid
    # Python 3.12 on macOS lacks waitid. Do not poll via Popen, which would
    # reap the group leader before the final signal to its descendants.
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True
    except psutil.AccessDenied as exc:
        raise FoundryError(
            "worker_monitor", "Worker exit monitoring became unavailable.", 503
        ) from exc


def _await_exit(pid: int, deadline: float, cancel: threading.Event) -> None:
    """A worker may close all pipes before exiting. Keep cancellation active."""
    while not _exited(pid):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FoundryError(
                "worker_timeout", "Worker did not exit within its budget.", 504
            )
        if cancel.wait(min(0.01, remaining)):
            raise FoundryError("cancelled", "Research was cancelled.", 409)


def _stop_group(process: subprocess.Popen[bytes]) -> None:
    """Signal only the owned group, while its leader still reserves the ID."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError as denied:
        # Darwin can report EPERM when the last member is already a zombie.
        # Accept only a reaped child AND a group that has ceased to exist.
        # Once the PID can be reused, signal zero is the only safe probe.
        try:
            process.wait(timeout=_EXIT_GRACE_SECONDS)
        except subprocess.TimeoutExpired as timeout:
            raise denied from timeout
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        raise
    process.wait(timeout=_REAP_SECONDS)


def _reap(process: subprocess.Popen[bytes]) -> None:
    """Bound final cleanup. Never return evidence if containment is uncertain."""
    try:
        _stop_group(process)
    except (OSError, subprocess.TimeoutExpired) as exc:
        failure = FoundryError(
            "worker_cleanup", "Worker shutdown could not be confirmed.", 503
        )
        if process.returncode is None:
            try:
                process.kill()
                process.wait(timeout=_REAP_SECONDS)
            except (OSError, subprocess.TimeoutExpired) as final:
                raise failure from final
        raise failure from exc


def execute(
    command: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    payload: bytes,
    cancel: threading.Event,
    timeout: float,
    maximum_output: int = MAX_EVIDENCE_BYTES,
    maximum_rss: int = 2 * 1024**3,
) -> bytes:
    """Return bounded stdout or raise a sanitized, cause-preserving failure.

    The stdout/stderr cap is shared. Close every pipe and stop the isolated
    group before accepting output. Unconfirmed cleanup fails closed. Two
    bounded two-second reap attempts can extend the work deadline on failure.
    No shell or preexec callback runs. The child sets its own POSIX resource limits.
    """
    if (
        os.name != "posix"
        or not 0 < timeout <= 180
        or len(payload) > MAX_REQUEST_BYTES
        or not 64 << 20 <= maximum_rss <= 8 << 30
    ):
        raise FoundryError("execution_policy", "Unsupported process policy.")
    if cancel.is_set():
        raise FoundryError("cancelled", "Research was cancelled.", 409)
    try:
        process = subprocess.Popen(
            list(command),
            cwd=cwd,
            env=dict(environment),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        raise FoundryError(
            "worker_unavailable",
            "Install the documented locked package environment.",
            503,
        ) from exc
    assert (
        process.stdin is not None
        and process.stdout is not None
        and process.stderr is not None
    )
    pipes = (process.stdin, process.stdout, process.stderr)
    output = bytearray()
    total = 0
    written = 0
    deadline = time.monotonic() + timeout
    try:
        with selectors.DefaultSelector() as selector:
            for stream in pipes:
                os.set_blocking(stream.fileno(), False)
            selector.register(process.stdin, selectors.EVENT_WRITE)
            selector.register(process.stdout, selectors.EVENT_READ)
            selector.register(process.stderr, selectors.EVENT_READ)
            while selector.get_map():
                if cancel.is_set():
                    raise FoundryError("cancelled", "Research was cancelled.", 409)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise FoundryError(
                        "worker_timeout", "Research exceeded its wall-time budget.", 504
                    )
                try:
                    monitored = psutil.Process(process.pid)
                    children = monitored.children(recursive=True)
                    if len(children) > 16:
                        raise FoundryError(
                            "worker_process_limit",
                            "Worker descendant count exceeded its budget.",
                            507,
                        )
                    resident = monitored.memory_info().rss
                    for child in children:
                        try:
                            resident += child.memory_info().rss
                        except psutil.NoSuchProcess:
                            continue
                    if resident > maximum_rss:
                        raise FoundryError(
                            "worker_memory_limit",
                            "Worker exceeded its sampled resident-memory budget.",
                            507,
                        )
                except psutil.NoSuchProcess:
                    # An exited process still has bounded pipe output to drain.
                    pass
                except psutil.AccessDenied as exc:
                    raise FoundryError(
                        "worker_monitor",
                        "Worker resource monitoring became unavailable.",
                        503,
                    ) from exc
                for key, _ in selector.select(min(0.05, remaining)):
                    ready_stream = key.fileobj
                    if ready_stream is process.stdin:
                        try:
                            written += os.write(
                                process.stdin.fileno(), payload[written:]
                            )
                        except BrokenPipeError:
                            selector.unregister(process.stdin)
                            process.stdin.close()
                            continue
                        if written == len(payload):
                            selector.unregister(process.stdin)
                            process.stdin.close()
                    else:
                        chunk = os.read(key.fd, 65_536)
                        if not chunk:
                            selector.unregister(ready_stream)
                            continue
                        total += len(chunk)
                        if total > maximum_output:
                            raise FoundryError(
                                "worker_output_limit",
                                "Worker output exceeded its byte budget.",
                                507,
                            )
                        if ready_stream is process.stdout:
                            output.extend(chunk)
            _await_exit(process.pid, deadline, cancel)
    except OSError as exc:
        raise FoundryError("worker_io", "Worker communication failed.", 503) from exc
    finally:
        try:
            _reap(process)
        finally:
            for stream in pipes:
                stream.close()
    if cancel.is_set():
        raise FoundryError("cancelled", "Research was cancelled.", 409)
    if process.returncode != 0:
        raise FoundryError(
            "worker_failed",
            "Worker failed. No partial evidence was published.",
            422,
        )
    return bytes(output)
