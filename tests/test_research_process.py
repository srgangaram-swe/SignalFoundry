"""Real POSIX pipe/process lifecycle and deterministic resource-fault tests."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psutil
import pytest

import signal_foundry.process as process_module
from signal_foundry.boundary import FoundryError
from signal_foundry.process import execute


def run(code: str, tmp_path: Path, **options: Any) -> bytes:
    return execute(
        [sys.executable, "-I", "-c", code],
        cwd=tmp_path,
        environment={"PATH": "/usr/bin:/bin"},
        payload=options.pop("payload", b"hello"),
        cancel=options.pop("cancel", threading.Event()),
        timeout=options.pop("timeout", 3),
        **options,
    )


def test_success_is_bounded_and_does_not_inherit_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NASDAQ_DATA_LINK_API_KEY", "MARKER_SECRET")
    result = run(
        "import os,sys; assert 'NASDAQ_DATA_LINK_API_KEY' not in os.environ;"
        " sys.stdout.buffer.write(sys.stdin.buffer.read())",
        tmp_path,
    )
    assert result == b"hello"
    assert (
        run("import sys; sys.stdout.write('empty')", tmp_path, payload=b"") == b"empty"
    )


@pytest.mark.parametrize(
    "code,options,error",
    [
        ("import sys; sys.exit(2)", {}, "worker_failed"),
        (
            "import sys; sys.stdout.write('x'*10000)",
            {"maximum_output": 100},
            "worker_output_limit",
        ),
        (
            "import sys; sys.stderr.write('x'*10000)",
            {"maximum_output": 100},
            "worker_output_limit",
        ),
        ("import time; time.sleep(10)", {"timeout": 0.1}, "worker_timeout"),
        ("pass", {"timeout": 0}, "execution_policy"),
        ("pass", {"payload": b"x" * 16385}, "execution_policy"),
        ("pass", {"maximum_rss": 1}, "execution_policy"),
    ],
)
def test_failure_paths_reap_children(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    options: dict[str, Any],
    error: str,
) -> None:
    spawned: list[subprocess.Popen[bytes]] = []
    original = subprocess.Popen

    def record(*args: Any, **kwargs: Any):
        child = original(*args, **kwargs)
        spawned.append(child)
        return child

    monkeypatch.setattr(process_module.subprocess, "Popen", record)
    with pytest.raises(FoundryError, match=error):
        run(code, tmp_path, **options)
    for child in spawned:
        assert child.poll() is not None
        assert all(
            stream.closed for stream in (child.stdin, child.stdout, child.stderr)
        )


def test_cancellation_before_and_after_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(FoundryError, match="cancelled"):
        run("pass", tmp_path, cancel=cancel)
    cancel.clear()
    spawned = threading.Event()
    original = subprocess.Popen

    def record(*args: Any, **kwargs: Any):
        child = original(*args, **kwargs)
        spawned.set()
        return child

    monkeypatch.setattr(process_module.subprocess, "Popen", record)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            run, "import time; time.sleep(10)", tmp_path, cancel=cancel
        )
        assert spawned.wait(2)
        cancel.set()
        with pytest.raises(FoundryError, match="cancelled"):
            future.result(timeout=3)


@pytest.mark.parametrize(
    "fault,code",
    [
        ("rss", "worker_memory_limit"),
        ("children", "worker_process_limit"),
        ("permission", "worker_monitor"),
    ],
)
def test_monitor_faults_are_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, code: str
) -> None:
    def monitor(pid: int):
        if fault == "permission":
            raise psutil.AccessDenied(pid)
        return SimpleNamespace(
            children=lambda **_: [None] * 17 if fault == "children" else [],
            memory_info=lambda: SimpleNamespace(rss=3 << 30),
        )

    monkeypatch.setattr(process_module.psutil, "Process", monitor)
    with pytest.raises(FoundryError, match=code):
        run("import time; time.sleep(10)", tmp_path)


def test_missing_executable_preserves_cause(tmp_path: Path) -> None:
    with pytest.raises(FoundryError, match="worker_unavailable") as error:
        execute(
            [str(tmp_path / "missing")],
            cwd=tmp_path,
            environment={},
            payload=b"{}",
            cancel=threading.Event(),
            timeout=1,
        )
    assert isinstance(error.value.__cause__, OSError)


def test_pipe_io_fault_reaps_owned_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = os.set_blocking

    def fail(fd: int, blocking: bool) -> None:
        if not blocking:
            raise OSError("injected private IO message")
        original(fd, blocking)

    monkeypatch.setattr(process_module.os, "set_blocking", fail)
    with pytest.raises(FoundryError, match="worker_io") as error:
        run("pass", tmp_path)
    assert "private" not in error.value.detail


@pytest.fixture
def real_worker(monkeypatch: pytest.MonkeyPatch):
    """Check ownership, reaping and pipe closure even when group cleanup fails."""
    children = []
    create = subprocess.Popen

    def spawn(*args: Any, **kwargs: Any):
        assert kwargs["start_new_session"]
        child = create(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(process_module.subprocess, "Popen", spawn)
    yield children
    for child in children:
        assert child.returncode is not None
        assert all(pipe.closed for pipe in (child.stdin, child.stdout, child.stderr))


@pytest.mark.parametrize("extra", [True, False])
def test_last_member_exited_before_group_signal(
    tmp_path, monkeypatch, real_worker, extra
):
    calls = []

    def signal_group(pid: int, sig: int):
        (child,) = real_worker
        assert pid == child.pid
        calls.append(sig)
        if sig == signal.SIGKILL:
            assert child.returncode is None
            # Reproduce the zombie state without depending on scheduler timing.
            process_module._await_exit(
                pid, process_module.time.monotonic() + 2, threading.Event()
            )
            raise PermissionError("exited worker")
        assert sig == 0 and child.returncode == 0
        raise ProcessLookupError()

    monkeypatch.setattr(process_module.os, "killpg", signal_group)
    code = "import sys; sys.stdout.write('x'*101)"
    if extra:
        with pytest.raises(FoundryError, match="worker_output_limit"):
            run(code, tmp_path, maximum_output=100)
    else:
        assert run(code, tmp_path) == b"x" * 101
    assert calls == [signal.SIGKILL, 0]


@pytest.mark.parametrize("probe", ["permission", "remains", "io"])
def test_uncertain_group_cleanup_never_publishes(
    tmp_path, monkeypatch, real_worker, probe
):
    def signal_group(pid: int, sig: int):
        (child,) = real_worker
        assert pid == child.pid
        if sig == signal.SIGKILL:
            assert child.returncode is None
            if probe == "io":
                raise OSError("private I/O message")
            raise PermissionError("private group message")
        assert sig == 0 and child.returncode == 0
        if probe == "permission":
            raise PermissionError("private probe message")

    monkeypatch.setattr(process_module.os, "killpg", signal_group)
    with pytest.raises(FoundryError, match="worker_cleanup") as info:
        run("print('never publish')", tmp_path)
    assert info.value.status == 503
    assert "private" not in info.value.detail
    assert isinstance(info.value.__cause__, OSError)


def test_permission_denied_for_live_group_reaps_direct_child(
    tmp_path, monkeypatch, real_worker
):
    def deny(pid: int, sig: int):
        assert pid == real_worker[0].pid and sig == signal.SIGKILL
        raise PermissionError("live group refused")

    monkeypatch.setattr(process_module.os, "killpg", deny)
    with pytest.raises(FoundryError, match="worker_cleanup") as info:
        run(
            "import sys,time;print('xx',flush=True);time.sleep(10)",
            tmp_path,
            maximum_output=1,
        )
    assert isinstance(info.value.__cause__, PermissionError)
    assert real_worker[0].returncode == -signal.SIGKILL


def test_failed_direct_reap_is_bounded_and_sanitized():
    waits = []

    def wait(*, timeout):
        waits.append(timeout)
        raise subprocess.TimeoutExpired("private command", timeout)

    child = SimpleNamespace(pid=123, returncode=None, wait=wait, kill=lambda: None)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(process_module.os, "killpg", lambda *_: None)
        with pytest.raises(FoundryError, match="worker_cleanup") as info:
            process_module._reap(child)
    assert waits == [2, 2]
    assert isinstance(info.value.__cause__, subprocess.TimeoutExpired)
    assert "private" not in info.value.detail


@pytest.mark.parametrize("status", ["zombie", "alive", "gone", "denied"])
def test_non_reaping_observation_without_waitid(monkeypatch, status):
    def inspect(pid):
        if status == "gone":
            raise psutil.NoSuchProcess(pid)
        if status == "denied":
            raise psutil.AccessDenied(pid)
        return SimpleNamespace(
            status=lambda: (
                psutil.STATUS_ZOMBIE if status == "zombie" else psutil.STATUS_RUNNING
            )
        )

    monkeypatch.delattr(process_module.os, "waitid", raising=False)
    monkeypatch.setattr(process_module.psutil, "Process", inspect)
    if status == "denied":
        with pytest.raises(FoundryError, match="worker_monitor"):
            process_module._exited(100)
    else:
        assert process_module._exited(100) is (status != "alive")


def test_closed_pipes_do_not_bypass_deadline_or_cancellation(
    monkeypatch, tmp_path, real_worker
):
    closed = "import os,time; os.close(0); os.close(1); os.close(2); time.sleep(10)"
    with pytest.raises(FoundryError, match="worker_timeout"):
        run(closed, tmp_path, timeout=0.3)
    cancel = threading.Event()

    def observed(pid):
        assert pid == real_worker[-1].pid
        cancel.set()
        return False

    monkeypatch.setattr(process_module, "_exited", observed)
    with pytest.raises(FoundryError, match="cancelled"):
        run(closed, tmp_path, cancel=cancel)
    assert cancel.is_set()
    assert all(worker.returncode == -signal.SIGKILL for worker in real_worker)


def test_exit_observation_keeps_group_until_descendants_stop(
    tmp_path, monkeypatch, real_worker
):
    seen = []
    original = os.killpg

    def record(pid, sig):
        if sig == signal.SIGKILL:
            assert real_worker[0].returncode is None
            seen.append(pid)
        original(pid, sig)

    monkeypatch.setattr(process_module.os, "killpg", record)
    # A descendant closes all inherited pipes and sleeps after its parent exits.
    code = (
        "import subprocess,sys; "
        "p=subprocess.Popen([sys.executable,'-I','-c','import time;time.sleep(10)'],"
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
        "stderr=subprocess.DEVNULL); "
        "print(p.pid)"
    )
    pid = int(run(code, tmp_path))
    assert seen == [real_worker[0].pid]
    try:
        orphan = psutil.Process(pid)
        try:
            orphan.wait(timeout=1)
        except psutil.TimeoutExpired:
            # Containers may not promptly reap an adopted child.
            assert orphan.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        pass


def test_absent_group_reaps_leader_and_checks_final_cancel(
    tmp_path, monkeypatch, real_worker
):
    cancel = threading.Event()

    def gone(pid, sig):
        assert real_worker[-1].pid == pid
        assert sig == signal.SIGKILL
        cancel.set()
        raise ProcessLookupError()

    monkeypatch.setattr(process_module.os, "killpg", gone)
    with pytest.raises(FoundryError, match="cancelled"):
        run("print('discard late output')", tmp_path, cancel=cancel)
    assert real_worker[0].returncode == 0
