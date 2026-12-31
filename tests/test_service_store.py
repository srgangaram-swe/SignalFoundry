"""Exercise the generated SQLite setup and lock under independent processes."""

import sqlite3
import subprocess
import sys
from pathlib import Path

from foundry_build.workflows import generate

ROOT = Path(__file__).resolve().parents[1]
_READER = """
import sqlite3, sys
db = sqlite3.connect(sys.argv[1], uri=True, timeout=0.1)
try:
    db.execute("SELECT * FROM health").fetchall()
except sqlite3.OperationalError as exc:
    if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
        raise
    print("busy")
else:
    print("ready")
finally:
    db.close()
"""


def test_healthy_locked_recovered(tmp_path: Path) -> None:
    """Use the same CLI and exclusive-lock fragments that run in containers."""
    job = generate(ROOT)["jobs"]["signalattice-service-supply-chain"]
    runtime = next(
        step["run"]
        for step in job["steps"]
        if step.get("name", "").startswith("Exercise read-only")
    )
    subprocess.run(["bash", "-n"], input=runtime, text=True, timeout=5, check=True)
    assert 'docker run --rm --interactive --name "$lock_container"' in runtime
    assert '[[ "$exit_code" == 0 ]]' in runtime
    db = tmp_path / "registry" / "registry.sqlite3"
    db.parent.mkdir()
    connection = sqlite3.connect(db, isolation_level=None)
    assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    connection.execute("CREATE TABLE health(value INTEGER)")
    connection.close()
    uri = db.as_uri() + "?mode=ro"
    startup = runtime.split('  -c "import sqlite3; ', 1)[1].split('"\n', 1)[0]
    command = "import sqlite3; " + startup.replace(
        "file:/registry/registry.sqlite3?mode=ro", uri
    )
    subprocess.run([sys.executable, "-I", "-c", command], check=True, timeout=5)
    probe = [sys.executable, "-I", "-c", _READER, uri]
    assert subprocess.check_output(probe, timeout=5) == b"ready\n"
    lock = runtime.split("<<'PY' &\n", 1)[1].split("\nPY\n", 1)[0]
    # Synchronize with a second reader inside the lock interval without sleeps.
    lock = lock.replace('Path("/state")', f"Path({str(tmp_path)!r})")
    lock = lock.replace(
        "time.sleep(5.0)",
        f"import subprocess; subprocess.run({probe!r}, check=True, timeout=5)",
    )
    assert (
        subprocess.check_output([sys.executable, "-I", "-c", lock], timeout=10)
        == b"busy\n"
    )
    for suffix in ("-shm", "-wal"):
        assert Path(str(db) + suffix).is_file()
    assert subprocess.check_output(probe, timeout=5) == b"ready\n"
