"""Check STFT magnitudes against the isolated Signalattice environment."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from signal_foundry.trading.pace.spectrum import WIDTHS, transform

REFERENCE = """
import sys, numpy as np
from quant_platform.features.spectral_transforms import causal_windows, stft
x=np.load(sys.argv[1],allow_pickle=False)
frames=causal_windows(x,64)[63:]
data={str(n):stft(frames,segment_length=n,hop=1,n_fft=n)[:,-1] for n in (16,32,64)}
np.savez(sys.argv[2],**data)
"""


def compare(root: Path) -> float:
    """Reference only. Run the installed, locked worker on deterministic arrays."""
    python = root / "packages/signalattice/.venv/bin/python"
    bars = np.arange(512)
    x = np.random.default_rng(17).normal(size=len(bars)) + np.sin(2 * np.pi * bars / 16)
    x[:80] = 0
    with TemporaryDirectory() as temp:
        src = Path(temp) / "input.npy"
        dst = Path(temp) / "check.npz"
        np.save(src, x, allow_pickle=False)
        subprocess.run(
            [str(python), "-I", "-B", "-c", REFERENCE, str(src), str(dst)],
            check=True,
            timeout=45,
            cwd=temp,
            stdin=subprocess.DEVNULL,
            env={
                "PATH": os.defpath,
                "HOME": temp,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MPLCONFIGDIR": temp,
            },
        )
        worst = 0.0
        with np.load(dst, allow_pickle=False) as data:
            for n in WIDTHS:
                want = data[str(n)]
                windows = np.lib.stride_tricks.sliding_window_view(x, n)[64 - n :]
                actual = np.abs(transform(windows))
                np.testing.assert_allclose(actual, want, rtol=1e-12, atol=1e-11)
                worst = max(worst, float(np.abs(actual - want).max()))
        return worst


if __name__ == "__main__":
    print("Largest absolute STFT difference", compare(Path.cwd()))
