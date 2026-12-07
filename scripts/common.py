"""Shared helpers of the scripts that run simulations: thread pinning, the run folder, the log and the summary.

Each such script pins the BLAS threads itself, before numpy is imported, writes its own log to
logs/<run id>.log, ends with summary.json and prints at most 15 lines. Stdlib only: nothing here
imports numpy.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
RUNS_DIR = "outputs/runs"
LOGS_DIR = "logs"
MAX_LINES = 15


def cpu_now() -> float:
    """CPU seconds of this process and of its finished children."""
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def pin_threads() -> None:
    """One BLAS thread per process; call before numpy is imported."""
    if "numpy" in sys.modules:
        raise RuntimeError("pin_threads must run before numpy is imported")
    for var in THREAD_VARS:
        os.environ[var] = "1"


def stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


class Run:
    """A run folder outputs/runs/<run_id>/ with a log file logs/<run_id>.log."""

    def __init__(self, run_id, *, exist_ok=False):
        self.run_id = run_id
        self.dir = Path(RUNS_DIR) / run_id
        self.dir.mkdir(parents=True, exist_ok=exist_ok)
        Path(LOGS_DIR).mkdir(exist_ok=True)
        self.log_path = Path(LOGS_DIR) / f"{run_id}.log"
        self.wall_0, self.cpu_0 = time.perf_counter(), cpu_now()
        self.log(f"start {run_id}: {' '.join(sys.argv)}")

    def log(self, line) -> None:
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {line}\n")

    def finish(self, summary, lines, *, name="summary.json") -> int:
        """Write the summary (never over an existing one) and print at most 15 lines."""
        summary = {"run_id": self.run_id, "argv": sys.argv, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "wall_s": time.perf_counter() - self.wall_0, "cpu_s": cpu_now() - self.cpu_0, **summary}
        with open(self.dir / name, "x", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1, allow_nan=False, default=str)
            fh.write("\n")
        lines = [str(line) for line in lines][:MAX_LINES - 1] + [f"summary: {self.dir.as_posix()}/{name}"]
        for line in lines:
            print(line)
            self.log(line)
        return 0


def fail(run, message) -> int:
    """Log and print one STOP line; return exit status 1."""
    if run is not None:
        run.log(f"STOP: {message}")
    print(f"STOP: {message}")
    return 1
