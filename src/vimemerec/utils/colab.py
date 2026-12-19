"""Shared CLI step runner with unbuffered live log streaming for Colab notebooks."""

from __future__ import annotations

import subprocess
import sys
from typing import Sequence


def run_cli_step(
    script_name: str,
    overrides: Sequence[str] = (),
    extra_args: Sequence[str] = (),
    config_path: str = "configs/default.yaml",
) -> None:
    """Execute a `scripts/<script_name>` CLI step with unbuffered stdout/stderr streaming."""
    cmd = [sys.executable, "-u", f"scripts/{script_name}", "--config", config_path]
    if extra_args:
        cmd.extend(extra_args)
    if overrides:
        cmd.extend(["--override", *overrides])
    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)
