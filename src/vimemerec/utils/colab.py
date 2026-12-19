"""Shared CLI step runner with unbuffered live log streaming for Colab notebooks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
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

    env = os.environ.copy()
    src_path = str((Path.cwd() / "src").resolve())
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path

    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)
