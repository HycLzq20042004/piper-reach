"""Stop only the PiPER playback process recorded by this project."""

import contextlib
from pathlib import Path

import psutil

root = Path(__file__).resolve().parents[1]
pid = int((root / "evidence/play-launcher-pid.txt").read_text(encoding="utf-8-sig").strip())
try:
    process = psutil.Process(pid)
    expected = root.parent / "tools/uv-0.13.6/uv.exe"
    if Path(process.exe()).resolve() != expected.resolve() or not {"isaaclab", "play", "Isaac-PiPER-Reach-v0"}.issubset(
        process.cmdline()
    ):
        raise RuntimeError("Recorded PID does not identify this project's playback; no process was stopped")
    targets = process.children(recursive=True)[::-1] + [process]
    for target in targets:
        with contextlib.suppress(psutil.NoSuchProcess):
            target.terminate()
    _, alive = psutil.wait_procs(targets, timeout=3)
    for target in alive:
        target.kill()
    print("This project's automatically launched playback has stopped.")
except psutil.NoSuchProcess:
    print("The playback is already stopped.")
