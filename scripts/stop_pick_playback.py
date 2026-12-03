"""Stop only the automatically launched playback for this new manipulation task."""

import contextlib
from pathlib import Path

import psutil

root = Path(__file__).resolve().parents[1]
record = root / "evidence/pickplace/play-launcher-pid.txt"
if not record.exists():
    print("No automatically launched PickPlace playback is recorded.")
    raise SystemExit(0)
pid = int(record.read_text(encoding="utf-8-sig").strip())
try:
    process = psutil.Process(pid)
    expected = root.parent / "tools/uv-0.13.6/uv.exe"
    if Path(process.exe()).resolve() != expected.resolve() or not {
        "isaaclab",
        "play",
        "Isaac-PiPER-PickPlace-v0",
    }.issubset(process.cmdline()):
        raise RuntimeError("PID identity mismatch: no process was stopped")
    targets = process.children(recursive=True)[::-1] + [process]
    for target in targets:
        with contextlib.suppress(psutil.NoSuchProcess):
            target.terminate()
    _, alive = psutil.wait_procs(targets, timeout=3)
    for target in alive:
        target.kill()
    print("PickPlace playback stopped.")
except psutil.NoSuchProcess:
    print("PickPlace playback is already stopped.")
