"""Stop only the automatically launched three-camera inspection process."""

import contextlib
from pathlib import Path

import psutil

root = Path(__file__).resolve().parents[1]
record = root / "evidence/three_cameras/viewer-pid.txt"
if not record.exists():
    print("No automatically launched camera viewer was recorded.")
    raise SystemExit(0)
try:
    process = psutil.Process(int(record.read_text(encoding="utf-8-sig").strip()))
    expected = root.parent / "tools/uv-0.13.6/uv.exe"
    command = process.cmdline()
    if Path(process.exe()).resolve() != expected.resolve() or not any("test_three_cameras.py" in a for a in command):
        raise RuntimeError("PID identity mismatch: no process stopped")
    targets = process.children(recursive=True)[::-1] + [process]
    for target in targets:
        with contextlib.suppress(psutil.NoSuchProcess):
            target.terminate()
    _, alive = psutil.wait_procs(targets, timeout=3)
    for target in alive:
        target.kill()
    print("Three-camera viewer stopped.")
except psutil.NoSuchProcess:
    print("The camera viewer is already stopped.")
