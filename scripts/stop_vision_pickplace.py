"""Stop only the automatically launched visual feedback demonstration."""

import contextlib
from pathlib import Path

import psutil

root = Path(__file__).resolve().parents[1]
record = root / "evidence/vision_pickplace/viewer-pid.txt"
if not record.exists():
    print("No automatically launched vision viewer was recorded. Close its window to stop it.")
    raise SystemExit(0)
try:
    process = psutil.Process(int(record.read_text(encoding="utf-8-sig").strip()))
    expected = root.parent / "tools/uv-0.13.6/uv.exe"
    if Path(process.exe()).resolve() != expected.resolve() or not any(
        "run_vision_pickplace.py" in a for a in process.cmdline()
    ):
        raise RuntimeError("PID identity mismatch: no process stopped. Close the intended window manually.")
    targets = process.children(recursive=True)[::-1] + [process]
    for target in targets:
        with contextlib.suppress(psutil.NoSuchProcess):
            target.terminate()
    _, alive = psutil.wait_procs(targets, timeout=3)
    for target in alive:
        target.kill()
    print("Visual feedback demonstration stopped.")
except psutil.NoSuchProcess:
    print("The visual feedback demonstration is already stopped.")
