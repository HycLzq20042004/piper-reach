"""Stop only the automatically launched dual-arm demonstration after PID checks."""

import contextlib
from pathlib import Path

import psutil

root = Path(__file__).resolve().parents[1]
record = root / "evidence/dual_ball/viewer-pid.txt"
if not record.exists():
    print("No automatic dual-arm viewer was recorded. Close its window to stop it.")
    raise SystemExit(0)
try:
    process = psutil.Process(int(record.read_text(encoding="utf-8-sig").strip()))
    expected = root.parent / "tools/uv-0.13.6/uv.exe"
    if Path(process.exe()).resolve() != expected.resolve() or not any(
        a.replace(chr(92), "/").endswith("/run_dual_ball.py") for a in process.cmdline()
    ):
        raise RuntimeError("PID identity mismatch: no process stopped.")
    targets = process.children(recursive=True)[::-1] + [process]
    for target in targets:
        with contextlib.suppress(psutil.NoSuchProcess):
            target.terminate()
    _, alive = psutil.wait_procs(targets, timeout=3)
    for target in alive:
        target.kill()
    print("Dual-arm demonstration stopped.")
except psutil.NoSuchProcess:
    print("Dual-arm demonstration is already stopped.")
