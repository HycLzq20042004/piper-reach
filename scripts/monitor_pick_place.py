"""Log resource usage without changing the original Reach evidence."""

import csv
import subprocess
import time
from datetime import datetime
from pathlib import Path

import psutil

folder = Path(__file__).resolve().parents[1] / "evidence/pickplace"
with (folder / "resources.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["time", "gpu_util_percent", "gpu_memory_mib", "power_w", "ram_used_mib", "ram_available_mib"])
    for _ in range(2400):
        if (folder / "train.done").exists():
            break
        gpu = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            .strip()
            .split(",")
        )
        mem = psutil.virtual_memory()
        writer.writerow(
            [
                datetime.now().astimezone().isoformat(),
                *[v.strip() for v in gpu],
                mem.used / 2**20,
                mem.available / 2**20,
            ]
        )
        f.flush()
        time.sleep(5)
