"""Record coarse GPU and RAM samples during the project's training run."""

import csv
import subprocess
import time
from datetime import datetime
from pathlib import Path

import psutil

root = Path(__file__).resolve().parents[1]
with (root / "evidence/resources-train.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(["time", "gpu_util_percent", "gpu_memory_mib", "power_w", "ram_used_mib", "ram_available_mib"])
    for _ in range(2400):
        if (root / "evidence/train.done").exists():
            break
        values = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            .strip()
            .split(",")
        )
        memory = psutil.virtual_memory()
        writer.writerow(
            [
                datetime.now().astimezone().isoformat(),
                *[value.strip() for value in values],
                round(memory.used / 2**20, 1),
                round(memory.available / 2**20, 1),
            ]
        )
        handle.flush()
        time.sleep(3)
