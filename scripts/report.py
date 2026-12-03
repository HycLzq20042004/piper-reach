"""Produce figures and measured training, evaluation, and resource summaries."""

import csv
import importlib.metadata
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = Path(__file__).resolve().parents[1]
evaluation = json.loads((root / "evidence/evaluation.json").read_text(encoding="utf-8"))
run_dir = Path(evaluation["checkpoint"]).parent
accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0}).Reload()
tags = ["Train/mean_reward", "Metrics/ee_pose/position_error", "Metrics/success_rate"]
metrics = {}
for tag in tags:
    events = accumulator.Scalars(tag)
    metrics[tag] = {
        "samples": len(events),
        "first": events[0].value,
        "last": events[-1].value,
        "last_20_mean": float(np.mean([event.value for event in events[-20:]])),
    }
figure, axes = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
for axis, tag, ylabel, scale in zip(
    axes[:2], tags[:2], ["Mean episode reward", "Training mean TCP error [mm]"], [1, 1000], strict=True
):
    events = accumulator.Scalars(tag)
    axis.plot([event.step for event in events], [event.value * scale for event in events], color="#137e84", lw=1.5)
    axis.set(xlabel="PPO iteration", ylabel=ylabel)
    axis.grid(alpha=0.2)
axes[1].set_yscale("log")
for mode, label, color in [
    ("zero_actions", "Zero control", "#92979f"),
    ("trained_policy", "Trained policy", "#137e84"),
]:
    errors = np.array(evaluation[mode]["mean_error_trajectory_m"]) * 1000
    axes[2].plot(np.arange(1, len(errors) + 1) / 60, errors, label=label, color=color, lw=2)
axes[2].axhline(30, color="#d88625", linestyle="--", label="30 mm threshold")
axes[2].set(xlabel="Time [s]", ylabel="Held-out mean TCP error [mm]", yscale="log")
axes[2].grid(alpha=0.2)
axes[2].legend(fontsize=8)
figure.suptitle("PiPER Reach | Newton MJWarp | PPO | 512 training environments")
figure.savefig(root / "evidence/training-results.png", dpi=170)
plt.close(figure)
with (root / "evidence/resources-train.csv").open(encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
resources = {
    key: {"min": min(float(row[key]) for row in rows), "max": max(float(row[key]) for row in rows)}
    for key in ["gpu_util_percent", "gpu_memory_mib", "power_w", "ram_used_mib", "ram_available_mib"]
}
urdf = ET.parse(root / "assets/piper/piper_description/urdf/piper_description.urdf").getroot()
inertias = []
for link in urdf.findall("link"):
    inertial = link.find("inertial")
    if inertial is None:
        continue
    inertia = inertial.find("inertia")
    values = {key: float(value) for key, value in inertia.attrib.items()}
    matrix = np.array(
        [
            [values["ixx"], values["ixy"], values["ixz"]],
            [values["ixy"], values["iyy"], values["iyz"]],
            [values["ixz"], values["iyz"], values["izz"]],
        ]
    )
    eigenvalues = np.linalg.eigvalsh(matrix)
    inertias.append(
        {
            "link": link.get("name"),
            "principal_inertia_kg_m2": eigenvalues.tolist(),
            "positive_definite": bool((eigenvalues > 0).all()),
            "triangle_inequality": bool(eigenvalues[-1] <= eigenvalues[:2].sum() + 1e-10),
        }
    )
summary = {
    "run_dir": str(run_dir),
    "checkpoint": evaluation["checkpoint"],
    "checkpoints": [str(path) for path in sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))],
    "training_metrics": metrics,
    "resource_samples": len(rows),
    "resource_ranges": resources,
    "resource_note": "Coarse samples include concurrent checkpoint evaluations; RAM includes other applications.",
    "versions": {
        name: importlib.metadata.version(name)
        for name in ["piper-reach", "torch", "newton", "warp-lang", "mujoco-warp", "rsl-rl-lib"]
    },
    "source_inertia_audit": inertias,
}
(root / "evidence/summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(
    json.dumps(
        {key: value for key, value in summary.items() if key not in ["source_inertia_audit", "checkpoints"]}, indent=2
    )
)
print(
    "Inertia issues:",
    [item["link"] for item in inertias if not item["positive_definite"] or not item["triangle_inequality"]],
)
