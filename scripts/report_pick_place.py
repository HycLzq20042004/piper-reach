"""Save measured results and curves for the independent manipulation experiment."""

import csv
import importlib.metadata
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = Path(__file__).resolve().parents[1]
folder = root / "evidence/pickplace"
evaluation = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
baseline = json.loads((folder / "baseline-evaluation.json").read_text(encoding="utf-8"))
control = json.loads((folder / "open-jaws-control.json").read_text(encoding="utf-8"))
confirmation = json.loads((folder / "evaluation-confirmation.json").read_text(encoding="utf-8"))
last_checkpoint_eval = json.loads((folder / "evaluation-499.json").read_text(encoding="utf-8"))
checkpoint = Path(evaluation["checkpoint"]).resolve()
events = EventAccumulator(str(checkpoint.parent), size_guidance={"scalars": 0}).Reload()
reward = events.Scalars("Train/mean_reward")
fig, ax = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
ax[0].plot([e.step for e in reward], [e.value for e in reward], color="#17668b")
ax[0].set(xlabel="PPO iteration", ylabel="Mean episode reward")
labels = ["Open jaws\nnegative control", "Phase controller\nzero residual", "Trained\nresidual PPO"]
rates = [control["success_rate"], baseline["success_rate"], evaluation["success_rate"]]
bars = ax[1].bar(labels, np.array(rates) * 100, color=["#a8a8a8", "#d1a148", "#167d6b"])
ax[1].set(ylabel="Successful released placements [%]", ylim=(0, 112))
for bar, rate in zip(bars, rates, strict=True):
    ax[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{rate:.1%}", ha="center")
trace = [r for r in evaluation["trace"] if r["batch"] == 0]
ax[2].plot([r["time"] for r in trace], [r["cube"][2] * 100 for r in trace], label="Red cube", color="#b72626")
ax[2].plot([r["time"] for r in trace], [r["tcp"][2] * 100 for r in trace], label="Gripper TCP", color="#17668b")
ax[2].axhline(6, color="#16823a", linestyle="--", label="Bucket rim")
ax[2].set(xlabel="Episode time [s]", ylabel="Height above table [cm]")
ax[2].legend(fontsize=8)
for a in ax:
    a.grid(alpha=0.15)
fig.suptitle("PiPER PickPlace | Newton MJWarp | phase controller + residual PPO")
fig.savefig(folder / "training-results.png", dpi=160)
plt.close(fig)
with (folder / "resources.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
resources = {
    key: max(float(r[key]) for r in rows) for key in ["gpu_util_percent", "gpu_memory_mib", "power_w", "ram_used_mib"]
}
resources["min_ram_available_mib"] = min(float(r["ram_available_mib"]) for r in rows)
report = {
    "checkpoint": str(checkpoint),
    "iterations": reward[-1].step + 1,
    "total_steps": (reward[-1].step + 1) * 256 * 32,
    "final_training_mean_reward": reward[-1].value,
    "last_20_mean_reward": float(np.mean([e.value for e in reward[-20:]])),
    "evaluation": {k: v for k, v in evaluation.items() if not isinstance(v, list)},
    "baseline": {k: v for k, v in baseline.items() if not isinstance(v, list)},
    "negative_control": {k: v for k, v in control.items() if not isinstance(v, list)},
    "new_seed_confirmation": {k: v for k, v in confirmation.items() if not isinstance(v, list)},
    "last_checkpoint_evaluation": {k: v for k, v in last_checkpoint_eval.items() if not isinstance(v, list)},
    "checkpoint_selection": (
        "Iteration 100 selected over 499 using the 256-episode validation set; new seed tested after selection."
    ),
    "resource_peaks": resources,
    "resource_note": "System-wide coarse samples include other apps and concurrent evaluation.",
    "versions": {
        name: importlib.metadata.version(name)
        for name in ["piper-reach", "torch", "newton", "warp-lang", "mujoco-warp", "rsl-rl-lib"]
    },
    "scope": (
        "Fixed downward orientation; phase guidance plus learned XYZ/gripper residuals; "
        "30x30 mm randomized cube region; state observations, no vision."
    ),
}
(folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
(folder / "recommended-checkpoint.txt").write_text(str(checkpoint), encoding="utf-8")
print(json.dumps(report, indent=2))
