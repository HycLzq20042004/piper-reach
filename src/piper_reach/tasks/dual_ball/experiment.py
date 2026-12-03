"""Small, controlled position tests and descriptive outcome labels.

These plans and diagnostics belong to reset/evaluation, never to the controller.
"""

import hashlib
import json

import numpy as np

from .control import BASE_ROTATIONS, BASES, BOX_CENTER, SIDES
from .measurement import CONTACT_TOLERANCE_M, GRASP_HOLD_S, MEASUREMENT_VERSION, PLACEMENT_HOLD_S

REFERENCE_BALL_LOCAL = np.array([0.25, -0.10, 0.021])


def pilot_cases(side):
    """Four cell centers in a 12 x 16 cm pilot area; no statistical claim."""
    if side not in SIDES:
        raise ValueError(f"Unknown arm: {side}")
    return [
        {
            "case_id": f"{side}-{'AB'[row]}{col + 1}",
            "active_arm": side,
            "row": row,
            "column": col,
            "ball_local_m": [x, y, 0.021],
            "cell_bounds_local_m": {"x": [x - 0.03, x + 0.03], "y": [y - 0.04, y + 0.04]},
        }
        for row, y in enumerate((-0.14, -0.06))
        for col, x in enumerate((0.23, 0.29))
    ]


def pilot_reset(cases):
    local = np.tile(REFERENCE_BALL_LOCAL, (len(cases), 2, 1))
    for i, case in enumerate(cases):
        local[i, SIDES.index(case["active_arm"])] = case["ball_local_m"]
    positions = np.stack([BASE_ROTATIONS[a].apply(local[:, a]) + BASES[a] for a in range(2)], axis=1)
    return positions, np.tile(BOX_CENTER, (len(cases), 1))


def source_fingerprint(root):
    paths = sorted(p for p in (root / "src").rglob("*") if p.is_file() and p.suffix in (".py", ".usda", ".usdc"))
    paths.append(root / "scripts/run_dual_ball.py")
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def study_plan(root, samples_per_cell, seed):
    if samples_per_cell < 1:
        raise ValueError("samples_per_cell must be positive")
    rng = np.random.default_rng(seed)
    cases = []
    for side in SIDES:
        for repetition in range(1, samples_per_cell + 1):
            for cell in pilot_cases(side):
                bounds = cell["cell_bounds_local_m"]
                cases.append(
                    {
                        **cell,
                        "trial_id": f"{cell['case_id']}-r{repetition:02d}",
                        "sample": repetition,
                        "ball_local_m": [float(rng.uniform(*bounds["x"])), float(rng.uniform(*bounds["y"])), 0.021],
                    }
                )
    plan = {
        "kind": "two_by_two_uniform_position_study",
        "measurement_version": MEASUREMENT_VERSION,
        "samples_per_cell": samples_per_cell,
        "seed": seed,
        "planned_trials": len(cases),
        "box_initial_position_m": BOX_CENTER.tolist(),
        "box_external_size_m": [0.28, 0.28, 0.08],
        "box_is_dynamic": True,
        "partner_ball_local_m": REFERENCE_BALL_LOCAL.tolist(),
        "ball_diameter_m": 0.04,
        "ball_mass_kg": 0.04,
        "robot_bases_m": BASES.tolist(),
        "grasp_hold_s": GRASP_HOLD_S,
        "placement_hold_s": PLACEMENT_HOLD_S,
        "containment_contact_tolerance_m": CONTACT_TOLERANCE_M,
        "source_files": source_fingerprint(root),
        "cases": cases,
    }
    plan["plan_hash"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return plan


def load_progress(path, plan, resume):
    if not path.exists():
        return {"episodes": [], "elapsed_wall_s": 0.0}
    if not resume:
        raise ValueError("Result already exists; use --resume or choose a different --output")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("plan_hash") != plan["plan_hash"]:
        raise ValueError("The frozen plan/code changed. Use a new output name; old and new results cannot be mixed.")
    rows = result.get("episodes", [])
    if len(rows) > len(plan["cases"]) or len(rows) % 4:
        raise ValueError("Checkpoint must contain complete batches of four trials")
    for row, case in zip(rows, plan["cases"], strict=False):
        if row.get("case", {}).get("trial_id") != case["trial_id"]:
            raise ValueError("Checkpoint trial order/identity does not match the frozen plan")
    return result


def write_json_atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def summarize_cells(episodes):
    summary = {
        cell["case_id"]: {
            "active_arm": side,
            "row": cell["row"],
            "column": cell["column"],
            "bounds": cell["cell_bounds_local_m"],
            "n": 0,
            "grasp_successes": 0,
            "placement_successes": 0,
            "outcomes": {},
            "grasp_outcomes": {},
            "tcp_below_14cm": 0,
            "box_moved_over_5mm": 0,
        }
        for side in SIDES
        for cell in pilot_cases(side)
    }
    for row in episodes:
        case = row["case"]
        item = summary[case["case_id"]]
        side = case["active_arm"]
        arm = SIDES.index(side)
        item["n"] += 1
        item["grasp_successes"] += bool(row["grasp_success"][arm])
        item["placement_successes"] += bool(row[side + "_success"])
        outcome = row["diagnostics"][side]["outcome"]
        item["outcomes"][outcome] = item["outcomes"].get(outcome, 0) + 1
        grasp_outcome = row["grasp_outcome"][arm]
        item["grasp_outcomes"][grasp_outcome] = item["grasp_outcomes"].get(grasp_outcome, 0) + 1
        item["tcp_below_14cm"] += row["minimum_tcp_separation_m"] < 0.14
        item["box_moved_over_5mm"] += row["max_box_displacement_m"] > 0.005
    return summary


def outcome_label(success, lifted, terminal_phase, last_active_phase, lost_before_release):
    """Observed outcome, not a claim about the underlying mechanical cause."""
    if success:
        return "success"
    if not lifted:
        return "acquisition_incomplete" if last_active_phase == "acquire" else "not_lifted"
    if lost_before_release:
        return "ball_fell_before_release"
    if terminal_phase == "done":
        return "visual_physical_disagreement"
    if last_active_phase == "transport":
        return "transport_incomplete"
    return "placement_not_confirmed"


class TrialDiagnostics:
    def __init__(self):
        self.last_active_phase = ["acquire", "acquire"]
        self.phase_history = [[], []]
        self.missing_frames = [0, 0]
        self.frames = 0
        self.lost_before_release = [False, False]

    def update_phases(self, controllers, time_s, lifted, ball_heights):
        for a, controller in enumerate(controllers):
            phase = controller.NAMES[controller.phase]
            if controller.phase < 9:
                self.last_active_phase[a] = phase
            if not self.phase_history[a] or self.phase_history[a][-1]["phase"] != phase:
                self.phase_history[a].append({"time_s": time_s, "phase": phase})
            if lifted[a] and controller.phase in (4, 5) and ball_heights[a] < 0.060:
                self.lost_before_release[a] = True

    def observe_sources(self, sources):
        self.frames += 1
        for a, source in enumerate(sources):
            self.missing_frames[a] += source is None

    def results(self, success, lifted, controllers):
        return {
            side: {
                "outcome": outcome_label(
                    bool(success[a]),
                    bool(lifted[a]),
                    controllers[a].NAMES[controllers[a].phase],
                    self.last_active_phase[a],
                    self.lost_before_release[a],
                ),
                "last_active_phase": self.last_active_phase[a],
                "phase_history": self.phase_history[a],
                "camera_frames": self.frames,
                "missing_detection_frames": self.missing_frames[a],
                "ball_fell_before_release": self.lost_before_release[a],
            }
            for a, side in enumerate(SIDES)
        }
