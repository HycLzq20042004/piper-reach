"""The pilot varies only one ball, and outcome labels follow measured events."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from piper_reach.tasks.dual_ball.control import BASES, BOX_CENTER
from piper_reach.tasks.dual_ball.experiment import (
    TrialDiagnostics,
    load_progress,
    outcome_label,
    pilot_cases,
    pilot_reset,
    study_plan,
)
from piper_reach.tasks.vision_pick_place.control import VisionController


@pytest.mark.parametrize("side,active", [("left", 0), ("right", 1)])
def test_pilot_changes_only_selected_ball_and_fixes_box(side, active):
    cases = pilot_cases(side)
    positions, boxes = pilot_reset(cases)
    assert len({case["case_id"] for case in cases}) == 4
    assert len({tuple(point) for point in positions[:, active]}) == 4
    np.testing.assert_allclose(boxes, np.tile(BOX_CENTER, (4, 1)))
    reference = np.array([0.25, -0.10, 0.021]) + BASES[1 - active]
    np.testing.assert_allclose(positions[:, 1 - active], np.tile(reference, (4, 1)))
    for case, point in zip(cases, positions[:, active], strict=True):
        np.testing.assert_allclose(point - BASES[active], case["ball_local_m"])


@pytest.mark.parametrize(
    "success,lifted,terminal,stage,fell,expected",
    [
        (True, True, "done", "verify", False, "success"),
        (False, False, "failed", "acquire", False, "acquisition_incomplete"),
        (False, False, "failed", "lift", False, "not_lifted"),
        (False, True, "failed", "transport", True, "ball_fell_before_release"),
        (False, True, "failed", "transport", False, "transport_incomplete"),
        (False, True, "done", "verify", False, "visual_physical_disagreement"),
    ],
)
def test_outcome_labels_distinguish_observed_failure_stages(success, lifted, terminal, stage, fell, expected):
    assert outcome_label(success, lifted, terminal, stage, fell) == expected


def test_diagnostics_preserve_stage_before_failure_and_do_not_call_release_a_drop():
    controllers = [
        SimpleNamespace(NAMES=VisionController.NAMES, phase=5),
        SimpleNamespace(NAMES=VisionController.NAMES, phase=6),
    ]
    diagnostics = TrialDiagnostics()
    diagnostics.update_phases(controllers, 8.0, [True, True], [0.16, 0.028])
    diagnostics.observe_sources([None, "head"])
    controllers[0].phase = 10
    controllers[1].phase = 9
    diagnostics.update_phases(controllers, 9.0, [True, True], [0.028, 0.028])
    results = diagnostics.results([False, True], [True, True], controllers)
    assert results["left"]["last_active_phase"] == "transport"
    assert results["left"]["outcome"] == "transport_incomplete"
    assert results["left"]["missing_detection_frames"] == 1
    assert not results["right"]["ball_fell_before_release"]
    json.dumps(results)


def test_study_samples_are_reproducible_and_resume_rejects_changed_code_and_reordered_trials(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "scripts").mkdir()
    source = tmp_path / "scripts/run_dual_ball.py"
    source.write_text("version = 1")
    plan = study_plan(tmp_path, 3, 123)
    assert plan == study_plan(tmp_path, 3, 123)
    assert len(plan["cases"]) == 24
    assert len({tuple(case["ball_local_m"]) for case in plan["cases"]}) == 24
    for case in plan["cases"]:
        x, y, _ = case["ball_local_m"]
        assert case["cell_bounds_local_m"]["x"][0] < x < case["cell_bounds_local_m"]["x"][1]
        assert case["cell_bounds_local_m"]["y"][0] < y < case["cell_bounds_local_m"]["y"][1]
    path = tmp_path / "result.json"
    checkpoint = {"plan_hash": plan["plan_hash"], "episodes": [{"case": case} for case in plan["cases"][:4]]}
    path.write_text(json.dumps(checkpoint))
    assert len(load_progress(path, plan, True)["episodes"]) == 4
    with pytest.raises(ValueError, match="already exists"):
        load_progress(path, plan, False)
    source.write_text("version = 2")
    with pytest.raises(ValueError, match="changed"):
        load_progress(path, study_plan(tmp_path, 3, 123), True)
    checkpoint["episodes"].reverse()
    path.write_text(json.dumps(checkpoint))
    with pytest.raises(ValueError, match="order/identity"):
        load_progress(path, plan, True)
