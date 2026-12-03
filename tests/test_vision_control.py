"""Check calibrated perception and that camera feedback changes control targets."""

import numpy as np

from piper_reach.tasks.vision_pick_place.control import Detection, VisionController, detect


def test_optical_depth_backprojection_with_rotated_camera_and_color_distractor():
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    depth = np.zeros((100, 100), dtype=np.float32)
    rgb[40:61, 40:61] = (220, 0, 0)
    depth[40:61, 40:61] = 0.96
    # A tiny red distractor must not replace the main connected component.
    rgb[5:8, 5:8] = (255, 0, 0)
    depth[5:8, 5:8] = 0.5
    rgb[20:41, 70:91] = (0, 200, 0)
    depth[20:41, 70:91] = 1.0
    k = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    detected = detect(rgb, depth, k, np.array([0.3, -0.1, 1.0]), [1, 0, 0, 0])
    np.testing.assert_allclose(detected["cube"].position, [0.3, -0.1, 0.02], atol=1e-6)
    np.testing.assert_allclose(detected["bucket"].position, [0.6, 0.1, 0], atol=1e-6)
    assert detected["cube"].pixels == 441


def test_colored_pixels_without_valid_depth_cannot_be_used():
    rgb = np.full((32, 32, 3), (255, 0, 0), dtype=np.uint8)
    depth = np.full((32, 32), np.nan)
    result = detect(rgb, depth, np.eye(3), np.zeros(3), [0, 0, 0, 1])
    assert result == {"cube": None, "bucket": None}


def test_no_images_means_no_target_motion_and_no_grasp():
    start = np.array([0.25, 0.0, 0.15])
    controller = VisionController(start)
    for _ in range(200):
        controller.observe({"cube": None, "bucket": None})
        command = controller.advance(1 / 60, start)
        np.testing.assert_allclose(command[:3], start)
        assert command[7] > 0.03
    assert controller.NAMES[controller.phase] == "failed"
    assert not controller.visual_success


def test_changed_image_detection_redirects_the_reach():
    start = np.array([0.30, -0.1, 0.115])
    controller = VisionController(start)
    cube = Detection(start.copy(), 100, (0, 0, 10, 10))
    bucket = Detection(np.array([0.3, 0.12, 0]), 100, (0, 0, 10, 10))
    for _ in range(3):
        controller.observe({"cube": cube, "bucket": bucket})
    controller.advance(1 / 60, start)
    cube.position[0] += 0.02
    controller.observe({"cube": cube, "bucket": bucket})
    command = controller.advance(1 / 60, start)
    assert start[0] < command[0] <= start[0] + 0.11 / 60 + 1e-7


def test_release_requires_visual_cube_alignment_instead_of_only_tcp_alignment():
    tcp = np.array([0.3, 0.12, 0.16])
    controller = VisionController(tcp)
    controller.phase = 5
    controller.phase_time = 2.0
    cube = Detection(np.array([0.3, 0.08, 0.08]), 100, (0, 0, 10, 10))
    bucket = Detection(np.array([0.3, 0.12, 0]), 100, (0, 0, 10, 10))
    controller.observe({"cube": cube, "bucket": bucket})
    command = controller.advance(1 / 60, tcp)
    assert controller.NAMES[controller.phase] == "transport"
    assert command[1] > tcp[1]
    assert command[7] < 0.02
