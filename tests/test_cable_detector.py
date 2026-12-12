"""Run with:  python -m pytest tests -q   (from perception/cable_detection)"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from cable_detector import (CameraModel, CableDetector, DetectorConfig, PolicyConfig, decide,  # noqa: E402
                            LOW_HAZARD, UNKNOWN)
from make_dataset import SCENES, render  # noqa: E402

CAM = CameraModel.hp60c_depth()
SC = {s.name: s for s in SCENES}


def run(name, seed=0):
    depth, gt, _ = render(SC[name], CAM, seed)
    det = CableDetector(CAM, DetectorConfig())
    res = det.detect(depth)
    return res, decide(res, det.cfg, PolicyConfig())[0]


def test_dataset_is_repeatable():
    a, _, _ = render(SC["C2_cable8_1.0m"], CAM, 3)
    b, _, _ = render(SC["C2_cable8_1.0m"], CAM, 3)
    assert np.array_equal(a, b)


def test_plain_floor_is_clear():
    res, dec = run("N1_floor_plain")
    assert res.floor_ok and dec == "CLEAR" and not res.blobs


def test_flat_picture_is_not_an_obstacle():
    assert run("N5_flat_picture")[1] == "CLEAR"


def test_pose_error_is_corrected_by_floor_fit():
    res, dec = run("N3_floor_pose_error")
    assert res.floor_ok and dec == "CLEAR"


def test_cable_in_path_is_avoided_not_crossed():
    res, dec = run("C2_cable8_1.0m")
    assert dec in ("AVOID", "STOP")
    assert any(b.cls == LOW_HAZARD and b.in_corridor for b in res.blobs)


def test_dark_cable_without_depth_is_unknown_hazard():
    res, dec = run("C10_dark_cable8_1.0m")
    assert dec in ("AVOID", "STOP")
    assert any(b.cls == UNKNOWN and b.in_corridor for b in res.blobs)


def test_cable_beside_corridor_does_not_stop_robot():
    res, dec = run("C9_cable8_side")
    assert dec == "CLEAR" and any(b.cls == LOW_HAZARD for b in res.blobs)


def test_no_depth_at_all_means_stop():
    det = CableDetector(CAM, DetectorConfig())
    res = det.detect(np.zeros((CAM.height, CAM.width), np.uint16))
    assert not res.floor_ok
    assert decide(res, det.cfg, PolicyConfig())[0] == "STOP"


def test_stop_distance_grows_with_speed():
    assert PolicyConfig(speed=0.5).stop_distance > PolicyConfig(speed=0.3).stop_distance
