# Scout robot: cable detection

Part of the two-robot cube-finding project in the **AI & Autonomous Systems Lab** at SRH University Leipzig, built by Team Scout (Scrum Master: Abd Alah Fashesh). The scout robot maps a 5 × 5 m area and must **never drive over loose cables**. This module finds cables and other low objects in the depth image and decides whether the path ahead is clear.

Finds loose cables and other low objects on the floor in the depth camera image, so Scout can plan around them and never drive over them.

Full write-up (method, no-crossing policy, results, limitations): [`docs/cable-detection.md`](docs/cable-detection.md)

```
cable_detector/core.py       detector + no-crossing decision (numpy + OpenCV only)
cable_detector/viz.py        overlay + top-down images
tools/make_dataset.py        repeatable synthetic floor-with/without-cable dataset
tools/evaluate.py            report + overlays (also runs on real 16-bit depth PNGs)
tools/sweep.py               smallest detectable cable / carpet limits
tools/save_depth_frames.py   ROS 2: save real depth frames for testing (untested)
ros2/cable_detector_node.py  ROS 2 node for Nav2 (untested)
config/                      node parameters + Nav2 cable layer
results/                     generated report, limits and overlay images
tests/                       pytest
```

Quick start:

```bash
pip install numpy opencv-python pytest
python -m pytest tests -q
python tools/evaluate.py
```

Synthetic results only: not a safety claim for the real robot.


![Example overlay](results/overlays/C7_cable8_curved_carpet.jpg)
