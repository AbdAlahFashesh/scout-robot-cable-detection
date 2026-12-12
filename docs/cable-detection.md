# Detecting low floor cables with depth sensing (issue #48, S3-07)

**Status:** working prototype, tested on synthetic depth data only. **No real-robot safety claim**: the real camera, carpet and cables still have to be tested (blocked by depth sensor data, #22/#24 and #43).
**Owner:** Abd Alah Fashesh · **Area:** safety perception · **Code:** [`perception/cable_detection/`](../perception/cable_detection/)

## Acceptance criteria

| Criterion | Where |
|---|---|
| Low floor obstacle test dataset documented | [Section 5](#5-test-dataset), generator `tools/make_dataset.py`, 19 scenes × 10 seeds |
| Detection output visible for at least one cable test example | [Section 6](#6-results), overlay images in `results/overlays/` |
| No-crossing policy and uncertainty handling documented | [Section 3](#3-uncertainty-handling) and [Section 4](#4-no-crossing-policy) |
| False negatives / limitations openly reported; no real-robot safety claim based only on simulation | [Section 7](#7-limitations-and-false-negatives) |

## 1. Problem

The customer said cables lie **loose on the floor, not taped down**, and the robot must **take another path and never drive over a cable**.

The LiDAR scans one flat plane at its own height on top of the robot, so the beam passes over a cable lying on the floor (see `research/sensors.md`). The **depth camera** on the front of the robot looks down at the floor ahead, so it has to find cables.

Depth camera (Angstrong/Nuwa HP60C, datasheet values):

| Spec | Value |
|---|---|
| Depth image | 640 × 480, up to 20 fps, RAW16 (mm) |
| Depth field of view | H 73.8° × V 58.8° |
| Range | 0.2 – 4 m (blind below 0.2 m) |
| Plane accuracy | < 2 mm at 1 m |

**Geometry.** The camera sits at about 11 cm above the floor (estimated from photos, **must be measured**). Looking straight ahead, it first sees the floor about 0.2 m in front of it. A cable is only a few pixel rows tall:

| Distance | 4 mm cable | 6 mm cable | 8 mm cable | One pixel row covers |
|---|---|---|---|---|
| 0.4 m | 4 rows | 6 rows | 8 rows | 0.4 cm of floor |
| 0.7 m | 2.4 | 3.6 | 4.8 | 1.1 cm |
| 1.0 m | 1.7 | 2.5 | 3.4 | 2.2 cm |
| 1.5 m | 1.1 | 1.7 | 2.3 | 5.0 cm |

So thin cables can only be seen reliably when they are fairly close. That is why the evaluated range stops at 1.5 m.

## 2. How the detector works

For every depth frame (`cable_detector/core.py`):

1. **3D points.** Turn each depth pixel into a 3D point using the camera model (from `camera_info` on the robot, from the datasheet field of view until then).
2. **Level frame.** Rotate the points with the nominal camera mount (height, pitch, roll) into a frame with x forward, y left, z up, origin on the floor.
3. **Fit the real floor.** RANSAC fits a plane to the points near the expected floor. This corrects small errors in camera height or tilt, so a slightly wrong mount does not create fake obstacles. If the fit fails or looks wrong (tilt > 8°, offset > 4 cm), the floor is **not trusted**.
4. **Height above floor.** Each pixel gets its height above the fitted plane:
   - **low hazard**: higher than 3 mm + 1 mm per metre of distance, and up to 6 cm (cables, small items)
   - **tall obstacle**: above 6 cm (boxes, walls)
5. **Unknown.** A pixel where the camera *should* see floor but returns no depth (black or shiny cable, reflections) is marked **unknown**.
6. **Blobs.** Close pixels are grouped into blobs; groups smaller than 12 pixels are noise and dropped. Each blob reports its distance, height, length and whether it is inside the driving corridor.
7. **Output.** A hazard mask, hazard points for the costmap (`hazard_points`), and a decision: `CLEAR`, `AVOID` or `STOP`.

It needs only numpy + OpenCV, and runs in about 30 ms per frame on a laptop.

## 3. Uncertainty handling

Rule: **when the robot is not sure the floor is free, it treats it as blocked.**

| Situation | What the detector does |
|---|---|
| No depth where floor is expected (e.g. a black cable) | Marked **unknown**. Unknown inside the corridor counts as a hazard, so the robot plans around it or stops. |
| Floor plane cannot be fitted or looks wrong | `floor_ok = False` and the decision is **STOP**. |
| No depth at all (camera blocked, cable unplugged) | Floor not trusted, so **STOP**. |
| Cable enters the 0.2 m blind zone | The camera can no longer see it, so the costmap must **remember** it. The cable layer only marks, never clears (Section 4). |
| Thin cable far away (few pixels) | Not seen yet. It is caught when the robot is closer (Section 7), so the speed must stay low enough to stop in time. |
| Missing depth just outside the blind zone | Ignored; it is expected, not a hazard. |

An unknown blob is placed where the ray would have hit the floor, which is a few centimetres *behind* the real cable. The inflation radius (15–25 cm) covers this offset.

## 4. No-crossing policy

1. **A detected cable is an obstacle, never a bump to drive over.** Cable pixels go into the costmap as lethal obstacles and are inflated by at least the robot's half width (~8 cm) plus a margin.
2. **Plan around it.** Decision `AVOID`: Nav2 plans a path around the inflated area.
3. **If there is no path around it, stop and report.** The robot never crosses as a fallback. It reports "blocked by cable" to the team (and to Picker if needed).
4. **Unknown = obstacle** inside the corridor (Section 3).
5. **Stop in time.** Decision `STOP` if a hazard is closer than the stop distance. Stop distance = speed × latency + braking distance + 10 cm margin:

| Speed (configurable) | Stop distance |
|---|---|
| 0.2 m/s | 0.19 m |
| 0.3 m/s (our safety limit) | 0.27 m |
| 0.4 m/s | 0.36 m |
| 0.5 m/s | 0.47 m |

6. **Separate costmap layer.** Cable hazards go into their **own** Nav2 obstacle layer (`config/nav2_cable_layer.yaml`) with `clearing: False`. In the same layer as the LiDAR, the LiDAR's clearing would erase the cable marks, because its beam passes over the cable. Each obstacle layer keeps its own grid, so scan clearing cannot touch the cable layer.
7. **Ackermann steering.** The robot cannot turn on the spot, so the planner needs room to steer around a cable (a car-like planner such as Nav2's Smac Hybrid-A*, to be decided with the navigation tickets).

## 5. Test dataset

Generated with `python tools/make_dataset.py --out data/synthetic --seeds 10`. Same scene + same seed always gives exactly the same frame, so the dataset is not stored in git: anyone can regenerate it.

Each frame is a synthetic HP60C-style depth image (640×480, mm) from the MentorPi camera position, with a ground-truth label image. The model includes camera height/pitch/roll error, carpet texture, depth noise twice the datasheet value, slight lens warp, the blind zone, missing pixels, and missing depth on black cables. Every seed also randomly changes the camera height (±5 mm), pitch (±1°) and roll (±0.5°).

| Scene | What it tests |
|---|---|
| N1 floor plain | Baseline: no false alarm |
| N2 floor carpet | 1.5 mm carpet texture |
| N3 floor pose error | Camera 1 cm higher, 2° pitch, 1° roll |
| N4 floor box | Tall obstacle (20 cm box) in the corridor |
| N5 flat picture | A4 picture on the floor: must **not** stop the robot |
| N6 carpet + pose error | Both together |
| C1–C3 8 mm cable across | Distance 0.5 / 1.0 / 1.4 m |
| C4 4 mm cable | Thin cable at the height threshold |
| C5 6 mm cable on carpet | Small cable + texture |
| C6 10 mm diagonal | Not perpendicular to the path |
| C7 curved cable on carpet | Not straight |
| C8 cable along the path | Lies in the driving direction |
| C9 cable beside the path | Outside the corridor: detected, but no stop |
| C10 black cable | Most depth pixels missing (unknown handling) |
| C11 cable next to a box | Cable + tall obstacle |
| C12 cable at 2 m | Beyond the 1.5 m range (expected miss) |
| C13 cable + carpet + pose error | Worst combination |

**Real data (from S4).** Record floor-with-cable and floor-without-cable frames with `tools/save_depth_frames.py` (e.g. cable at 0.5 / 1.0 / 1.5 m, on the lab floor, our real cables), then run `python tools/evaluate.py --folder recordings/<run> --height <measured> --pitch <measured>`.

## 6. Results

Full tables: [`results/report.md`](../perception/cable_detection/results/report.md) and [`results/limits.md`](../perception/cable_detection/results/limits.md) (regenerate with `tools/evaluate.py` and `tools/sweep.py`).

- **Cable scenes with 6–10 mm cables inside 1.5 m** (C1–C3, C5–C11, C13, including the black cable and the pose errors): decision correct in **every run** (110 of 110 frames).
- **False alarms on empty floor** (plain, carpet, pose error, flat picture): **0 of 70 frames**.
- **Missed:** the 4 mm cable at 1.0 m (C4) in 10 of 10 runs, see Section 7.

Example: 8 mm cable at 1.0 m. Left: depth image with the cable in red. Right: top view with the inflated no-go area in grey and the corridor in green. Decision AVOID.

![cable at 1 m](../perception/cable_detection/results/overlays/C2_cable8_1.0m.jpg)

Black cable: no depth on the cable itself, marked unknown (magenta) and still avoided.

![black cable](../perception/cable_detection/results/overlays/C10_dark_cable8_1.0m.jpg)

Cable next to a box: the cable is a low hazard and the box a tall obstacle; both are kept out of the path.

![cable next to box](../perception/cable_detection/results/overlays/C11_cable_next_to_box.jpg)

## 7. Limitations and false negatives

**Simulation-only results.** All numbers above come from synthetic data. They show the method works in principle; they do **not** show the real robot is safe. In particular, the simulator (#22/#24) is unlikely to render thin cables realistically, so the real test must use real camera data.

**Smallest cable it finds (synthetic, 10 runs each, `results/limits.md`):**

| Cable | Found reliably up to about |
|---|---|
| 3 mm | not found at all |
| 4 mm | 0.4–0.7 m |
| 5 mm | 0.7–1.0 m (9 of 10 runs at 1.0 m) |
| 6 mm | 1.3 m (8 of 10 runs at 1.5 m) |
| 8 mm and thicker | 1.5 m (the range limit) |

At 0.3 m/s the stop distance is 0.27 m, so in the synthetic tests even a 4 mm cable is seen before it is too late. At higher speeds this margin shrinks, so the configurable speed should keep its 0.3 m/s limit until the real tests are done.

**Known weaknesses:**
- **Rough carpet:** false alarms start at about 4 mm texture amplitude (4 of 10 runs) and happen every time at 5 mm. On a rougher carpet the threshold has to go up, which makes thin cables harder to see.
- **Real camera artefacts** are not modelled: flying pixels at object edges, reflections, multipath, and structured-light failure on shiny or black surfaces (only partly covered by C10).
- **Cables beyond 1.5 m** are not evaluated; they are picked up as the robot gets closer.
- **Single frame:** no tracking over time yet. On the robot, add "seen in k of n frames" to reduce flicker.
- **Fixed thresholds:** chosen by hand on synthetic data and must be re-tuned on real recordings.
- **Untested ROS parts:** `ros2/cable_detector_node.py`, `tools/save_depth_frames.py` and the Nav2 layer config have not run on ROS yet (only a stubbed smoke test). The default topic names follow Hiwonder's naming on other robots and must be checked with `ros2 topic list`.
- **Mount values are estimates:** camera height 0.11 m, pitch 0°, x-offset 0.10 m.

## 8. How to run

From `perception/cable_detection/` (Python 3 with numpy and opencv-python):

```bash
pip install numpy opencv-python pytest
python -m pytest tests -q                 # 9 tests
python tools/evaluate.py                  # report + overlays in results/
python tools/sweep.py                     # limits table in results/limits.md
python tools/make_dataset.py --out data/synthetic --seeds 10   # optional: save the frames
```

On the robot or in simulation (ROS 2 Humble):

```bash
python3 ros2/cable_detector_node.py --ros-args --params-file config/detector_hp60c_mentorpi.yaml
ros2 topic echo /cable_detector/decision
```

## 9. Next steps

| Step | Blocked by |
|---|---|
| Confirm cable thickness, colour and how visible they are on the floor with the PO/customer | #43 |
| Measure camera height, pitch and x-offset on the real robot; read `camera_info` | robot (S4) |
| Record real floor-with-cable / without-cable frames and re-tune the thresholds | depth sensor data |
| Run the node in the simulator and check the costmap layer | #22 / #24 |
| Add frame-to-frame tracking ("k of n frames") | – |

## Sources

- HP60C depth camera specs: [YDLIDAR HP60C datasheet values (ThinkRobotics)](https://thinkrobotics.com/products/ydlidar-hp60c), [Yahboom Nuwa-HP60C specs (RCDrone)](https://rcdrone.top/products/yahboom-nuwa-hp60c-camera)
- Hiwonder sells the same camera as "Angstrong Nuwa-HP60C": [Hiwonder product page](https://www.hiwonder.com/products/ros-real-sense-depth-camera)
- Hiwonder depth camera setup (ascamera package): [MentorPi wiki, Depth Camera Basic Lesson](https://wiki.hiwonder.com/projects/MentorPi/en/latest/docs/6.depth_camera_basic_lesson.html)
- Nav2 obstacle layer parameters: [Nav2 docs](https://docs.nav2.org/configuration/packages/costmap-plugins/obstacle.html)
- LiDAR scan plane and sensor overview: `research/sensors.md` (team research, issue #7)
