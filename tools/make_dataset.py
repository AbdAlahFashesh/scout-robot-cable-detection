#!/usr/bin/env python3
"""Generate a repeatable floor-with-cable / floor-without-cable depth dataset (issue #48).

Every frame is a synthetic HP60C-style depth image (640x480, RAW16 in mm, H73.8 x V58.8 deg)
seen from the MentorPi A1 camera mount, with a ground-truth label image.
Same scene + same seed = exactly the same frame, so anyone can regenerate it:

    python tools/make_dataset.py --out data/synthetic --seeds 10

What the model includes: pinhole camera, camera height/pitch/roll error, carpet texture,
depth noise growing with distance, slight lens warp, 0.2 m blind zone, 4 m max range,
random missing pixels, and missing depth on dark cables.
What it does NOT include (see docs/cable-detection.md): real structured-light artefacts,
reflections, motion blur, real carpet, real cable colours. Synthetic results are NOT a
safety claim for the real robot.
"""
from __future__ import annotations

import argparse
import json
import zlib
import math
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cable_detector.core import CameraModel, _rotation_level_from_optical, pixel_rays  # noqa: E402

# ground-truth labels
GT_FLOOR, GT_CABLE, GT_BOX, GT_FLAT, GT_NONE = 0, 1, 2, 3, 255


@dataclass
class Cable:
    points: list            # [(x, y), ...] on the floor, metres (x forward, y left)
    diameter: float         # metres
    dark: bool = False      # black cable -> structured light often returns no depth


@dataclass
class Box:
    x0: float
    x1: float
    y0: float
    y1: float
    height: float
    flat: bool = False      # e.g. a printed picture lying on the floor (~1 mm)


@dataclass
class Scene:
    name: str
    description: str
    cables: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    carpet_mm: float = 0.0          # carpet texture amplitude
    cam_height: float = 0.11
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    # what we expect from a correct detector
    has_low_hazard: bool = False    # a cable/low object inside the evaluated range
    corridor_blocked: bool = False  # something inside the driving corridor -> must not be CLEAR


def _line(x0, y0, x1, y1):
    return [(x0, y0), (x1, y1)]


def _curve(x_c, amp, y0=-0.6, y1=0.6, n=12):
    ys = np.linspace(y0, y1, n)
    return [(x_c + amp * math.sin(2 * math.pi * (y - y0) / (y1 - y0)), y) for y in ys]


SCENES = [
    # ----- no cable
    Scene("N1_floor_plain", "Plain even floor, nominal camera mount."),
    Scene("N2_floor_carpet", "Floor with 1.5 mm carpet texture.", carpet_mm=1.5),
    Scene("N3_floor_pose_error", "Plain floor, camera 1 cm higher, pitched 2 deg down, rolled 1 deg.",
          cam_height=0.12, pitch_deg=2.0, roll_deg=1.0),
    Scene("N4_floor_box", "Box (20 cm tall) in the corridor at 1.0 m.",
          boxes=[Box(1.0, 1.2, -0.12, 0.12, 0.20)], corridor_blocked=True),
    Scene("N5_flat_picture", "A4 picture (1 mm) lying flat in the corridor at 0.8 m: must NOT stop the robot.",
          boxes=[Box(0.8, 1.1, -0.105, 0.105, 0.001, flat=True)], carpet_mm=1.0),
    Scene("N6_carpet_pose_error", "Carpet texture + camera pitched 1.5 deg down, rolled -1 deg.",
          carpet_mm=1.5, pitch_deg=1.5, roll_deg=-1.0),
    # ----- cables
    Scene("C1_cable8_0.5m", "8 mm cable across the path at 0.5 m.",
          cables=[Cable(_line(0.5, -0.7, 0.5, 0.7), 0.008)], has_low_hazard=True, corridor_blocked=True),
    Scene("C2_cable8_1.0m", "8 mm cable across the path at 1.0 m.",
          cables=[Cable(_line(1.0, -0.8, 1.0, 0.8), 0.008)], has_low_hazard=True, corridor_blocked=True),
    Scene("C3_cable8_1.4m", "8 mm cable across the path at 1.4 m (near max range).",
          cables=[Cable(_line(1.4, -0.8, 1.4, 0.8), 0.008)], has_low_hazard=True, corridor_blocked=True),
    Scene("C4_cable4_1.0m", "Thin 4 mm cable across the path at 1.0 m (at the height threshold).",
          cables=[Cable(_line(1.0, -0.8, 1.0, 0.8), 0.004)], has_low_hazard=True, corridor_blocked=True),
    Scene("C5_cable6_1.0m_carpet", "6 mm cable at 1.0 m on 1.5 mm carpet.",
          cables=[Cable(_line(1.0, -0.8, 1.0, 0.8), 0.006)], carpet_mm=1.5,
          has_low_hazard=True, corridor_blocked=True),
    Scene("C6_cable10_diagonal", "10 mm cable lying diagonally from 0.6 m to 1.3 m.",
          cables=[Cable(_line(0.6, 0.5, 1.3, -0.5), 0.010)], has_low_hazard=True, corridor_blocked=True),
    Scene("C7_cable8_curved_carpet", "Curved 8 mm cable around 0.9 m on carpet.",
          cables=[Cable(_curve(0.9, 0.15), 0.008)], carpet_mm=1.5,
          has_low_hazard=True, corridor_blocked=True),
    Scene("C8_cable6_along_path", "6 mm cable lying along the driving direction in the corridor.",
          cables=[Cable(_line(0.4, 0.03, 1.4, -0.03), 0.006)], has_low_hazard=True, corridor_blocked=True),
    Scene("C9_cable8_side", "8 mm cable along the side at y = +0.5 m, outside the corridor.",
          cables=[Cable(_line(0.4, 0.5, 1.4, 0.5), 0.008)], has_low_hazard=True, corridor_blocked=False),
    Scene("C10_dark_cable8_1.0m", "Black 8 mm cable at 1.0 m: most of its depth pixels are missing.",
          cables=[Cable(_line(1.0, -0.8, 1.0, 0.8), 0.008, dark=True)], has_low_hazard=True,
          corridor_blocked=True),
    Scene("C11_cable_next_to_box", "8 mm cable at 0.8 m running to a box at 1.1 m.",
          cables=[Cable(_line(0.8, -0.6, 0.8, 0.4), 0.008)], boxes=[Box(1.1, 1.3, 0.2, 0.45, 0.20)],
          has_low_hazard=True, corridor_blocked=True),
    Scene("C12_cable8_2.0m", "8 mm cable at 2.0 m: beyond our 1.5 m evaluation range (expected miss).",
          cables=[Cable(_line(2.0, -0.8, 2.0, 0.8), 0.008)], has_low_hazard=False, corridor_blocked=False),
    Scene("C13_cable6_pose_error_carpet", "6 mm cable at 1.0 m, carpet, camera 1 cm higher and pitched 2 deg.",
          cables=[Cable(_line(1.0, -0.8, 1.0, 0.8), 0.006)], carpet_mm=1.5, cam_height=0.12,
          pitch_deg=2.0, has_low_hazard=True, corridor_blocked=True),
]


# --------------------------------------------------------------------------- ray casting

def _carpet(x, y, amp_m, rng_seed):
    if amp_m <= 0:
        return np.zeros_like(x)
    r = np.random.default_rng(rng_seed)
    h = np.zeros_like(x)
    for _ in range(12):
        k = r.uniform(30, 160)               # wavelengths ~4-20 cm
        a = r.uniform(0, 2 * np.pi)
        ph = r.uniform(0, 2 * np.pi)
        h += np.sin(k * (x * np.cos(a) + y * np.sin(a)) + ph)
    h += 0.6 * r.standard_normal(x.shape)    # pile fuzz
    return amp_m * h / np.nanmax(np.abs(h))


def _hit_cylinder(O, D, A, B, r):
    """Ray (O + tD) vs finite cylinder A-B, radius r. Returns t (inf where no hit)."""
    axis = B - A
    L = np.linalg.norm(axis)
    u = axis / L
    w = O - A
    Du = D @ u
    Dp = D - Du[..., None] * u
    wu = w @ u
    wp = w - wu * u
    a = np.einsum("...i,...i", Dp, Dp)
    b = 2 * (Dp @ wp)
    c = wp @ wp - r * r
    disc = b * b - 4 * a * c
    t = np.full(a.shape, np.inf)
    ok = (disc >= 0) & (a > 1e-12)
    tt = (-b[ok] - np.sqrt(disc[ok])) / (2 * a[ok])
    s = wu + tt * Du[ok]
    good = (tt > 0) & (s >= 0) & (s <= L)
    tmp = np.full(tt.shape, np.inf)
    tmp[good] = tt[good]
    t[ok] = tmp
    return t


def _hit_sphere(O, D, P, r):
    w = O - P
    a = np.einsum("...i,...i", D, D)
    b = 2 * (D @ w)
    c = w @ w - r * r
    disc = b * b - 4 * a * c
    t = np.full(a.shape, np.inf)
    ok = disc >= 0
    tt = (-b[ok] - np.sqrt(disc[ok])) / (2 * a[ok])
    tt[tt <= 0] = np.inf
    t[ok] = tt
    return t


def _hit_box(O, D, bx: Box):
    lo = np.array([bx.x0, bx.y0, 0.0])
    hi = np.array([bx.x1, bx.y1, bx.height])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - O) / D
        t2 = (hi - O) / D
    tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
    hit = (tmax >= tmin) & (tmax > 0)
    return np.where(hit, np.maximum(tmin, 0), np.inf)


def render(scene: Scene, cam: CameraModel, seed: int = 0, jitter: bool = True):
    """Return depth_mm (uint16), gt labels (uint8), meta (dict)."""
    rng = np.random.default_rng(seed * 1000 + zlib.crc32(scene.name.encode()) % 997)
    h = scene.cam_height + (rng.uniform(-0.005, 0.005) if jitter and seed > 0 else 0.0)
    pitch = scene.pitch_deg + (rng.uniform(-1.0, 1.0) if jitter and seed > 0 else 0.0)
    roll = scene.roll_deg + (rng.uniform(-0.5, 0.5) if jitter and seed > 0 else 0.0)

    rays_opt = pixel_rays(cam)
    R = _rotation_level_from_optical(pitch, roll)
    D = rays_opt @ R.T                                   # optical z == 1 -> t is the Z depth
    O = np.array([0.0, 0.0, h])

    t_best = np.full(D.shape[:2], np.inf)
    gt = np.full(D.shape[:2], GT_NONE, np.uint8)
    dark = np.zeros(D.shape[:2], bool)

    # floor (+ carpet texture)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(D[..., 2] < 0, -h / D[..., 2], np.inf)
    fx = O[0] + D[..., 0] * t_floor
    fy = O[1] + D[..., 1] * t_floor
    fin = np.isfinite(fx) & np.isfinite(fy)
    carpet = _carpet(np.where(fin, fx, 0.0), np.where(fin, fy, 0.0), scene.carpet_mm / 1000, rng_seed=7)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(np.isfinite(t_floor), (carpet - h) / D[..., 2], np.inf)
    upd = t_floor < t_best
    t_best[upd], gt[upd] = t_floor[upd], GT_FLOOR

    for bx in scene.boxes:
        t = _hit_box(O, D, bx)
        upd = t < t_best
        t_best[upd], gt[upd] = t[upd], (GT_FLAT if bx.flat else GT_BOX)

    for cb in scene.cables:
        r = cb.diameter / 2
        pts = [np.array([x, y, r]) for x, y in cb.points]
        t = np.full(D.shape[:2], np.inf)
        for a, b in zip(pts[:-1], pts[1:]):
            t = np.minimum(t, _hit_cylinder(O, D, a, b, r))
        for p in pts[1:-1]:
            t = np.minimum(t, _hit_sphere(O, D, p, r))
        upd = t < t_best
        t_best[upd], gt[upd] = t[upd], GT_CABLE
        if cb.dark:
            dark |= upd

    # sensor model
    z = np.where(np.isfinite(t_best), t_best, 0.0)
    u = (np.arange(cam.width) - cam.cx) / cam.cx
    warp = 0.003 * z * (u[None, :] ** 2)                 # slight lens warp (~3 mm at 1 m, edge)
    noise = rng.standard_normal(z.shape) * 0.004 * z ** 2  # ~2x the datasheet's 2 mm @ 1 m
    zn = np.where(np.isfinite(t_best), z + warp + noise, np.inf)
    invalid = ~np.isfinite(zn) | (zn < 0.2) | (zn > 4.0)
    invalid |= rng.random(z.shape) < 0.003               # fill rate > 99.5 %
    invalid |= dark & (rng.random(z.shape) < 0.8)        # black cable: most pixels missing
    depth_mm = np.where(invalid, 0, np.round(zn * 1000)).astype(np.uint16)

    meta = {"scene": scene.name, "description": scene.description, "seed": seed,
            "true_cam_height": h, "true_pitch_deg": pitch, "true_roll_deg": roll,
            "carpet_mm": scene.carpet_mm, "has_low_hazard": scene.has_low_hazard,
            "corridor_blocked": scene.corridor_blocked,
            "cables": [asdict(c) for c in scene.cables], "boxes": [asdict(b) for b in scene.boxes]}
    return depth_mm, gt, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seeds", type=int, default=10, help="noise/pose variations per scene")
    args = ap.parse_args()
    cam = CameraModel.hp60c_depth()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for sc in SCENES:
        for s in range(args.seeds):
            depth, gt, meta = render(sc, cam, s)
            stem = f"{sc.name}__s{s:02d}"
            cv2.imwrite(str(out / f"{stem}_depth.png"), depth)
            cv2.imwrite(str(out / f"{stem}_gt.png"), gt)
            (out / f"{stem}.json").write_text(json.dumps(meta, indent=1))
            index.append(stem)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"wrote {len(index)} frames to {out}")


if __name__ == "__main__":
    main()
