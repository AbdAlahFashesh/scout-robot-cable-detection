"""Low floor obstacle (cable) detection from a single depth image.

Pipeline (issue #48):
  1. Back-project the depth image to 3D points (camera optical frame).
  2. Rotate into a "level" frame using the nominal camera mount
     (x forward, y left, z up, origin on the floor below the camera).
  3. Fit the real floor plane with RANSAC near the nominal floor, so small
     errors in camera height/pitch and a slightly tilted floor do not create
     fake obstacles.
  4. Height of every pixel above that plane -> low hazard / tall obstacle.
  5. Pixels where we EXPECT to see floor but the camera returns no depth are
     "unknown". Unknown inside the driving corridor is treated as a hazard.
  6. Remove speckle, keep blobs above a minimum size, describe each blob.

Only numpy + OpenCV are needed, so the same code runs on a laptop and on the
Raspberry Pi 5. Units: metres, unless a name says otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

# Pixel classes in the output mask
FREE = 0
LOW_HAZARD = 1      # low object on the floor, e.g. a cable
TALL_OBSTACLE = 2   # anything taller than tall_height (box, wall, leg)
UNKNOWN = 3         # floor expected but no depth -> treated as hazard in corridor
OUT_OF_ROI = 255    # not evaluated (sky, beyond range, too close)

CLASS_NAMES = {FREE: "free", LOW_HAZARD: "low_hazard", TALL_OBSTACLE: "tall_obstacle",
               UNKNOWN: "unknown", OUT_OF_ROI: "out_of_roi"}


@dataclass
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float, vfov_deg: float) -> "CameraModel":
        """Pinhole model from field of view (used until we read camera_info on the robot)."""
        fx = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        fy = (height / 2) / math.tan(math.radians(vfov_deg) / 2)
        return cls(width, height, fx, fy, (width - 1) / 2, (height - 1) / 2)

    @classmethod
    def hp60c_depth(cls) -> "CameraModel":
        """Angstrong/Nuwa HP60C depth stream: 640x480, FOV H73.8 x V58.8 deg (datasheet)."""
        return cls.from_fov(640, 480, 73.8, 58.8)


@dataclass
class DetectorConfig:
    depth_scale: float = 0.001          # raw depth unit -> metres (RAW16 in mm)
    # Nominal mount: MEASURE on the real robot and update (issue #48, step 2)
    cam_height: float = 0.11            # optical centre above floor
    cam_pitch_deg: float = 0.0          # + = tilted down
    cam_roll_deg: float = 0.0
    # Region we evaluate, in the level frame
    min_range: float = 0.20             # HP60C blind zone
    max_range: float = 1.50             # beyond this a cable is only a few pixels tall
    roi_half_width: float = 0.80
    corridor_half_width: float = 0.15   # robot half width (~0.08 m) + margin
    # Floor fit
    floor_band: float = 0.03            # candidates within +-3 cm of nominal floor
    ransac_iters: int = 120
    ransac_inlier_thresh: float = 0.004
    ransac_max_points: int = 6000
    max_floor_tilt_deg: float = 8.0     # sanity check on the fitted plane
    max_floor_offset: float = 0.04      # fitted vs nominal floor height
    min_floor_points: int = 1500
    # Height thresholds
    hazard_min_height: float = 0.003    # 3 mm + noise_coeff*range: above carpet texture, below a cable
    noise_coeff: float = 0.001          # extra threshold per metre of range (depth noise grows)
    tall_height: float = 0.06           # above this: normal obstacle (LiDAR also sees most)
    max_height: float = 0.50            # ignore things above the robot
    # Blob filtering
    close_kernel: int = 3               # joins the few-pixel-tall rows of a far cable
    blind_margin: float = 0.03          # ignore missing depth just outside the 0.2 m blind zone
    min_blob_pixels: int = 12
    min_unknown_blob_pixels: int = 25
    unknown_as_hazard: bool = True
    seed: int = 0                       # RANSAC seed -> repeatable results


@dataclass
class Blob:
    cls: int
    pixels: int
    min_distance: float     # closest ground distance ahead of the camera
    max_height: float
    length: float           # longest extent on the floor (m)
    lateral_min: float
    lateral_max: float
    in_corridor: bool
    bbox: tuple             # x, y, w, h in pixels

    @property
    def name(self) -> str:
        return CLASS_NAMES[self.cls]


@dataclass
class DetectionResult:
    mask: np.ndarray                    # uint8 classes, image size
    height: np.ndarray                  # float32 height above floor (nan where invalid)
    points_level: np.ndarray            # HxWx3 level-frame points (nan where invalid)
    hazard_points: np.ndarray           # Nx3 (x fwd, y left, z height) of LOW/TALL/UNKNOWN pixels
    blobs: list = field(default_factory=list)
    floor_ok: bool = True
    floor_normal: np.ndarray = None
    floor_d: float = 0.0
    floor_inliers: int = 0
    notes: list = field(default_factory=list)


# --------------------------------------------------------------------------- geometry

def _rotation_level_from_optical(pitch_deg: float, roll_deg: float) -> np.ndarray:
    """3x3 matrix mapping optical-frame vectors (x right, y down, z fwd) to the
    level frame (x fwd, y left, z up). Pitch + = nose down, roll + = right side down."""
    # optical -> camera body (x fwd, y left, z up)
    base = np.array([[0, 0, 1],
                     [-1, 0, 0],
                     [0, -1, 0]], dtype=np.float64)
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    ry = np.array([[math.cos(p), 0, math.sin(p)],
                   [0, 1, 0],
                   [-math.sin(p), 0, math.cos(p)]])
    rx = np.array([[1, 0, 0],
                   [0, math.cos(r), -math.sin(r)],
                   [0, math.sin(r), math.cos(r)]])
    return ry @ rx @ base


def pixel_rays(cam: CameraModel) -> np.ndarray:
    """HxWx3 optical-frame ray directions scaled so that z == 1."""
    u = np.arange(cam.width, dtype=np.float64)
    v = np.arange(cam.height, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    return np.dstack([(uu - cam.cx) / cam.fx, (vv - cam.cy) / cam.fy, np.ones_like(uu)])


def fit_plane_ransac(pts: np.ndarray, iters: int, thresh: float, rng: np.random.Generator):
    """Robust plane fit. Returns (normal pointing up, d, inlier_mask) with n.p + d = 0."""
    n_pts = len(pts)
    best_inl, best = None, None
    for _ in range(iters):
        a, b, c = pts[rng.choice(n_pts, 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if n[2] < 0:
            n = -n
        d = -n @ a
        inl = np.abs(pts @ n + d) < thresh
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl, best = inl, (n, d)
    if best is None:
        return None, None, None
    # least-squares refinement on inliers (SVD)
    q = pts[best_inl]
    centroid = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - centroid, full_matrices=False)
    n = vt[-1]
    if n[2] < 0:
        n = -n
    d = -n @ centroid
    inl = np.abs(pts @ n + d) < thresh
    return n, d, inl


# --------------------------------------------------------------------------- detector

class CableDetector:
    def __init__(self, cam: CameraModel, cfg: DetectorConfig | None = None):
        self.cam = cam
        self.cfg = cfg or DetectorConfig()
        self._rays_opt = pixel_rays(cam)
        self._rot = _rotation_level_from_optical(self.cfg.cam_pitch_deg, self.cfg.cam_roll_deg)
        self._rays_level = self._rays_opt @ self._rot.T     # still scaled so optical z == 1
        self._rng = np.random.default_rng(self.cfg.seed)

    def detect(self, depth_raw: np.ndarray) -> DetectionResult:
        cfg, cam = self.cfg, self.cam
        if depth_raw.shape != (cam.height, cam.width):
            raise ValueError(f"depth image {depth_raw.shape} does not match camera {cam.height}x{cam.width}")
        z = depth_raw.astype(np.float64) * cfg.depth_scale
        valid = np.isfinite(z) & (z > 0)
        z = np.where(valid, z, np.nan)

        # 1-2. back-project and level
        pts = self._rays_level * z[..., None]
        pts[..., 2] += cfg.cam_height                       # origin on the floor
        notes = []

        # 3. floor fit near nominal floor, inside the evaluated region
        x, y, hz = pts[..., 0], pts[..., 1], pts[..., 2]
        with np.errstate(invalid="ignore"):
            in_roi_xy = (x >= cfg.min_range) & (x <= cfg.max_range) & (np.abs(y) <= cfg.roi_half_width)
            cand = valid & in_roi_xy & (np.abs(hz) < cfg.floor_band)
        cand_pts = pts[cand]
        floor_ok = True
        n_nom, d_nom = np.array([0.0, 0.0, 1.0]), 0.0
        n, d, inliers = n_nom, d_nom, 0
        if len(cand_pts) >= cfg.min_floor_points:
            sample = cand_pts
            if len(sample) > cfg.ransac_max_points:
                sample = sample[self._rng.choice(len(sample), cfg.ransac_max_points, replace=False)]
            n_fit, d_fit, inl = fit_plane_ransac(sample, cfg.ransac_iters, cfg.ransac_inlier_thresh, self._rng)
            if n_fit is not None:
                tilt = math.degrees(math.acos(min(1.0, abs(n_fit[2]))))
                if tilt <= cfg.max_floor_tilt_deg and abs(d_fit) <= cfg.max_floor_offset \
                        and inl.sum() >= 0.3 * len(sample):
                    n, d, inliers = n_fit, d_fit, int(inl.sum())
                else:
                    floor_ok = False
                    notes.append(f"floor fit rejected (tilt {tilt:.1f} deg, offset {d_fit*1000:.0f} mm)")
            else:
                floor_ok = False
                notes.append("floor fit failed")
        else:
            floor_ok = False
            notes.append(f"too few floor points ({len(cand_pts)})")

        # 4. height above floor
        height = pts @ n + d
        # ground position of each pixel: where its ray meets the fitted floor
        o = np.array([0.0, 0.0, cfg.cam_height])
        denom = self._rays_level @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -(o @ n + d) / denom
            ground = o + self._rays_level * t[..., None]
            sees_floor = (t > 0) & (denom < 0)
            gx, gy = ground[..., 0], ground[..., 1]
            ground_in_roi = sees_floor & (gx >= cfg.min_range) & (gx <= cfg.max_range) & (np.abs(gy) <= cfg.roi_half_width)
            # t is the expected Z depth of the floor; the camera cannot measure below min_range
            measurable = t > (cfg.min_range + cfg.blind_margin)

        with np.errstate(invalid="ignore"):
            pt_in_roi = valid & in_roi_xy & (height < cfg.max_height)
            thr = cfg.hazard_min_height + cfg.noise_coeff * np.nan_to_num(x)
            low = pt_in_roi & (height > thr) & (height <= cfg.tall_height)
            tall = pt_in_roi & (height > cfg.tall_height)

        unknown = (~valid) & ground_in_roi & measurable

        mask = np.full(z.shape, OUT_OF_ROI, np.uint8)
        mask[pt_in_roi | ground_in_roi] = FREE

        # 6. speckle removal + blobs
        k = np.ones((cfg.close_kernel, cfg.close_kernel), np.uint8)
        blobs = []
        for cls, m, min_px in ((LOW_HAZARD, low, cfg.min_blob_pixels),
                               (TALL_OBSTACLE, tall, cfg.min_blob_pixels),
                               (UNKNOWN, unknown, cfg.min_unknown_blob_pixels)):
            # Group with a closed mask (joins the 1-3 pixel rows of a far cable and nearby
            # fragments), but only keep the original pixels. Small groups = speckle, dropped.
            grouped = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k)
            n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
            for i in range(1, n_lab):
                if stats[i, cv2.CC_STAT_AREA] < min_px:
                    continue
                sel = (lab == i) & m
                if sel.sum() < min_px:
                    continue
                gpos = ground[sel] if cls == UNKNOWN else pts[sel]
                gpos = gpos[np.isfinite(gpos).all(axis=1)]
                if len(gpos) == 0:
                    continue
                in_corr = bool(np.any(np.abs(gpos[:, 1]) <= cfg.corridor_half_width))
                if cls == UNKNOWN and not cfg.unknown_as_hazard:
                    continue
                mask[sel] = cls
                span = gpos[:, :2].max(axis=0) - gpos[:, :2].min(axis=0)
                blobs.append(Blob(
                    cls=cls, pixels=int(sel.sum()),
                    min_distance=float(gpos[:, 0].min()),
                    max_height=float(np.nanmax(height[sel])) if cls != UNKNOWN else float("nan"),
                    length=float(np.hypot(*span)),
                    lateral_min=float(gpos[:, 1].min()), lateral_max=float(gpos[:, 1].max()),
                    in_corridor=in_corr,
                    bbox=tuple(int(v) for v in stats[i, :4]),
                ))

        haz_sel = (mask == LOW_HAZARD) | (mask == TALL_OBSTACLE)
        hp = pts[haz_sel].copy()
        hp[:, 2] = height[haz_sel]
        unk_sel = mask == UNKNOWN
        if unk_sel.any():
            up = ground[unk_sel].copy()
            up[:, 2] = cfg.hazard_min_height      # mark at floor level so costmaps keep it
            hp = np.vstack([hp, up])

        return DetectionResult(mask=mask, height=height.astype(np.float32), points_level=pts.astype(np.float32),
                               hazard_points=hp.astype(np.float32), blobs=blobs, floor_ok=floor_ok,
                               floor_normal=n, floor_d=float(d), floor_inliers=inliers, notes=notes)


# --------------------------------------------------------------------------- no-crossing policy

@dataclass
class PolicyConfig:
    speed: float = 0.3                  # configurable (customer requirement), m/s
    max_decel: float = 0.5              # m/s^2, conservative
    latency: float = 0.25               # s, camera + processing + control
    stop_margin: float = 0.10
    grid_res: float = 0.02
    inflation_radius: float = 0.15      # robot half width + margin
    camera_x_offset: float = 0.10       # camera ahead of the robot centre (measure!)

    @property
    def stop_distance(self) -> float:
        v = self.speed
        return v * self.latency + v * v / (2 * self.max_decel) + self.stop_margin


def hazard_grid(res: DetectionResult, cfg: DetectorConfig, pol: PolicyConfig):
    """Top-down occupancy grid (like a costmap) of hazards, plus the inflated no-go area.
    Rows = forward distance, cols = lateral (left on the left)."""
    nx = int(round(cfg.max_range / pol.grid_res)) + 1
    ny = int(round(2 * cfg.roi_half_width / pol.grid_res)) + 1
    grid = np.zeros((nx, ny), np.uint8)
    p = res.hazard_points
    if len(p):
        ix = np.round(p[:, 0] / pol.grid_res).astype(int)
        iy = np.round((cfg.roi_half_width - p[:, 1]) / pol.grid_res).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        grid[ix[ok], iy[ok]] = 1
    r = max(1, int(round(pol.inflation_radius / pol.grid_res)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    nogo = cv2.dilate(grid, kernel)
    return grid, nogo


def decide(res: DetectionResult, cfg: DetectorConfig, pol: PolicyConfig) -> tuple[str, str]:
    """Simple, conservative decision for the straight path ahead.

    STOP  : floor not trusted, or a hazard/unknown area inside the stop distance
            in the corridor -> stop now, never cross.
    AVOID : a hazard lies in the corridor further ahead -> keep it as an obstacle
            and let the planner go around it (or stop if there is no way around).
    CLEAR : nothing in the corridor up to max range.
    """
    if not res.floor_ok:
        return "STOP", "floor plane not trusted: " + "; ".join(res.notes)
    stop_d = pol.stop_distance
    in_corr = [b for b in res.blobs if b.in_corridor]
    near = [b for b in in_corr if b.min_distance <= stop_d]
    if near:
        b = min(near, key=lambda b: b.min_distance)
        return "STOP", f"{b.name} {b.min_distance:.2f} m ahead (stop distance {stop_d:.2f} m)"
    if in_corr:
        b = min(in_corr, key=lambda b: b.min_distance)
        return "AVOID", f"{b.name} {b.min_distance:.2f} m ahead in the corridor: plan around it, never cross"
    return "CLEAR", f"corridor clear up to {cfg.max_range:.1f} m"
