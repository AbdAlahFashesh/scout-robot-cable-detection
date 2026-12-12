"""Make the detection output visible: depth image with coloured hazards + a top-down grid."""
from __future__ import annotations

import cv2
import numpy as np

from .core import (DetectionResult, DetectorConfig, PolicyConfig, hazard_grid, decide,
                   LOW_HAZARD, TALL_OBSTACLE, UNKNOWN, OUT_OF_ROI)

# BGR colours
COL_LOW = (0, 0, 255)        # red: cable / low hazard
COL_TALL = (0, 165, 255)     # orange: tall obstacle
COL_UNK = (255, 0, 255)      # magenta: unknown (no depth where floor expected)
COL_DECISION = {"CLEAR": (60, 180, 60), "AVOID": (0, 165, 255), "STOP": (0, 0, 230)}


def colorize_depth(depth_m: np.ndarray, max_range: float = 3.0) -> np.ndarray:
    d = np.nan_to_num(depth_m, nan=0.0)
    norm = np.clip(d / max_range, 0, 1)
    img = cv2.applyColorMap((255 - norm * 255).astype(np.uint8), cv2.COLORMAP_BONE)
    img[d <= 0] = (40, 40, 40)
    return img


def overlay(depth_raw: np.ndarray, res: DetectionResult, cfg: DetectorConfig) -> np.ndarray:
    img = colorize_depth(depth_raw.astype(np.float64) * cfg.depth_scale)
    dim = res.mask == OUT_OF_ROI
    img[dim] = (img[dim] * 0.45).astype(np.uint8)
    for cls, col in ((TALL_OBSTACLE, COL_TALL), (UNKNOWN, COL_UNK), (LOW_HAZARD, COL_LOW)):
        sel = res.mask == cls
        if cls == LOW_HAZARD:   # a far cable is only 1-3 pixels tall: thicken for display only
            sel = cv2.dilate(sel.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        img[sel] = (0.25 * img[sel] + 0.75 * np.array(col)).astype(np.uint8)
    for b in res.blobs:
        x, y, w, h = b.bbox
        col = {LOW_HAZARD: COL_LOW, TALL_OBSTACLE: COL_TALL, UNKNOWN: COL_UNK}[b.cls]
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 1)
        if b.pixels < 60:          # keep the picture readable: label only bigger blobs
            continue
        label = f"{b.name} {b.min_distance:.2f}m"
        if b.cls == LOW_HAZARD:
            label += f" h{b.max_height*1000:.0f}mm"
        cv2.putText(img, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return img


def topdown(res: DetectionResult, cfg: DetectorConfig, pol: PolicyConfig, px: int = 4) -> np.ndarray:
    """Bird's-eye view: grey = no-go (inflated), red = hazard cells, green box = corridor,
    blue line = stop distance. Robot camera at the bottom centre, forward = up."""
    grid, nogo = hazard_grid(res, cfg, pol)
    nx, ny = grid.shape
    img = np.full((nx, ny, 3), 245, np.uint8)
    img[nogo > 0] = (170, 170, 170)
    img[grid > 0] = COL_LOW
    img = img[::-1]                                         # forward up
    img = cv2.resize(img, (ny * px, nx * px), interpolation=cv2.INTER_NEAREST)
    h, w = img.shape[:2]
    m_to_px = px / pol.grid_res
    cx = w // 2
    # corridor
    cw = int(cfg.corridor_half_width * m_to_px)
    cv2.rectangle(img, (cx - cw, 0), (cx + cw, h - 1), (60, 160, 60), 1)
    # min range (blind zone) and stop distance
    y_min = h - int(cfg.min_range * m_to_px)
    cv2.line(img, (0, y_min), (w, y_min), (120, 120, 120), 1)
    cv2.putText(img, "blind < 0.2 m", (4, y_min - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)
    y_stop = h - int(pol.stop_distance * m_to_px)
    cv2.line(img, (0, y_stop), (w, y_stop), (200, 90, 0), 1)
    cv2.putText(img, f"stop dist {pol.stop_distance:.2f} m @ {pol.speed:.1f} m/s", (4, y_stop - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 90, 0), 1)
    for d in np.arange(0.5, cfg.max_range + 1e-6, 0.5):
        y = h - int(d * m_to_px)
        cv2.putText(img, f"{d:.1f}", (w - 26, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 80), 1)
    cv2.circle(img, (cx, h - 1), 5, (0, 0, 0), -1)
    return img


def panel(depth_raw: np.ndarray, res: DetectionResult, cfg: DetectorConfig, pol: PolicyConfig,
          title: str = "") -> np.ndarray:
    left = overlay(depth_raw, res, cfg)
    right = topdown(res, cfg, pol)
    scale = left.shape[0] / right.shape[0]
    right = cv2.resize(right, (int(right.shape[1] * scale), left.shape[0]), interpolation=cv2.INTER_NEAREST)
    body = np.hstack([left, np.full((left.shape[0], 6, 3), 255, np.uint8), right])
    decision, why = decide(res, cfg, pol)
    bar = np.full((44, body.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(bar, f"{decision}: {why}", (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                COL_DECISION[decision], 1, cv2.LINE_AA)
    legend = np.full((20, body.shape[1], 3), 255, np.uint8)
    x = 6
    for name, col in (("cable / low hazard", COL_LOW), ("tall obstacle", COL_TALL),
                      ("unknown (no depth)", COL_UNK), ("no-go (inflated)", (170, 170, 170))):
        cv2.rectangle(legend, (x, 5), (x + 12, 15), col, -1)
        cv2.putText(legend, name, (x + 16, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        x += 170
    return np.vstack([bar, body, legend])
