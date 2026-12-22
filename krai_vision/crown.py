"""Crown scanner: rekonstruksi Sky Block yang terlewat YOLO di puncak tower.

Sky Block 200 mm di ketinggian ~700-900 mm sering menghadap lampu plafon
(backlight) sehingga confidence YOLO turun di bawah ambang. Scanner ini
memeriksa ROI tepat di atas Earth Block teratas memakai depth D455 + warna.

Karena ini heuristik (bukan output model), hasilnya diberi
`BlockSource.CROWN` agar downstream bisa membedakan.
"""

from __future__ import annotations

import cv2
import numpy as np

from .blocks import build_block
from .colors import analyze_skyblock_orientation, get_color_masks
from .config import MountConfig, VisionConfig
from .geometry import CameraModel, extract_sub_contour
from .types import Block3D, BlockSource


def scan_tower_crown_for_skyblock(
    frame: np.ndarray,
    depth_image,
    depth_scale_mm: float,
    top_earth: Block3D,
    camera: CameraModel,
    mount: MountConfig,
    cfg: VisionConfig,
) -> Block3D | None:
    """Cari Sky Block di atas `top_earth`. Kembalikan None jika tidak valid."""
    bx1, by1, bx2, by2 = top_earth.bbox
    eb_w_px = bx2 - bx1
    eb_h_px = by2 - by1
    ref_z = top_earth.dist_mm

    if eb_w_px < 20 or by1 < 15:
        return None

    # Sky block 200 mm ~= 57-68% ukuran earth block 350 mm.
    exp_sky_h_px = int(eb_h_px * 0.68)
    bx_center = (bx1 + bx2) // 2

    rx1 = max(0, bx_center - int(0.45 * eb_w_px))
    rx2 = min(frame.shape[1], bx_center + int(0.45 * eb_w_px))
    ry2 = max(0, by1 - 2)                       # berhenti 2 px di atas EB
    ry1 = max(0, by1 - int(1.15 * exp_sky_h_px))

    if (rx2 - rx1) < 12 or (ry2 - ry1) < 12:
        return None

    roi_bgr = frame[ry1:ry2, rx1:rx2]
    full_roi_mask = np.ones(roi_bgr.shape[:2], dtype=np.uint8) * 255

    # Filter depth: hanya piksel yang sejajar tower (buang dinding/lampu latar).
    if depth_image is not None:
        roi_depth_mm = depth_image[ry1:ry2, rx1:rx2].astype(np.float32) * depth_scale_mm
        valid_depth_px = (roi_depth_mm > (ref_z - cfg.crown_gap_mm)) & \
                         (roi_depth_mm < (ref_z + cfg.crown_gap_mm))
        if np.count_nonzero(valid_depth_px) > 35:
            full_roi_mask = valid_depth_px.astype(np.uint8) * 255

    red_m, blue_m = get_color_masks(roi_bgr, full_roi_mask)
    color_mask = cv2.bitwise_or(red_m, blue_m)

    kernel = np.ones((3, 3), np.uint8)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    sub_contour = extract_sub_contour(color_mask, rx1, ry1)
    if sub_contour is None:
        return None

    sx, sy, sw, sh = cv2.boundingRect(sub_contour)

    # Validasi geometri terhadap Earth Block di bawahnya.
    if not (0.35 * eb_w_px <= sw <= 0.85 * eb_w_px):
        return None
    if not (0.25 * eb_h_px <= sh <= 0.90 * eb_h_px):
        return None
    if abs(by1 - (sy + sh)) > (0.25 * eb_h_px):
        return None

    sky_dist = ref_z
    if depth_image is not None:
        roi_d = depth_image[sy:sy + sh, sx:sx + sw].astype(np.float32) * depth_scale_mm
        valid_z = roi_d[(roi_d > (ref_z - cfg.crown_gap_mm)) & (roi_d < (ref_z + cfg.crown_gap_mm))]
        if len(valid_z) > 15:
            sky_dist = float(np.median(valid_z))

    local_mask = np.zeros(roi_bgr.shape[:2], dtype=np.uint8)
    shifted = sub_contour.copy()
    shifted[:, 0] -= rx1
    shifted[:, 1] -= ry1
    cv2.fillPoly(local_mask, [shifted], 255)

    top_c, bot_c, _, _ = analyze_skyblock_orientation(roi_bgr, local_mask, cfg.color_min_ratio)
    if top_c == "UNKNOWN" and bot_c == "UNKNOWN":
        return None

    return build_block(
        cls_id=0, conf=cfg.crown_conf, source=BlockSource.CROWN,
        bbox=(sx, sy, sx + sw, sy + sh), contour=sub_contour,
        dist_mm=sky_dist, camera=camera, mount=mount,
        label="sky_block", top_color=top_c, bottom_color=bot_c,
    )
