"""Dekomposisi poligon gabungan (tumpukan balok yang menyatu).

YOLO dilatih pada foto satu balok. Ketika beberapa balok ditumpuk, model bisa
menganggap seluruh tugu sebagai satu poligon (sering sebagai `sky_block`).
Modul ini memecah poligon tersebut memakai dua sinyal:

- **Profil lebar baris** ("leher botol"): Sky Block 200 mm di atas Earth Block
  350 mm membentuk penyempitan di puncak.
- **Gradien warna R-B**: batas antara Earth Block merah dan biru.

Semua ambang ada di `VisionConfig` supaya bisa di-tuning dari log, bukan
dengan cara mencari baris kode.
"""

from __future__ import annotations

import cv2
import numpy as np

from .blocks import build_block
from .colors import analyze_skyblock_orientation, detect_region_color
from .config import MountConfig, VisionConfig
from .geometry import CameraModel, extract_sub_contour, median_depth, row_widths
from .types import Block3D, BlockSource


def find_color_transition_row(
    bgr_slice: np.ndarray,
    mask_slice: np.ndarray,
    search_start_ratio: float = 0.25,
    search_end_ratio: float = 0.75,
) -> int:
    """Baris Y tempat gradien warna Merah <-> Biru paling tajam."""
    h = mask_slice.shape[0]
    if h < 16:
        return h // 2

    r_start = int(search_start_ratio * h)
    r_end = int(search_end_ratio * h)

    b_ch, _, r_ch = cv2.split(bgr_slice)
    rb_diff = r_ch.astype(np.float32) - b_ch.astype(np.float32)

    row_scores = np.zeros(h, dtype=np.float32)
    for r in range(h):
        valid = mask_slice[r, :] > 0
        if np.count_nonzero(valid) > 4:
            row_scores[r] = float(np.mean(rb_diff[r, valid]))

    best_r = h // 2
    max_grad = 0.0
    window = max(3, h // 18)
    for r in range(r_start, r_end):
        upper = row_scores[max(0, r - window):r]
        lower = row_scores[r:min(h, r + window)]
        if upper.size == 0 or lower.size == 0:
            continue
        grad = abs(float(np.mean(upper)) - float(np.mean(lower)))
        if grad > max_grad:
            max_grad = grad
            best_r = r

    if max_grad < 22.0:
        return h // 2
    return best_r


def find_skyblock_neck_row(
    widths: np.ndarray,
    height: int,
    search_top_ratio: float,
    search_bot_ratio: float,
    cfg: VisionConfig,
) -> int | None:
    """Cari baris 'leher botol' (puncak menyempit ke < 78% lebar badan).

    Hanya mengembalikan nilai jika penyempitan benar-benar ada, supaya
    tumpukan 2 Earth Block (lebar seragam) tidak dipotong palsu.
    """
    r_top = max(5, int(search_top_ratio * height))
    r_bot = min(height - 10, int(search_bot_ratio * height))
    if r_bot <= r_top:
        return None

    body_rows = widths[int(0.50 * height):int(0.92 * height)]
    median_body_w = float(np.median(body_rows)) if len(body_rows) > 0 else float(np.max(widths))
    if median_body_w < 15:
        return None

    best_r = None
    max_step = 0.0
    win = max(4, height // 25)

    for r in range(r_top, r_bot):
        upper_w = float(np.mean(widths[max(2, r - win):r]))
        lower_w = float(np.mean(widths[r:min(height, r + win)]))
        step = lower_w - upper_w

        if upper_w > 8 and (upper_w < cfg.neck_width_ratio * median_body_w) \
                and (lower_w > 0.85 * median_body_w):
            if step > max_step:
                max_step = step
                best_r = r

    if max_step >= cfg.neck_min_step_ratio * median_body_w:
        return best_r
    return None


def _earth_class_from_color(bgr_roi, mask_roi, cfg: VisionConfig) -> tuple[int, str]:
    """Tentukan earth_block_red / blue dari warna dominan."""
    dom, red_ratio, blue_ratio = detect_region_color(bgr_roi, mask_roi, cfg.color_min_ratio)
    if dom == "RED":
        return 1, "earth_block_red"
    if dom == "BLUE":
        return 2, "earth_block_blue"
    # Warna tidak terbaca: pilih rasio terbesar, default biru (perilaku lama).
    if red_ratio > blue_ratio:
        return 1, "earth_block_red"
    return 2, "earth_block_blue"


def decompose_merged_stack(
    *,
    bgr_roi: np.ndarray,
    mask_roi: np.ndarray,
    depth_roi,
    depth_scale_mm: float,
    bbox: tuple[int, int, int, int],
    dist_mm: float,
    camera: CameraModel,
    mount: MountConfig,
    cfg: VisionConfig,
    conf: float,
) -> list[Block3D]:
    """Pecah satu poligon gabungan menjadi 2-3 blok terpisah."""
    x1, y1 = int(bbox[0]), int(bbox[1])
    height, width = mask_roi.shape[:2]
    real_h_mm = ((bbox[3] - bbox[1]) * dist_mm) / camera.fy

    widths = row_widths(mask_roi)
    top_crown_w = float(np.median(widths[int(0.05 * height):int(0.22 * height)])) if height > 20 else float(width)
    bot_body_w = float(np.median(widths[int(0.50 * height):int(0.90 * height)])) if height > 20 else float(width)
    width_ratio = top_crown_w / max(1.0, bot_body_w)

    segments: list[tuple[int, int, str]] = []  # (baris awal, baris akhir, "SKY"/"EB")

    neck_r_3 = find_skyblock_neck_row(widths, height, 0.12, 0.34, cfg)
    neck_r_2 = find_skyblock_neck_row(widths, height, 0.22, 0.48, cfg)

    if real_h_mm >= cfg.stack3_min_h_mm or (
        real_h_mm >= cfg.stack3_neck_min_h_mm and neck_r_3 is not None and width_ratio < cfg.neck_width_ratio
    ):
        # SKENARIO A: 2 Earth Block + 1 Sky Block menyatu.
        neck_r = neck_r_3 if neck_r_3 is not None else int(height * 0.22)
        segments.append((0, neck_r, "SKY"))
        eb_bgr = bgr_roi[neck_r:height, :]
        eb_mask = mask_roi[neck_r:height, :]
        mid_r = neck_r + find_color_transition_row(eb_bgr, eb_mask)
        segments.append((neck_r, mid_r, "EB"))
        segments.append((mid_r, height, "EB"))

    elif real_h_mm < cfg.stack2_neck_max_h_mm and neck_r_2 is not None and width_ratio < cfg.neck_width_ratio:
        # SKENARIO B: 1 Earth Block + 1 Sky Block (leher jelas).
        segments.append((0, neck_r_2, "SKY"))
        segments.append((neck_r_2, height, "EB"))

    else:
        # SKENARIO C (paling umum): 2 Earth Block menyatu, lebar seragam.
        mid_r = find_color_transition_row(bgr_roi, mask_roi)
        segments.append((0, mid_r, "EB"))
        segments.append((mid_r, height, "EB"))

    blocks: list[Block3D] = []
    for r1, r2, seg_type in segments:
        if (r2 - r1) < 12:
            continue

        sub_mask = mask_roi[r1:r2, :]
        sub_bgr = bgr_roi[r1:r2, :]
        sub_contour = extract_sub_contour(sub_mask, x1, y1 + r1)
        if sub_contour is None:
            continue

        sx, sy, sw, sh = cv2.boundingRect(sub_contour)
        seg_bbox = (sx, sy, sx + sw, sy + sh)

        seg_dist = dist_mm
        if depth_roi is not None:
            seg_depth = median_depth(depth_roi[r1:r2, :], sub_mask, depth_scale_mm)
            if seg_depth is not None:
                seg_dist = seg_depth

        if seg_type == "SKY":
            top_c, bot_c, _, _ = analyze_skyblock_orientation(sub_bgr, sub_mask, cfg.color_min_ratio)
            blocks.append(
                build_block(
                    cls_id=0, conf=conf, source=BlockSource.MERGED,
                    bbox=seg_bbox, contour=sub_contour, dist_mm=seg_dist,
                    camera=camera, mount=mount,
                    label="sky_block", top_color=top_c, bottom_color=bot_c,
                )
            )
        else:
            cid, label = _earth_class_from_color(sub_bgr, sub_mask, cfg)
            dom = "RED" if cid == 1 else "BLUE"
            blocks.append(
                build_block(
                    cls_id=cid, conf=conf, source=BlockSource.MERGED,
                    bbox=seg_bbox, contour=sub_contour, dist_mm=seg_dist,
                    camera=camera, mount=mount,
                    label=label, top_color=dom, bottom_color=dom,
                )
            )

    return blocks
