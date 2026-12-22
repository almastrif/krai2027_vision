"""Rekonstruksi tower dari blok-blok yang sudah terdeteksi.

Perbedaan penting dibanding versi lama:
- Penyusunan memakai `base_z_mm` (sumbu atas hasil rotasi pitch), bukan
  koordinat Y kamera. Jadi tetap benar saat kamera dipasang menunduk.
- Filter duplikat memakai jarak 3D sesungguhnya, bukan "kedekatan kedalaman".
- Sky block hasil crown scanner ditandai `BlockSource.CROWN`.
"""

from __future__ import annotations

import numpy as np

from .config import MountConfig, VisionConfig
from .crown import scan_tower_crown_for_skyblock
from .geometry import CameraModel, bbox_iou, distance_3d_mm
from .types import Block3D, Tower, TowerStatus


def dedupe_blocks(blocks: list[Block3D], cfg: VisionConfig) -> list[Block3D]:
    """Buang deteksi ganda pada objek fisik yang sama (IoU tinggi / jarak dekat)."""
    # Sky block diprioritaskan agar tidak "termakan" earth block yang tumpang tindih.
    ordered = sorted(blocks, key=lambda b: (1 if b.is_sky else 0, b.conf), reverse=True)
    result: list[Block3D] = []
    for block in ordered:
        duplicate = False
        for kept in result:
            if bbox_iou(block.bbox, kept.bbox) > cfg.dedupe_iou:
                duplicate = True
                break
            if distance_3d_mm(block, kept) < cfg.dedupe_dist_mm:
                duplicate = True
                break
        if not duplicate:
            result.append(block)
    return result


def evaluate_tower_status(stack: list[Block3D], our_team: str) -> tuple[TowerStatus, str]:
    """Status tower sesuai aturan Complete Tower (2 EB + 1 SKY)."""
    num_earth = sum(1 for b in stack if b.cls_id in (1, 2))
    has_sky = bool(stack) and stack[-1].is_sky

    if len(stack) != 3 or num_earth != 2 or not has_sky:
        return TowerStatus.INCOMPLETE, "UNKNOWN"

    top_color = stack[-1].top_color
    if top_color == our_team:
        return TowerStatus.VALID, top_color
    if top_color in ("RED", "BLUE"):
        return TowerStatus.STOLEN, top_color
    return TowerStatus.COMPLETE, top_color


def build_towers(
    blocks: list[Block3D],
    cfg: VisionConfig,
    *,
    frame: np.ndarray | None = None,
    depth_image=None,
    depth_scale_mm: float = 1.0,
    camera: CameraModel | None = None,
    mount: MountConfig | None = None,
    our_team: str = "RED",
    use_3d: bool = True,
) -> list[Tower]:
    """Susun blok dari fondasi (bawah) ke atas menjadi daftar `Tower`."""
    mount = mount or cfg.mount
    ordered = sorted(blocks, key=lambda b: b.base_z_mm)  # bawah -> atas
    used = [False] * len(ordered)
    towers: list[Tower] = []

    for i, base in enumerate(ordered):
        # Fondasi tower wajib Earth Block; sky block tunggal bukan tower.
        if used[i] or base.cls_id not in (1, 2):
            continue

        stack = [base]
        used[i] = True
        current = base

        for j in range(i + 1, len(ordered)):
            if used[j]:
                continue
            cand = ordered[j]

            gap = cand.base_z_mm - current.base_z_mm
            gap_ok = cfg.stack_gap_min_mm < gap < cfg.stack_gap_max_mm

            # Fallback 2D (tetap dipakai seperti versi lama): tepi bawah kandidat
            # menempel dekat tepi atas blok sekarang, dan kandidat ada di atasnya.
            gap_2d_px = abs(current.bbox[1] - cand.bbox[3])
            curr_h_2d = max(1, current.bbox[3] - current.bbox[1])
            if not gap_ok and cand.bbox[1] < current.bbox[1]:
                gap_ok = gap_2d_px < cfg.stack_gap_2d_ratio * curr_h_2d
            if not gap_ok:
                continue

            aligned_forward = abs(cand.base_x_mm - current.base_x_mm) < cfg.align_forward_mm
            aligned_lateral = abs(cand.base_y_mm - current.base_y_mm) < cfg.align_lateral_mm

            curr_cx = (current.bbox[0] + current.bbox[2]) * 0.5
            cand_cx = (cand.bbox[0] + cand.bbox[2]) * 0.5
            curr_w = max(1.0, current.bbox[2] - current.bbox[0])
            aligned_lateral_2d = abs(cand_cx - curr_cx) < cfg.align_lateral_2d_ratio * curr_w

            if aligned_forward and (aligned_lateral or aligned_lateral_2d):
                stack.append(cand)
                used[j] = True
                current = cand
                if cand.is_sky or len(stack) == 3:
                    break

        # Baru 2 Earth Block: pindai mahkota untuk Sky Block yang terlewat YOLO.
        if (
            use_3d
            and cfg.crown_enabled
            and len(stack) == 2
            and all(b.cls_id in (1, 2) for b in stack)
            and frame is not None
            and camera is not None
        ):
            crown_sky = scan_tower_crown_for_skyblock(
                frame, depth_image, depth_scale_mm, stack[-1], camera, mount, cfg
            )
            if crown_sky is not None:
                stack.append(crown_sky)
                blocks.append(crown_sky)

        if len(stack) >= 2:
            status, top_color = evaluate_tower_status(stack, our_team)
            towers.append(Tower(blocks=stack, status=status, top_color=top_color))

    return towers
