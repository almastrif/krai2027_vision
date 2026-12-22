"""Visualisasi OpenCV (dipisah dari core agar node ROS bisa headless)."""

from __future__ import annotations

import cv2
import numpy as np

from .types import Block3D, FrameResult, TowerStatus

COLOR_SKY = (0, 255, 255)
COLOR_EARTH_RED = (0, 0, 255)
COLOR_EARTH_BLUE = (255, 120, 0)
COLOR_INCOMPLETE = (0, 165, 255)
COLOR_VALID = (0, 255, 0)
COLOR_STOLEN = (0, 0, 255)


def block_color(block: Block3D):
    if block.cls_id == 0:
        return COLOR_SKY
    return COLOR_EARTH_RED if block.cls_id == 1 else COLOR_EARTH_BLUE


def tower_color(status: TowerStatus):
    if status is TowerStatus.VALID:
        return COLOR_VALID
    if status is TowerStatus.STOLEN:
        return COLOR_STOLEN
    return COLOR_INCOMPLETE


def draw_result(
    frame: np.ndarray,
    result: FrameResult,
    *,
    our_team: str,
    source_name: str,
    fps: float = 0.0,
) -> np.ndarray:
    """Gambar poligon blok, label 3D, hull tower, dan HUD. Mengembalikan frame."""
    # 1. Isi poligon (transparan) lalu outline.
    overlay = frame.copy()
    for block in result.blocks:
        cv2.drawContours(overlay, [block.contour], -1, block_color(block), -1)
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
    for block in result.blocks:
        cv2.drawContours(frame, [block.contour], -1, block_color(block), 2)

    # 2. Label tiap blok.
    for block in result.blocks:
        x1, y1, x2, y2 = block.bbox
        base = f"{block.label} | Z:{block.dist_mm / 10:.0f}cm ({block.width_mm:.0f}x{block.height_mm:.0f}mm)"
        if block.source.value != "yolo":
            base += f" [{block.source.value}]"
        if block.cls_id == 0:
            base += f" [Top:{block.top_color}|Bot:{block.bottom_color}]"
        text_y = max(25, (y1 + y2) // 2)
        cv2.putText(frame, base, (x1 + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    block_color(block), 1)

    # 3. Tower: hull + status.
    for idx, tower in enumerate(result.towers):
        points = np.vstack([b.contour.reshape(-1, 2) for b in tower.blocks])
        hull = cv2.convexHull(points)
        color = tower_color(tower.status)

        text = f"TOWER #{idx + 1} ({len(tower.blocks)}/3) [{tower.sequence}]: {tower.status.value}"
        if tower.status is TowerStatus.STOLEN and tower.top_color in ("RED", "BLUE"):
            text = f"TOWER #{idx + 1} ({len(tower.blocks)}/3) [{tower.sequence}]: STOLEN BY {tower.top_color}!"

        cv2.polylines(frame, [hull], True, color, 3)
        tx, ty, _, _ = cv2.boundingRect(hull)
        anchor = (tx, max(55, ty - 12))
        cv2.putText(frame, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(frame, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # 4. HUD.
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (20, 20, 20), -1)
    hud = (
        f"[{source_name}] TEAM: {our_team} ('T') | "
        f"Blocks: {result.num_blocks} | Towers: {len(result.towers)} | "
        f"{result.total_ms:.0f}ms ({fps:.0f} FPS)"
    )
    cv2.putText(frame, hud, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return frame
