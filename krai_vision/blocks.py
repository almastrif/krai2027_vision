"""Pabrik `Block3D`: satu tempat untuk semua konversi geometri blok.

Sebelumnya rumus yang sama (bbox -> mm, pusat -> 3D) ditulis ulang di tiga
tempat (`d455.py`, `decompose_merged_stack`, `scan_tower_crown_for_skyblock`).
Sekarang semuanya lewat `build_block()` agar konsisten dan mudah diuji.
"""

from __future__ import annotations

import numpy as np

from .config import CLASS_NAMES, MountConfig
from .geometry import CameraModel
from .types import Block3D, BlockSource


def build_block(
    *,
    cls_id: int,
    conf: float,
    source: BlockSource,
    bbox: tuple[int, int, int, int],
    contour: np.ndarray,
    dist_mm: float,
    camera: CameraModel,
    mount: MountConfig,
    label: str | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
    top_color: str = "UNKNOWN",
    bottom_color: str = "UNKNOWN",
) -> Block3D:
    """Bangun `Block3D` dari bbox + kontur (keduanya koordinat frame penuh)."""
    x1, y1, x2, y2 = bbox
    u = (x1 + x2) / 2.0
    v = (y1 + y2) / 2.0

    base_x, base_y, base_z = camera.pixel_to_base(u, v, dist_mm, mount)

    if width_mm is None or height_mm is None:
        full_w, full_h = camera.size_mm(x2 - x1, y2 - y1, dist_mm)
        width_mm = full_w if width_mm is None else width_mm
        height_mm = full_h if height_mm is None else height_mm

    return Block3D(
        cls_id=cls_id,
        label=label if label is not None else CLASS_NAMES.get(cls_id, str(cls_id)),
        conf=float(conf),
        source=source,
        bbox=(int(x1), int(y1), int(x2), int(y2)),
        contour=np.asarray(contour, dtype=np.int32).reshape(-1, 2),
        dist_mm=float(dist_mm),
        base_x_mm=float(base_x),
        base_y_mm=float(base_y),
        base_z_mm=float(base_z),
        width_mm=float(width_mm),
        height_mm=float(height_mm),
        top_color=top_color,
        bottom_color=bottom_color,
    )
