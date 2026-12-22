"""Matematika kamera: deproyeksi 2D -> 3D dan transformasi ke base robot.

Ini adalah inti perbaikan arsitektur untuk ROS 2:

Sebelumnya `d455.py` memakai sumbu *kamera* (`y_mm` = vertikal gambar) untuk
menyusun tower. Itu hanya benar kalau kamera menghadap datar. Begitu D455
dipasang menunduk di robot, sumbu kamera bercampur dengan jarak dan logika
tower menjadi salah.

Sekarang setiap blok dihitung dalam frame `base_link` (REP-103):
x = depan, y = kiri, z = atas. Kemiringan kamera cukup diatur lewat
`MountConfig.pitch_deg`, dan node ROS 2 nanti tinggal mempublish `base_*`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .config import MountConfig


@dataclass(frozen=True)
class CameraModel:
    """Intrinsik kamera warna (piksel)."""

    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def fallback(cls, width: int, height: int, fx: float = 600.0, fy: float = 600.0) -> "CameraModel":
        """Intrinsik perkiraan untuk webcam/video 2D tanpa data RealSense."""
        return cls(fx=float(fx), fy=float(fy), cx=width / 2.0, cy=height / 2.0)

    def pixel_to_camera(self, u: float, v: float, z_mm: float) -> tuple[float, float, float]:
        """Piksel -> koordinat kamera optik (x kanan, y bawah, z depan)."""
        x = ((u - self.cx) * z_mm) / self.fx
        y = ((v - self.cy) * z_mm) / self.fy
        return x, y, z_mm

    def pixel_to_base(
        self, u: float, v: float, z_mm: float, mount: MountConfig
    ) -> tuple[float, float, float]:
        """Piksel -> koordinat base robot (x depan, y kiri, z atas)."""
        return camera_to_base(self.pixel_to_camera(u, v, z_mm), mount)

    def size_mm(self, px_w: float, px_h: float, z_mm: float) -> tuple[float, float]:
        """Ukuran fisik (mm) dari ukuran piksel pada jarak z."""
        return (px_w * z_mm) / self.fx, (px_h * z_mm) / self.fy


def camera_to_base(
    xyz_cam: tuple[float, float, float], mount: MountConfig
) -> tuple[float, float, float]:
    """Transformasi kamera optik -> base robot.

    Langkah:
    1. Optik (x kanan, y bawah, z depan) -> kerangka gaya REP-103
       (x depan, y kiri, z atas): ``(Z, -X, -Y)``.
    2. Rotasi pitch terhadap sumbu Y (kiri). Pitch positif = kamera menunduk.
    3. Translasi posisi pemasangan kamera.
    """
    x_cam, y_cam, z_cam = xyz_cam

    # 1. Tukar konvensi sumbu.
    vx, vy, vz = z_cam, -x_cam, -y_cam

    # 2. Rotasi pitch (R_y).
    theta = math.radians(mount.pitch_deg)
    c, s = math.cos(theta), math.sin(theta)
    bx = c * vx + s * vz
    by = vy
    bz = -s * vx + c * vz

    # 3. Translasi.
    return (
        bx + mount.x_mm,
        by + mount.y_mm,
        bz + mount.z_mm,
    )


def median_depth(depth_roi, mask_roi, depth_scale_mm: float) -> float | None:
    """Median kedalaman (mm) hanya pada piksel di dalam mask."""
    if depth_roi is None or mask_roi is None:
        return None
    valid = depth_roi[(mask_roi > 0) & (depth_roi > 0)]
    if valid.size == 0:
        return None
    return float(np.median(valid)) * float(depth_scale_mm)


def row_widths(mask: np.ndarray) -> np.ndarray:
    """Lebar (jumlah piksel) setiap baris mask, untuk analisis profil tumpukan."""
    return np.sum(mask > 0, axis=1).astype(np.float32)


def extract_sub_contour(
    mask_slice: np.ndarray, x_offset: int, y_offset: int, min_area: float = 25.0
) -> np.ndarray | None:
    """Ambil kontur terbesar dari potongan mask, kembalikan (N, 2) frame penuh."""
    contours, _ = cv2.findContours(mask_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None
    contour = largest.reshape(-1, 2).astype(np.int32)
    contour[:, 0] += x_offset
    contour[:, 1] += y_offset
    return contour


def bbox_iou(box_a, box_b) -> float:
    """IoU 2D untuk mencegah deteksi/teks ganda."""
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])
    inter_w = max(0, x_b - x_a)
    inter_h = max(0, y_b - y_a)
    inter_area = float(inter_w * inter_h)
    if inter_area <= 0:
        return 0.0
    area_a = float((box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = float((box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter_area / max(1.0, area_a + area_b - inter_area)


def distance_3d_mm(a: "object", b: "object") -> float:
    """Jarak 3D (mm) antara dua blok memakai koordinat base."""
    return math.sqrt(
        (a.base_x_mm - b.base_x_mm) ** 2
        + (a.base_y_mm - b.base_y_mm) ** 2
        + (a.base_z_mm - b.base_z_mm) ** 2
    )
