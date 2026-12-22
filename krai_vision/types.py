"""Tipe data hasil persepsi visi.

Semua angka posisi memakai dua sistem sekaligus supaya aman saat pindah ke
robot:

1. **Kamera optik** (`dist_mm`): x kanan, y bawah, z depan (milimeter).
   Dipakai untuk menampilkan jarak ke kamera dan untuk kalibrasi.
2. **Base robot** (`base_*_mm`): x depan, y kiri, z atas (REP-103).
   Ini yang nanti dipakai node ROS 2 / kontroler gripper.

`base_z_mm` adalah "tinggi" yang dipakai untuk menyusun tower, sehingga
logika tower tidak lagi bergantung pada kemiringan kamera.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class BlockSource(str, Enum):
    """Asal sebuah deteksi, supaya downstream tahu mana yang dari model."""

    YOLO = "yolo"        # langsung dari YOLOv8-Seg
    MERGED = "merged"    # hasil dekomposisi poligon gabungan
    CROWN = "crown"      # hasil rekonstruksi crown scanner (heuristik)


class TowerStatus(str, Enum):
    INCOMPLETE = "INCOMPLETE"          # belum 3 blok
    VALID = "VALID"                    # 3 blok, puncak milik tim kita
    STOLEN = "STOLEN"                  # 3 blok, puncak milik lawan
    COMPLETE = "COMPLETE"              # 3 blok, warna puncak tidak terbaca


@dataclass
class Block3D:
    cls_id: int
    label: str
    conf: float
    source: BlockSource
    bbox: tuple[int, int, int, int]        # (x1, y1, x2, y2) koordinat frame penuh
    contour: np.ndarray                    # (N, 2) int32, koordinat frame penuh

    dist_mm: float                         # jarak kamera -> blok (median depth)
    base_x_mm: float                       # depan
    base_y_mm: float                       # kiri
    base_z_mm: float                       # atas (ini "tinggi" untuk tower)

    width_mm: float
    height_mm: float

    top_color: str = "UNKNOWN"
    bottom_color: str = "UNKNOWN"

    @property
    def is_sky(self) -> bool:
        return self.cls_id == 0

    @property
    def center_uv(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def to_dict(self) -> dict:
        """Representasi datar untuk CSV / logging / JSON ROS."""
        return {
            "cls_id": self.cls_id,
            "label": self.label,
            "conf": round(float(self.conf), 4),
            "source": self.source.value,
            "x1": self.bbox[0],
            "y1": self.bbox[1],
            "x2": self.bbox[2],
            "y2": self.bbox[3],
            "dist_mm": round(float(self.dist_mm), 1),
            "base_x_mm": round(float(self.base_x_mm), 1),
            "base_y_mm": round(float(self.base_y_mm), 1),
            "base_z_mm": round(float(self.base_z_mm), 1),
            "width_mm": round(float(self.width_mm), 1),
            "height_mm": round(float(self.height_mm), 1),
            "top_color": self.top_color,
            "bottom_color": self.bottom_color,
        }


@dataclass
class Tower:
    """Susunan vertikal 2 Earth Block + 1 Sky Block (dari bawah ke atas)."""

    blocks: list[Block3D] = field(default_factory=list)
    status: TowerStatus = TowerStatus.INCOMPLETE
    top_color: str = "UNKNOWN"

    @property
    def num_earth(self) -> int:
        return sum(1 for b in self.blocks if b.cls_id in (1, 2))

    @property
    def has_sky(self) -> bool:
        return bool(self.blocks) and self.blocks[-1].is_sky

    @property
    def sequence(self) -> str:
        """Contoh: 'EB_B -> EB_R -> SKY'."""
        names = []
        for b in self.blocks:
            if b.cls_id == 0:
                names.append("SKY")
            elif b.cls_id == 1:
                names.append("EB_R")
            else:
                names.append("EB_B")
        return " -> ".join(names)

    @property
    def base_z_mm(self) -> float:
        return self.blocks[0].base_z_mm if self.blocks else 0.0


@dataclass
class FrameResult:
    """Hasil satu frame."""

    blocks: list[Block3D] = field(default_factory=list)
    towers: list[Tower] = field(default_factory=list)
    infer_ms: float = 0.0
    total_ms: float = 0.0

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)
