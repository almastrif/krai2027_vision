"""Konfigurasi terpusat pipeline visi KRAI 2027.

Semua angka ajaib (magic number) yang sebelumnya tersebar di `d455.py`
dikumpulkan di sini supaya:
- mudah di-tuning tanpa mencari baris,
- bisa dicetak saat program start (`VisionConfig.describe()`), sehingga
  hasil tuning tercatat di log/laporan,
- bisa di-override dari CLI maupun dari file parameter ROS 2 nanti.
"""

from dataclasses import asdict, dataclass, field
import os

# Urutan kelas WAJIB sama dengan dataset/model (jangan diacak).
CLASS_NAMES = {
    0: "sky_block",
    1: "earth_block_red",
    2: "earth_block_blue",
}

DEFAULT_MODEL_PATH = os.path.expanduser(
    "~/krai2027_vision/models/krai2027_seg_v2/weights/best.pt"
)


@dataclass
class MountConfig:
    """Posisi kamera relatif `base_link` robot.

    Memakai konvensi REP-103: x = depan, y = kiri, z = atas (satuan mm).

    `pitch_deg` positif berarti kamera menunduk (melihat ke lantai).
    Selama kamera masih di meja/laptop, biarkan 0 -- hasilnya setara dengan
    perilaku `d455.py` versi lama.
    """

    pitch_deg: float = 0.0
    x_mm: float = 0.0
    y_mm: float = 0.0
    z_mm: float = 0.0


@dataclass
class VisionConfig:
    # ---------------- Model / inferensi ----------------
    model_path: str = DEFAULT_MODEL_PATH
    device: object = None          # None = otomatis, 0 = GPU0, "cpu" = CPU
    conf_min: float = 0.30         # ambang awal YOLO (sky block sering redup)
    conf_min_earth: float = 0.42   # ambang tambahan khusus earth block
    iou_nms: float = 0.45
    imgsz: int = 640

    # ---------------- Ukuran fisik rulebook (mm) ----------------
    earth_block_mm: float = 350.0
    sky_block_mm: float = 200.0

    # ---------------- Dekomposisi poligon tumpukan (mm) ----------------
    decompose_h_mm: float = 480.0        # >= ini dianggap poligon gabungan
    stack3_min_h_mm: float = 830.0       # 2 EB + 1 SKY menyatu
    stack3_neck_min_h_mm: float = 680.0  # 2 EB + 1 SKY dengan leher jelas
    stack2_neck_max_h_mm: float = 620.0  # 1 EB + 1 SKY
    neck_width_ratio: float = 0.78       # puncak harus < 78% lebar badan
    neck_min_step_ratio: float = 0.12

    # ---------------- Klasifikasi balok tunggal ----------------
    # Jika YOLO sudah bilang sky_block dan tinggi fisik masih di bawah ini,
    # JANGAN diturunkan menjadi earth block (perbaikan bug "sky demote").
    sky_demote_h_mm: float = 450.0
    sky_strict_size_mm: float = 285.0    # di bawah ini pasti sky block
    dual_color_min_ratio: float = 0.14   # rasio minimal tiap warna
    dual_color_max_h_mm: float = 320.0
    color_min_ratio: float = 0.12        # ambang RED/BLUE pada detect_region_color

    # ---------------- Filter duplikat ----------------
    dedupe_iou: float = 0.40
    dedupe_dist_mm: float = 160.0        # jarak 3D minimal agar dianggap kembar

    # ---------------- Penyusunan tower ----------------
    stack_gap_min_mm: float = 60.0
    stack_gap_max_mm: float = 500.0
    stack_gap_2d_ratio: float = 0.55      # fallback 2D: gap < 55% tinggi EB
    align_forward_mm: float = 380.0      # toleransi sumbu x robot (kedalaman)
    align_lateral_mm: float = 250.0      # toleransi sumbu y robot (kiri-kanan)
    align_lateral_2d_ratio: float = 0.65

    # ---------------- Crown scanner (sky block di puncak tower) ----------------
    crown_enabled: bool = True
    crown_gap_mm: float = 260.0          # toleransi kedalaman depth (mm)
    crown_conf: float = 0.90             # confidence sintetis (ditandai source=crown)

    # ---------------- Fallback kamera 2D ----------------
    webcam_fx: float = 600.0
    webcam_fy: float = 600.0
    depth_default_mm: float = 1000.0

    mount: MountConfig = field(default_factory=MountConfig)

    # ---------------- Util ----------------
    def describe(self) -> str:
        """Rangkuman konfigurasi untuk dicetak ke log saat start."""
        data = asdict(self)
        mount = data.pop("mount")
        lines = ["=== KONFIGURASI VISI KRAI 2027 ==="]
        for key, value in data.items():
            lines.append(f"  {key:26s} = {value}")
        lines.append("  --- mount kamera (REP-103) ---")
        for key, value in mount.items():
            lines.append(f"  mount.{key:20s} = {value}")
        lines.append("===================================")
        return "\n".join(lines)
