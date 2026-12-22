"""Smoke test tanpa kamera dan tanpa dataset.

Jalankan:
    .venv/bin/python tests/smoke_test.py            # tes murni (cepat)
    .venv/bin/python tests/smoke_test.py --with-model  # + inferensi YOLO nyata

Tujuan: memastikan refactor arsitektur tidak mengubah perilaku geometri,
dekomposisi tumpukan, dan rekonstruksi tower.
"""

from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from krai_vision.blocks import build_block  # noqa: E402
from krai_vision.colors import detect_region_color  # noqa: E402
from krai_vision.config import MountConfig, VisionConfig  # noqa: E402
from krai_vision.decompose import decompose_merged_stack  # noqa: E402
from krai_vision.geometry import CameraModel, camera_to_base  # noqa: E402
from krai_vision.pipeline import VisionPipeline  # noqa: E402
from krai_vision.tower import build_towers  # noqa: E402
from krai_vision.types import BlockSource, TowerStatus  # noqa: E402

RED = (0, 0, 255)
BLUE = (255, 0, 0)


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  [OK]   {name}")
    else:
        raise AssertionError(f"{name} gagal {detail}")


def test_geometry() -> None:
    print("== 1. Transformasi kamera -> base ==")
    mount = MountConfig()

    # Titik tepat di depan kamera 1 m.
    check("depan 1 m -> base x=1000", camera_to_base((0, 0, 1000), mount)[0] == 1000)
    # Kiri kamera 200 mm -> base y positif (kiri).
    check("kiri 200 mm -> base y=+200", camera_to_base((-200, 0, 1000), mount)[1] == 200)
    # Di atas kamera 350 mm -> base z positif (atas).
    check("atas 350 mm -> base z=+350", camera_to_base((0, -350, 1000), mount)[2] == 350)

    # Kamera menunduk 90 derajat: objek 1 m di depan kamera = 1 m di bawah robot.
    down = MountConfig(pitch_deg=90.0, z_mm=500.0)
    bx, by, bz = camera_to_base((0, 0, 1000), down)
    check("pitch 90 -> base z = 500-1000", abs(bz - (-500.0)) < 1e-6, f"dapat {bz}")
    check("pitch 90 -> base x = 0", abs(bx) < 1e-6, f"dapat {bx}")

    cam = CameraModel(fx=500, fy=500, cx=320, cy=240)
    w, h = cam.size_mm(250, 100, 1000)
    check("size_mm fx=500 px=250 -> 500 mm", abs(w - 500) < 1e-6, f"dapat {w}")
    check("size_mm px=100 -> 200 mm", abs(h - 200) < 1e-6, f"dapat {h}")


def test_colors() -> None:
    print("== 2. Deteksi warna ==")
    red_img = np.zeros((60, 60, 3), np.uint8)
    red_img[:] = RED
    mask = np.full((60, 60), 255, np.uint8)
    label, r_ratio, _ = detect_region_color(red_img, mask)
    check("blok merah -> RED", label == "RED" and r_ratio > 0.9, f"dapat {label} {r_ratio:.2f}")

    blue_img = np.zeros((60, 60, 3), np.uint8)
    blue_img[:] = BLUE
    label, _, b_ratio = detect_region_color(blue_img, mask)
    check("blok biru -> BLUE", label == "BLUE" and b_ratio > 0.9, f"dapat {label} {b_ratio:.2f}")


def _synthetic_stack(height=480, top_w=100, body_w=175):
    """Siluet tumpukan 2 EB + 1 SKY: puncak sempit, badan lebar."""
    width = 200
    mask = np.zeros((height, width), np.uint8)
    bgr = np.zeros((height, width, 3), np.uint8)
    neck = int(0.22 * height)

    def fill(r1, r2, w, color):
        x1 = (width - w) // 2
        mask[r1:r2, x1:x1 + w] = 255
        bgr[r1:r2, x1:x1 + w] = color

    # Sky block: atas merah, bawah biru.
    fill(0, neck // 2, top_w, RED)
    fill(neck // 2, neck, top_w, BLUE)
    # Earth block: tengah biru, bawah merah (transisi di tengah badan).
    body_mid = neck + (height - neck) // 2
    fill(neck, body_mid, body_w, BLUE)
    fill(body_mid, height, body_w, RED)
    return bgr, mask


def test_decompose() -> None:
    print("== 3. Dekomposisi tumpukan (poligon menyatu) ==")
    cfg = VisionConfig()
    cam = CameraModel(fx=500, fy=500, cx=100, cy=240)
    bgr, mask = _synthetic_stack()
    depth = np.full(mask.shape, 1000, np.uint16)
    x, y, w, h = 0, 0, mask.shape[1], mask.shape[0]

    blocks = decompose_merged_stack(
        bgr_roi=bgr, mask_roi=mask, depth_roi=depth, depth_scale_mm=1.0,
        bbox=(x, y, x + w, y + h), dist_mm=1000.0,
        camera=cam, mount=MountConfig(), cfg=cfg, conf=0.8,
    )
    check("terpecah menjadi 3 blok", len(blocks) == 3, f"dapat {len(blocks)}")
    check("segmen pertama sky_block", blocks[0].is_sky)
    check("segmen kedua earth_block_blue", blocks[1].cls_id == 2, f"dapat {blocks[1].label}")
    check("segmen ketiga earth_block_red", blocks[2].cls_id == 1, f"dapat {blocks[2].label}")
    check("semua bertanda source=merged", all(b.source is BlockSource.MERGED for b in blocks))
    check(
        "urutan base_z: sky paling tinggi",
        blocks[0].base_z_mm > blocks[1].base_z_mm > blocks[2].base_z_mm,
    )


def _make_block(cam, mount, cls_id, center_v, size_px, colors=("UNKNOWN", "UNKNOWN"), conf=0.9):
    u, v = cam.cx, center_v
    half = size_px // 2
    bbox = (int(u - half), int(v - half), int(u + half), int(v + half))
    contour = np.array(
        [[bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[3]], [bbox[0], bbox[3]]],
        np.int32,
    )
    label = {0: "sky_block", 1: "earth_block_red", 2: "earth_block_blue"}[cls_id]
    return build_block(
        cls_id=cls_id, conf=conf, source=BlockSource.YOLO, bbox=bbox, contour=contour,
        dist_mm=1000.0, camera=cam, mount=mount, label=label,
        top_color=colors[0], bottom_color=colors[1],
    )


def test_tower() -> None:
    print("== 4. Rekonstruksi tower ==")
    cfg = VisionConfig()
    cam = CameraModel(fx=500, fy=500, cx=320, cy=240)
    mount = MountConfig()

    # base_z = -(v - cy) * z / fy ; 175 px = 350 mm, 100 px = 200 mm.
    bottom = _make_block(cam, mount, 2, center_v=400, size_px=175)
    middle = _make_block(cam, mount, 1, center_v=225, size_px=175)
    top = _make_block(cam, mount, 0, center_v=125, size_px=100, colors=("RED", "BLUE"))

    towers = build_towers([top, bottom, middle], cfg, our_team="RED", use_3d=True)
    check("terbentuk 1 tower", len(towers) == 1, f"dapat {len(towers)}")
    tower = towers[0]
    check("tower berisi 3 blok", len(tower.blocks) == 3, f"dapat {len(tower.blocks)}")
    check("urutan bawah->atas", tower.sequence == "EB_B -> EB_R -> SKY", tower.sequence)
    check("status VALID untuk tim RED", tower.status is TowerStatus.VALID, str(tower.status))

    towers_enemy = build_towers([top, bottom, middle], cfg, our_team="BLUE", use_3d=True)
    check(
        "status STOLEN untuk tim BLUE",
        towers_enemy[0].status is TowerStatus.STOLEN,
        str(towers_enemy[0].status),
    )


class _FakeBox:
    def __init__(self, cls_id, conf, xyxy):
        self.cls = np.array([float(cls_id)])
        self.conf = np.array([float(conf)])
        self.xyxy = np.array([xyxy], dtype=float)


class _FakeModel:
    def __init__(self, boxes, mask_xy):
        self._result = SimpleNamespace(
            boxes=boxes,
            masks=SimpleNamespace(xy=mask_xy) if mask_xy is not None else None,
        )

    def predict(self, frame, **kwargs):
        return [self._result]


def test_pipeline_end_to_end() -> None:
    print("== 5. Pipeline end-to-end dengan model palsu ==")
    cfg = VisionConfig()
    cam = CameraModel(fx=500, fy=500, cx=320, cy=240)
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[300:475, 232:407] = RED          # earth block merah 175x175 px
    depth = np.full((480, 640), 1000, np.uint16)

    bbox = [232, 300, 407, 475]
    contour = np.array([[232, 300], [407, 300], [407, 475], [232, 475]], np.int32)
    model = _FakeModel([_FakeBox(1, 0.95, bbox)], [contour])
    pipeline = VisionPipeline(cfg, model=model)

    result = pipeline.process(frame, cam, depth_image=depth, depth_scale_mm=1.0)
    check("1 blok terdeteksi", result.num_blocks == 1, f"dapat {result.num_blocks}")
    block = result.blocks[0]
    check("klasifikasi earth_block_red", block.cls_id == 1, block.label)
    check("lebar fisik ~350 mm", abs(block.width_mm - 350) < 5, f"{block.width_mm:.1f}")
    check("source=yolo", block.source is BlockSource.YOLO)

    # Mode 2D (tanpa depth): kelas YOLO dipakai apa adanya.
    model2 = _FakeModel([_FakeBox(0, 0.60, [280, 180, 360, 260])],
                        [np.array([[280, 180], [360, 180], [360, 260], [280, 260]], np.int32)])
    result2 = VisionPipeline(cfg, model=model2).process(frame, cam, depth_image=None)
    check("mode 2D tetap sky_block", result2.blocks and result2.blocks[0].is_sky,
          f"dapat {result2.blocks[0].label if result2.blocks else 'kosong'}")

    # Sky block tidak boleh diturunkan jadi earth block (bug lama).
    big_sky = [280, 120, 380, 240]  # 100x120 px, ~200x240 mm di 1 m
    model3 = _FakeModel([_FakeBox(0, 0.55, big_sky)],
                        [np.array([[280, 120], [380, 120], [380, 240], [280, 240]], np.int32)])
    result3 = VisionPipeline(cfg, model=model3).process(frame, cam, depth_image=depth)
    check("sky_block tidak di-demote", result3.blocks and result3.blocks[0].is_sky,
          f"dapat {result3.blocks[0].label if result3.blocks else 'kosong'}")


def test_with_real_model() -> None:
    print("== 6. Inferensi model nyata pada 1 gambar dataset ==")
    cfg = VisionConfig()
    img_dir = os.path.join(REPO_ROOT, "final_yolo_dataset", "images", "val")
    samples = sorted(os.listdir(img_dir))
    if not samples:
        print("  [SKIP] tidak ada gambar validasi")
        return

    import cv2

    frame = cv2.imread(os.path.join(img_dir, samples[0]))
    cam = CameraModel.fallback(frame.shape[1], frame.shape[0], cfg.webcam_fx, cfg.webcam_fy)
    pipeline = VisionPipeline(cfg)
    result = pipeline.process(frame, cam, depth_image=None)
    check("model nyata berjalan", result.total_ms > 0)
    print(f"  [INFO] {len(samples)} gambar tersedia; contoh {samples[0]}")
    print(f"  [INFO] {result.num_blocks} blok terdeteksi, {result.total_ms:.1f} ms")
    for block in result.blocks:
        print(f"         - {block.label} conf={block.conf:.2f} {block.width_mm:.0f}x{block.height_mm:.0f}mm")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-model", action="store_true", help="jalankan inferensi YOLO nyata")
    args = parser.parse_args()

    test_geometry()
    test_colors()
    test_decompose()
    test_tower()
    test_pipeline_end_to_end()
    if args.with_model:
        test_with_real_model()

    print("\nSEMUA SMOKE TEST LULUS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
