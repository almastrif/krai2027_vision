"""Pipeline persepsi: frame masuk -> daftar blok + daftar tower.

Kelas `VisionPipeline` adalah satu-satunya pintu masuk yang dipakai oleh:
- `d455.py` (demo GUI),
- `krai_vision.cli` (replay video / CSV),
- node ROS 2 nanti (panggil `process()` dari timer callback).

Tidak ada state antar-frame di sini (kecuali bobot model), sehingga aman
dipanggil dari callback ROS tanpa race condition.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from .blocks import build_block
from .colors import analyze_skyblock_orientation, detect_region_color
from .config import MountConfig, VisionConfig
from .decompose import decompose_merged_stack
from .geometry import CameraModel, median_depth
from .tower import build_towers, dedupe_blocks
from .types import Block3D, BlockSource, FrameResult


class VisionPipeline:
    def __init__(self, config: VisionConfig | None = None, model=None):
        self.cfg = config or VisionConfig()
        if model is None:
            from ultralytics import YOLO  # import lambat agar unit test ringan

            model = YOLO(self.cfg.model_path)
        self.model = model

    # ------------------------------------------------------------------ model
    def _predict(self, frame: np.ndarray):
        kwargs = {
            "conf": self.cfg.conf_min,
            "iou": self.cfg.iou_nms,
            "imgsz": self.cfg.imgsz,
            "agnostic_nms": True,      # cegah 2 kelas menandai objek yang sama
            "retina_masks": True,      # mask resolusi penuh -> kontur presisi
            "verbose": False,
        }
        if self.cfg.device is not None:
            kwargs["device"] = self.cfg.device
        return self.model.predict(frame, **kwargs)[0]

    def warmup(self) -> None:
        """Panaskan CUDA sebelum kamera streaming (mencegah buffer USB penuh)."""
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self._predict(dummy)

    # ---------------------------------------------------------------- proses
    def process(
        self,
        frame: np.ndarray,
        camera: CameraModel,
        depth_image: np.ndarray | None = None,
        depth_scale_mm: float = 1.0,
        mount: MountConfig | None = None,
        our_team: str = "RED",
    ) -> FrameResult:
        """Jalankan deteksi + deproyeksi 3D + rekonstruksi tower pada 1 frame."""
        started = time.perf_counter()
        mount = mount or self.cfg.mount
        use_3d = depth_image is not None
        cfg = self.cfg

        infer_started = time.perf_counter()
        results = self._predict(frame)
        infer_ms = (time.perf_counter() - infer_started) * 1000.0

        blocks: list[Block3D] = []
        if results.masks is not None:
            for box, mask_xy in zip(results.boxes, results.masks.xy):
                blocks.extend(
                    self._process_box(
                        frame, box, mask_xy, camera, mount,
                        depth_image, depth_scale_mm, use_3d,
                    )
                )

        blocks = dedupe_blocks(blocks, cfg)
        towers = build_towers(
            blocks, cfg,
            frame=frame, depth_image=depth_image, depth_scale_mm=depth_scale_mm,
            camera=camera, mount=mount, our_team=our_team, use_3d=use_3d,
        )

        total_ms = (time.perf_counter() - started) * 1000.0
        return FrameResult(blocks=blocks, towers=towers, infer_ms=infer_ms, total_ms=total_ms)

    # ----------------------------------------------------------- per deteksi
    def _process_box(
        self,
        frame: np.ndarray,
        box,
        mask_xy,
        camera: CameraModel,
        mount: MountConfig,
        depth_image,
        depth_scale_mm: float,
        use_3d: bool,
    ) -> list[Block3D]:
        cfg = self.cfg
        if len(mask_xy) < 3:
            return []

        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        if cls_id != 0 and conf < cfg.conf_min_earth:
            return []

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if (x2 - x1) < 12 or (y2 - y1) < 12:
            return []

        contour = np.asarray(mask_xy, dtype=np.int32)
        mask_full = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask_full, [contour], 255)

        mask_roi = mask_full[y1:y2, x1:x2]
        bgr_roi = frame[y1:y2, x1:x2]
        depth_roi = depth_image[y1:y2, x1:x2] if use_3d else None

        dist = median_depth(depth_roi, mask_roi, depth_scale_mm)
        dist = cfg.depth_default_mm if dist is None else dist

        bbox = (x1, y1, x2, y2)
        width_mm, height_mm = camera.size_mm(x2 - x1, y2 - y1, dist)

        # KASUS 1: poligon gabungan tumpukan -> pecah menjadi beberapa blok.
        if use_3d and height_mm >= cfg.decompose_h_mm:
            return decompose_merged_stack(
                bgr_roi=bgr_roi, mask_roi=mask_roi, depth_roi=depth_roi,
                depth_scale_mm=depth_scale_mm, bbox=bbox, dist_mm=dist,
                camera=camera, mount=mount, cfg=cfg, conf=conf,
            )

        # KASUS 2: balok tunggal.
        top_col, bot_col, red_all, blue_all = analyze_skyblock_orientation(
            bgr_roi, mask_roi, cfg.color_min_ratio
        )
        is_dual_color = red_all > cfg.dual_color_min_ratio and blue_all > cfg.dual_color_min_ratio

        if not use_3d:
            # Mode 2D: ukuran mm tidak valid, percayakan ke kelas YOLO.
            cls_id, label = self._class_from_yolo(cls_id, bgr_roi, mask_roi)
        else:
            cls_id, label = self._classify_3d(
                yolo_cls=cls_id,
                width_mm=width_mm, height_mm=height_mm,
                is_dual_color=is_dual_color,
                bgr_roi=bgr_roi, mask_roi=mask_roi,
            )

        return [
            build_block(
                cls_id=cls_id, conf=conf, source=BlockSource.YOLO,
                bbox=bbox, contour=contour, dist_mm=dist,
                camera=camera, mount=mount, label=label,
                width_mm=width_mm, height_mm=height_mm,
                top_color=top_col if cls_id == 0 else ("RED" if cls_id == 1 else "BLUE"),
                bottom_color=bot_col if cls_id == 0 else ("RED" if cls_id == 1 else "BLUE"),
            )
        ]

    def _class_from_yolo(self, yolo_cls: int, bgr_roi, mask_roi) -> tuple[int, str]:
        if yolo_cls == 0:
            return 0, "sky_block"
        dom, _, _ = detect_region_color(bgr_roi, mask_roi, self.cfg.color_min_ratio)
        if dom == "RED" or (dom == "UNKNOWN" and yolo_cls == 1):
            return 1, "earth_block_red"
        return 2, "earth_block_blue"

    def _classify_3d(
        self,
        *,
        yolo_cls: int,
        width_mm: float,
        height_mm: float,
        is_dual_color: bool,
        bgr_roi,
        mask_roi,
    ) -> tuple[int, str]:
        cfg = self.cfg

        if yolo_cls == 0:
            # PERBAIKAN: sky block TIDAK boleh diturunkan hanya karena ukuran.
            # Sky 200 mm dilihat miring bisa terproyeksi ~283-320 mm, dan bbox
            # YOLO menggelembung. Turunkan hanya jika jelas setinggi EB.
            if height_mm >= cfg.sky_demote_h_mm:
                return self._earth_class(bgr_roi, mask_roi)
            return 0, "sky_block"

        if width_mm < cfg.sky_strict_size_mm and height_mm < cfg.sky_strict_size_mm:
            return 0, "sky_block"
        if is_dual_color and height_mm < cfg.dual_color_max_h_mm:
            return 0, "sky_block"
        return self._earth_class(bgr_roi, mask_roi)

    def _earth_class(self, bgr_roi, mask_roi) -> tuple[int, str]:
        dom, red_ratio, blue_ratio = detect_region_color(
            bgr_roi, mask_roi, self.cfg.color_min_ratio
        )
        if dom == "RED" or (dom == "UNKNOWN" and red_ratio > blue_ratio):
            return 1, "earth_block_red"
        return 2, "earth_block_blue"
