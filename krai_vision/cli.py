"""CLI demo/replay untuk pipeline visi KRAI 2027.

Contoh:
    .venv/bin/python d455.py
    .venv/bin/python d455.py --source webcam
    .venv/bin/python d455.py --source video --video raw_assets/biru.mp4 --no-gui
    .venv/bin/python d455.py --source video --video raw_assets/biru.mp4 --save-csv out.csv

Opsi `--pitch` dan `--mount-*` adalah kunci untuk ROS 2: begitu kamera
dipasang di robot, cukup isi sudut kemiringan dan offset, tanpa mengubah kode
logika tower.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import cv2

from .config import MountConfig, VisionConfig
from .pipeline import VisionPipeline
from .sources import FrameSource, RealSenseSource, SourceError, build_source
from .viz import draw_result

CSV_FIELDS = [
    "frame", "timestamp", "kind", "tower_id", "tower_status",
    "cls_id", "label", "conf", "source", "x1", "y1", "x2", "y2",
    "dist_mm", "base_x_mm", "base_y_mm", "base_z_mm",
    "width_mm", "height_mm", "top_color", "bottom_color",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="KRAI 2027 Vision - demo / replay (core: krai_vision)"
    )
    parser.add_argument("--source", default="auto",
                        choices=["auto", "realsense", "webcam", "video"],
                        help="sumber frame (default: auto = D455 lalu webcam)")
    parser.add_argument("--video", default=None, help="path file video untuk --source video")
    parser.add_argument("--camera-index", type=int, default=0, help="index webcam (default 0)")
    parser.add_argument("--model", default=None, help="override path bobot .pt")
    parser.add_argument("--team", default="RED", choices=["RED", "BLUE"],
                        help="tim kita (tombol 'T' untuk ganti saat runtime)")
    parser.add_argument("--device", default=None,
                        help="device YOLO: '0' untuk GPU0, 'cpu', atau 'auto'")
    parser.add_argument("--conf", type=float, default=None, help="override conf_min YOLO")

    # Kalibrasi mounting kamera (mm / derajat).
    parser.add_argument("--pitch", type=float, default=0.0,
                        help="kemiringan kamera, positif = menunduk (derajat)")
    parser.add_argument("--mount-x", type=float, default=0.0, help="offset kamera x depan (mm)")
    parser.add_argument("--mount-y", type=float, default=0.0, help="offset kamera y kiri (mm)")
    parser.add_argument("--mount-z", type=float, default=0.0, help="tinggi kamera z atas (mm)")

    parser.add_argument("--no-crown", action="store_true", help="matikan crown scanner")
    parser.add_argument("--no-gui", action="store_true", help="headless (untuk batch/SSH)")
    parser.add_argument("--no-warmup", action="store_true", help="lewati CUDA warm-up")
    parser.add_argument("--max-frames", type=int, default=0, help="berhenti setelah N frame (0 = tanpa batas)")
    parser.add_argument("--save-csv", default=None, help="simpan deteksi per frame ke CSV")
    parser.add_argument("--quiet", action="store_true", help="jangan cetak konfigurasi")
    return parser


def config_from_args(args) -> VisionConfig:
    cfg = VisionConfig()
    if args.model:
        cfg.model_path = os.path.expanduser(args.model)
    if args.conf is not None:
        cfg.conf_min = args.conf
    if args.device is not None and args.device != "auto":
        cfg.device = int(args.device) if args.device.isdigit() else args.device
    cfg.crown_enabled = not args.no_crown
    cfg.mount = MountConfig(
        pitch_deg=args.pitch,
        x_mm=args.mount_x,
        y_mm=args.mount_y,
        z_mm=args.mount_z,
    )
    return cfg


def open_source(args, cfg: VisionConfig) -> FrameSource:
    """Buka sumber; mode `auto` mencoba D455 lalu jatuh ke webcam."""
    if args.source == "auto":
        try:
            source = build_source(cfg, "realsense")
            _open_with_reset(source, retries=1)
            return source
        except SourceError as exc:
            print(f"[INFO] D455 tidak tersedia ({exc}). Beralih ke webcam 2D...")
            source = build_source(cfg, "webcam", index=args.camera_index)
            source.open()
            return source

    source = build_source(cfg, args.source, video=args.video, index=args.camera_index)
    _open_with_reset(source, retries=1 if args.source == "realsense" else 0)
    return source


def _open_with_reset(source: FrameSource, retries: int) -> None:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            source.open()
            print(f"[SUKSES] Sumber aktif: {source.describe()}")
            return
        except SourceError as exc:
            last_error = exc
            print(f"[PERINGATAN] Gagal membuka sumber: {exc}")
            if isinstance(source, RealSenseSource) and attempt < retries:
                source.hardware_reset()
    raise SourceError(str(last_error))


class CsvLogger:
    def __init__(self, path: str):
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=CSV_FIELDS)
        self.writer.writeheader()

    def log(self, frame_idx: int, timestamp: float, result) -> None:
        tower_of = {}
        for tid, tower in enumerate(result.towers, start=1):
            for block in tower.blocks:
                tower_of[id(block)] = (tid, tower.status.value)

        for block in result.blocks:
            tid, status = tower_of.get(id(block), ("", ""))
            row = block.to_dict()
            row.update(
                frame=frame_idx,
                timestamp=f"{timestamp:.3f}",
                kind="block",
                tower_id=tid,
                tower_status=status,
            )
            self.writer.writerow(row)

        for tid, tower in enumerate(result.towers, start=1):
            row = {field: "" for field in CSV_FIELDS}
            row.update(
                frame=frame_idx,
                timestamp=f"{timestamp:.3f}",
                kind="tower",
                tower_id=tid,
                tower_status=tower.status.value,
                label=tower.sequence,
                source=",".join(sorted({b.source.value for b in tower.blocks})),
                top_color=tower.top_color,
                base_z_mm=round(tower.base_z_mm, 1),
            )
            self.writer.writerow(row)

    def close(self) -> None:
        self.file.close()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)

    if not args.quiet:
        print(cfg.describe())

    try:
        pipeline = VisionPipeline(cfg)
    except Exception as exc:
        print(f"[ERROR] Gagal memuat model {cfg.model_path}: {exc}")
        return 1

    if not args.no_warmup:
        print("[INFO] Pemanasan GPU (CUDA warm-up)...")
        pipeline.warmup()

    try:
        source = open_source(args, cfg)
    except SourceError as exc:
        print(f"[ERROR] {exc}")
        return 1

    if not args.no_gui:
        cv2.namedWindow("KRAI 2027 - Vision (T=team, Q=quit)", cv2.WINDOW_NORMAL)

    logger = CsvLogger(os.path.expanduser(args.save_csv)) if args.save_csv else None
    our_team = args.team
    frame_idx = 0
    failures = 0
    fps = 0.0
    last_time = time.time()

    try:
        while True:
            try:
                frame = source.read()
                failures = 0
            except SourceError as exc:
                failures += 1
                print(f"[PERINGATAN] Gagal baca frame ({failures}/3): {exc}")
                if failures >= 3:
                    print("[ERROR] Sumber kamera tidak pulih. Keluar.")
                    break
                continue

            if frame is None:  # EOF video
                break

            result = pipeline.process(
                frame.bgr, frame.camera,
                depth_image=frame.depth,
                depth_scale_mm=frame.depth_scale_mm,
                our_team=our_team,
            )
            frame_idx += 1

            now = time.time()
            inst_fps = 1.0 / max(1e-6, now - last_time)
            last_time = now
            fps = inst_fps if fps == 0.0 else 0.9 * fps + 0.1 * inst_fps

            if logger is not None:
                logger.log(frame_idx, frame.timestamp, result)

            if not args.no_gui:
                vis = draw_result(
                    frame.bgr, result,
                    our_team=our_team, source_name=source.describe(), fps=fps,
                )
                cv2.imshow("KRAI 2027 - Vision (T=team, Q=quit)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("t"), ord("T")):
                    our_team = "BLUE" if our_team == "RED" else "RED"

            if args.max_frames and frame_idx >= args.max_frames:
                break

    except KeyboardInterrupt:
        print("\n[INFO] Dihentikan oleh pengguna.")
    finally:
        source.close()
        if logger is not None:
            logger.close()
        if not args.no_gui:
            cv2.destroyAllWindows()

    print(f"[INFO] Selesai: {frame_idx} frame diproses, FPS akhir ~{fps:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
