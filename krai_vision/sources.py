"""Sumber frame: RealSense D455, webcam 2D, atau file video (replay).

Semua sumber mengembalikan `Frame` yang seragam, sehingga `VisionPipeline`
tidak peduli hardware apa yang dipakai. Ini juga yang memungkinkan tuning
tanpa kamera: cukup `--source video --video rekaman.mp4`.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np

from .config import VisionConfig
from .geometry import CameraModel

try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:  # pragma: no cover - tergantung mesin
    rs = None
    REALSENSE_AVAILABLE = False


class SourceError(RuntimeError):
    """Gagal membuka / membaca frame dari sumber kamera."""


@dataclass
class Frame:
    bgr: np.ndarray
    camera: CameraModel
    depth: np.ndarray | None = None
    depth_scale_mm: float = 1.0
    timestamp: float = 0.0

    @property
    def is_3d(self) -> bool:
        return self.depth is not None


class FrameSource:
    name = "unknown"
    is_live = False

    def open(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def read(self) -> Frame | None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - interface
        pass

    def describe(self) -> str:
        return self.name

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()


class RealSenseSource(FrameSource):
    """Intel RealSense D455: RGB + depth terselaras (aligned to color)."""

    is_live = True

    def __init__(self, cfg: VisionConfig, warmup_frames: int = 5, timeout_ms: int = 10000):
        self.cfg = cfg
        self.warmup_frames = warmup_frames
        self.timeout_ms = timeout_ms
        self.pipeline = None
        self.align = None
        self.depth_scale_mm = 1.0
        self.camera: CameraModel | None = None
        self.usb_type = "Unknown"
        self.name = "realsense"

    def open(self) -> None:
        if not REALSENSE_AVAILABLE:
            raise SourceError("pyrealsense2 tidak terpasang")

        context = rs.context()
        devices = context.query_devices()
        if len(devices) == 0:
            raise SourceError("Tidak ada perangkat RealSense yang tercolok")

        device = devices[0]
        device_name = device.get_info(rs.camera_info.name)
        if device.supports(rs.camera_info.usb_type_descriptor):
            self.usb_type = device.get_info(rs.camera_info.usb_type_descriptor)

        # USB 2.0 tidak sanggup RGB+depth 30 FPS; turunkan agar tidak timeout.
        fps = 15 if self.usb_type.startswith("2") else 30
        self.name = f"realsense ({device_name}, USB {self.usb_type}, {fps} FPS)"
        print(f"[INFO] Perangkat ditemukan: {device_name} (Port USB: {self.usb_type})")

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, fps)

        try:
            profile = pipeline.start(config)
        except RuntimeError as exc:
            raise SourceError(f"pipeline.start() gagal: {exc}") from exc

        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale_mm = depth_sensor.get_depth_scale() * 1000.0
        self.align = rs.align(rs.stream.color)

        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.camera = CameraModel(fx=intr.fx, fy=intr.fy, cx=intr.ppx, cy=intr.ppy)
        self.pipeline = pipeline

        # Buang frame awal supaya auto-exposure/auto-white-balance stabil.
        for _ in range(self.warmup_frames):
            try:
                pipeline.wait_for_frames(self.timeout_ms)
            except RuntimeError as exc:
                self.close()
                raise SourceError(f"Stream D455 tidak mengirim frame: {exc}") from exc

    def read(self) -> Frame | None:
        try:
            frames = self.pipeline.wait_for_frames(5000)
        except RuntimeError as exc:
            raise SourceError(f"Frame tidak datang dalam 5 detik: {exc}") from exc

        aligned = self.align.process(frames)
        depth_frame = aligned.get_depth_frame()
        color_frame = aligned.get_color_frame()
        if not depth_frame or not color_frame:
            return None

        return Frame(
            bgr=np.asanyarray(color_frame.get_data()),
            camera=self.camera,
            depth=np.asanyarray(depth_frame.get_data()),
            depth_scale_mm=self.depth_scale_mm,
            timestamp=time.time(),
        )

    def hardware_reset(self) -> None:
        try:
            context = rs.context()
            devices = context.query_devices()
            if len(devices) > 0:
                print("[INFO] Melakukan hardware reset D455...")
                devices[0].hardware_reset()
                time.sleep(5)
        except Exception as exc:  # pragma: no cover - tergantung driver
            print(f"[PERINGATAN] Hardware reset gagal: {exc}")

    def close(self) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None


class _Cv2Source(FrameSource):
    """Basis untuk webcam dan file video (mode 2D, tanpa depth)."""

    def __init__(self, cfg: VisionConfig):
        self.cfg = cfg
        self.cap: cv2.VideoCapture | None = None
        self.camera: CameraModel | None = None

    def _open_capture(self, capture: cv2.VideoCapture) -> None:
        if not capture.isOpened():
            raise SourceError("Kamera / file video tidak bisa dibuka")
        self.cap = capture
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        self.camera = CameraModel.fallback(width, height, self.cfg.webcam_fx, self.cfg.webcam_fy)

    def read(self) -> Frame | None:
        ok, frame = self.cap.read()
        if not ok:
            return None
        return Frame(bgr=frame, camera=self.camera, timestamp=time.time())

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class WebcamSource(_Cv2Source):
    is_live = True

    def __init__(self, cfg: VisionConfig, index: int = 0):
        super().__init__(cfg)
        self.index = index
        self.name = f"webcam {index} (2D)"

    def open(self) -> None:
        self._open_capture(cv2.VideoCapture(self.index))


class VideoSource(_Cv2Source):
    def __init__(self, cfg: VisionConfig, path: str):
        super().__init__(cfg)
        self.path = path
        self.name = f"video {path} (2D)"

    def open(self) -> None:
        self._open_capture(cv2.VideoCapture(self.path))


def build_source(cfg: VisionConfig, kind: str, video: str | None = None, index: int = 0) -> FrameSource:
    """Factory sederhana untuk CLI."""
    if kind == "realsense":
        return RealSenseSource(cfg)
    if kind == "webcam":
        return WebcamSource(cfg, index)
    if kind == "video":
        if not video:
            raise SourceError("--source video butuh --video PATH")
        return VideoSource(cfg, video)
    raise SourceError(f"Sumber tidak dikenal: {kind}")
