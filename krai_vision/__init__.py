"""Core visi KRAI 2027 (RGB-D + YOLOv8-Seg).

Paket ini sengaja dibuat **bebas GUI dan bebas ROS**:
- Tidak ada `cv2.imshow`, tidak ada `rclpy`, tidak ada akses kamera langsung.
- Semua input berupa array NumPy, semua output berupa dataclass.

Dengan begitu, `VisionPipeline` bisa dipakai ulang oleh:
1. Skrip demo `d455.py` (GUI).
2. Node ROS 2 `vision_perception_node` (timer callback).
3. Unit test / replay video tanpa kamera.

Contoh pemakaian minimal::

    from krai_vision import VisionPipeline, VisionConfig, CameraModel

    pipe = VisionPipeline(VisionConfig())
    cam = CameraModel(fx=380, fy=380, cx=320, cy=240)
    result = pipe.process(frame_bgr, camera=cam, depth_image=depth_z16,
                          depth_scale_mm=1.0)
    for block in result.blocks:
        print(block.label, block.base_x_mm, block.base_y_mm, block.base_z_mm)
"""

from .config import CLASS_NAMES, MountConfig, VisionConfig
from .geometry import CameraModel, camera_to_base
from .pipeline import VisionPipeline
from .types import Block3D, BlockSource, FrameResult, Tower, TowerStatus

__all__ = [
    "CLASS_NAMES",
    "MountConfig",
    "VisionConfig",
    "CameraModel",
    "camera_to_base",
    "VisionPipeline",
    "Block3D",
    "BlockSource",
    "FrameResult",
    "Tower",
    "TowerStatus",
]
