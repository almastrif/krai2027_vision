import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import time
import cv2
import numpy as np
from ultralytics import YOLO

try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False

# ==================== KONFIGURASI UTAMA KRAI 2027 ====================
MODEL_PATH = os.path.expanduser("~/krai2027_vision/models/krai2027_seg_v2/weights/best.pt")
OUR_TEAM = "RED"  # Tekan tombol 'T' di keyboard untuk ganti "RED" <-> "BLUE"

# Spesifikasi Fisik dari Rulebook ABU Robocon 2027 (dalam milimeter)
EARTH_BLOCK_SIZE_MM = 350.0  # 350 x 350 x 350 mm
SKY_BLOCK_SIZE_MM   = 200.0  # 200 x 200 x 200 mm
# =====================================================================

class Block3D:
    def __init__(self, cls_id, label, conf, bbox, contour, x_mm, y_mm, z_mm, w_mm, h_mm, top_color, bottom_color):
        self.cls_id = cls_id
        self.label = label
        self.conf = conf
        self.bbox = bbox          # (x1, y1, x2, y2)
        self.contour = np.asarray(contour, dtype=np.int32).reshape(-1, 2)
        self.x_mm = x_mm
        self.y_mm = y_mm
        self.z_mm = z_mm
        self.w_mm = w_mm
        self.h_mm = h_mm
        self.top_color = top_color
        self.bottom_color = bottom_color


def compute_iou_2d(boxA, boxB):
    """Menghitung Intersection over Union (IoU) 2D untuk mencegah deteksi/teks ganda."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = float(inter_w * inter_h)
    if inter_area <= 0:
        return 0.0

    areaA = float((boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = float((boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return inter_area / max(1.0, areaA + areaB - inter_area)


def get_color_masks(bgr_img, mask_img):
    """Menghasilkan mask piksel Merah dan Biru yang tahan terhadap silau lampu."""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

    r1 = cv2.inRange(hsv, np.array([0, 32, 30]), np.array([18, 255, 255]))
    r2 = cv2.inRange(hsv, np.array([160, 32, 30]), np.array([179, 255, 255]))
    red_hsv = cv2.bitwise_or(r1, r2)

    blue_hsv = cv2.inRange(hsv, np.array([85, 32, 30]), np.array([140, 255, 255]))

    b_ch, g_ch, r_ch = cv2.split(bgr_img)
    r_f = r_ch.astype(np.int16)
    g_f = g_ch.astype(np.int16)
    b_f = b_ch.astype(np.int16)

    red_dom = ((r_f - b_f > 25) & (r_f - g_f > 12) & (r_f > 45)).astype(np.uint8) * 255
    blue_dom = ((b_f - r_f > 20) & (b_f - g_f > 4) & (b_f > 40)).astype(np.uint8) * 255

    red_mask = cv2.bitwise_and(cv2.bitwise_or(red_hsv, red_dom), mask_img)
    blue_mask = cv2.bitwise_and(cv2.bitwise_or(blue_hsv, blue_dom), mask_img)
    return red_mask, blue_mask


def detect_region_color(bgr_img, mask_img):
    """Mendeteksi warna dominan (RED / BLUE) beserta rasio pikselnya."""
    if bgr_img.size == 0 or mask_img.size == 0:
        return "UNKNOWN", 0.0, 0.0

    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(mask_img, kernel, iterations=1)
    if cv2.countNonZero(eroded) < 10:
        eroded = mask_img
    total_px = float(cv2.countNonZero(eroded))
    if total_px < 5:
        return "UNKNOWN", 0.0, 0.0

    red_mask, blue_mask = get_color_masks(bgr_img, eroded)
    red_ratio = cv2.countNonZero(red_mask) / total_px
    blue_ratio = cv2.countNonZero(blue_mask) / total_px

    if red_ratio > blue_ratio and red_ratio > 0.12:
        return "RED", red_ratio, blue_ratio
    elif blue_ratio > red_ratio and blue_ratio > 0.12:
        return "BLUE", red_ratio, blue_ratio

    return "UNKNOWN", red_ratio, blue_ratio


def analyze_skyblock_orientation(bgr_roi, mask_roi):
    """Menganalisis warna paruh ATAS (Top) dan BAWAH (Bottom) pada Sky Block."""
    ys, xs = np.where(mask_roi > 0)
    if len(ys) < 15:
        return "UNKNOWN", "UNKNOWN", 0.0, 0.0

    y_min, y_max = int(np.min(ys)), int(np.max(ys))
    h_active = y_max - y_min
    if h_active < 8:
        return "UNKNOWN", "UNKNOWN", 0.0, 0.0

    top_y1 = y_min + int(0.06 * h_active)
    top_y2 = max(top_y1 + 2, y_min + int(0.48 * h_active))
    bot_y1 = y_min + int(0.52 * h_active)
    bot_y2 = max(bot_y1 + 2, y_min + int(0.94 * h_active))

    top_color, _, _ = detect_region_color(bgr_roi[top_y1:top_y2, :], mask_roi[top_y1:top_y2, :])
    bot_color, _, _ = detect_region_color(bgr_roi[bot_y1:bot_y2, :], mask_roi[bot_y1:bot_y2, :])
    _, r_all, b_all = detect_region_color(bgr_roi, mask_roi)

    if top_color == "UNKNOWN" and bot_color != "UNKNOWN":
        top_color = bot_color
    elif bot_color == "UNKNOWN" and top_color != "UNKNOWN":
        bot_color = top_color

    return top_color, bot_color, r_all, b_all


def extract_sub_contour(mask_slice, x_offset, y_offset):
    """Mengambil kontur poligon 2D (N, 2) dari potongan mask vertikal."""
    contours, _ = cv2.findContours(mask_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 25:
        return None
    largest = largest.reshape(-1, 2)
    largest[:, 0] += x_offset
    largest[:, 1] += y_offset
    return largest


def find_color_transition_row(bgr_slice, mask_slice, search_start_ratio=0.25, search_end_ratio=0.75):
    """Mencari baris Y tempat terjadinya pergantian warna Merah <-> Biru."""
    h, w = mask_slice.shape[:2]
    if h < 16:
        return h // 2

    r_start = int(search_start_ratio * h)
    r_end = int(search_end_ratio * h)

    b_ch, _, r_ch = cv2.split(bgr_slice)
    rb_diff = r_ch.astype(np.float32) - b_ch.astype(np.float32)

    row_scores = np.zeros(h, dtype=np.float32)
    for r in range(h):
        valid = mask_slice[r, :] > 0
        if np.count_nonzero(valid) > 4:
            row_scores[r] = np.mean(rb_diff[r, valid])

    best_r = h // 2
    max_grad = 0.0
    window = max(3, h // 18)
    for r in range(r_start, r_end):
        grad = abs(np.mean(row_scores[max(0, r - window):r]) - np.mean(row_scores[r:min(h, r + window)]))
        if grad > max_grad:
            max_grad = grad
            best_r = r

    if max_grad < 22.0:
        return h // 2
    return best_r


def find_skyblock_neck_row(row_widths, h, search_top_ratio, search_bot_ratio):
    """
    Mencari baris 'leher botol' (transisi dari Sky Block 200mm yang sempit di atas
    ke Earth Block 350mm yang lebar di bawah).
    PENTING: Hanya mengembalikan nilai jika bagian atas benar-benar menyempit (< 78% lebar badan)!
    """
    r_top = max(5, int(search_top_ratio * h))
    r_bot = min(h - 10, int(search_bot_ratio * h))
    if r_bot <= r_top:
        return None

    body_rows = row_widths[int(0.50 * h):int(0.92 * h)]
    median_body_w = float(np.median(body_rows)) if len(body_rows) > 0 else float(np.max(row_widths))
    if median_body_w < 15:
        return None

    best_r = None
    max_step = 0.0
    win = max(4, h // 25)

    for r in range(r_top, r_bot):
        upper_w = float(np.mean(row_widths[max(2, r - win):r]))
        lower_w = float(np.mean(row_widths[r:min(h, r + win)]))
        step = lower_w - upper_w

        # Syarat ketat: lebar bagian atas harus < 78% lebar badan bawah Earth Block
        if upper_w > 8 and (upper_w < 0.78 * median_body_w) and (lower_w > 0.85 * median_body_w):
            if step > max_step:
                max_step = step
                best_r = r

    if max_step >= 0.12 * median_body_w:
        return best_r
    return None


def decompose_merged_stack(frame, depth_roi, depth_scale_mm, mask_roi, x1, y1, x2, y2, z_mm, fx, fy, cx_intr, cy_intr, conf):
    """
    MEMECAH POLIGON GABUNGAN TANPA MEMOTONG PALSU EARTH BLOCK:
    - Puncak poligon HANYA dipotong menjadi Sky Block jika lebarnya benar-benar menyempit
      (ada 'leher botol') atau tingginya > 830 mm.
    - Jika lebar dari atas ke bawah seragam (~350-430mm), maka dipotong menjadi 2 Earth Block!
    """
    h, w = mask_roi.shape[:2]
    real_h_mm = ((y2 - y1) * z_mm) / fy
    bgr_roi = frame[y1:y2, x1:x2]

    row_widths = np.sum(mask_roi > 0, axis=1).astype(np.float32)
    top_crown_w = float(np.median(row_widths[int(0.05 * h):int(0.22 * h)])) if h > 20 else float(w)
    bot_body_w  = float(np.median(row_widths[int(0.50 * h):int(0.90 * h)])) if h > 20 else float(w)
    width_ratio = top_crown_w / max(1.0, bot_body_w)

    sliced_segments = []  # List of (r_start, r_end, "SKY" / "EB")

    # Cek apakah ada leher penyempitan Sky Block di bagian atas
    neck_r_3 = find_skyblock_neck_row(row_widths, h, 0.12, 0.34)
    neck_r_2 = find_skyblock_neck_row(row_widths, h, 0.22, 0.48)

    if real_h_mm >= 830.0 or (real_h_mm >= 680.0 and neck_r_3 is not None and width_ratio < 0.78):
        # SKENARIO A: Benar-benar 3 Balok Menyatu (2 EB + 1 Sky Block di puncak)
        neck_r = neck_r_3 if neck_r_3 is not None else int(h * 0.22)
        sliced_segments.append((0, neck_r, "SKY"))
        eb_bgr = bgr_roi[neck_r:h, :]
        eb_mask = mask_roi[neck_r:h, :]
        mid_r = neck_r + find_color_transition_row(eb_bgr, eb_mask)
        sliced_segments.append((neck_r, mid_r, "EB"))
        sliced_segments.append((mid_r, h, "EB"))

    elif real_h_mm < 620.0 and neck_r_2 is not None and width_ratio < 0.78:
        # SKENARIO B: 1 Earth Block + 1 Sky Block yang menyatu (ada leher botol jelas)
        sliced_segments.append((0, neck_r_2, "SKY"))
        sliced_segments.append((neck_r_2, h, "EB"))

    else:
        # SKENARIO C (Paling Umum): 2 Earth Block (EB_R + EB_B) yang menyatu!
        # Jangan pernah memotong bagian atas menjadi Sky Block jika lebarnya masih sama!
        mid_r = find_color_transition_row(bgr_roi, mask_roi)
        sliced_segments.append((0, mid_r, "EB"))
        sliced_segments.append((mid_r, h, "EB"))

    output_blocks = []
    for r1, r2, seg_type in sliced_segments:
        if (r2 - r1) < 12:
            continue
        sub_mask = mask_roi[r1:r2, :]
        sub_bgr = bgr_roi[r1:r2, :]
        sub_contour = extract_sub_contour(sub_mask, x1, y1 + r1)
        if sub_contour is None:
            continue

        sx, sy, sw, sh = cv2.boundingRect(sub_contour)
        sx1, sy1, sx2, sy2 = sx, sy, sx + sw, sy + sh

        seg_z_mm = z_mm
        if depth_roi is not None:
            sub_depth = depth_roi[r1:r2, :]
            valid_d = sub_depth[(sub_mask > 0) & (sub_depth > 0)]
            if len(valid_d) > 20:
                seg_z_mm = float(np.median(valid_d)) * depth_scale_mm

        seg_w_mm = (sw * seg_z_mm) / fx
        seg_h_mm = (sh * seg_z_mm) / fy
        u_c = (sx1 + sx2) / 2.0
        v_c = (sy1 + sy2) / 2.0
        x_3d = ((u_c - cx_intr) * seg_z_mm) / fx
        y_3d = ((v_c - cy_intr) * seg_z_mm) / fy

        if seg_type == "SKY":
            top_c, bot_c, _, _ = analyze_skyblock_orientation(sub_bgr, sub_mask)
            output_blocks.append(Block3D(
                0, "sky_block", conf, (sx1, sy1, sx2, sy2), sub_contour,
                x_3d, y_3d, seg_z_mm, seg_w_mm, seg_h_mm, top_c, bot_c
            ))
        else:
            dom_color, _, _ = detect_region_color(sub_bgr, sub_mask)
            cid = 1 if dom_color == "RED" else 2
            lbl = "earth_block_red" if cid == 1 else "earth_block_blue"
            output_blocks.append(Block3D(
                cid, lbl, conf, (sx1, sy1, sx2, sy2), sub_contour,
                x_3d, y_3d, seg_z_mm, seg_w_mm, seg_h_mm, dom_color, dom_color
            ))

    return output_blocks


def scan_tower_crown_for_skyblock(frame, depth_image, depth_scale_mm, top_eb, fx, fy, cx_intr, cy_intr):
    """
    PEMINDAI MAHKOTA TOWER (Crown Scanner):
    Memeriksa area tepat di atas Earth Block teratas untuk mendeteksi keberadaan Sky Block
    yang terlewat oleh YOLO (seperti pada Gambar 2 Anda).
    """
    bx1, by1, bx2, by2 = top_eb.bbox
    eb_w_px = bx2 - bx1
    eb_h_px = by2 - by1
    bz_mm = top_eb.z_mm
    if eb_w_px < 20 or by1 < 15:
        return None

    # Ukuran Sky Block (200mm) adalah ~57% dari lebar/tinggi Earth Block (350mm)
    exp_sky_h_px = int(eb_h_px * 0.68)
    bx_center = (bx1 + bx2) // 2

    # Kotak pencarian tepat di atas atap Earth Block (by1)
    rx1 = max(0, bx_center - int(0.45 * eb_w_px))
    rx2 = min(frame.shape[1], bx_center + int(0.45 * eb_w_px))
    ry2 = max(0, by1 - 2)  # Berhenti 2 piksel di atas Earth Block agar warna EB tidak bocor masuk
    ry1 = max(0, by1 - int(1.15 * exp_sky_h_px))

    if (rx2 - rx1) < 12 or (ry2 - ry1) < 12:
        return None

    roi_bgr = frame[ry1:ry2, rx1:rx2]
    full_roi_mask = np.ones(roi_bgr.shape[:2], dtype=np.uint8) * 255

    # Gunakan filter Depth jika piksel depth valid tersedia, jika lubang/silau gunakan warna murni
    if depth_image is not None:
        roi_depth_mm = depth_image[ry1:ry2, rx1:rx2].astype(np.float32) * depth_scale_mm
        valid_depth_px = (roi_depth_mm > (bz_mm - 180.0)) & (roi_depth_mm < (bz_mm + 260.0))
        if np.count_nonzero(valid_depth_px) > 35:
            full_roi_mask = (valid_depth_px.astype(np.uint8)) * 255

    # Cari piksel Merah atau Biru milik Sky Block di area mahkota tersebut
    red_m, blue_m = get_color_masks(roi_bgr, full_roi_mask)
    color_mask = cv2.bitwise_or(red_m, blue_m)

    kernel = np.ones((3, 3), np.uint8)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    sub_contour = extract_sub_contour(color_mask, rx1, ry1)
    if sub_contour is None:
        return None

    sx, sy, sw, sh = cv2.boundingRect(sub_contour)
    sx1, sy1, sx2, sy2 = sx, sy, sx + sw, sy + sh

    # Validasi Geometri:
    # 1. Lebar Sky Block harus antara 35% s/d 85% dari lebar Earth Block di bawahnya
    # 2. Tinggi Sky Block minimal 25% dari tinggi Earth Block
    # 3. Bagian bawah Sky Block (sy2) harus menempel dekat dengan bagian atas Earth Block (by1)
    if not (0.35 * eb_w_px <= sw <= 0.85 * eb_w_px):
        return None
    if not (0.25 * eb_h_px <= sh <= 0.90 * eb_h_px):
        return None
    if abs(by1 - sy2) > (0.25 * eb_h_px):
        return None

    sky_z_mm = bz_mm
    if depth_image is not None:
        roi_d = depth_image[sy1:sy2, sx1:sx2].astype(np.float32) * depth_scale_mm
        valid_z = roi_d[(roi_d > (bz_mm - 180.0)) & (roi_d < (bz_mm + 260.0))]
        if len(valid_z) > 15:
            sky_z_mm = float(np.median(valid_z))

    real_w_mm = (sw * sky_z_mm) / fx
    real_h_mm = (sh * sky_z_mm) / fy

    local_mask = np.zeros(roi_bgr.shape[:2], dtype=np.uint8)
    shifted_c = sub_contour.copy()
    shifted_c[:, 0] -= rx1
    shifted_c[:, 1] -= ry1
    cv2.fillPoly(local_mask, [shifted_c], 255)

    top_c, bot_c, _, _ = analyze_skyblock_orientation(roi_bgr, local_mask)
    if top_c == "UNKNOWN" and bot_c == "UNKNOWN":
        return None

    u_c = (sx1 + sx2) / 2.0
    v_c = (sy1 + sy2) / 2.0
    x_3d = ((u_c - cx_intr) * sky_z_mm) / fx
    y_3d = ((v_c - cy_intr) * sky_z_mm) / fy

    return Block3D(
        0, "sky_block", 0.90, (sx1, sy1, sx2, sy2), sub_contour,
        x_3d, y_3d, sky_z_mm, real_w_mm, real_h_mm, top_c, bot_c
    )


def init_realsense_d455():
    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        raise RuntimeError("Tidak ada perangkat RealSense yang tercolok.")

    dev = devices[0]
    dev_name = dev.get_info(rs.camera_info.name)
    usb_type = dev.get_info(rs.camera_info.usb_type_descriptor) if dev.supports(rs.camera_info.usb_type_descriptor) else "Unknown"
    print(f"[INFO] Perangkat ditemukan : {dev_name} (Mode Port USB: {usb_type})")

    target_fps = 15 if usb_type.startswith("2") else 30
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, target_fps)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, target_fps)

    profile = pipeline.start(config)
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale_mm = depth_sensor.get_depth_scale() * 1000.0
    align = rs.align(rs.stream.color)

    for _ in range(5):
        pipeline.wait_for_frames(10000)

    return pipeline, align, depth_scale_mm


def main():
    global OUR_TEAM
    print(f"[INFO] 1/2 Memuat model YOLOv8-Seg v2 di GPU: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    print("[INFO] Melakukan pemanasan GPU (CUDA Warm-up)...")
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    model.predict(dummy_img, conf=0.30, agnostic_nms=True, verbose=False)

    win_name = "KRAI 2027 - Vision System v2 (Press 'T' for Team, 'Q' to Quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    use_d455 = False
    pipeline, align, cap = None, None, None
    depth_scale_mm = 1.0

    if REALSENSE_AVAILABLE:
        try:
            pipeline, align, depth_scale_mm = init_realsense_d455()
            use_d455 = True
            print("[SUKSES] Streaming Intel RealSense D455 berjalan lancar!")
        except Exception as e:
            print(f"[PERINGATAN] Reset D455 ({e})...")
            try:
                ctx = rs.context()
                if len(ctx.query_devices()) > 0:
                    ctx.query_devices()[0].hardware_reset()
                    time.sleep(5)
                    pipeline, align, depth_scale_mm = init_realsense_d455()
                    use_d455 = True
            except Exception:
                use_d455 = False

    if not use_d455:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Kamera tidak ditemukan!")
            return

    try:
        while True:
            if use_d455:
                try:
                    frames = pipeline.wait_for_frames(5000)
                except RuntimeError:
                    continue
                aligned_frames = align.process(frames)
                depth_frame = aligned_frames.get_depth_frame()
                color_frame = aligned_frames.get_color_frame()
                if not depth_frame or not color_frame:
                    continue

                intr = color_frame.profile.as_video_stream_profile().intrinsics
                fx, fy, cx_intr, cy_intr = intr.fx, intr.fy, intr.ppx, intr.ppy
                frame = np.asanyarray(color_frame.get_data())
                depth_image = np.asanyarray(depth_frame.get_data())
            else:
                ret, frame = cap.read()
                if not ret:
                    break
                fx, fy = 600.0, 600.0
                cx_intr, cy_intr = frame.shape[1] / 2.0, frame.shape[0] / 2.0
                depth_image = None

            # agnostic_nms=True mencegah YOLO menghasilkan 2 mask bertumpuk pada objek yang sama
            results = model.predict(frame, conf=0.30, iou=0.45, agnostic_nms=True, retina_masks=True, verbose=False)[0]
            blocks_3d = []

            if results.masks is not None:
                for box, mask_xy in zip(results.boxes, results.masks.xy):
                    if len(mask_xy) < 3:
                        continue

                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    if cls_id != 0 and conf < 0.42:
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                    if (x2 - x1) < 12 or (y2 - y1) < 12:
                        continue

                    contour = np.array(mask_xy, dtype=np.int32)

                    mask_full = np.zeros(frame.shape[:2], dtype=np.uint8)
                    cv2.fillPoly(mask_full, [contour], 255)
                    mask_roi = mask_full[y1:y2, x1:x2]
                    bgr_roi = frame[y1:y2, x1:x2]
                    depth_roi = depth_image[y1:y2, x1:x2] if (use_d455 and depth_image is not None) else None

                    px_w = x2 - x1
                    px_h = y2 - y1
                    u_center = (x1 + x2) / 2.0
                    v_center = (y1 + y2) / 2.0

                    if depth_roi is not None:
                        valid_depths = depth_roi[(mask_roi > 0) & (depth_roi > 0)]
                        if len(valid_depths) == 0:
                            continue
                        z_mm = float(np.median(valid_depths)) * depth_scale_mm
                    else:
                        z_mm = 1000.0

                    real_w_mm = (px_w * z_mm) / fx
                    real_h_mm = (px_h * z_mm) / fy
                    x_3d_mm = ((u_center - cx_intr) * z_mm) / fx
                    y_3d_mm = ((v_center - cy_intr) * z_mm) / fy

                    # KASUS 1: Poligon tinggi (>= 480 mm) -> Tumpukan Balok yang Menyatu
                    if use_d455 and real_h_mm >= 480.0:
                        decomposed = decompose_merged_stack(
                            frame, depth_roi, depth_scale_mm, mask_roi,
                            x1, y1, x2, y2, z_mm, fx, fy, cx_intr, cy_intr, conf
                        )
                        blocks_3d.extend(decomposed)
                        continue

                    # KASUS 2: Balok Tunggal (< 480 mm)
                    top_col, bot_col, r_all, b_all = analyze_skyblock_orientation(bgr_roi, mask_roi)
                    is_dual_color = (r_all > 0.14 and b_all > 0.14)

                    if (cls_id == 0 and real_h_mm < 330.0 and real_w_mm < 330.0) or \
                       (real_w_mm < 285.0 and real_h_mm < 285.0) or \
                       (is_dual_color and real_h_mm < 320.0):
                        cls_id = 0
                        label = "sky_block"
                    else:
                        dom_c, _, _ = detect_region_color(bgr_roi, mask_roi)
                        if dom_c == "RED" or (dom_c == "UNKNOWN" and cls_id == 1):
                            cls_id = 1
                            label = "earth_block_red"
                        else:
                            cls_id = 2
                            label = "earth_block_blue"

                    blocks_3d.append(Block3D(
                        cls_id, label, conf, (x1, y1, x2, y2), contour,
                        x_3d_mm, y_3d_mm, z_mm, real_w_mm, real_h_mm, top_col, bot_col
                    ))

            # Filter duplikasi menggunakan IoU 2D + jarak 3D agar tidak ada teks bertumpuk ganda
            filtered_blocks = []
            blocks_3d.sort(key=lambda b: (1 if b.cls_id == 0 else 0, b.conf), reverse=True)
            for b in blocks_3d:
                duplicate = False
                for fb in filtered_blocks:
                    iou_2d = compute_iou_2d(b.bbox, fb.bbox)
                    dist_close = (abs(b.x_mm - fb.x_mm) < 130.0 and abs(b.y_mm - fb.y_mm) < 130.0 and abs(b.z_mm - fb.z_mm) < 250.0)
                    if iou_2d > 0.40 or dist_close:
                        duplicate = True
                        break
                if not duplicate:
                    filtered_blocks.append(b)
            blocks_3d = filtered_blocks

            # Rekonstruksi Susunan Tower dari Bawah ke Atas (y_mm terbesar = paling bawah)
            blocks_3d.sort(key=lambda b: b.y_mm, reverse=True)
            used = [False] * len(blocks_3d)
            towers = []

            for i in range(len(blocks_3d)):
                if used[i]:
                    continue
                if blocks_3d[i].cls_id == 0:
                    continue

                stack = [blocks_3d[i]]
                used[i] = True
                curr = blocks_3d[i]

                for j in range(i + 1, len(blocks_3d)):
                    if used[j]:
                        continue
                    cand = blocks_3d[j]

                    aligned_x_3d = abs(cand.x_mm - curr.x_mm) < 250.0
                    curr_cx_2d = (curr.bbox[0] + curr.bbox[2]) * 0.5
                    cand_cx_2d = (cand.bbox[0] + cand.bbox[2]) * 0.5
                    curr_w_2d  = curr.bbox[2] - curr.bbox[0]
                    aligned_x_2d = abs(cand_cx_2d - curr_cx_2d) < (0.65 * curr_w_2d)
                    aligned_z = abs(cand.z_mm - curr.z_mm) < 380.0

                    dy_3d = curr.y_mm - cand.y_mm
                    gap_2d_px = abs(curr.bbox[1] - cand.bbox[3])
                    curr_h_2d = curr.bbox[3] - curr.bbox[1]
                    vertically_touching = (60.0 < dy_3d < 500.0) or (gap_2d_px < 0.55 * curr_h_2d and cand.bbox[1] < curr.bbox[1])

                    if (aligned_x_3d or aligned_x_2d) and aligned_z and vertically_touching:
                        stack.append(cand)
                        curr = cand
                        used[j] = True
                        if cand.cls_id == 0 or len(stack) == 3:
                            break

                # Jika baru terdeteksi 2 Earth Block bertumpuk, pindai area mahkota di atasnya untuk Sky Block!
                if use_d455 and len(stack) == 2 and all(b.cls_id in [1, 2] for b in stack):
                    crown_sky = scan_tower_crown_for_skyblock(
                        frame, depth_image, depth_scale_mm, stack[-1], fx, fy, cx_intr, cy_intr
                    )
                    if crown_sky is not None:
                        stack.append(crown_sky)
                        blocks_3d.append(crown_sky)

                if len(stack) >= 2:
                    towers.append(stack)

            total_boxes_visible = len(blocks_3d)

            # Visualisasi Poligon Setiap Blok Secara Terpisah
            overlay = frame.copy()
            for b in blocks_3d:
                color = (0, 255, 255) if b.cls_id == 0 else ((0, 0, 255) if b.cls_id == 1 else (255, 120, 0))
                cv2.drawContours(overlay, [b.contour], -1, color, -1)
                cv2.drawContours(frame, [b.contour], -1, color, 2)

            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

            # Gambar teks label setelah addWeighted agar tajam dan tidak berbayang
            for b in blocks_3d:
                color = (0, 255, 255) if b.cls_id == 0 else ((0, 0, 255) if b.cls_id == 1 else (255, 120, 0))
                x1, y1, x2, y2 = b.bbox
                info = f"{b.label} | Z:{b.z_mm/10:.0f}cm ({b.w_mm:.0f}x{b.h_mm:.0f}mm)"
                if b.cls_id == 0:
                    info += f" [Top:{b.top_color}|Bot:{b.bottom_color}]"
                text_y = max(25, (y1 + y2) // 2)
         
                cv2.putText(frame, info, (x1 + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            # Visualisasi Poligon Tower & Status Pencurian Sky Block
            for idx, stack in enumerate(towers):
                all_pts = np.vstack([b.contour.reshape(-1, 2) for b in stack])
                tower_hull = cv2.convexHull(all_pts)

                num_eb = sum(1 for b in stack if b.cls_id in [1, 2])
                has_sky = (stack[-1].cls_id == 0)
                top_block = stack[-1]

                seq_names = ["SKY" if b.cls_id == 0 else ("EB_R" if b.cls_id == 1 else "EB_B") for b in stack]
                seq_str = " -> ".join(seq_names)

                status_text = f"TOWER #{idx+1} ({len(stack)}/3) [{seq_str}]: "
                tower_color = (0, 165, 255)  # Oranye = Baru 2 blok (belum ada Sky Block)

                if len(stack) == 3 and num_eb == 2 and has_sky:
                    if top_block.top_color == OUR_TEAM:
                        status_text += f"VALID ({OUR_TEAM})"
                        tower_color = (0, 255, 0)  # Hijau = Sah milik tim kita
                    elif top_block.top_color in ["RED", "BLUE"] and top_block.top_color != OUR_TEAM:
                        status_text += f"STOLEN BY {top_block.top_color}!"
                        tower_color = (0, 0, 255)  # Merah = Dicuri lawan!
                    else:
                        status_text += "COMPLETE"
                else:
                    status_text += "INCOMPLETE"

                cv2.polylines(frame, [tower_hull], True, tower_color, 3)
                tx, ty, tw, th = cv2.boundingRect(tower_hull)
                cv2.putText(frame, status_text, (tx, max(55, ty - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
                cv2.putText(frame, status_text, (tx, max(55, ty - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, tower_color, 2)

            # HUD Bar di Atas Layar
            cam_mode = "D455 3D" if use_d455 else "2D WEBCAM"
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (20, 20, 20), -1)
            hud_str = f"[{cam_mode}] TEAM: {OUR_TEAM} ('T') | Visible Boxes: {total_boxes_visible} | Towers: {len(towers)}"
            cv2.putText(frame, hud_str, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            cv2.imshow(win_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in [27, ord('q'), ord('Q')]:
                break
            elif key in [ord('t'), ord('T')]:
                OUR_TEAM = "BLUE" if OUR_TEAM == "RED" else "RED"

    finally:
        if use_d455 and pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass
        elif cap is not None:
            cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
