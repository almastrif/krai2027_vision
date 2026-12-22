"""Deteksi warna merah/biru yang tahan silau lampu arena.

Pendekatan ganda:
1. HSV (untuk merah/biru "bersih").
2. Dominasi kanal RGB (untuk permukaan yang terkena glare sehingga saturasi
   HSV turun tetapi kanal warna masih dominan).
"""

from __future__ import annotations

import cv2
import numpy as np


def get_color_masks(bgr_img: np.ndarray, mask_img: np.ndarray):
    """Hasilkan (red_mask, blue_mask) yang sudah dipotong oleh `mask_img`."""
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


def detect_region_color(
    bgr_img: np.ndarray, mask_img: np.ndarray, min_ratio: float = 0.12
):
    """Warna dominan (RED / BLUE / UNKNOWN) + rasio piksel tiap warna."""
    if bgr_img.size == 0 or mask_img.size == 0:
        return "UNKNOWN", 0.0, 0.0

    # Erosi 1 iterasi membuang piksel tepi yang biasanya bercampur latar.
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

    if red_ratio > blue_ratio and red_ratio > min_ratio:
        return "RED", red_ratio, blue_ratio
    if blue_ratio > red_ratio and blue_ratio > min_ratio:
        return "BLUE", red_ratio, blue_ratio
    return "UNKNOWN", red_ratio, blue_ratio


def analyze_skyblock_orientation(
    bgr_roi: np.ndarray, mask_roi: np.ndarray, min_ratio: float = 0.12
):
    """Warna paruh ATAS vs BAWAH Sky Block (untuk deteksi pencurian).

    Paruh atas = 6%..48% tinggi aktif mask, paruh bawah = 52%..94%, sehingga
    transisi warna tepat di tengah tidak ikut terhitung.
    """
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

    top_color, _, _ = detect_region_color(
        bgr_roi[top_y1:top_y2, :], mask_roi[top_y1:top_y2, :], min_ratio
    )
    bot_color, _, _ = detect_region_color(
        bgr_roi[bot_y1:bot_y2, :], mask_roi[bot_y1:bot_y2, :], min_ratio
    )
    _, r_all, b_all = detect_region_color(bgr_roi, mask_roi, min_ratio)

    # Jika salah satu paruh gagal terbaca, pakai warna paruh lainnya.
    if top_color == "UNKNOWN" and bot_color != "UNKNOWN":
        top_color = bot_color
    elif bot_color == "UNKNOWN" and top_color != "UNKNOWN":
        bot_color = top_color

    return top_color, bot_color, r_all, b_all
