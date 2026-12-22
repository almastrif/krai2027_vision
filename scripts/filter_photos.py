import cv2
import os
import shutil
from glob import glob

# Konfigurasi Path
INPUT_DIR = os.path.expanduser("~/krai2027_vision/raw_assets/")
OUTPUT_DIR = os.path.expanduser("~/krai2027_vision/curated_dataset/skyblock")

# Parameter Threshold (Bisa disesuaikan)
BLUR_THRESHOLD = 80.0      # Semakin tinggi = semakin ketat membuang foto blur
DIFF_THRESHOLD = 0.12      # Minimum perbedaan visual antar frame (0.0 - 1.0)

os.makedirs(OUTPUT_DIR, exist_ok=True)
image_paths = sorted(glob(os.path.join(INPUT_DIR, "*.*")))

prev_hist = None
saved_count = 0

print(f"Total foto awal: {len(image_paths)}. Memulai proses kurasi...")

for idx, img_path in enumerate(image_paths):
    img = cv2.imread(img_path)
    if img is None:
        continue

    # 1. Cek Motion Blur menggunakan variasi Laplacian
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_score < BLUR_THRESHOLD:
        continue  # Lewati jika gambar terlalu blur

    # 2. Cek kemiripan dengan frame sebelumnya menggunakan Histogram HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)

    if prev_hist is not None:
        # Hitung jarak Bhattacharyya (0.0 = identik, 1.0 = sangat berbeda)
        diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
        if diff < DIFF_THRESHOLD:
            continue  # Lewati jika terlalu mirip dengan foto sebelumnya

    # Simpan foto yang lolos seleksi
    filename = f"skyblock_{saved_count:04d}.jpg"
    shutil.copy(img_path, os.path.join(OUTPUT_DIR, filename))
    prev_hist = hist
    saved_count += 1

print(f"Selesai! Berhasil menyaring {len(image_paths)} foto menjadi {saved_count} foto unik & tajam.")
