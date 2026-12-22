import os
import json
import shutil
import random
from glob import glob
import cv2

# ================= KONFIGURASI =================
SOURCE_DIR = os.path.expanduser("~/krai2027_vision/curated_dataset")
OUTPUT_DIR = os.path.expanduser("~/krai2027_vision/final_yolo_dataset")

FOLDERS = ["skyblock", "earthblock_red", "earthblock_blue"]
CLASSES = ["sky_block", "earth_block_red", "earth_block_blue"]

TRAIN_RATIO = 0.80
RANDOM_SEED = 42
# ===============================================

random.seed(RANDOM_SEED)

# 1. Bersihkan folder final_yolo_dataset lama agar tidak bentrok
if os.path.exists(OUTPUT_DIR):
    print(f"[INFO] Membersihkan dataset lama di: {OUTPUT_DIR} ...")
    shutil.rmtree(OUTPUT_DIR)

for split in ["train", "val"]:
    os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

train_pairs = []
val_pairs = []

print("=== 1. Mengumpulkan & Membagi 80/20 Secara Seimbang (Stratified) ===")
for folder in FOLDERS:
    folder_path = os.path.join(SOURCE_DIR, folder)
    if not os.path.exists(folder_path):
        print(f"[PERINGATAN] Folder tidak ditemukan: {folder_path}")
        continue

    img_files = sorted(glob(os.path.join(folder_path, "*.jpg")) +
                       glob(os.path.join(folder_path, "*.jpeg")) +
                       glob(os.path.join(folder_path, "*.png")))

    folder_pairs = []
    for img_path in img_files:
        json_path = os.path.splitext(img_path)[0] + ".json"
        if os.path.exists(json_path):
            folder_pairs.append((folder, img_path, json_path))

    random.shuffle(folder_pairs)
    split_idx = int(len(folder_pairs) * TRAIN_RATIO)
    
    f_train = folder_pairs[:split_idx]
    f_val = folder_pairs[split_idx:]
    
    train_pairs.extend(f_train)
    val_pairs.extend(f_val)
    print(f"  -> [{folder}] Total: {len(folder_pairs)} | Train: {len(f_train)} | Val: {len(f_val)}")

random.shuffle(train_pairs)
random.shuffle(val_pairs)

def process_and_export(pairs, split_name):
    count = 0
    total = len(pairs)
    for idx, (folder, img_path, json_path) in enumerate(pairs, 1):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        img_w = data.get("imageWidth")
        img_h = data.get("imageHeight")
        shapes = data.get("shapes", [])

        if not img_w or not img_h:
            img = cv2.imread(img_path)
            if img is None:
                continue
            img_h, img_w = img.shape[:2]

        yolo_lines = []
        for shape in shapes:
            points = shape.get("points", [])
            if len(points) < 3:
                continue

            label = shape.get("label")
            if label not in CLASSES:
                continue
            cls_id = CLASSES.index(label)

            norm_coords = []
            for pt in points:
                nx = min(max(pt[0] / img_w, 0.0), 1.0)
                ny = min(max(pt[1] / img_h, 0.0), 1.0)
                norm_coords.append(f"{nx:.6f} {ny:.6f}")

            yolo_lines.append(f"{cls_id} " + " ".join(norm_coords))

        if yolo_lines:
            unique_base = f"{folder}_{os.path.splitext(os.path.basename(img_path))[0]}"
            ext = os.path.splitext(img_path)[1].lower()

            dst_img = os.path.join(OUTPUT_DIR, "images", split_name, unique_base + ext)
            dst_txt = os.path.join(OUTPUT_DIR, "labels", split_name, unique_base + ".txt")

            shutil.copy2(img_path, dst_img)
            with open(dst_txt, "w", encoding="utf-8") as out_f:
                out_f.write("\n".join(yolo_lines))
            count += 1

        if idx % 1000 == 0 or idx == total:
            print(f"  -> Progress [{split_name.upper()}]: {idx}/{total} selesai diekspor...")

    return count

print("\n=== 2. Mengekspor ke Format YOLO-Seg (Train & Val) ===")
train_total = process_and_export(train_pairs, "train")
val_total = process_and_export(val_pairs, "val")

yaml_path = os.path.join(OUTPUT_DIR, "dataset.yaml")
with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(f"path: {OUTPUT_DIR}\n")
    f.write("train: images/train\n")
    f.write("val: images/val\n\n")
    f.write("names:\n")
    for idx, cls_name in enumerate(CLASSES):
        f.write(f"  {idx}: {cls_name}\n")

print("\n=====================================================================")
print("               EKSPOR DATASET V2 SELESAI & SIAP TRAINING!            ")
print("=====================================================================")
print(f"Lokasi Dataset Final : {OUTPUT_DIR}")
print(f"Total Data Train     : {train_total} pasang")
print(f"Total Data Val       : {val_total} pasang")
print(f"Urutan ID Kelas      : { {i: c for i, c in enumerate(CLASSES)} }")
print(f"File Konfigurasi     : {yaml_path}")