import os
import json
import shutil
from glob import glob
import cv2
import numpy as np
from ultralytics import YOLO

# ================= KONFIGURASI PATH =================
BASE_DIR = os.path.expanduser("~/krai2027_vision/curated_dataset")
WORK_DIR = os.path.expanduser("~/krai2027_vision/yolo_seg_workspace")

# Folder yang berisi foto & file .json Anda (sesuaikan jika nama foldernya berbeda)
FOLDERS = ["skyblock", "earthblock_red", "earthblock_blue"]

CONFIDENCE_THRESHOLD = 0.45  # Minimal keyakinan AI (0.0 - 1.0)
EPOCHS = 40                  # Jumlah epoch training
POLYGON_EPSILON = 0.004      # Kerapatan titik poligon hasil auto-label (makin kecil = makin detail)
# ====================================================

# Bersihkan workspace sementara jika pernah dibuat sebelumnya
if os.path.exists(WORK_DIR):
    shutil.rmtree(WORK_DIR)

train_img_dir = os.path.join(WORK_DIR, "images/train")
train_lbl_dir = os.path.join(WORK_DIR, "labels/train")
os.makedirs(train_img_dir, exist_ok=True)
os.makedirs(train_lbl_dir, exist_ok=True)

CLASSES = []
labeled_count = 0
unlabeled_images = []

print("=== TAHAP 1: Membaca 469 Data Polygon Anda (Read-Only & Aman) ===")

for folder in FOLDERS:
    folder_path = os.path.join(BASE_DIR, folder)
    if not os.path.exists(folder_path):
        print(f"[PERINGATAN] Folder tidak ditemukan: {folder_path}")
        continue
        
    img_files = sorted(glob(os.path.join(folder_path, "*.jpg")) + 
                       glob(os.path.join(folder_path, "*.jpeg")) + 
                       glob(os.path.join(folder_path, "*.png")))
                       
    for img_path in img_files:
        json_path = os.path.splitext(img_path)[0] + ".json"
        
        if os.path.exists(json_path):
            # Jika SUDAH ada file .json, konversi ke format YOLO-Seg di folder sementara
            with open(json_path, "r") as f:
                data = json.load(f)
            
            img_w = data.get("imageWidth")
            img_h = data.get("imageHeight")
            shapes = data.get("shapes", [])
            
            if not img_w or not img_h:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img_h, img_w = img.shape[:2]
                
            yolo_seg_lines = []
            for shape in shapes:
                points = shape.get("points", [])
                # Polygon minimal butuh 3 titik
                if len(points) < 3:
                    continue
                    
                label = shape.get("label")
                if label not in CLASSES:
                    CLASSES.append(label)
                cls_id = CLASSES.index(label)
                
                # Normalisasi titik poligon (x1/w y1/h x2/w y2/h ... xn/w yn/h)
                norm_coords = []
                for pt in points:
                    nx = min(max(pt[0] / img_w, 0.0), 1.0)
                    ny = min(max(pt[1] / img_h, 0.0), 1.0)
                    norm_coords.append(f"{nx:.6f} {ny:.6f}")
                
                yolo_seg_lines.append(f"{cls_id} " + " ".join(norm_coords))
            
            if yolo_seg_lines:
                unique_name = f"{folder}_{os.path.basename(img_path)}"
                shutil.copy(img_path, os.path.join(train_img_dir, unique_name))
                txt_name = os.path.splitext(unique_name)[0] + ".txt"
                with open(os.path.join(train_lbl_dir, txt_name), "w") as out_txt:
                    out_txt.write("\n".join(yolo_seg_lines))
                labeled_count += 1
        else:
            # Jika BELUM ada file .json, masukkan ke daftar yang akan dilabeli otomatis
            unlabeled_images.append(img_path)

print(f"-> Kelas yang terdeteksi otomatis dari JSON Anda: {CLASSES}")
print(f"-> Ditemukan {labeled_count} foto berlabel Polygon (100% Aman, tidak akan disentuh).")
print(f"-> Ditemukan {len(unlabeled_images)} foto kosong yang siap diisi Polygon otomatis.")

if labeled_count == 0:
    print("Error: Tidak ada file .json Polygon yang ditemukan! Cek kembali path BASE_DIR dan FOLDERS.")
    exit()

# Buat file data.yaml untuk YOLOv8-Seg
yaml_path = os.path.join(WORK_DIR, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(f"path: {WORK_DIR}\n")
    f.write("train: images/train\n")
    f.write("val: images/train\n")
    f.write("names:\n")
    for idx, cls_name in enumerate(CLASSES):
        f.write(f"  {idx}: {cls_name}\n")

print("\n=== TAHAP 2: Melatih Model Segmentasi (YOLOv8n-seg) dari Polygon Anda ===")
model = YOLO("yolov8n-seg.pt")
model.train(
    data=yaml_path,
    epochs=EPOCHS,
    imgsz=640,
    batch=16,
    project=WORK_DIR,
    name="polygon_assistant",
    exist_ok=True
)

best_model_path = os.path.join(WORK_DIR, "polygon_assistant/weights/best.pt")
trained_model = YOLO(best_model_path)

print(f"\n=== TAHAP 3: Mengisi Polygon Otomatis pada {len(unlabeled_images)} Foto Sisa ===")
auto_labeled_count = 0

for img_path in unlabeled_images:
    json_path = os.path.splitext(img_path)[0] + ".json"
    
    # PENGAMAN: Jangan pernah menimpa file .json yang sudah ada
    if os.path.exists(json_path):
        continue
        
    img = cv2.imread(img_path)
    if img is None:
        continue
    img_h, img_w = img.shape[:2]
    
    # Prediksi menggunakan model segmentasi dengan retina_masks=True agar tepi poligon halus
    results = trained_model.predict(img_path, conf=CONFIDENCE_THRESHOLD, retina_masks=True, verbose=False)[0]
    
    shapes = []
    if results.masks is not None:
        for box, mask_xy in zip(results.boxes, results.masks.xy):
            if len(mask_xy) < 3:
                continue
                
            cls_id = int(box.cls[0].item())
            label_name = CLASSES[cls_id]
            conf_score = round(float(box.conf[0].item()), 4)
            
            # Sederhanakan jumlah titik poligon (Douglas-Peucker) agar mudah diedit di X-AnyLabeling
            contour = np.array(mask_xy, dtype=np.float32).reshape((-1, 1, 2))
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, POLYGON_EPSILON * peri, True)
            
            # Jika penyederhanaan menghasilkan minimal 3 titik, gunakan approx; jika tidak, gunakan titik asli
            pts_array = approx.reshape(-1, 2) if len(approx) >= 3 else mask_xy
            points = [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in pts_array]
            
            shapes.append({
                "label": label_name,
                "score": conf_score,
                "points": points,
                "group_id": None,
                "description": "auto_polygon",
                "difficult": False,
                "shape_type": "polygon",
                "flags": {},
                "attributes": {}
            })
            
    # Simpan ke file .json jika objek ditemukan
    if shapes:
        anylabeling_json = {
            "version": "4.1.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": os.path.basename(img_path),
            "imageData": None,
            "imageHeight": img_h,
            "imageWidth": img_w
        }
        with open(json_path, "w") as f:
            json.dump(anylabeling_json, f, indent=2)
        auto_labeled_count += 1

print(f"\n=== SELESAI! ===")
print(f"Berhasil membuat label POLYGON otomatis (.json) untuk {auto_labeled_count} foto baru!")
print("Silakan buka kembali X-AnyLabeling untuk mengecek dan merapikan titik poligonnya.")
