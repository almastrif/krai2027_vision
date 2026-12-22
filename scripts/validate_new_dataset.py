import os
import json
from glob import glob
from collections import Counter

# Daftar 3 sumber dataset baru di drive eksternal
SOURCES = {
    "EARTH_BLOCK_BLUE": "/media/almastrif/UBUNTU 22_0/Vision Box Biru/frame_vidio/output/boxbiru_fikri",
    "EARTH_BLOCK_RED":  "/media/almastrif/UBUNTU 22_0/Vision Box Merah/frame_video/output/boxmerah_fikri",
    "SKY_BLOCK":        "/media/almastrif/UBUNTU 22_0/Vision skyblock/frame_vidio/output/skyblock fikri"
}

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")

print("=====================================================================")
print("          LAPORAN VALIDASI & AUDIT DATASET BARU KRAI 2027            ")
print("=====================================================================")

for category, folder_path in SOURCES.items():
    print(f"\n[{category}]")
    print(f"Path : {folder_path}")

    if not os.path.exists(folder_path):
        print("  -> [ERROR] Folder tidak ditemukan! Cek apakah drive sudah ter-mount atau ada typo path.")
        continue

    json_files = sorted(glob(os.path.join(folder_path, "*.json")))
    img_in_same_dir = [f for f in os.listdir(folder_path) if f.endswith(IMG_EXTENSIONS)]

    # Cek juga folder induk (parent directory) jika foto tidak ada di folder output
    parent_dir = os.path.dirname(folder_path)
    grandparent_dir = os.path.dirname(parent_dir)
    img_in_parent = [f for f in os.listdir(parent_dir) if f.endswith(IMG_EXTENSIONS)] if os.path.exists(parent_dir) else []
    img_in_grandparent = [f for f in os.listdir(grandparent_dir) if f.endswith(IMG_EXTENSIONS)] if os.path.exists(grandparent_dir) else []

    print(f"  -> Total File JSON ditemukan         : {len(json_files)}")
    print(f"  -> Foto di folder yang sama          : {len(img_in_same_dir)}")
    if len(img_in_same_dir) == 0:
        print(f"  -> Foto di folder induk (../)        : {len(img_in_parent)} ({parent_dir})")
        print(f"  -> Foto di folder atasnya (../../)   : {len(img_in_grandparent)} ({grandparent_dir})")

    label_counter = Counter()
    shape_type_counter = Counter()
    empty_json_count = 0
    corrupt_json_count = 0
    matched_image_count = 0
    sample_image_path_field = None

    # Kumpulkan daftar nama dasar (basename) foto untuk cek kecocokan pasangan
    same_dir_basenames = {os.path.splitext(f)[0] for f in img_in_same_dir}
    parent_basenames = {os.path.splitext(f)[0] for f in img_in_parent}
    grandparent_basenames = {os.path.splitext(f)[0] for f in img_in_grandparent}

    for jp in json_files:
        base_name = os.path.splitext(os.path.basename(jp))[0]
        if base_name in same_dir_basenames or base_name in parent_basenames or base_name in grandparent_basenames:
            matched_image_count += 1

        try:
            with open(jp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            corrupt_json_count += 1
            continue

        if sample_image_path_field is None and "imagePath" in data:
            sample_image_path_field = data["imagePath"]

        shapes = data.get("shapes", [])
        if not shapes:
            empty_json_count += 1
            continue

        for s in shapes:
            lbl = s.get("label", "NO_LABEL")
            stype = s.get("shape_type", "UNKNOWN")
            pts = s.get("points", [])
            label_counter[lbl] += 1
            shape_type_counter[f"{stype} (min_pts>=3: {len(pts)>=3})"] += 1

    print(f"  -> Pasangan JSON + Foto cocok        : {matched_image_count} / {len(json_files)}")
    print(f"  -> Contoh isi 'imagePath' di JSON    : {sample_image_path_field}")
    print(f"  -> JSON Kosong (tanpa anotasi)       : {empty_json_count}")
    print(f"  -> JSON Rusak/Corrupt                : {corrupt_json_count}")
    print(f"  -> Daftar Nama Class (Label)         : {dict(label_counter)}")
    print(f"  -> Tipe Geometri Label               : {dict(shape_type_counter)}")

print("\n=====================================================================")
