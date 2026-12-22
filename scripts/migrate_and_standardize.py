import os
import json
import shutil
from glob import glob

# ==================== KONFIGURASI MIGRASI ====================
CURATED_DIR = os.path.expanduser("~/krai2027_vision/curated_dataset")
BACKUP_OLD_DIR = os.path.expanduser("~/krai2027_vision/backup_curated_v1")

# Ubah ke True jika ingin memindahkan ~1.200 data lama ke folder backup_curated_v1
# Biarkan False jika ingin menggabungkan data lama + data baru (~10.484 total data)
ARCHIVE_OLD_DATA = False

MIGRATION_MAP = [
    {
        "src_dir": "/media/almastrif/UBUNTU 22_0/Vision skyblock/frame_vidio/output/skyblock fikri",
        "dst_subfolder": "skyblock",
        "prefix": "fikri_sky",
        "old_labels": ["skyblock_", "sky_block", "skyblock"],
        "standard_label": "sky_block"
    },
    {
        "src_dir": "/media/almastrif/UBUNTU 22_0/Vision Box Merah/frame_video/output/boxmerah_fikri",
        "dst_subfolder": "earthblock_red",
        "prefix": "fikri_red",
        "old_labels": ["Boxmerah", "boxmerah", "earth_block_red"],
        "standard_label": "earth_block_red"
    },
    {
        "src_dir": "/media/almastrif/UBUNTU 22_0/Vision Box Biru/frame_vidio/output/boxbiru_fikri",
        "dst_subfolder": "earthblock_blue",
        "prefix": "fikri_blue",
        "old_labels": ["boxbiru_", "boxbiru", "earth_block_blue"],
        "standard_label": "earth_block_blue"
    }
]

IMG_EXTS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
# =============================================================

if ARCHIVE_OLD_DATA and os.path.exists(CURATED_DIR):
    print(f"[INFO] Mengarsipkan curated_dataset lama ke: {BACKUP_OLD_DIR}")
    shutil.move(CURATED_DIR, BACKUP_OLD_DIR)

print("=====================================================================")
print("     MEMULAI MIGRASI & STANDARISASI DATASET KE CURATED_DATASET       ")
print("=====================================================================")

grand_total_copied = 0

for item in MIGRATION_MAP:
    src_dir = item["src_dir"]
    dst_dir = os.path.join(CURATED_DIR, item["dst_subfolder"])
    prefix = item["prefix"]
    target_label = item["standard_label"]

    os.makedirs(dst_dir, exist_ok=True)
    json_files = sorted(glob(os.path.join(src_dir, "*.json")))
    total_files = len(json_files)

    print(f"\n-> Memproses [{item['dst_subfolder']}] ({total_files} pasang file)...")
    copied_count = 0

    for idx, jp in enumerate(json_files, 1):
        base_name = os.path.splitext(os.path.basename(jp))[0]

        # Cari pasangan file gambarnya
        img_src_path = None
        img_ext = None
        for ext in IMG_EXTS:
            candidate = os.path.join(src_dir, base_name + ext)
            if os.path.exists(candidate):
                img_src_path = candidate
                img_ext = ext.lower()
                break

        if img_src_path is None:
            continue

        # Nama file baru yang unik di dalam curated_dataset
        new_base = f"{prefix}_{base_name}"
        new_img_name = new_base + img_ext
        new_json_name = new_base + ".json"

        dst_img_path = os.path.join(dst_dir, new_img_name)
        dst_json_path = os.path.join(dst_dir, new_json_name)

        # Baca JSON, seragamkan nama label, dan perbarui imagePath
        with open(jp, "r", encoding="utf-8") as f:
            data = json.load(f)

        data["imagePath"] = new_img_name
        for shape in data.get("shapes", []):
            if shape.get("label") in item["old_labels"]:
                shape["label"] = target_label

        # Salin foto dan simpan JSON yang sudah distandarisasi
        shutil.copy2(img_src_path, dst_img_path)
        with open(dst_json_path, "w", encoding="utf-8") as out_f:
            json.dump(data, out_f, indent=2)

        copied_count += 1
        if idx % 500 == 0 or idx == total_files:
            print(f"   Progress: {idx}/{total_files} selesai disalin & distandarisasi...")

    grand_total_copied += copied_count
    total_in_dst = len(glob(os.path.join(dst_dir, "*.json")))
    print(f"   [SELESAI] {copied_count} pasang baru ditambahkan. Total di folder '{item['dst_subfolder']}' sekarang: {total_in_dst}")

print("\n=====================================================================")
print(f"MIGRASI BERHASIL! Total data baru dipindahkan: {grand_total_copied} pasang.")
print(f"Lokasi Terpusat: {CURATED_DIR}")
print("=====================================================================")
