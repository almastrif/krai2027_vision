# KRAI 2027 Vision

Sistem persepsi visi untuk robot **KRAI 2027 (ABU Robocon 2027)**: mendeteksi blok
`sky_block`, `earth_block_red`, dan `earth_block_blue` menggunakan
**YOLOv8 Segmentation**, mengestimasi posisi 3D dari **Intel RealSense D455**,
lalu merekonstruksi tumpukan/tower dan menentukan statusnya.

Core visi `krai_vision/` dirancang **bebas GUI dan bebas ROS** sehingga dapat
dipakai ulang oleh demo CLI (`d455.py`), node ROS 2, maupun unit test/replay video.

---

## Fitur Utama

- **Segmentasi 3 kelas** dengan YOLOv8-Seg (`sky_block`, `earth_block_red`, `earth_block_blue`).
- **RGB-D 3D perception**: median depth di dalam mask + deproyeksi piksel ke koordinat `base_link` (REP-103: x depan, y kiri, z atas).
- **Kalibrasi mounting kamera**: pitch dan offset `x/y/z` dapat diatur lewat `MountConfig` / argumen CLI tanpa mengubah logika tower.
- **Dekomposisi poligon gabungan**: memecah tumpukan yang terdeteksi sebagai satu poligon memakai profil lebar baris ("leher botol") dan gradien warna merah-biru.
- **Klasifikasi warna tahan glare**: kombinasi HSV + dominasi kanal RGB untuk blok merah/biru, termasuk analisis warna atas/bawah sky block.
- **Filter duplikat**: IoU 2D + jarak 3D antar blok.
- **Rekonstruksi tower**: menyusun blok dari bawah ke atas dan menentukan status `INCOMPLETE`, `COMPLETE`, `VALID`, atau `STOLEN`.
- **Crown scanner**: rekonstruksi heuristik sky block di puncak tower yang terlewat YOLO (berbasis depth + warna).
- **Fallback 2D**: dapat berjalan dengan webcam atau file video tanpa depth.
- **CLI lengkap**: mode GUI/headless, replay video, pemilihan tim, logging CSV, dan pembatasan jumlah frame.
- **Eksperimen C++ standalone**: uji inferensi ONNX Runtime + OpenCV di `cpp_standalone_test/`.

---

## Kelas dan Urutan ID

Urutan ID kelas **wajib sama** dengan dataset dan model:

| ID | Nama kelas | Ukuran fisik referensi |
|----|------------|------------------------|
| 0  | `sky_block` | 200 mm |
| 1  | `earth_block_red` | 350 mm |
| 2  | `earth_block_blue` | 350 mm |

> Catatan: `classes.txt` masih memuat label lama `mustika`, tetapi dataset dan model
> yang digunakan saat ini hanya 3 kelas di atas.

---

## Struktur Proyek

```text
krai2027_vision/
├── d455.py                     # Entry point demo (memanggil krai_vision.cli)
├── krai_vision/                # Core visi, bebas GUI & ROS
│   ├── config.py               # Semua ambang/tuning + MountConfig
│   ├── types.py                # Block3D, Tower, FrameResult, enum status
│   ├── geometry.py             # Deproyeksi, camera_to_base(), IoU, depth
│   ├── colors.py               # Masker merah/biru & analisis warna sky block
│   ├── blocks.py               # Pabrik Block3D
│   ├── decompose.py            # Dekomposisi poligon tumpukan
│   ├── crown.py                # Crown scanner sky block di puncak tower
│   ├── tower.py                # Dedupe + rekonstruksi & status tower
│   ├── pipeline.py             # VisionPipeline.process()
│   ├── sources.py              # Sumber frame: D455 / webcam / video
│   ├── viz.py                  # Visualisasi OpenCV
│   └── cli.py                  # Argumen CLI, loop demo, logger CSV
├── legacy/
│   └── d455_pre_refactor.py    # Arsip versi monolitik sebelum refactor
├── tests/
│   └── smoke_test.py           # Smoke test tanpa kamera
├── scripts/                    # Pipeline dataset & auto-label
│   ├── validate_new_dataset.py
│   ├── migrate_and_standardize.py
│   ├── filter_photos.py
│   ├── auto_label_polygon.py
│   └── build_final_dataset.py
├── models/                     # Metadata training (weights di-ignore)
│   ├── krai2027_seg_v1/
│   └── krai2027_seg_v2/
├── curated_dataset/            # Dataset hasil kurasi (isi di-ignore)
├── final_yolo_dataset/         # Dataset siap training YOLO (isi di-ignore)
├── yolo_seg_workspace/         # Workspace eksperimen training (isi di-ignore)
├── raw_assets/                 # Video/gambar mentah (isi di-ignore)
├── backup_manual_labels/       # Backup label manual (isi di-ignore)
├── weights/                    # Bobot model lokal (isi di-ignore)
├── cpp_standalone_test/        # Uji C++ ONNX Runtime + OpenCV
├── AGENTS.md                   # Panduan kontribusi/agent
├── .gitignore
└── README.md
```

### Aset Besar Tidak Disertakan di GitHub

Repo ini hanya menyimpan source code, konfigurasi, metadata training kecil, dan
struktur folder. File berikut tetap di lokal dan di-ignore oleh Git:

- `curated_dataset/`, `final_yolo_dataset/`, `yolo_seg_workspace/` (gambar, label, JSON, cache)
- `raw_assets/`, `backup_manual_labels/`
- Bobot model: `*.pt`, `*.pth`, `*.onnx`, model OpenVINO (`*.bin`, `*.xml`)
- Plot/hasil training berupa JPG/PNG
- Video hasil prediksi di `scripts/runs/`
- `.venv/`, `__pycache__/`, build artifacts, dan file cadangan `*.save`

Folder induk tetap tersedia di repo melalui file `.gitkeep` agar struktur proyek
tetap utuh.

Untuk menjalankan pipeline secara penuh, siapkan secara lokal:

- Bobot model di `models/krai2027_seg_v2/weights/best.pt` (atau override lewat `--model`)
- Dataset/gambar sesuai kebutuhan di `curated_dataset/`, `final_yolo_dataset/`, dsb.

---

## Kebutuhan Lingkungan

- **Python** 3.12 (disarankan menggunakan virtualenv `.venv`)
- **Paket Python**:
  - `ultralytics` (YOLOv8)
  - `torch` (sesuaikan dengan CUDA jika tersedia)
  - `opencv-python`
  - `numpy`
  - `pyrealsense2` (opsional, hanya untuk kamera RealSense D455)
- **Hardware**: Intel RealSense D455 untuk mode 3D; webcam/video untuk mode 2D
- **ROS 2** (opsional): Jazzy, untuk integrasi node robot di workspace terpisah
- **C++ build** (opsional): CMake, OpenCV, ONNX Runtime

### Instalasi

```bash
git clone https://github.com/almastrif/krai2027_vision.git
cd krai2027_vision

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install ultralytics opencv-python numpy pyrealsense2
```

Jika memakai GPU NVIDIA, pasang build PyTorch yang sesuai dengan versi CUDA
sebelum/bersamaan dengan instalasi `ultralytics`.

---

## Cara Menjalankan

Semua contoh mengasumsikan proyek berada di `~/krai2027_vision` dan virtualenv
`.venv` sudah aktif.

### 1. Demo kamera RealSense D455

```bash
.venv/bin/python d455.py
```

Mode `auto` akan mencoba D455 terlebih dahulu, lalu beralih ke webcam 2D jika
D455 tidak tersedia.

### 2. Webcam 2D

```bash
.venv/bin/python d455.py --source webcam --camera-index 0
```

### 3. Replay video tanpa GUI

```bash
.venv/bin/python d455.py --source video --video raw_assets/biru.mp4 --no-gui
```

Batasi jumlah frame:

```bash
.venv/bin/python d455.py --source video --video raw_assets/biru.mp4 --no-gui --max-frames 100
```

### 4. Simpan deteksi ke CSV

```bash
.venv/bin/python d455.py --source video --video raw_assets/biru.mp4 --no-gui --save-csv out.csv
```

CSV berisi deteksi per blok dan ringkasan per tower (status, urutan blok, sumber deteksi).

### 5. Pilih tim & kalibrasi mounting kamera

```bash
# Tim kita BLUE
.venv/bin/python d455.py --team BLUE

# Kamera menunduk 20 derajat, tinggi 300 mm dari base
.venv/bin/python d455.py --pitch 20 --mount-z 300
```

Di mode GUI:

- `T` — ganti tim (`RED` / `BLUE`)
- `Q` atau `ESC` — keluar

### Opsi CLI Penting

| Opsi | Keterangan |
|------|------------|
| `--source {auto,realsense,webcam,video}` | Sumber frame (default `auto`) |
| `--video PATH` | File video untuk `--source video` |
| `--camera-index N` | Index webcam (default `0`) |
| `--model PATH` | Override path bobot `.pt` |
| `--team {RED,BLUE}` | Tim kita untuk status tower |
| `--device DEVICE` | `0` untuk GPU0, `cpu`, atau `auto` |
| `--conf FLOAT` | Override `conf_min` YOLO |
| `--pitch DERAJAT` | Kemiringan kamera, positif = menunduk |
| `--mount-x/-y/-z MM` | Offset kamera terhadap `base_link` |
| `--no-crown` | Matikan crown scanner |
| `--no-gui` | Mode headless (batch/SSH) |
| `--no-warmup` | Lewati CUDA warm-up |
| `--max-frames N` | Berhenti setelah N frame (`0` = tanpa batas) |
| `--save-csv PATH` | Simpan hasil ke CSV |
| `--quiet` | Jangan cetak konfigurasi saat start |

---

## Alur Pipeline

```text
Frame (D455 / webcam / video)
        │
        ▼
YOLOv8-Seg (mask + bbox + kelas)
        │
        ▼
Per mask:
  ├─ median depth → jarak mm
  ├─ ukuran fisik (mm) dari intrinsik kamera
  ├─ jika tinggi ≥ decompose_h_mm → pecah poligon tumpukan
  └─ klasifikasi ulang 3D + warna (jika depth tersedia)
        │
        ▼
Dedupe blok (IoU + jarak 3D)
        │
        ▼
Susun tower (base_z_mm, gap, alignment)
  └─ crown scanner untuk sky block yang terlewat (mode 3D)
        │
        ▼
FrameResult: blocks + towers + timing
```

Semua ambang/tuning terpusat di `krai_vision/config.py` (`VisionConfig`).
Konfigurasi aktif dicetak saat program start (kecuali `--quiet`) agar mudah
direproduksi dan dicatat di log.

### Status Tower

| Status | Arti |
|--------|------|
| `INCOMPLETE` | Belum lengkap (kurang dari 2 Earth Block + 1 Sky Block) |
| `VALID` | Lengkap 3 blok dan warna atas sky block sesuai tim kita |
| `STOLEN` | Lengkap 3 blok tetapi warna atas sky block milik lawan |
| `COMPLETE` | Lengkap 3 blok tetapi warna atas sky block tidak terbaca |

### Tipe Data Hasil

`VisionPipeline.process()` mengembalikan `FrameResult`:

- `blocks: list[Block3D]` — `cls_id`, `label`, `conf`, `source` (`yolo`/`merged`/`crown`), `bbox`, `contour`, `dist_mm`, `base_x_mm`, `base_y_mm`, `base_z_mm`, `width_mm`, `height_mm`, `top_color`, `bottom_color`
- `towers: list[Tower]` — daftar blok dari bawah ke atas, `status`, `top_color`, `sequence`
- `infer_ms`, `total_ms` — waktu inferensi dan total pemrosesan

Koordinat `base_*_mm` memakai kerangka `base_link` REP-103: **x depan, y kiri, z atas** (mm).

---

## Pemakaian Sebagai Library

```python
import cv2
from krai_vision import CameraModel, VisionConfig, VisionPipeline

pipe = VisionPipeline(VisionConfig())

frame = cv2.imread("contoh.jpg")
camera = CameraModel.fallback(frame.shape[1], frame.shape[0])

# Mode 2D (tanpa depth)
result = pipe.process(frame, camera, depth_image=None, our_team="RED")

for block in result.blocks:
    print(block.label, block.base_x_mm, block.base_y_mm, block.base_z_mm)

for tower in result.towers:
    print(tower.sequence, tower.status.value, tower.top_color)
```

Untuk mode 3D, kirim `depth_image` dan `depth_scale_mm` dari D455:

```python
result = pipe.process(
    frame_bgr,
    camera,
    depth_image=depth_z16,
    depth_scale_mm=1.0,
    our_team="RED",
)
```

---

## Dataset dan Training

Pipeline dataset berjalan dari data mentah hingga dataset YOLO siap training:

```text
raw_assets/
   │  filter_photos.py / migrate_and_standardize.py
   ▼
curated_dataset/  (gambar + anotasi polygon JSON X-AnyLabeling)
   │  build_final_dataset.py  (split 80/20 per kelas, seed 42)
   ▼
final_yolo_dataset/  (images/ + labels/ + dataset.yaml)
   │  training YOLOv8n-seg (imgsz 640)
   ▼
models/krai2027_seg_v1|v2/
```

### Script Dataset

| Script | Fungsi |
|--------|--------|
| `scripts/validate_new_dataset.py` | Audit pasangan JSON + gambar, cek label, JSON kosong/rusak, dan tipe geometri |
| `scripts/migrate_and_standardize.py` | Migrasi data dari drive eksternal ke `curated_dataset/` dan menyeragamkan nama label |
| `scripts/filter_photos.py` | Menyaring frame blur (variansi Laplacian) dan duplikat (histogram HSV) |
| `scripts/auto_label_polygon.py` | Training polygon assistant (YOLOv8n-seg, 40 epoch) lalu auto-label gambar tanpa JSON |
| `scripts/build_final_dataset.py` | Membangun `final_yolo_dataset/` dengan split train/val 80/20 per kelas |

### Konfigurasi Training

Metadata kecil disertakan di repo:

- `models/krai2027_seg_v2/args.yaml` — konfigurasi training model default (YOLOv8n-seg, 50 epoch, batch 16, imgsz 640)
- `models/krai2027_seg_v1/args.yaml` — konfigurasi model sebelumnya (80 epoch)
- `models/*/results.csv` — ringkasan metrik training
- `final_yolo_dataset/dataset.yaml` dan `yolo_seg_workspace/data.yaml` — definisi path & urutan kelas

> Script dataset memakai path absolut `~/krai2027_vision/...` dan sebagian path
> drive eksternal. Sesuaikan konstanta path di script jika lokasi proyek berbeda.

---

## Pengujian

Smoke test tanpa kamera dan tanpa dataset:

```bash
.venv/bin/python tests/smoke_test.py
```

Smoke test dengan inferensi model nyata (membutuhkan `models/krai2027_seg_v2/weights/best.pt`
dan sampel gambar di `final_yolo_dataset/images/val/`):

```bash
.venv/bin/python tests/smoke_test.py --with-model
```

Cek sintaks Python:

```bash
.venv/bin/python -m compileall krai_vision tests scripts d455.py
```

---

## Eksperimen C++ Standalone

`cpp_standalone_test/` berisi demo inferensi YOLOv8-Seg memakai **ONNX Runtime**
dan OpenCV, terpisah dari pipeline Python.

File library biner `onnxruntime/lib/libonnxruntime.so.1.17.1` tidak disertakan di
repo karena berukuran besar. Letakkan library tersebut secara manual di:

```text
cpp_standalone_test/onnxruntime/lib/
```

Build dan jalankan:

```bash
cd cpp_standalone_test
mkdir -p build && cd build
cmake ..
make -j
./vision_test /path/ke/model.onnx
```

> `main.cpp` masih memakai path model dan index kamera default yang di-hardcode.
> Sesuaikan `model_path` dan `cv::VideoCapture` di `main.cpp` untuk perangkat Anda.

---

## Catatan Kontribusi

- Jangan mengubah urutan kelas atau nama kelas tanpa retraining model.
- Jangan commit bobot, dataset, atau video besar; gunakan `.gitignore` yang sudah ada.
- Jangan mengubah `raw_assets/`, `backup_manual_labels/`, atau label dataset tanpa konfirmasi.
- Setelah mengubah kode Python, minimal jalankan `compileall` pada file yang berubah.
- Lihat `AGENTS.md` untuk panduan lengkap pengembangan di lingkungan robot.
