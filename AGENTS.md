# KRAI 2027 Vision — Panduan Agent

Project visi robot KRAI 2027 (ABU Robocon 2027): deteksi dan estimasi posisi 3D
blok (sky block, earth block red/blue) dari kamera Intel RealSense D455 memakai
YOLO segmentation.

## Lingkungan

- Python project: `.venv/bin/python` (Python 3.12). Jangan pakai `python3` sistem.
- Ultralytics 8.4.184, PyTorch 2.14.1+cu130 (CUDA tersedia), OpenCV, pyrealsense2.
- ROS 2 Jazzy ada di `/opt/ros/jazzy`; workspace robot ada di `~/krai2027_ws`.
- `d455.py` membutuhkan GUI/X11 dan sudah men-set `QT_QPA_PLATFORM=xcb`.
- GPU tersedia: gunakan `device=0` untuk training/inference bila memungkinkan.

## Perintah penting

- Demo kamera: `.venv/bin/python d455.py`
- Replay video tanpa kamera: `.venv/bin/python d455.py --source video --video raw_assets/biru.mp4 --no-gui`
- Simpan deteksi ke CSV: `... --save-csv out.csv`
- Smoke test core (tanpa kamera): `.venv/bin/python tests/smoke_test.py`
- Smoke test + inferensi model nyata: `.venv/bin/python tests/smoke_test.py --with-model`
- Build ROS 2: `source /opt/ros/jazzy/setup.bash && cd ~/krai2027_ws && colcon build --symlink-install`
- Validasi dataset: `.venv/bin/python scripts/validate_new_dataset.py`
- Bangun dataset final: `.venv/bin/python scripts/build_final_dataset.py`
- Auto-label polygon: `.venv/bin/python scripts/auto_label_polygon.py`
- Training mengikuti args terakhir di `models/krai2027_seg_v2/args.yaml`
  (`task: segment`, data `final_yolo_dataset/dataset.yaml`, `imgsz: 640`).
- `ruff` belum terpasang. Untuk cek sintaks gunakan
  `.venv/bin/python -m compileall <file-atau-folder>`.

## Struktur

- `krai_vision/` — **core visi, bebas GUI & bebas ROS** (dipakai ulang oleh
  node ROS 2 nanti):
  - `config.py` — semua ambang/tuning + `MountConfig` (pitch & offset kamera).
  - `types.py` — `Block3D` (koordinat base REP-103), `Tower`, `FrameResult`.
  - `geometry.py` — deproyeksi piksel→3D, `camera_to_base()`, IoU, profil baris.
  - `colors.py` — masker merah/biru (HSV + dominasi RGB) & warna atas/bawah.
  - `blocks.py` — pabrik `Block3D` (satu tempat untuk semua konversi geometri).
  - `decompose.py` — pecah poligon gabungan (leher botol + gradien warna).
  - `crown.py` — crown scanner sky block di puncak tower.
  - `tower.py` — filter duplikat + rekonstruksi & status tower.
  - `pipeline.py` — `VisionPipeline.process()`: satu frame → blok + tower.
  - `sources.py` — sumber frame (D455 / webcam / video).
  - `viz.py` — visualisasi OpenCV.
  - `cli.py` — argumen CLI, loop demo, logger CSV.
- `d455.py` — entry point tipis yang memanggil `krai_vision.cli.main()`.
- `legacy/d455_pre_refactor.py` — arsip versi monolitik sebelum refactor.
- `tests/smoke_test.py` — smoke test tanpa kamera.
- `models/krai2027_seg_v2/weights/best.pt` — model yang dipakai pipeline.
- `final_yolo_dataset/` — dataset produksi (`dataset.yaml`).
- `yolo_seg_workspace/` — eksperimen training dan output.
- `scripts/` — pipeline dataset dan auto-label.
- `cpp_standalone_test/` — uji C++ standalone.
- `raw_assets/`, `backup_manual_labels/` — data mentah dan label cadangan.

## Aturan

- JANGAN mengubah `raw_assets/`, `backup_manual_labels/`, atau label di
  `final_yolo_dataset/` tanpa konfirmasi.
- Jangan commit weights/dataset besar (`*.pt`, `*.onnx`, dll. sudah di-.gitignore).
- Jangan edit `.venv/` atau hasil training di `models/*/` kecuali diminta.
- Urutan kelas = ID model dan tidak boleh diacak:
  0 `sky_block`, 1 `earth_block_red`, 2 `earth_block_blue`.
  `classes.txt` juga memuat `mustika`, tetapi dataset/model saat ini hanya 3 kelas;
  konfirmasi dulu sebelum menambah atau mengubah kelas.
- `d455.py` sedang ada perubahan user; jangan revert atau ubah tanpa izin.
- Pertahankan komentar dan pesan berbahasa Indonesia.
- Setelah mengubah kode Python, minimal jalankan `compileall` pada file yang berubah.
- Jangan jalankan training panjang atau menulis dataset baru tanpa persetujuan.
