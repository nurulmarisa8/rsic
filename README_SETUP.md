# Panduan Setup & Penelitian Adversarial Patch (100×100) untuk YOLO

## 1. Apa Saja yang Dibutuhkan

### Hardware & Sistem
- **GPU NVIDIA** (GTX 1650 4GB VRAM sudah terdeteksi di sistem ini) + driver CUDA terbaru.
- **Python 3.14** (`py` launcher sudah terpasang di Windows).

### Ekstensi VS Code (sudah terpasang di VS Code Anda)
- `ms-python.python` & `ms-python.vscode-pylance` (Python + IntelliSense)
- `ms-python.debugpy` (Debugger & F5 Run)
- `ms-toolsai.jupyter` (menjalankan `main.ipynb`)

### Library Python (di dalam `.venv`)
- `torch` + `torchvision` (versi CUDA `cu126` agar training memakai GPU GTX 1650)
- `ultralytics` (model YOLOv8n / YOLO11n + inference)
- `opencv-python`, `pillow`, `numpy`, `matplotlib`, `tqdm`, `ipykernel`

---

## 2. Langkah Setup di VS Code (Jika Ingin Setup / Verifikasi Mandiri)

> Catatan: Konfigurasi workspace sudah disiapkan di `.vscode/settings.json` dan `.vscode/launch.json`.

1. **Buka folder proyek** `E:\Kuliah\risc\project` di VS Code.
2. **Buat virtual environment `.venv`** (lewati jika folder `.venv` sudah ada):
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   ```
3. **Install PyTorch CUDA (`cu126`) + Ultralytics & library pendukung**:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   .\.venv\Scripts\python.exe -m pip install ultralytics opencv-python pillow numpy matplotlib tqdm ipykernel
   ```
4. **Daftarkan kernel Jupyter `.venv`** (agar bisa pilih kernel di `main.ipynb`):
   ```powershell
   .\.venv\Scripts\python.exe -m ipykernel install --user --name risc-adv-patch --display-name "Python (.venv)"
   ```
5. **Pilih Interpreter di VS Code**:
   - Tekan `Ctrl+Shift+P` → ketik `Python: Select Interpreter` → pilih `.\.venv\Scripts\python.exe`.
   - Untuk `main.ipynb`: klik **Select Kernel** (pojok kanan atas notebook) → pilih **Python (.venv)**.

6. **Verifikasi GPU & PyTorch**:
   ```powershell
   .\.venv\Scripts\python.exe -c "import torch, ultralytics; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
   ```

---

## 3. Cara Kerja Pola Serangan (Adversarial Patch 100×100)

Berbeda dengan FGSM/PGD yang menyebar noise ke seluruh piksel foto, implementasi di `src/patch.py` dan `src/train_patch.py` memusatkan serangan ke **satu tensor kotak berukuran `100×100` piksel (`[1, 3, 100, 100]`)**:

1. **Inisialisasi Patch**: Tensor `patch` berukuran `3 × 100 × 100` dengan nilai RGB `[0, 1]` dan `requires_grad=True`.
2. **Penempelan Differentiable ke Tubuh Pejalan Kaki (`src/patch.py`)**:
   - Koordinat bounding box `person` dibaca dari XML (`dataset/Train/Annotations/*.xml`).
   - Patch ditempel tepat di area dada/torso (`cx = (xmin + xmax)/2`, `cy = ymin + 0.36 * height`) menggunakan `F.affine_grid` + `F.grid_sample`.
   - Mode `proportional` (default) menskalakan patch `100×100` secara proporsional terhadap ukuran bounding box orang (agar pas di tubuh pejalan kaki kecil maupun besar). Gunakan `--patch-mode fixed` jika ingin menempel 100×100 piksel persis tanpa scaling.
   - Selama training diterapkan **Expectation over Transformation (EoT)** (sedikit rotasi ±15°, skala ±15%, geser posisi, kontras/kecerahan) agar pola abstrak lebih tangguh.
3. **Rumus Optimasi (Loss Function)**:
   $$\mathcal{L}_{\text{total}} = \underbrace{\left(0.5 \cdot \max(\text{conf}_{\text{person}}) + 0.5 \cdot \text{mean}(\text{top-}k\;\text{conf}_{\text{person}})\right)}_{\mathcal{L}_{\text{det}} \text{ (menekan skor deteksi 'person')}} + \lambda_{\text{TV}} \cdot \mathcal{L}_{\text{TV}}(\text{patch})$$
   - Bobot model YOLO dibekukan, gradien mengalir balik langsung ke tensor `patch` `100×100`.
   - $\mathcal{L}_{\text{TV}}$ (Total Variation) membuat pola warna abstrak di dalam kotak lebih halus dan tidak sekadar noise acak berfrekuensi tinggi.

---

## 4. Menjalankan Eksperimen

- **Uji cepat (smoke test 4 gambar, 2 epoch)**:
  ```powershell
  .\.venv\Scripts\python.exe main.py --mode all --epochs 2 --max-samples 4
  ```
- **Training penuh pada `dataset/Train` (614 gambar) + Evaluasi `dataset/Test` (288 gambar)**:
  ```powershell
  .\.venv\Scripts\python.exe main.py --mode all --epochs 20 --batch-size 2 --grad-accum 4
  ```
- **Atau tekan `F5` di VS Code** menggunakan konfigurasi di `.vscode/launch.json`, atau jalankan sel-sel di `main.ipynb`.

### Output yang Dihasilkan (`outputs/`)
- `outputs/patch_100x100.png` & `outputs/patch_100x100.pt`: Pola warna abstrak adversarial patch 100×100.
- `outputs/loss_curve.png`: Grafik penurunan detection loss & TV loss.
- `outputs/train_preview.png`: Contoh gambar train dengan patch tertempel di torso.
- `outputs/eval_metrics.json`: Perbandingan Recall & Attack Success Rate (ASR) sebelum vs sesudah patch ditempel di `dataset/Test`.
- `outputs/eval_samples/`: Gambar perbandingan deteksi **Clean** vs **Patched 100×100**.
