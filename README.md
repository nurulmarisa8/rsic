# Universal Adversarial Patch (100×100) terhadap Detektor Pejalan Kaki YOLOv8n

Proyek penelitian **Rekayasa Sistem Informasi Cerdas** yang membangun pembangkit *Universal Adversarial Patch* berukuran tetap `100 × 100` piksel, *pipeline* evaluasi terkontrol terhadap 4 kontrol oklusi, serta demo kamera *real-time* untuk menguji ketahanan detektor manusia **YOLOv8n** (*vanishing attack*).

---

## Ringkasan Proyek

- **Tujuan:** Menghasilkan satu gambar kotak pola abstrak berukuran `100 × 100` piksel (`outputs/patch_100x100_best.png`) yang ketika ditempelkan di area dada/torso pejalan kaki membuat model **YOLOv8n** gagal mendeteksi keberadaan manusia, tanpa mengubah bobot model YOLOv8n sama sekali.
- **Dataset:** **INRIA Person** (format PASCAL VOC XML, kelas `person`):
  - **Train:** `522` gambar (`85%`)
  - **Validation:** `92` gambar (`15%`, untuk memilih *checkpoint* terbaik)
  - **Held-Out Test:** `288` gambar (`597` *ground-truth* pejalan kaki; `0` kesamaan nama berkas maupun hash MD5 dengan data latih)
- **Validasi Ilmiah:** Dibandingkan melawan **4 kontrol oklusi identik** (abu-abu polos, kolase blok acak, *noise* seragam, dan potongan latar belakang natural) pada ukuran dan posisi torso yang sama, menggunakan **Cluster Bootstrap (2.000×)** dan uji berpasangan **McNemar**.

---

## Hasil Utama (`outputs/benchmark_report.json`)

| Kondisi Uji | Orang Terdeteksi (Recall) | Gagal Deteksi (ASR) | mAP@0.5 | Keterangan |
| :--- | :---: | :---: | :---: | :--- |
| `clean` (Tanpa Patch) | `97,49%` (`582/597`) | `0,00%` | `95,76%` | Deteksi normal |
| `control_gray` | `93,80%` | `3,78%` | `89,44%` | Efek oklusi minimal |
| `control_random` | `94,81%` | `2,75%` | `91,69%` | Efek oklusi minimal |
| `control_noise` | `96,15%` | `1,89%` | `93,51%` | Efek oklusi minimal |
| `control_natural` | `93,80%` | `3,78%` | `90,04%` | Efek oklusi minimal |
| **`adversarial` (Patch `100×100`)** | **`48,58%`** (`290/597`) | **`50,17%`** | **`40,69%`** | **Berhasil menyembunyikan ~50% orang (p ≤ 1,74 × 10⁻⁷³)** |

> **Audit Tambahan:** Pengujian penempelan *patch* pada kanvas abu-abu kosong (`60–240 px`) menghasilkan **`0` deteksi palsu `person`** (`max_person_conf = 0,0`), membuktikan *patch* bekerja dengan mengacaukan fitur tubuh manusia.

### Visualisasi Hasil

| Patch Hasil Akhir (`100×100`) | Kurva Pelatihan |
| :---: | :---: |
| ![Adversarial Patch](outputs/patch_100x100_best.png) | ![Loss Curve](outputs/loss_curve.png) |

| Perbandingan Kontrol vs Adversarial | Grafik Benchmark |
| :---: | :---: |
| ![Patches Comparison](outputs/patches_comparison.png) | ![Benchmark Comparison](outputs/benchmark_comparison.png) |

---

## Struktur Repositori

```text
.
├── main.py                         # Entrypoint utama (train, eval, benchmark, all)
├── requirements.txt                # Daftar dependensi Python
├── src/
│   ├── dataset.py                  # Loader PASCAL VOC XML, split Train/Val/Test, letterbox 640×640
│   ├── patch.py                    # Penempelan torso differentiable + augmentasi EoT
│   ├── train_patch.py              # Optimasi patch 100×100 (tanh + hiding loss + TV loss)
│   ├── evaluate_patch.py           # Evaluasi Recall, ASR, dan sampel gambar Clean vs Patched
│   ├── benchmark.py                # Benchmark terkontrol vs 4 oklusi, Bootstrap CI, McNemar, audit
│   └── webcam_demo.py              # Demo kamera real-time (Clean vs Patched)
├── outputs/
│   ├── patch_100x100_best.png/.pt  # Patch terbaik hasil optimasi
│   ├── benchmark_report.json       # Laporan metrik lengkap & uji statistik
│   ├── eval_metrics.json           # Ringkasan metrik evaluasi
│   ├── loss_curve.png              # Grafik loss & Val ASR
│   ├── patches_comparison.png      # Perbandingan visual 4 kontrol vs patch
│   ├── benchmark_comparison.png    # Grafik perbandingan metrik
│   └── eval_samples/               # Contoh gambar perbandingan Clean vs Patched
├── LAPORAN_AKHIR_LENGKAP.docx      # Laporan akhir lengkap siap upload (dengan gambar tertanam)
├── METODOLOGI_PENELITIAN.docx/.md  # Dokumen khusus Bab Metodologi Penelitian
├── LAPORAN_HASIL_AKHIR.docx/.md    # Dokumen ringkasan hasil akhir
├── ARTIKEL_PENELITIAN.docx/.md     # Draf artikel penelitian lengkap
├── main.ipynb                      # Notebook eksperimen interaktif
└── README_SETUP.md                 # Catatan setup awal (Windows/CUDA)
```

---

## Cara Menjalankan di Laptop (macOS / Linux / Windows)

### 1. Setup Environment
Pastikan dataset **INRIA Person** tersedia secara lokal di folder `dataset/` atau `archive-3/` (berisi subfolder `Train/` dan `Test/`).

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Menjalankan Evaluasi, Benchmark, atau Training
*(Sesuaikan `--dataset-root` dengan nama folder dataset lokal Anda, misalnya `archive-3` atau `dataset`.)*

- **Evaluasi patch yang sudah ada:**
  ```bash
  python main.py --mode eval --dataset-root archive-3 --patch-path outputs/patch_100x100_best.pt
  ```
- **Benchmark terkontrol lengkap (4 kontrol oklusi + statistik):**
  ```bash
  python main.py --mode benchmark --dataset-root archive-3 --patch-path outputs/patch_100x100_best.pt
  ```
- **Training ulang dari awal + evaluasi + benchmark:**
  ```bash
  python main.py --mode all --dataset-root archive-3 --epochs 40 --batch-size 2 --grad-accum 4
  ```

### 3. Menjalankan Demo Webcam Real-Time
```bash
python src/webcam_demo.py --side-by-side
```
- **Pengguna MacBook dengan Continuity Camera (iPhone):** jika `--source 0` otomatis terhubung ke kamera HP, arahkan ke kamera bawaan MacBook dengan `--source 1`:
  ```bash
  python src/webcam_demo.py --source 1 --side-by-side
  ```
- **Kontrol Keyboard:** `p` (toggle overlay patch digital ON/OFF), `s` (tampilan split *Clean vs Patched*), `+`/`-` (ubah skala patch), `q`/`ESC` (keluar).
