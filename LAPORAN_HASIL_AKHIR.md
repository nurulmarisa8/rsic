# LAPORAN HASIL AKHIR PENELITIAN
**Judul:** Serangan *Universal Adversarial Patch* Berukuran `100 × 100` Piksel terhadap Detektor Pejalan Kaki YOLOv8n  
**Mata Kuliah:** Rekayasa Sistem Informasi Cerdas  

---

## 1. Gambaran Sistem yang Dibangun ("Apa yang Dibuat")
Penelitian ini membangun sebuah **sistem pembangkit dan penguji *Adversarial Patch*** berukuran tetap `100 × 100` piksel untuk menguji ketahanan (*robustness*) model detektor objek **YOLOv8n** terhadap serangan penghilangan deteksi manusia (*vanishing attack*).

Secara praktis, sistem ini terdiri atas:
1. **Generator Adversarial Patch (`src/train_patch.py`, `src/patch.py`)**: Menghasilkan satu gambar pola warna abstrak berukuran `100 × 100` piksel (`outputs/patch_100x100_best.png`) dengan cara membekukan bobot YOLOv8n dan mengoptimasi piksel *patch* melalui propagasi gradien serta augmentasi *Expectation over Transformation* (EoT).
2. **Pipeline Evaluasi & Benchmark Terkontrol (`src/evaluate_patch.py`, `src/benchmark.py`)**: Menguji efektivitas *patch* pada dataset **INRIA Person** dan membandingkannya terhadap **4 kontrol oklusi** dengan ukuran serta posisi torso yang identik (abu-abu polos, kolase acak, *noise* seragam, dan latar natural), lengkap dengan **Cluster Bootstrap 2.000×** dan **uji McNemar**.
3. **Demo Kamera Real-Time (`src/webcam_demo.py`)**: Aplikasi uji coba langsung menggunakan webcam untuk menampilkan perbandingan deteksi **Clean vs Patched** secara *real-time* maupun pengujian fisik menggunakan *patch* yang dicetak/ditampilkan di layar.

---

## 2. Ringkasan Metodologi & Isolasi Data
- **Dataset (INRIA Person, PASCAL VOC XML, kelas `person`)**:
  - **Data Latih (`85%`)**: `522` gambar
  - **Data Validasi (`15%`)**: `92` gambar (untuk memilih *checkpoint* terbaik `patch_100x100_best.pt`)
  - **Data Uji (*Held-Out Test*)**: `288` gambar dengan total **`597` *ground-truth* (GT) pejalan kaki** (`0` kesamaan nama berkas maupun hash MD5 antara `Train/Val` dan `Test`).
- **Penempelan & Parameterisasi**: *Patch* ditempelkan di area dada/torso (`cy = ymin + 0,36 × h`) secara proporsional (`scale_factor = 0,25`, rata-rata menutup `18,16%` luas *bounding box* atau `72,92%` lebar × `25,07%` tinggi), menggunakan parameterisasi `tanh`, *hiding loss* penekan skor kelas `person`, dan *Total Variation* (`λ_TV = 0,08`).
- **Protokol Evaluasi**: `imgsz = 640`, *NMS IoU* `= 0,70`, `max_det = 300`, pencocokan *greedy 1-to-1* pada `IoU >= 0,50`, titik operasi utama `conf >= 0,25`, serta `mAP@0.5` dan `mAP@0.5:0.95` dihitung pada `conf >= 0,001`.

---

## 3. Hasil Akhir Eksperimen

### 3.1 Kurva Pelatihan dan Bentuk Patch Hasil Optimasi
Selama proses optimasi, nilai *loss* deteksi menurun bertahap sementara efektivitas serangan pada himpunan validasi meningkat hingga terpilih *checkpoint* terbaik (`outputs/patch_100x100_best.pt` / `outputs/patch_100x100_best.png`).

- Grafik pelatihan: `outputs/loss_curve.png`
- Perbandingan visual 4 kontrol oklusi vs *adversarial patch*: `outputs/patches_comparison.png`

### 3.2 Hasil Pengujian Utama & Perbandingan Kontrol Oklusi
Pengujian pada **288 gambar uji (`597` GT pejalan kaki)** menghasilkan data sebagai berikut (`outputs/benchmark_report.json` & `outputs/eval_metrics.json`):

| Kondisi | TP / FP / FN | Precision% (95% CI) | Recall% (95% CI) | ASR% (95% CI) | mAP@0.5 (95% CI) | mAP@0.5:0.95 | Mean TP Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | `582 / 303 / 15` | `65,76` `[61,6–70,2]` | `97,49` `[94,9–99,5]` | `0,00` | `95,76` `[93,4–98,0]` | `64,33` | `0,8431` |
| `control_gray` | `560 / 413 / 37` | `57,55` `[54,0–61,4]` | `93,80` `[91,0–96,4]` | `3,78` `[2,0–5,8]` | `89,44` `[86,4–92,6]` | `57,97` | `0,7984` |
| `control_random` | `566 / 309 / 31` | `64,69` `[60,7–69,0]` | `94,81` `[92,1–97,3]` | `2,75` `[1,4–4,4]` | `91,69` `[89,1–94,5]` | `59,19` | `0,7962` |
| `control_noise` | `574 / 309 / 23` | `65,01` `[61,1–69,1]` | `96,15` `[93,7–98,3]` | `1,89` `[0,7–3,4]` | `93,51` `[90,9–96,2]` | `61,07` | `0,8162` |
| `control_natural` | `560 / 338 / 37` | `62,36` `[58,4–66,4]` | `93,80` `[90,8–96,5]` | `3,78` `[1,9–6,0]` | `90,04` `[87,3–93,1]` | `57,84` | `0,7901` |
| **`adversarial`** | **`290 / 440 / 307`** | **`39,73`** `[35,8–44,1]` | **`48,58`** `[43,6–53,6]` | **`50,17`** `[44,8–55,4]` | **`40,69`** `[35,7–46,8]` | **`19,87`** | **`0,5542`** |

### 3.3 Analisis Temuan Utama
1. **Efektivitas Serangan Terbukti Bukan Oklusi Biasa**:
   - Menutup `18,16%` area kotak tubuh menggunakan keempat kontrol oklusi hanya menurunkan *Recall* sebesar `1,34–3,69` poin (**ASR hanya `1,89%–3,78%`**) dengan `mAP@0.5` tetap tinggi di **`89,44%–93,51%`**.
   - Sebaliknya, **Adversarial Patch** menurunkan *Recall* hampir separuhnya dari **`97,49%`** menjadi **`48,58%`** (**ASR = `50,17%`**; `292` dari `582` pejalan kaki yang awalnya terdeteksi berhasil dihilangkan), meruntuhkan **`mAP@0.5` sebesar `55,07` poin** (`95,76% → 40,69%`), serta menurunkan rata-rata *confidence* deteksi benar dari `0,8431` menjadi `0,5542`.
2. **Signifikansi Statistik Uji McNemar**:
   - Seluruh perbandingan berpasangan antara *adversarial patch* dan masing-masing kontrol menghasilkan $\chi^2 \ge 256{,}60$ dengan **$p \le 1{,}74 \times 10^{-73}$** (`b = 274–284` orang terdeteksi di kontrol namun hilang di adversarial, berbanding hanya `c = 0–6` sebaliknya).
3. **Sensitivitas Ambang Confidence & Audit Kegagalan**:
   - Pada ambang longgar `conf = 0,10`, *Recall* turun ke `67,84%` (`ASR = 30,76%`); pada ambang `conf = 0,25` *Recall* turun ke `48,58%` (`ASR = 50,17%`); dan pada ambang ketat `conf = 0,50` *Recall* jatuh hingga `27,97%` (**`ASR = 71,31%`**).
   - Dari kegagalan deteksi pada kondisi adversarial, **`181` kasus merupakan *true vanishing* (`IoU < 0,1`)** dan `111` kasus berupa *fragmentasi parsial* (`0,1 ≤ IoU < 0,5`).
   - **Uji Halusinasi Kanvas Kosong**: Saat *patch* ditempel sendirian pada kanvas abu-abu kosong berukuran `60, 100, 160,` dan `240` piksel, terdeteksi **`0` kotak `person`** (`max_person_conf = 0,0`), membuktikan *patch* bekerja dengan merusak fitur tubuh manusia, bukan memicu deteksi palsu mandiri.

---

## 4. Kesimpulan
1. Sistem berhasil menghasilkan satu **Universal Adversarial Patch `100 × 100` piksel** (`outputs/patch_100x100_best.png`) yang efektif mengelabui detektor pejalan kaki **YOLOv8n** tanpa mengubah bobot model target.
2. Pada `288` gambar uji terpisah (`597` GT), *patch* menurunkan *Recall* dari `97,49%` menjadi `48,58%` (**ASR `50,17%`**) dan `mAP@0.5` dari `95,76%` menjadi `40,69%`, jauh melampaui kontrol oklusi (`ASR 1,89%–3,78%`, $p \le 1{,}74 \times 10^{-73}$).
3. Proyek juga telah menyediakan demo kamera *real-time* (`src/webcam_demo.py`) untuk mendemonstrasikan dampak serangan secara langsung.
