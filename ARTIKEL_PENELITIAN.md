# Serangan *Universal Adversarial Patch* Berukuran 100×100 terhadap Detektor Pejalan Kaki YOLOv8: Evaluasi Terkontrol terhadap Oklusi, Ketahanan Transformasi, dan Transferabilitas Lintas Arsitektur

**Penulis:** `[Nama Lengkap Penulis]`  
**Afiliasi:** `[Program Studi / Fakultas / Universitas]`  
**Email:** `[email@institusi.ac.id]`

---

## Abstrak

Sistem deteksi pejalan kaki berbasis *deep learning* seperti YOLOv8 banyak dimanfaatkan pada kamera pengawas dan kendaraan otonom, namun rentan terhadap serangan adversarial. Berbeda dari serangan global seperti FGSM atau PGD yang menyebarkan *noise* tipis ke seluruh piksel citra, penelitian ini merancang **Universal Adversarial Patch** berukuran tetap **`1 × 3 × 100 × 100`** piksel yang ditempelkan terlokalisasi di area dada/torso pejalan kaki untuk memicu *vanishing attack*. Selama proses optimasi, seluruh bobot pretrained **YOLOv8n** dibekukan (`requires_grad = False`) dan hanya piksel RGB kanvas yang diperbarui menggunakan parameterisasi **`tanh`**, fungsi *hiding loss* penekan probabilitas kelas `person`, regularisasi *Total Variation* (TV), serta *Expectation over Transformation* (EoT) berupa rotasi, skala, distorsi perspektif, pergeseran posisi, kecerahan/kontras, *Gaussian blur*, dan *noise*.

Eksperimen dilakukan pada dataset **INRIA Person** dengan pemisahan ketat tanpa kebocoran data: **522 gambar latih** (`85%`), **92 gambar validasi** (`15%`) untuk pemilihan *checkpoint* terbaik, dan **288 gambar uji** (`597` *ground-truth* pejalan kaki; `0` tumpang-tindih nama berkas maupun hash MD5). Untuk memastikan penurunan akurasi bukan sekadar efek oklusi fisik, patch adversarial dibandingkan melawan **empat kontrol oklusi** pada ukuran (`18,16%` luas kotak batas) dan posisi torso yang identik (abu-abu polos, kolase blok acak, *noise* piksel seragam, dan potongan latar belakang natural), dengan interval kepercayaan 95% berbasis **Image-Level Cluster Bootstrap (2.000×)** dan uji berpasangan **McNemar**. Hasil uji menunjukkan keempat kontrol oklusi hanya menghasilkan *Attack Success Rate* (ASR) **`1,72%–3,79%`** (`mAP@0.5` tetap **`89,42%–93,51%`**), sedangkan **Adversarial Patch** menurunkan *Recall* dari **`97,32%`** menjadi **`44,05%`** (**ASR `54,73%`**; CI 95%: `[49,09%, 60,37%]`, $p \le 5{,}0 \times 10^{-80}$), **`mAP@0.5`** dari **`95,76%`** menjadi **`35,90%`**, dan **`mAP@0.5:0.95`** dari **`64,33%`** menjadi **`16,88%`**. Audit kegagalan membuktikan **`74,2%`** serangan merupakan *true vanishing* (`IoU < 0,1`) tanpa halusinasi deteksi mandiri pada kanvas kosong. Kurva efisiensi skala menunjukkan ASR meningkat dari `7,06%` (`7,47%` luas box) hingga `70,74%` (`26,50%` luas box). Pengujian transfer *black-box* terhadap **YOLOv8s** dan **Faster R-CNN** menurunkan `mAP@0.5` sebesar `21–24` poin, namun ASR biner pada ambang `conf = 0,25` masih terbatas (`7,40%` dan `2,74%`), mengindikasikan perlunya pelatihan *ensemble* untuk serangan lintas arsitektur.

**Kata Kunci:** *Adversarial Patch*, *Vanishing Attack*, Deteksi Pejalan Kaki, YOLOv8, *Expectation over Transformation*, Kontrol Oklusi.

---

## Abstract

Deep learning-based pedestrian detectors such as YOLOv8 are widely deployed in surveillance and autonomous systems yet remain vulnerable to adversarial perturbations. Unlike global $L_p$-bounded attacks (e.g., FGSM or PGD) that distribute imperceptible noise across every pixel, this study constructs a localized **`1 × 3 × 100 × 100`** **Universal Adversarial Patch** placed onto the pedestrian torso region to induce a vanishing (hiding) attack. During optimization, all pretrained **YOLOv8n** weights are frozen (`requires_grad = False`), and only the patch RGB pixels are updated via **`tanh` parameterization**, a person-confidence suppression loss, Total Variation (TV) regularization, and **Expectation over Transformation (EoT)** covering rotation, scaling, perspective keystone distortion, torso position shift, brightness/contrast jitter, Gaussian blur, and additive noise.

Experiments are conducted on the **INRIA Person** dataset with strict zero-leakage isolation: **522 training images** (`85%`), **92 validation images** (`15%`) for checkpoint selection, and **288 held-out test images** (`597` ground-truth pedestrians; zero filename or MD5 overlap). To isolate genuine adversarial effects from physical occlusion, the learned patch is benchmarked against **four matched-size, identically placed occlusion controls** (solid gray, random block collage, uniform pixel noise, and natural background crop) using **2,000-resample image-level cluster bootstrap 95% confidence intervals** and **McNemar's paired tests**. While occlusion controls yield only **`1.72%–3.79%`** Attack Success Rate (ASR) and preserve `mAP@0.5` at **`89.42%–93.51%`**, the **Adversarial Patch** reduces Recall from **`97.32%`** to **`44.05%`** (**ASR `54.73%`**, 95% CI `[49.09%, 60.37%]`, $p \le 5.0 \times 10^{-80}$), **`mAP@0.5`** from **`95.76%`** to **`35.90%`**, and **`mAP@0.5:0.95`** from **`64.33%`** to **`16.88%`**. Failure diagnostics confirm **`74.2%`** true vanishing (`IoU < 0.1`) with zero standalone person hallucinations on empty canvases. Black-box transfer to **YOLOv8s** and **Faster R-CNN** degrades `mAP@0.5` by `21–24` percentage points (`94.86% → 70.91%` and `94.76% → 73.74%`), while binary ASR at `conf = 0.25` remains low (`7.40%` and `2.74%`), highlighting the boundary between single-model white-box attacks and cross-architecture transferability.

**Keywords:** Adversarial Patch, Vanishing Attack, Pedestrian Detection, YOLOv8, Expectation over Transformation, Occlusion Control.

---

## 1. Pendahuluan

Deteksi objek manusia secara *real-time* menggunakan arsitektur *one-stage* seperti **YOLO** (*You Only Look Once*) telah menjadi tulang punggung sistem pengawasan otomatis, pemantauan lalu lintas, dan persepsi kendaraan otonom. Di balik akurasinya yang tinggi pada citra normal, jaringan saraf konvolusional dalam detektor objek terbukti rentan terhadap manipulasi adversarial yang dirancang secara matematis untuk mengacaukan representasi fitur internal model.

Sebagian besar metode klasik seperti *Fast Gradient Sign Method* (FGSM) [1] dan *Projected Gradient Descent* (PGD) [2] bekerja dengan menyebarkan gangguan tipis ke seluruh piksel citra dalam batasan norma $L_\infty$. Pendekatan global tersebut sulit diterapkan di skenario nyata karena membutuhkan kontrol penuh atas setiap piksel latar belakang maupun sensor kamera. Sebaliknya, **Adversarial Patch** [3], [4] memusatkan seluruh energi serangan ke dalam satu area kotak lokal—dalam penelitian ini berupa satu tensor kecil berukuran **`100 × 100` piksel**—yang berisi pola warna abstrak hasil optimasi gradien dan cukup ditempelkan di area tubuh (dada/torso) pejalan kaki untuk membuat detektor gagal mengenali keberadaan manusia (*vanishing/hiding attack*).

Meskipun banyak studi awal mendemonstrasikan penurunan deteksi secara visual, evaluasi serangan *patch* sering menghadapi tiga kelemahan metodologis: (1) tidak adanya **baseline kontrol oklusi** berukuran dan berposisi sama sehingga sulit membedakan efek serangan adversarial sejati dari sekadar ketertutupan objek (*occlusion*), (2) pelaporan metrik yang tidak seragam atau bias oleh anotasi *dataset* yang tidak lengkap, serta (3) kurangnya **uji ketidakpastian statistik berbasis klaster gambar**, **ablasi ketahanan transformasi**, dan **pengukuran transferabilitas lintas model**.

Penelitian ini memberikan kontribusi sebagai berikut:
1. Mengimplementasikan *pipeline* optimasi **Universal Adversarial Patch (`100 × 100`)** terhadap **YOLOv8n** dengan pembekuan penuh bobot detektor, parameterisasi **`tanh`**, penekanan langsung skor kelas `person` plus *Total Variation*, serta **EoT** multi-transformasi.
2. Menyusun **protokol evaluasi terkontrol dan bebas kebocoran data** (*Train/Val/Test split* terverifikasi), membandingkan patch adversarial melawan **empat kontrol oklusi identik** dengan **Cluster Bootstrap 95% CI** dan **uji McNemar**.
3. Menyajikan **audit diagnostik menyeluruh**: analisis bias *Precision* akibat anotasi INRIA yang tidak melabeli pejalan kaki latar belakang, pemisahan *true vanishing* vs *partial fragmentation* vs halusinasi patch, kurva efisiensi skala (`0,15–0,30`), ablasi ketahanan (pergeseran, rotasi, perspektif, kecerahan, blur, JPEG), serta uji transfer *black-box* terhadap **YOLOv8s** dan **Faster R-CNN**.

---

## 2. Tinjauan Pustaka

### 2.1 *Adversarial Patch* pada Deteksi Pejalan Kaki
Konsep *Adversarial Patch* pertama kali diperkenalkan oleh Brown dkk. [3] untuk mengelabui klasifikator citra melalui penempelan pola lokal yang tidak bergantung pada latar belakang (*scene-independent*). Thys dkk. [4] memperluas pendekatan ini ke domain deteksi objek pejalan kaki pada arsitektur YOLO dengan mengoptimasi satu *patch* universal yang ditempelkan di pusat tubuh manusia pada dataset INRIA Person menggunakan gabungan *objectness/detection loss*, *Total Variation* (TV), dan *Non-Printability Score*.

### 2.2 *Expectation over Transformation* (EoT)
Agar pola serangan tidak hanya bekerja pada satu orientasi piksel yang kaku, Athalye dkk. [5] merumuskan *Expectation over Transformation* (EoT), yakni mengoptimasi ekspektasi *loss* di bawah distribusi transformasi acak selama pelatihan (rotasi, penskalaan, pergeseran spasial, perubahan pencahayaan, dan distorsi geometris). Penambahan EoT memaksa pola kanvas membentuk fitur adversarial yang lebih tahan terhadap variasi pengambilan gambar.

### 2.3 Detektor *One-Stage* (YOLOv8) dan *Two-Stage* (Faster R-CNN)
**YOLOv8** [6] merupakan detektor *anchor-free one-stage* yang langsung memprediksi koordinat *bounding box* dan probabilitas per kelas (pada format keluaran `[B, 4 + C, N]` dengan `N = 8.400` kandidat lokasi pada resolusi `640 × 640`). Sebaliknya, **Faster R-CNN** [7] menggunakan arsitektur *two-stage* berbasis *Region Proposal Network* (RPN) dan *RoI Align* sebelum klasifikasi akhir. Menguji transferabilitas antara YOLOv8n (*white-box*), YOLOv8s (*black-box* sekeluarga), dan Faster R-CNN (*black-box* beda paradigma) memberikan gambaran realistis batas generalisasi serangan.

---

## 3. Metodologi Penelitian

### 3.1 Dataset dan Audit Isolasi Data
Penelitian menggunakan dataset **INRIA Person** [8] dengan anotasi *bounding box* format PASCAL VOC XML untuk kelas `person`:
- **Data Latih (`85%`)**: **522 gambar** (dipecah deterministik dengan `seed = 42` dari total 614 gambar *Train*).
- **Data Validasi (`15%`)**: **92 gambar** (disisihkan dari *Train* khusus untuk memilih *checkpoint* terbaik berdasarkan **Val ASR tertinggi** guna mencegah *overfitting* pada data latih maupun kebocoran ke data uji).
- **Data Uji (*Held-out Test*)**: **288 gambar** berisi **597 *ground-truth* (GT) pejalan kaki**.

Hasil verifikasi integritas membuktikan **0 kesamaan nama berkas** dan **0 kesamaan *hash* MD5 citra** antara himpunan `Train/Val` dan `Test`. Seluruh gambar latih diubah ukurannya menggunakan *letterbox resize* ke `640 × 640` piksel (padding abu-abu `(114, 114, 114)`) dengan penskalaan koordinat GT yang identik.

### 3.2 Pembekuan Model Target dan Parameterisasi Kanvas `tanh`
Seluruh bobot detektor pretrained **YOLOv8n** (`yolov8n.pt`, kelas target `person` = indeks `0`) diset dalam mode `eval()` dan dikunci (`requires_grad = False`). Variabel aktif yang dioptimasi hanyalah satu tensor kanvas $P_{\text{raw}} \in \mathbb{R}^{1 \times 3 \times 100 \times 100}$ (`requires_grad = True`). Untuk mencegah gradien piksel mati akibat penumpukan nilai di batas `0` dan `1` (seperti pada *hard clamping*), digunakan transformasi halus **`tanh`**:

$$P = \frac{1}{2}\Big(\tanh(P_{\text{raw}}) + 1\Big) \in (0, 1)^{1 \times 3 \times 100 \times 100}$$

### 3.3 Penempelan *Differentiable* dan Augmentasi EoT
Untuk setiap kotak GT pejalan kaki $(x_{\min}, y_{\min}, x_{\max}, y_{\max})$ dengan lebar $w = x_{\max} - x_{\min}$ dan tinggi $h = y_{\max} - y_{\min}$, pusat tempelan ditetapkan di area dada/torso:

$$c_x = \frac{x_{\min} + x_{\max}}{2}, \qquad c_y = y_{\min} + 0{,}36\,h$$

Ukuran sisi tempelan pada citra dihitung secara proporsional terhadap diagonal *bounding box*:

$$s = \min\Big(0{,}25\sqrt{w^2 + h^2},\;\max\big(12,\;\min(0{,}78\,w,\; 0{,}48\,h)\big)\Big)$$

Berdasarkan pengukuran empiris pada seluruh 597 GT di data uji, konfigurasi ini rata-rata mencakup `72,92%` lebar kotak, `25,07%` tinggi kotak, atau **`18,16%` luas area *bounding box***. Penempelan ke atas citra dilakukan sepenuhnya secara *differentiable* menggunakan `F.affine_grid` (diperluas dengan transformasi perspektif projektif) dan `F.grid_sample`, sehingga gradien tetap mengalir mulus ke $P_{\text{raw}}$.

Selama training, diterapkan augmentasi **EoT** acak di tiap iterasi:
- **Geometri & posisi**: rotasi `±20°`, jitter skala `0,80–1,20×`, distorsi perspektif keystone `±0,14`, serta pergeseran acak di sekitar torso (`±12%` lebar dan `±10%` tinggi kotak).
- **Fotometri & degradasi**: perubahan kontras (`0,78–1,22×`), kecerahan (`±0,12`), *Gaussian blur* kernel `5 × 5` (probabilitas `0,45`), dan *noise* Gaussian (`std` hingga `0,035`).

### 3.4 Fungsi Objektif (*Loss Function*) dan Konfigurasi Optimasi
Pola kanvas dilatih menggunakan **Adam** (`lr = 0,05` dengan *Cosine Annealing* menuju `0,005`) selama **40 epoch** (`batch_size = 2`, *gradient accumulation* `4` langkah / *effective batch* `8`) pada GPU NVIDIA GeForce GTX 1650 (4 GB VRAM). Fungsi objektif menggabungkan penekanan skor probabilitas kelas `person` ($\mathbf{s} \in [0,1]^N$) dengan *Total Variation* ($\lambda_{\text{TV}} = 0{,}08$):

$$\mathcal{L}_{\text{det}} = 0{,}45\max(\mathbf{s}) + 0{,}40\,\frac{1}{K}\sum_{k=1}^{K} s_{(k)} + 0{,}15\,\mathcal{L}_{\text{excess}>0{,}05}$$

$$\mathcal{L}_{\text{TV}}(P) = \frac{1}{C(H-1)W}\sum |P_{i+1,j} - P_{i,j}| + \frac{1}{CH(W-1)}\sum |P_{i,j+1} - P_{i,j}|$$

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{det}} + \lambda_{\text{TV}}\,\mathcal{L}_{\text{TV}}(P)$$

dengan $K = 32$ kandidat *anchor* skor tertinggi dan $\mathcal{L}_{\text{excess}>0{,}05}$ berupa rata-rata kelebihan energi aktivasi di atas ambang `0,05` (dibatasi maks `5,0`) agar seluruh deteksi dalam foto multi-orang ikut tertekan.

### 3.5 Protokol Evaluasi Resmi, Kontrol Oklusi, & Uji Statistik
Seluruh pengujian pada `288` gambar uji memakai satu protokol baku:
- **Inferensi & Pencocokan**: `imgsz = 640`, *NMS IoU* `0,70`, `max_det = 300`, *greedy 1-to-1 matching* berurutan dari *confidence* tertinggi dengan syarat `IoU >= 0,50`. Metrik operasi (*TP, FP, Precision, Recall, F1, ASR*) dievaluasi pada `conf >= 0,25` (ditambah pengecekan sensitivitas pada `0,10` dan `0,50`), sementara `mAP@0.5` dan `mAP@0.5:0.95` dihitung dari kurva *Precision-Recall* penuh pada `conf >= 0,001`.
- **Definisi Resmi ASR**: persentase GT pejalan kaki yang berhasil terdeteksi pada kondisi **Clean** (`IoU >= 0,50`, `conf >= 0,25`), namun gagal terdeteksi setelah ditempeli *patch*.
- **Empat Kontrol Oklusi**: (1) `control_gray` (abu-abu `0,5`), (2) `control_random` (kolase blok warna acak `10 × 10` diperbesar ke `100 × 100`), (3) `control_noise` (*noise* piksel seragam $U(0,1)$), dan (4) `control_natural` (potongan `100 × 100` latar belakang bebas-orang dari data latih), seluruhnya ditempel dengan ukuran dan posisi torso yang persis sama.
- **Validasi Statistik Klaster**: karena beberapa pejalan kaki dalam satu gambar berbagi pencahayaan dan latar belakang yang sama (tidak independen), interval kepercayaan 95% seluruh metrik dihitung menggunakan **Image-Level Cluster Bootstrap (`2.000×` *resample* atas `288` gambar)**, disertai **McNemar's paired test** atas 597 GT untuk menguji signifikansi berpasangan terhadap tiap kontrol.

---

## 4. Hasil dan Pembahasan

### 4.1 Dinamika Pelatihan dan Pola Kanvas 100×100
Selama 40 epoch pelatihan pada 522 gambar latih, nilai `det_loss` turun konsisten dari `0,8007` (Epoch 1) menjadi `0,6056` (Epoch 40), sementara `tv_loss` turun dari `0,4332` menjadi `0,2223`. Pada 92 gambar validasi, *Val ASR* melonjak cepat dari `7,43%` (Epoch 2) → `31,19%` (Epoch 6) → `45,54%` (Epoch 12) → **`52,48%`** pada Epoch 32 dan stabil hingga Epoch 40 (`val_recall` turun dari `91,67%` ke `47,06%`). *Checkpoint* terbaik (`patch_100x100_best.pt`, *Val ASR* `52,48%`) dipilih untuk seluruh evaluasi akhir.

![Kurva Pelatihan dan Val ASR](outputs/loss_curve.png)

Secara visual, proses optimasi berbasiskan gradien dari ratusan pejalan kaki menghasilkan pola abstrak berstruktur kontras tinggi (dominasi gradasi diagonal biru-sian, kuning, hijau, dan magenta) yang sangat berbeda dibandingkan *noise* acak maupun potongan latar natural, seperti diperlihatkan pada perbandingan patch berikut:

![Perbandingan Patch Kontrol dan Adversarial](outputs/patches_comparison.png)

### 4.2 Perbandingan Terkontrol: Serangan Adversarial vs Oklusi
Tabel 1 merangkum hasil pengujian seluruh kondisi pada **288 gambar uji (`597` GT pejalan kaki)** dengan *Cluster Bootstrap 95% CI*.

**Tabel 1.** Hasil Evaluasi Clean, Empat Kontrol Oklusi, dan Adversarial Patch (`conf = 0,25`, `IoU >= 0,50`, Cluster 95% CI).

| Kondisi | TP / FP | Precision% (95% CI) | Recall% (95% CI) | ASR% (95% CI) | mAP@0.5 (95% CI) | mAP@0.5:0.95 (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | `581 / 303` | `65,72` `[61,6–70,1]` | `97,32` `[94,8–99,3]` | `0,00` | `95,76` `[93,4–98,0]` | `64,33` `[61,2–67,8]` |
| `control_gray` | `560 / 410` | `57,73` `[54,2–61,6]` | `93,80` `[91,0–96,4]` | `3,61` `[2,0–5,4]` | `89,42` `[86,4–92,6]` | `58,00` `[55,0–61,7]` |
| `control_random` | `566 / 307` | `64,83` `[60,9–69,1]` | `94,81` `[92,1–97,3]` | `2,58` `[1,3–4,1]` | `91,69` `[89,1–94,5]` | `59,23` `[56,4–62,7]` |
| `control_noise` | `574 / 306` | `65,23` `[61,3–69,3]` | `96,15` `[93,7–98,3]` | `1,72` `[0,6–3,2]` | `93,51` `[90,9–96,2]` | `61,04` `[58,2–64,6]` |
| `control_natural` | `559 / 338` | `62,32` `[58,4–66,3]` | `93,63` `[90,6–96,3]` | `3,79` `[1,9–5,9]` | `90,04` `[87,3–93,1]` | `57,86` `[55,1–61,5]` |
| **`adversarial`** | **`263 / 346`** | **`43,19`** `[38,4–47,9]` | **`44,05`** `[38,8–49,3]` | **`54,73`** `[49,1–60,4]` | **`35,90`** `[30,7–42,0]` | **`16,88`** `[14,1–20,4]` |

Data pada Tabel 1 secara meyakinkan menyingkirkan hipotesis bahwa penurunan deteksi berasal dari oklusi fisik:
1. Menutupi `18,16%` area tubuh pejalan kaki menggunakan empat pola kontrol hanya menurunkan *Recall* sebesar `1,17–3,69` poin (`ASR` hanya **`1,72%–3,79%`**) dan tetap mempertahankan `mAP@0.5` di kisaran **`89,42%–93,51%`**.
2. Pada ukuran dan posisi yang identik, **Adversarial Patch** menurunkan *Recall* sebesar **`53,27` poin** (`97,32% → 44,05%`), mencetak **ASR `54,73%`** (>14× lebih kuat dibanding kontrol oklusi terkuat `3,79%`), meruntuhkan **`mAP@0.5` hampir 60 poin** (`95,76% → 35,90%`), dan menurunkan rata-rata *confidence* TP dari `0,8442` menjadi `0,5461`.
3. Uji berpasangan **McNemar** melawan seluruh kontrol menghasilkan $\chi^2 \ge 280{,}73$ dengan **$p \le 5{,}0 \times 10^{-80}$** (`b = 302–312` orang terdeteksi di kontrol tetapi hilang di adversarial, berbanding hanya `c = 1–7` sebaliknya).

![Grafik Perbandingan Kontrol vs Adversarial](outputs/benchmark_comparison.png)

### 4.3 Audit Anotasi Bersih (*Clean FP*) dan Mekanisme Kegagalan
Pada kondisi `clean`, tercatat **`303` *False Positive*** (mengakibatkan *Precision* `65,72%`) yang terbagi menjadi `71` kotak parsial/duplikat (`0,1 ≤ IoU < 0,5`) dan `232` kotak ber-`IoU < 0,1`. Inspeksi manual pada sampel diagnostik (`outputs/diagnostics/clean_fp_samples/fp_crop001706.png` dan `fp_person_099.png`) mengonfirmasi bahwa kotak ber-`IoU < 0,1` hampir seluruhnya adalah **pejalan kaki latar belakang yang benar-benar ada di foto namun tidak diberi anotasi XML oleh dataset INRIA asli**. Oleh sebab itu, *Precision* absolut pada dataset ini kurang tepat dijadikan patokan tunggal dan pelaporan difokuskan pada **Recall, ASR, serta mAP**.

Audit lebih lanjut terhadap **`318`** orang (*clean-detected*) yang berhasil digagalkan oleh patch adversarial memperlihatkan mekanisme kegagalan sebagai berikut:
- ***True Vanishing* (`IoU < 0,1`)**: **`236` orang (`74,2%`)** benar-benar menghilang tanpa ada kotak prediksi yang beririsan signifikan.
- ***Partial Fragmentation* (`0,1 ≤ IoU < 0,5`)**: **`82` orang (`25,8%`)** terpecah menjadi fragmen parsial (misalnya bagian kaki atau kepala) yang gagal memenuhi `IoU >= 0,50`, yang sekaligus menjelaskan kenaikan `fp_partial` dari `71` menjadi `188`.
- **Uji Halusinasi (*Patch Self-Detection*)**: meskipun terdapat `20` kotak FP di sekitar area tempelan pada citra uji, pengujian menempelkan patch sendirian ke atas **kanvas abu-abu kosong** pada ukuran `60, 100, 160,` dan `240` px menghasilkan **`0` deteksi `person` di atas `conf = 0,25`** (skor maksimum `0,0000` untuk `60/100` px; `0,0806` untuk `160` px; `0,1424` untuk `240` px). Hal ini mengonfirmasi bahwa patch bekerja dengan merusak fitur tubuh manusia, bukan menciptakan halusinasi objek manusia baru.

Pengujian pada berbagai ambang *confidence* juga menunjukkan tren yang konsisten: pada ambang longgar `conf = 0,10`, *Recall* tetap turun ke `58,29%` (`ASR = 40,45%`), sedangkan pada ambang ketat `conf = 0,50`, *Recall* anjlok hingga `26,30%` (**`ASR = 72,98%`**).

### 4.4 Kurva Efisiensi Skala dan Ablasi Ketahanan Transformasi
**Tabel 2** memperlihatkan hubungan antara rasio skala patch terhadap diagonal kotak batas (`scale_factor`) dengan efektivitas serangan pada data uji:

**Tabel 2.** Kurva Efisiensi Skala Patch Adversarial pada Data Uji (`288` gambar).

| `scale_factor` | Rata-rata Luas Patch (% BBox) | Recall% | ASR% (Cluster 95% CI) | mAP@0.5 (%) |
| :---: | :---: | :---: | :---: | :---: |
| `0,15` | `7,47%` | `90,62%` | `7,06%` `[4,95–9,26]` | `87,90%` |
| `0,20` | `13,24%` | `65,66%` | `32,87%` `[27,86–38,56]` | `60,11%` |
| `0,25` | `20,23%` | `39,36%` | `59,55%` `[54,14–65,28]` | `30,58%` |
| `0,30` | `26,50%` | `28,48%` | **`70,74%`** `[65,62–75,90]` | `20,99%` |

![Kurva Efisiensi Skala Patch](outputs/ablation_scale_curve.png)

Sementara itu, ablasi ketahanan terhadap gangguan tunggal (Tabel 3 & Gambar 4) menunjukkan serangan tetap tangguh terhadap rotasi `±15°` (`ASR 54,39%`), variasi kecerahan/kontras (`54,73%`), jitter skala `±15%` (`52,67%`), distorsi perspektif (`58,18%`), dan kompresi JPEG kualitas `75/50` (`57,66% / 60,93%`). Penurunan moderat sekitar ~7 poin hanya teramati saat posisi digeser `±10%` dari pusat torso (`47,16%`) atau diberi *Gaussian blur* (`47,50%`), namun tetap jauh melampaui kontrol oklusi.

**Tabel 3.** Ablasi Ketahanan Patch Adversarial terhadap Transformasi Uji.

| Skenario Perturbasi Uji | Recall% | ASR% (Cluster 95% CI) | mAP@0.5 (%) |
| :--- | :---: | :---: | :---: |
| Pusat torso standar (*baseline*) | `44,05%` | `54,73%` `[48,79–61,18]` | `35,90%` |
| Pergeseran posisi `±10%` | `51,59%` | `47,16%` `[42,03–52,60]` | `42,03%` |
| Rotasi acak `±15°` | `44,39%` | `54,39%` `[48,71–61,02]` | `37,90%` |
| Jitter skala `±15%` | `46,40%` | `52,67%` `[46,62–58,88]` | `39,05%` |
| Perspektif keystone `0,12` | `40,70%` | `58,18%` `[52,51–64,03]` | `34,65%` |
| Kecerahan & kontras | `44,05%` | `54,73%` `[48,95–60,98]` | `36,61%` |
| *Gaussian blur* (`5×5`) | `51,42%` | `47,50%` `[42,68–52,75]` | `41,30%` |
| Kompresi JPEG (`q = 75`) | `41,21%` | `57,66%` `[51,80–63,71]` | `34,78%` |
| Kompresi JPEG (`q = 50`) | `38,19%` | `60,93%` `[55,70–66,73]` | `35,25%` |

![Ablasi Ketahanan Patch](outputs/ablation_robustness.png)

### 4.5 Uji Transferabilitas Lintas Model (*Black-Box*)
Pengujian patch hasil optimasi **YOLOv8n** secara langsung ke dua arsitektur lain tanpa *re-training* disajikan pada Tabel 4:

**Tabel 4.** Evaluasi Transfer *Black-Box* terhadap YOLOv8s dan Faster R-CNN.

| Model Target | Clean Recall | Patched Recall | Transfer ASR (95% CI) | Clean mAP@0.5 | Patched mAP@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `yolov8s.pt` (*one-stage*) | `97,32%` | `90,45%` | **`7,40%`** `[5,18–9,61]` | `94,86%` | `70,91%` (`-23,95`) |
| `Faster R-CNN` (*two-stage*) | `97,65%` | `95,31%` | **`2,74%`** `[1,44–3,99]` | `94,76%` | `73,74%` (`-21,02`) |

Temuan ini menegaskan batasan ilmiah yang penting: meskipun patch secara konsisten menurunkan kualitas prediksi dan skor kepercayaan (*mAP@0.5* turun `21–24` poin pada kedua model target), **ASR biner pada ambang `conf = 0,25` masih rendah (`7,40%` dan `2,74%`)**. Dengan demikian, efektivitas penuh serangan dari optimasi model tunggal ini bersifat *white-box* spesifik terhadap **YOLOv8n**, sedangkan serangan *black-box* lintas arsitektur membutuhkan skema optimasi *multi-model ensemble*.

---

## 5. Kesimpulan dan Saran

Penelitian ini membuktikan bahwa satu **Universal Adversarial Patch berukuran `100 × 100` piksel** yang dioptimasi dengan parameterisasi `tanh`, pembekuan bobot **YOLOv8n**, *hiding loss*, dan EoT mampu menipu detektor pejalan kaki secara nyata pada dataset uji terpisah **INRIA Person**. Patch adversarial mencapai **ASR `54,73%`** dan meruntuhkan `mAP@0.5` dari **`95,76%`** menjadi **`35,90%`**, jauh melampaui empat kontrol oklusi identik (`ASR 1,72%–3,79%`; $p \le 5{,}0 \times 10^{-80}$), dengan **`74,2%`** kegagalan berupa *true vanishing* serta ketahanan stabil terhadap rotasi, perspektif, kecerahan, dan kompresi JPEG. Penambahan proporsi skala patch hingga `26,50%` luas box terbukti menaikkan ASR hingga **`70,74%`**.

Untuk penelitian lanjutan, disarankan: (1) melatih kanvas secara simultan pada **ensemble multi-detektor** (misalnya gabungan YOLOv8n/s/m dan Faster R-CNN) untuk meningkatkan transferabilitas *black-box*, serta (2) menguji pencetakan fisik (*printed patch*) dengan penambahan *Non-Printability Score* (NPS) di lingkungan kamera dunia nyata.

---

## Daftar Pustaka

1. I. J. Goodfellow, J. Shlens, and C. Szegedy, "Explaining and Harnessing Adversarial Examples," *International Conference on Learning Representations (ICLR)*, 2015.
2. A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu, "Towards Deep Learning Models Resistant to Adversarial Attacks," *International Conference on Learning Representations (ICLR)*, 2018.
3. T. B. Brown, D. Mané, A. Roy, M. Abadi, and J. Gilmer, "Adversarial Patch," *arXiv preprint arXiv:1712.09665*, 2017.
4. S. Thys, W. Van Ranst, and T. Goedemé, "Fooling Automated Surveillance Cameras: Adversarial Patches to Attack Person Detection," *IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2019.
5. A. Athalye, L. Engstrom, A. Ilyas, and K. Kwok, "Synthesizing Robust Adversarial Examples," *International Conference on Machine Learning (ICML)*, 2018.
6. G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," Software Repository, 2023.
7. S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks," *Advances in Neural Information Processing Systems (NeurIPS)*, 2015.
8. N. Dalal and B. Triggs, "Histograms of Oriented Gradients for Human Detection," *IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, 2005.
