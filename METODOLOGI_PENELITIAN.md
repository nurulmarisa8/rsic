# BAB III — METODOLOGI PENELITIAN

## 3.1 Rancangan Umum Penelitian
Penelitian ini bertujuan merancang, melatih, dan mengevaluasi **Universal Adversarial Patch** berukuran tetap `1 × 3 × 100 × 100` piksel yang mampu menyebabkan *vanishing attack* (penghilangan deteksi manusia) pada model detektor objek **YOLOv8n**. Alur penelitian disusun dalam lima tahapan sistematis berikut:

1. **Pengumpulan, Praproses, dan Isolasi Dataset**: Memuat dataset citra pejalan kaki beranotasi PASCAL VOC XML, melakukan pemisahan *Train/Validation/Test* secara deterministik, serta memverifikasi tidak adanya kebocoran data (*data leakage*).
2. **Penyiapan Model Target & Parameterisasi Kanvas**: Membekukan seluruh bobot model pretrained **YOLOv8n** dan menginisialisasi satu tensor kanvas latih berukuran `100 × 100` piksel dengan parameterisasi `tanh`.
3. **Penempelan *Differentiable* & *Expectation over Transformation* (EoT)**: Menempelkan kanvas secara proporsional pada area dada/torso setiap pejalan kaki melalui grid transformasi *differentiable* yang diperkaya augmentasi geometri dan fotometri.
4. **Optimasi Adversarial Patch**: Memperbarui piksel kanvas menggunakan kombinasi *hiding loss* (penekan skor kelas `person`) dan *Total Variation* (TV) *loss* dengan pengoptimal Adam serta pemilihan *checkpoint* terbaik pada data validasi.
5. **Evaluasi Terkontrol & Validasi Statistik**: Menguji *patch* pada himpunan uji terpisah (*held-out*), membandingkannya terhadap empat baseline kontrol oklusi identik, melakukan uji signifikansi statistik berbasis klaster gambar, audit kegagalan, uji ablasi skala dan ketahanan, serta evaluasi transferabilitas lintas model (*black-box*).

```text
[1. Dataset INRIA Person]
    ├── Train (522 gambar, 85%) ──► Letterbox 640×640
    ├── Val   ( 92 gambar, 15%) ──► Pemilihan Checkpoint (Val ASR tertinggi)
    └── Test  (288 gambar, 597 GT) ──► Evaluasi Akhir (Held-Out, 0 overlap)
            │
            ▼
[2. Model YOLOv8n Dibekukan] + [Kanvas P_raw (1×3×100×100) via tanh]
            │
            ▼
[3. Penempelan Torso Differentiable (affine_grid + grid_sample) + EoT]
            │
            ▼
[4. Optimasi Adam + Cosine Annealing (L_det + λ_TV · L_TV)]
            │
            ▼
[5. Benchmark Terkontrol & Audit]
    ├── 4 Kontrol Oklusi Identik (Gray, Random, Noise, Natural)
    ├── Cluster Bootstrap 2.000× (95% CI) & Uji McNemar
    ├── Audit Kegagalan (True Vanishing, Fragmentasi, Halusinasi)
    ├── Ablasi Skala (0,15–0,30) & Ketahanan (Rotasi, Blur, JPEG, dll.)
    └── Uji Transfer Black-Box (YOLOv8s & Faster R-CNN)
```

---

## 3.2 Dataset, Praproses, dan Verifikasi Isolasi Data
Penelitian menggunakan dataset **INRIA Person** dengan anotasi *bounding box* berformat **PASCAL VOC XML** khusus untuk kelas target `person`. Untuk menghindari bias evaluasi maupun kebocoran data antara proses optimasi dan pengujian akhir, data dipisahkan menjadi tiga bagian:

| Himpunan Data | Jumlah Sampel | Proporsi / Peran |
| :--- | :---: | :--- |
| **Data Latih (*Train*)** | `522` gambar | `85%` dari split *Train* (dipecah deterministik, `seed = 42`), digunakan untuk optimasi piksel *patch*. |
| **Data Validasi (*Val*)** | `92` gambar | `15%` dari split *Train*, khusus untuk memantau konvergensi dan memilih *checkpoint* terbaik (`Val ASR` tertinggi). |
| **Data Uji (*Held-out Test*)** | `288` gambar (`597` GT pejalan kaki) | Disimpan terpisah sepenuhnya hanya untuk pengujian akhir. |

Audit integritas pemisahan data memastikan **0 kesamaan nama berkas** dan **0 kesamaan *hash* MD5 citra** antara himpunan `Train/Val` dan `Test`. Pada tahap praproses pelatihan, setiap gambar diubah ukurannya menggunakan metode **letterbox resize** menjadi `640 × 640` piksel dengan menjaga rasio aspek asli, mengisi area tepi dengan warna abu-abu `(114, 114, 114)`, dan menskalakan koordinat *ground-truth bounding box* secara identik.

---

## 3.3 Pembekuan Model Target dan Parameterisasi Kanvas `tanh`
Model detektor yang dijadikan target serangan adalah **YOLOv8n** (`yolov8n.pt`), yakni detektor *one-stage anchor-free* yang menghasilkan `N = 8.400` kandidat prediksi pada resolusi `640 × 640`, dengan target kelas `person` pada indeks `0`.

1. **Pembekuan Bobot Detektor**: Seluruh parameter jaringan YOLOv8n ditempatkan pada mode evaluasi (`eval()`) dan dikunci (`requires_grad = False`), sehingga bobot detektor tidak berubah selama pelatihan.
2. **Inisialisasi & Parameterisasi `tanh`**: Variabel yang dilatih hanyalah satu tensor kanvas $P_{\text{raw}} \in \mathbb{R}^{1 \times 3 \times 100 \times 100}$ yang diinisialisasi dari $\mathcal{N}(0, 0{,}5^2)$ dengan `requires_grad = True`. Nilai RGB kanvas pada rentang $(0, 1)$ dipetakan melalui fungsi halus `tanh`:

$$P = \frac{1}{2}\Big(\tanh(P_{\text{raw}}) + 1\Big) \in (0, 1)^{1 \times 3 \times 100 \times 100}$$

Penggunaan `tanh` mencegah masalah *dead gradient* (gradien mati) di batas `0` dan `1` yang kerap terjadi apabila menggunakan pemotongan nilai keras (*hard clamping*).

---

## 3.4 Penempelan *Differentiable* dan *Expectation over Transformation* (EoT)
Agar gradien kesalahan deteksi dapat mengalir mundur (*backpropagation*) dari keluaran YOLOv8n ke piksel kanvas $P_{\text{raw}}$, proses penempelan *patch* dirancang sepenuhnya *differentiable*:

1. **Koordinat Pusat Torso**: Untuk setiap kotak batas *ground-truth* pejalan kaki $(x_{\min}, y_{\min}, x_{\max}, y_{\max})$ dengan lebar $w = x_{\max} - x_{\min}$ dan tinggi $h = y_{\max} - y_{\min}$, pusat penempelan diarahkan ke area dada/torso:
   $$c_x = \frac{x_{\min} + x_{\max}}{2}, \qquad c_y = y_{\min} + 0{,}36\,h$$

2. **Penskalaan Proporsional**: Panjang sisi *patch* pada citra ($s$) ditentukan secara proporsional terhadap diagonal *bounding box* dengan `scale_factor = 0,25` serta pembatas lebar (`0,78w`) dan tinggi (`0,48h`):
   $$s = \max\Big(10,\;\min\big(0{,}25\sqrt{w^2 + h^2},\;\max(12,\;\min(0{,}78\,w,\; 0{,}48\,h))\big)\Big)$$
   Berdasarkan pengukuran pada seluruh `597` GT di data uji, konfigurasi ini rata-rata menutup `72,92%` lebar kotak, `25,07%` tinggi kotak, atau **`18,16%` luas area *bounding box***.

3. **Proyeksi Spasial *Differentiable***: Kanvas diproyeksikan dan ditempelkan ke citra menggunakan `F.affine_grid` (yang diperluas dengan transformasi perspektif projektif) dan `F.grid_sample` secara bilinear.

4. **Augmentasi EoT saat Pelatihan**: Pada setiap langkah pelatihan, *patch* dikenai transformasi acak berikut agar pola adversarial tetap tangguh terhadap variasi kondisi pengambilan gambar:
   - **Transformasi Geometri & Posisi**: rotasi acak $\pm 20^\circ$, *jitter* skala `0,80–1,20×`, distorsi perspektif *keystone* $\pm 0{,}14$, serta pergeseran acak pusat torso ($\pm 12\%$ lebar dan $\pm 10\%$ tinggi kotak).
   - **Transformasi Fotometri & Degradasi**: perubahan kontras (`0,78–1,22×`), kecerahan ($\pm 0{,}12$), *Gaussian blur* kernel `5 × 5` ($\sigma \in [0{,}5,\,1{,}3]$, probabilitas `0,45`), dan *Gaussian noise* ($\text{std} \le 0{,}035$).

---

## 3.5 Fungsi Objektif (*Loss Function*) dan Konfigurasi Optimasi
Optimasi bertujuan menekan skor kepercayaan kelas `person` ($\mathbf{s} \in [0,1]^N$) sekaligus menjaga kelancaran pola visual kanvas agar tidak hanya berupa derau piksel acak:

1. **Detection Hiding Loss ($\mathcal{L}_{\text{det}}$)**:
   $$\mathcal{L}_{\text{det}} = 0{,}45\,\max(\mathbf{s}) + 0{,}40\left(\frac{1}{K}\sum_{k=1}^{K} s_{(k)}\right) + 0{,}15\,\mathcal{L}_{\text{excess}>0{,}05}$$
   dengan $K = 32$ kandidat *anchor* berprobabilitas tertinggi dan $\mathcal{L}_{\text{excess}>0{,}05} = \min\!\left(5{,}0,\;\frac{1}{24}\sum_{i=1}^{N}\max(0, s_i - 0{,}05)\right)$ untuk menekan deteksi ganda pada citra yang memuat lebih dari satu pejalan kaki.

2. **Total Variation Loss ($\mathcal{L}_{\text{TV}}$)**:
   $$\mathcal{L}_{\text{TV}}(P) = \frac{1}{C(H-1)W}\sum |P_{i+1,j} - P_{i,j}| + \frac{1}{CH(W-1)}\sum |P_{i,j+1} - P_{i,j}|$$

3. **Loss Gabungan**:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{det}} + \lambda_{\text{TV}}\,\mathcal{L}_{\text{TV}}(P), \qquad \lambda_{\text{TV}} = 0{,}08$$

4. **Hyperparameter Pelatihan**:
   - **Optimizer**: Adam (`lr` awal `= 0,05`) dengan penjadwal **Cosine Annealing** menurun menuju `0,005`.
   - **Epoch & Batch**: `40` epoch, `batch_size = 2`, *gradient accumulation* `4` langkah (*effective batch size* `= 8`).
   - **Seleksi Checkpoint**: Evaluasi validasi dilakukan setiap `2` epoch; model terbaik (`patch_100x100_best.pt`) disimpan berdasarkan **Val ASR tertinggi**.

---

## 3.6 Protokol Evaluasi, Kontrol Oklusi, dan Validasi Statistik
Pengujian akhir pada `288` gambar uji dijalankan dengan satu protokol baku (`imgsz = 640`, *NMS IoU* `= 0,70`, `max_det = 300`, dan pencocokan *greedy 1-to-1* berdasarkan skor tertinggi dengan syarat `IoU >= 0,50`).

1. **Metrik Evaluasi**:
   - *Precision*, *Recall*, *F1-score*, dan **Attack Success Rate (ASR)** pada titik operasi `conf >= 0,25` (beserta uji sensitivitas pada `0,10` dan `0,50`).
   - **ASR** didefinisikan sebagai persentase GT pejalan kaki yang berhasil terdeteksi pada kondisi **Clean** (`IoU >= 0,50`, `conf >= 0,25`), namun gagal terdeteksi setelah ditempeli *patch*.
   - `mAP@0.5` dan `mAP@0.5:0.95` dihitung dari kurva *Precision–Recall* penuh pada `conf >= 0,001`.

2. **Empat Baseline Kontrol Oklusi**: Untuk membedakan efek serangan adversarial sejati dari efek tertutupnya tubuh secara fisik (*occlusion*), *patch adversarial* dibandingkan dengan empat kontrol berukuran dan berposisi torso yang persis sama (`18,16%` luas box):
   - `control_gray`: blok abu-abu polos bernilai `0,5`.
   - `control_random`: kolase blok warna acak `10 × 10` yang diperbesar ke `100 × 100`.
   - `control_noise`: *noise* piksel acak seragam $U(0, 1)$.
   - `control_natural`: potongan `100 × 100` latar belakang bebas-orang dari data latih.

3. **Validasi Statistik Klaster**: Mengingat beberapa pejalan kaki di dalam satu foto berbagi latar belakang dan pencahayaan yang sama, interval kepercayaan `95%` dihitung memakai **Image-Level Cluster Bootstrap (`2.000×` *resampling* atas `288` gambar)**, serta uji perbedaan berpasangan memakai **McNemar's test** terhadap `597` GT.

4. **Audit Diagnostik, Ablasi, dan Transferabilitas**:
   - **Audit Kegagalan & Halusinasi**: Mengelompokkan kegagalan menjadi *true vanishing* (`IoU < 0,1`) vs *partial fragmentation* (`0,1 ≤ IoU < 0,5`), serta menguji penempelan *patch* sendirian di atas kanvas abu-abu kosong (`60, 100, 160, 240` px) guna memastikan tidak muncul deteksi palsu `person`.
   - **Uji Ablasi**: Mengevaluasi pengaruh variasi `scale_factor` (`0,15; 0,20; 0,25; 0,30`) serta perturbasi uji tunggal (pergeseran posisi `±10%`, rotasi `±15°`, *jitter* skala `±15%`, perspektif *keystone* `0,12`, kecerahan/kontras, *Gaussian blur* `5 × 5`, dan kompresi JPEG kualitas `75` & `50`).
   - **Transferabilitas *Black-Box***: Menguji *patch* hasil optimasi **YOLOv8n** secara langsung (tanpa pelatihan ulang) terhadap **YOLOv8s** (*one-stage*) dan **Faster R-CNN** (*two-stage*).
