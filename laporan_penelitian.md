# Klasifikasi Emosi Wajah Beresolusi Rendah pada Dataset FER2013 Menggunakan Transfer Learning Dua Tahap pada Arsitektur ResNet-18 dan EfficientNet-B0

**[Nama Penulis]**  
[Program Studi, Fakultas, Universitas, Kota, Negara]  
[alamat.surel@institusi.ac.id]

---

## Abstrak

Pengenalan emosi wajah pada kondisi tidak terkendali (*in-the-wild*) menghadapi kesulitan utama berupa resolusi citra yang sangat rendah, variasi pencahayaan dan kemiringan kepala, derau pelabelan, serta ketimpangan jumlah sampel antarkelas emosi. Penelitian ini menguji apakah pendekatan *transfer learning* dua tahap menggunakan arsitektur konvolusional modern yang ringkas mampu melampaui kinerja sekaligus menekan biaya komputasi dibandingkan arsitektur konvolusional klasik berkapasitas besar. Pengujian dilakukan pada 35.887 citra wajah skala keabuan dari dataset publik FER2013 yang dibagi secara berstrata menjadi 25.120 citra latih, 5.383 citra validasi, dan 5.384 citra uji dalam tujuh kelas emosi. Model pembanding VGG-13 (128,98 juta parameter) dibandingkan dengan dua model usulan, yaitu ResNet-18 (11,18 juta parameter) dan EfficientNet-B0 (4,02 juta parameter), menggunakan prapelatihan ImageNet-1K, pemanasan kepala klasifikasi selama 3 *epoch*, *full fine-tuning* dengan laju belajar diferensial hingga 45 *epoch*, *label smoothing* 0,05, serta evaluasi dengan dan tanpa *Test-Time Augmentation* (TTA) lima tampilan berdasarkan metrik utama akurasi, Macro-F1, dan GFLOPs per citra. Pada 5.384 citra uji tanpa TTA, akurasi mencapai 67,98% (Macro-F1 66,20%) pada VGG-13, meningkat menjadi 69,87% (Macro-F1 68,47%) pada ResNet-18 dan 69,99% (Macro-F1 67,79%) pada EfficientNet-B0. Dengan TTA lima tampilan, ResNet-18 mencapai hasil tertinggi sebesar 70,82% (Macro-F1 69,20%) dan EfficientNet-B0 mencapai 70,47% (Macro-F1 68,46%), melampaui VGG-13 yang memperoleh 69,58% (Macro-F1 67,93%) sekaligus memangkas komputasi satu tampilan dari 22,61 GFLOPs menjadi 3,63 GFLOPs pada ResNet-18 dan 0,77 GFLOPs pada EfficientNet-B0. Hasil ini membuktikan bahwa *transfer learning* dua tahap pada ResNet-18 dan EfficientNet-B0 lebih akurat dan jauh lebih efisien daripada VGG-13, dengan cakupan simpulan terbatas pada potongan wajah statis beresolusi rendah dalam pengujian satu *seed* pengacakan.

*Kata kunci* — ekspresi wajah, pengenalan emosi, *transfer learning*, ResNet-18, EfficientNet-B0, FER2013

---

## Abstract

Facial emotion recognition in unconstrained in-the-wild conditions remains challenging due to low spatial resolution, pose and illumination variations, annotation noise, and severe class imbalance across emotion categories. This study evaluates whether a two-stage transfer learning pipeline using compact modern convolutional architectures can improve classification performance while substantially reducing computational overhead compared with a high-capacity classical convolutional baseline. Experiments were conducted on 35,887 grayscale face images from the public FER2013 dataset, partitioned via stratified sampling into 25,120 training, 5,383 validation, and 5,384 test images across seven emotion classes. A VGG-13 baseline (128.98 million parameters) was compared against two proposed models, ResNet-18 (11.18 million parameters) and EfficientNet-B0 (4.02 million parameters), all initialized with ImageNet-1K weights and trained under an identical two-stage schedule (3-epoch head warm-up followed by up to 45 epochs of differential-learning-rate full fine-tuning with 0.05 label smoothing), evaluated both with standard single-view inference and 5-view Test-Time Augmentation (TTA) using accuracy, Macro-F1, and GFLOPs per image. On the 5,384 test images under single-view inference, test accuracy reached 67.98% (Macro-F1 66.20%) for VGG-13, rising to 69.87% (Macro-F1 68.47%) for ResNet-18 and 69.99% (Macro-F1 67.79%) for EfficientNet-B0. With 5-view TTA, ResNet-18 achieved the highest test accuracy of 70.82% (Macro-F1 69.20%) and EfficientNet-B0 reached 70.47% (Macro-F1 68.46%), outperforming VGG-13 at 69.58% (Macro-F1 67.93%) while reducing single-view compute from 22.61 GFLOPs to 3.63 GFLOPs and 0.77 GFLOPs, respectively. These results demonstrate that two-stage transfer learning with ResNet-18 and EfficientNet-B0 surpasses VGG-13 in both accuracy and parameter efficiency within the scope of static low-resolution face crops evaluated under a single random seed.

*Keywords* — facial expression, emotion recognition, transfer learning, ResNet-18, EfficientNet-B0, FER2013

---

## 1. Pendahuluan

Citra ekspresi wajah yang ditangkap di lingkungan sehari-hari sering kali memiliki resolusi spasial rendah, pencahayaan tidak merata, serta kemiringan sudut kepala yang beragam. Sebagai contoh, pada potongan wajah beresolusi $48\times 48$ piksel dari kamera web atau rekaman pengawasan, tarikan halus pada sudut bibir dan kerutan di pangkal alis menjadi kabur sehingga ekspresi takut (*fear*), sedih (*sad*), dan marah (*angry*) tampak sangat mirip secara visual. Kekeliruan membedakan emosi negatif yang berdekatan tersebut dapat menurunkan keandalan sistem interaksi manusia-komputer, pemantauan keterlibatan pengguna, maupun asesmen perilaku berbasis visi komputer.

Berbagai penelitian terdahulu telah mengeksplorasi jaringan saraf konvolusional (*Convolutional Neural Networks*, CNN) untuk mengatasi tantangan tersebut pada tolok ukur FER2013 [1]. Pramerdorfer dan Kampel [2] melatih arsitektur VGG, ResNet, dan Inception dari awal (*from scratch*) pada pembagian resmi FER2013 (28.709 citra latih dan 3.589 citra uji) serta melaporkan bahwa jaringan bergaya VGG mencapai akurasi uji tertinggi sebesar 72,7%, diikuti ResNet sebesar 72,4% dan Inception sebesar 71,6%. Khaireddin dan Chen [3] mengembangkan temuan tersebut dengan menyempurnakan hiperparameter arsitektur VGGNet yang dilatih dari awal selama 300 *epoch* ditambah 50 *epoch* penalaan lanjutan pada gabungan data latih dan validasi menggunakan *ten-crop averaging*, hingga mencapai akurasi jaringan tunggal 73,28% tanpa data eksternal. Sebaliknya, pada kelompok studi berbasis *transfer learning*, Khanzada dkk. [4] memanfaatkan ResNet-50 pra-latih VGG-Face dan memperoleh akurasi 73,2%, sedangkan Pham dkk. [5] serta Pecoraro dkk. [6] menunjukkan bahwa tulang punggung ResNet-34 pra-latih ImageNet yang dipadukan dengan penyetelan bertahap mampu mencapai 73,92% hingga 74,42%. Untuk arsitektur super-ringkas, Naik dkk. [7] menerapkan pelatihan dua tahap dengan *AdamW* dan *label smoothing* pada EfficientNet-B2 pra-latih ImageNet (akurasi uji 68,78% dengan parameter sekitar sepuluh kali lebih sedikit daripada VGG-16), sementara Barkah dan 'Uyun [8] memperlihatkan bahwa *fine-tuning* ResNet-50 pra-latih ImageNet tanpa skema adaptasi yang tepat hanya menghasilkan akurasi 64,89%.

Pada kondisi pelatihan yang seragam dengan anggaran *epoch* menengah dan tanpa dataset wajah tambahan selain bobot pra-latih ImageNet-1K, masih belum jelas apakah arsitektur residual ringan (ResNet-18) dan arsitektur berbasis penyekalaan majemuk (*compound scaling*, EfficientNet-B0) dapat secara konsisten melampaui arsitektur keluarga VGG (VGG-13) pada citra FER2013 yang sarat derau label dan ketimpangan kelas. Ketidakpastian ini penting dijawab karena literatur yang melatih model dari awal cenderung mengunggulkan VGG [2], [3], padahal keluarga VGG memuat lebih dari seratus juta parameter pada lapisan terhubung penuh yang rentan mengalami *overfitting* serta tidak praktis dijalankan pada perangkat berdaya komputasi terbatas.

Penelitian ini bertujuan mengevaluasi kinerja klasifikasi dan efisiensi komputasi *transfer learning* dua tahap (*head warm-up* diikuti *full fine-tuning* berlaju belajar diferensial) pada dataset FER2013 dengan membandingkan model pembanding VGG-13 terhadap dua model usulan, yaitu ResNet-18 dan EfficientNet-B0. Perbedaan antarmodel dinilai berdasarkan akurasi uji, Macro-F1, Weighted-F1, skor F1 per kelas emosi, jumlah parameter, serta biaya operasi titik-mengambang (GFLOPs per citra) pada kelompok data uji yang sama. Untuk memisahkan pengaruh kapasitas representasi arsitektur dari strategi agregasi prediksi saat pengujian, dilakukan pula percobaan ablasi yang membandingkan aturan inferensi standar satu tampilan terhadap *Test-Time Augmentation* (TTA) lima tampilan pada ketiga model.

---

## 2. Metode

### 2.1 Rancangan dan alur eksperimen

Penelitian ini merupakan studi eksperimental komparatif terkontrol dengan unit pengamatan berupa citra potongan wajah tunggal (*single face crop*) yang diklasifikasikan ke dalam salah satu dari tujuh kategori emosi dasar. Faktor utama yang diubah adalah arsitektur jaringan tulang punggung beserta pasangan laju belajar diferensialnya—yaitu model pembanding VGG-13 terhadap model usulan ResNet-18 dan EfficientNet-B0—serta mode agregasi prediksi saat inferensi (standar 1-tampilan dibandingkan TTA 5-tampilan). Seluruh faktor lainnya dijaga tetap di ketiga model, mencakup pembagian dataset, resolusi masukan $224\times 224$ piksel tiga kanal, transformasi augmentasi data latih, fungsi kerugian *Cross-Entropy* dengan *label smoothing* $\epsilon = 0{,}05$, ukuran *batch* 64, *seed* pengacakan 42, jadwal pemanasan kepala 3 *epoch*, batas *fine-tuning* 45 *epoch*, dan penjadwal penurunan laju belajar berbasis akurasi validasi. Alur eksperimen secara keseluruhan disajikan pada Gambar 1.

```mermaid
flowchart TD
    A["Dataset FER2013 (35.887 citra 48x48 skala keabuan)"] --> B["Pembagian Berstrata & Pemeriksaan Duplikat (0 irisan)"]
    B --> B1["Latih: 25.120 citra (70,00%)"]
    B --> B2["Validasi: 5.383 citra (15,00%)"]
    B --> B3["Uji: 5.384 citra (15,00%) - dikunci"]
    B1 --> C["Prapemrosesan (RGB 224x224, Normalisasi ImageNet) + Augmentasi Latih"]
    B2 --> D["Prapemrosesan Evaluasi (RGB 224x224, Normalisasi ImageNet)"]
    C --> E["Tahap 1: Head Warm-up (3 epoch, backbone dibekukan, AdamW lr=1e-3)"]
    E --> F["Tahap 2: Full Fine-Tuning (maks. 45 epoch, AdamW diferensial + ReduceLROnPlateau)"]
    D --> F
    F --> G{"Pantau Akurasi Validasi per Epoch (Early Stopping patience=8)"}
    G -->|"Simpan bobot puncak validasi"| H["Checkpoint Terbaik: VGG-13, ResNet-18, EfficientNet-B0"]
    B3 --> I["Evaluasi Akhir Satu Kali pada Data Uji"]
    H --> I
    I --> J["Perbandingan Inferensi Standar (1-tampilan) vs. Ablasi TTA (5-tampilan)"]
```

*Gambar 1. Alur eksperimen pelatihan dua tahap dan evaluasi komparatif pada dataset FER2013.*

Terdapat tiga keputusan pengendalian eksperimen pada Gambar 1. Pertama, data dipersiapkan di awal ke dalam tiga direktori terpisah (`train`, `val`, dan `test`), di mana transformasi augmentasi acak hanya diterapkan pada aliran data latih sementara data validasi dan uji hanya melewati pengubahan ukuran deterministik dan normalisasi statistik ImageNet. Kedua, selama Tahap 2 berlangsung, akurasi validasi dipantau pada setiap akhir *epoch*: laju belajar dipangkas setengah apabila akurasi validasi tidak meningkat selama 4 *epoch* berturut-turut, dan pelatihan dihentikan lebih awal (*early stopping*) apabila tidak ada peningkatan akurasi validasi baru selama 8 *epoch* berturut-turut. Ketiga, evaluasi pada 5.384 citra uji hanya dijalankan satu kali pada akhir eksperimen dengan memuat bobot *checkpoint* yang mencatat akurasi validasi tertinggi, tanpa melakukan penyetelan ulang hiperparameter berdasarkan hasil uji.

### 2.2 Sumber, pembagian, dan penyiapan data

Data penelitian bersumber dari dataset publik FER2013 [1] yang diunduh melalui paket repositori `msambare/fer2013` di KaggleHub (`download_data.py`). Dataset ini pertama kali diperkenalkan pada *ICML 2013 Workshop on Challenges in Representation Learning* melalui pengumpulan otomatis menggunakan antarmuka pencarian gambar Google untuk kata kunci terkait ekspresi wajah, kemudian dipotong pada area wajah dan diberi label ke dalam tujuh kelas emosi: *angry* (marah), *disgust* (jijik), *fear* (takut), *happy* (senang), *neutral* (netral), *sad* (sedih), dan *surprise* (terkejut). Dari 35.887 berkas citra berformat JPEG yang tersedia di repositori (satu baris rusak dari berkas CSV asli berjumlah 35.888 telah tersaring pada rilis citra), seluruh 35.887 citra memenuhi syarat pembacaan piksel dan dipertahankan tanpa pengurangan.

Untuk menyediakan himpunan validasi dan himpunan uji yang berukuran seimbang serta menjaga representasi kelas minoritas seperti *disgust* (hanya 547 citra secara keseluruhan atau 1,52% populasi), seluruh 35.887 citra dibagi menggunakan pencuplikan acak berstrata (*stratified split*) dengan rasio 70% latih, 15% validasi, dan 15% uji. Pemeriksaan duplikat lintas kelompok dilakukan dengan membandingkan himpunan nama pengenal berkas unik (`Training_*`, `PublicTest_*`, dan `PrivateTest_*`) pada ketiga direktori, yang menghasilkan nol irisan (`0` berkas duplikat antara latih–validasi, latih–uji, maupun validasi–uji). Realisasi distribusi jumlah citra secara keseluruhan dan per kelas disajikan pada Tabel 1.

**Tabel 1. Distribusi data FER2013 menurut kelompok penggunaan dan rincian kelas emosi**

| Subset | Sumber dan komposisi per kelas (*angry* / *disgust* / *fear* / *happy* / *neutral* / *sad* / *surprise*) | Jumlah | Proporsi (%) |
|---|---|---:|---:|
| Latih (`train`) | `msambare/fer2013` (3.467 / 383 / 3.585 / 6.292 / 4.338 / 4.254 / 2.801) | 25.120 | 70,00 |
| Validasi (`val`) | `msambare/fer2013` (743 / 82 / 768 / 1.348 / 930 / 911 / 601) | 5.383 | 15,00 |
| Uji (`test`) | `msambare/fer2013` (743 / 82 / 768 / 1.349 / 930 / 912 / 600) | 5.384 | 15,00 |
| **Total** | **Keseluruhan dataset FER2013 (4.953 / 547 / 5.121 / 8.989 / 6.198 / 6.077 / 4.002)** | **35.887** | **100,00** |

Setiap sampel data merupakan citra potongan wajah ketat (*tightly cropped face*) beresolusi asli $48\times 48$ piksel dalam skala keabuan 8-bit (`uint8`). Pada pipa prapemrosesan yang berlaku seragam untuk seluruh citra (`src/dataset.py`), citra dibaca dalam mode luminansi (`L`), digandakan menjadi tiga kanal identik agar sesuai dengan tensor masukan jaringan pra-latih ImageNet, diubah ukurannya menjadi $224\times 224$ piksel dengan interpolasi bilinear, diubah menjadi tensor `float32` berskala $[0, 1]$, lalu dinormalisasi per kanal menggunakan rata-rata $[0{,}485;\ 0{,}456;\ 0{,}406]$ dan simpangan baku $[0{,}229;\ 0{,}224;\ 0{,}225]$. Khusus pada data latih, sebelum konversi tensor diterapkan augmentasi spasial berupa pembalikan horizontal acak (*RandomHorizontalFlip* dengan peluang $p = 0{,}5$) dan transformasi afin acak (*RandomAffine* dengan rotasi $\pm 10^\circ$, pergeseran horizontal dan vertikal hingga $10\%$, serta penskalaan $0{,}9\text{--}1{,}1\times$), lalu sesudah normalisasi diterapkan penghapusan petak piksel acak (*RandomErasing* dengan peluang $p = 0{,}25$ dan proporsi luas $2\%\text{--}15\%$) untuk mensimulasikan oklusi parsial wajah.

### 2.3 Model dan perlakuan

Ketiga arsitektur dibangun menggunakan pustaka `torchvision.models` dengan inisialisasi bobot pra-latih ImageNet-1K (`src/train.py`):

1. **Model pembanding (`VGG-13`)**: Menggunakan lima blok konvolusi berurutan (10 lapisan konvolusi berfilter $3\times 3$ diselingi *max-pooling* $2\times 2$) untuk mengekstraksi fitur spasial hierarkis, diikuti tiga lapisan terhubung penuh (*fully connected*, FC) berdimensi $25.088 \to 4.096 \to 4.096 \to 7$ dengan *Dropout* bawaan $0{,}5$ pada dua lapisan FC pertama. Sebagai contoh fungsi komponennya, tumpukan lapisan FC berkapasitas besar mengombinasikan aktivasi lokal dari seluruh kisi $7\times 7$ peta fitur akhir, tetapi menyumbang lebih dari 119 juta parameter dari total 128,98 juta parameter model.
2. **Model usulan pertama (`ResNet-18`)**: Menggantikan tumpukan konvolusi polos dengan delapan blok residual (*basic residual blocks*) yang menambahkan sambungan pintas identitas (*identity skip connection*) langsung dari masukan ke keluaran blok, serta mengganti lapisan FC raksasa dengan *Global Average Pooling* (GAP) yang merangkum setiap peta fitur $7\times 7$ menjadi satu nilai rata-rata. Sebagai contoh, sambungan pintas memungkinkan gradien mengalir langsung ke lapisan konvolusi awal saat *fine-tuning* penuh tanpa peluruhan, sementara kepala klasifikasi cukup disusun dari `Dropout(0,5)` dan satu lapisan `Linear(512, 7)` sehingga total parameter turun menjadi 11,18 juta.
3. **Model usulan kedua (`EfficientNet-B0`)**: Menggunakan blok konvolusi terpisah kedalaman terbalik (*inverted residual depthwise-separable convolution*, MBConv) yang dilengkapi submodul *Squeeze-and-Excitation* (SE) serta aktivasi *SiLU/Swish*. Sebagai contoh, konvolusi *depthwise* memisahkan penyaringan spasial dari penggabungan lintas kanal untuk memangkas operasi perkalian-akumulasi, sedangkan blok SE memberi bobot adaptif pada kanal fitur yang sensitif terhadap lekukan mata atau mulut sebelum diringkas oleh GAP menuju kepala klasifikasi `Dropout(0,4)` dan `Linear(1280, 7)` (total 4,02 juta parameter).

Untuk memisahkan kontribusi arsitektur *backbone* dari teknik pengayaan prediksi saat pengujian, pada tahap evaluasi dilakukan percobaan ablasi terhadap komponen *Test-Time Augmentation* (`src/evaluate.py`). Pada kondisi dasar (*standar*), TTA dinonaktifkan sehingga prediksi diambil dari satu citra uji berukuran $224\times 224$. Pada kondisi perlakuan TTA (*dipertahankan*), model menerima lima tampilan deterministik dari setiap citra uji—citra asli, cerminan horizontal, rotasi $+5^\circ$, rotasi $-5^\circ$, serta pemotongan tengah (*center crop*) 90% yang dikembalikan ke ukuran $224\times 224$—kemudian vektor probabilitas *softmax* kelima tampilan dirata-ratakan sebelum penentuan kelas. Seluruh faktor pelatihan, pembagian data, dan bobot *checkpoint* dijaga tetap pada kedua kondisi tersebut.

### 2.4 Pelatihan dan pemilihan model

Seluruh eksperimen dijalankan menggunakan PyTorch 2.6.0 dengan akselerasi CUDA dan presisi campuran otomatis (*Automatic Mixed Precision*, AMP) pada GPU NVIDIA GeForce RTX 4050 Laptop. Untuk meredam kepercayaan berlebih (*overconfidence*) model terhadap derau anotasi bawaan FER2013, pelatihan meminimalkan fungsi kerugian *Cross-Entropy* dengan penghalusan label (*label smoothing*) yang dirumuskan sebagai:

$$\mathcal{L}_{\text{CE-LS}}(z, y) = -\sum_{c=1}^{C} \tilde{q}_c \log \left( \frac{\exp(z_c)}{\sum_{j=1}^{C} \exp(z_j)} \right), \quad \text{dengan } \tilde{q}_c = \begin{cases} 1 - \epsilon + \dfrac{\epsilon}{C}, & \text{jika } c = y \\[6pt] \dfrac{\epsilon}{C}, & \text{jika } c \neq y \end{cases}$$

di mana $C = 7$ menyatakan jumlah kelas emosi, $y \in \{1, \dots, C\}$ adalah indeks kelas acuan citra, $z = [z_1, \dots, z_C]^\top \in \mathbb{R}^C$ adalah vektor *logit* keluaran jaringan sebelum aktivasi *softmax*, $\tilde{q}_c$ adalah peluang target terhaluskan untuk kelas ke-$c$, dan $\epsilon = 0{,}05$ adalah konstanta *label smoothing*. Meskipun pipa kode (`src/train.py`) menyediakan opsi pembobotan kelas terpotong (`--use-class-weights`, batas atas `4,0`) dan opsi pengoptimasi SGD untuk ablasi lanjutan, pada rangkaian eksperimen utama yang dijalankan seluruh model menggunakan bobot kelas seragam (`1,0` pada setiap kelas) dan pengoptimasi `AdamW` agar perbandingan mencerminkan perbedaan murni antar-arsitektur tanpa pergeseran distribusi *prior* prediksi. Rincian pengaturan akhir disajikan pada Tabel 2.

**Tabel 2. Konfigurasi pelatihan dan variabel pembanding yang dijalankan**

| Komponen | Model pembanding (VGG-13) | Model usulan (ResNet-18 & EfficientNet-B0) |
|---|---|---|
| Arsitektur dan bobot awal | `vgg13` pra-latih ImageNet-1K (`VGG13_Weights.DEFAULT`), kepala FC akhir diganti `Linear(4096, 7)` | `resnet18` (`Dropout(0,5) + Linear(512, 7)`) dan `efficientnet_b0` (`Dropout(0,4) + Linear(1280, 7)`), pra-latih ImageNet-1K (`IMAGENET1K_V1`) |
| Fungsi kerugian | *Cross-Entropy* dengan *label smoothing* ($\mathcal{L}_{\text{CE-LS}}$) | *Cross-Entropy* dengan *label smoothing* ($\mathcal{L}_{\text{CE-LS}}$) |
| Bobot komponen tambahan | $\epsilon = 0{,}05$; bobot kelas seragam (`1,0`); *grad clip* $\ell_2 \le 1{,}0$ | $\epsilon = 0{,}05$; bobot kelas seragam (`1,0`); *grad clip* $\ell_2 \le 1{,}0$ |
| Ukuran *batch* dan *seed* | `batch_size = 64`, `seed = 42`, AMP aktif | `batch_size = 64`, `seed = 42`, AMP aktif |
| Optimisasi dan laju belajar | **Tahap 1:** `AdamW` (`lr = 1e-3`, `wd = 1e-4`), *backbone* beku.<br>**Tahap 2:** `AdamW` diferensial (`lr_backbone = 5e-5`, `lr_head = 3e-4`, `wd = 1e-4`) + `ReduceLROnPlateau` (`factor = 0,5`, `patience = 4`, `min_lr = 1e-6`) | **Tahap 1:** `AdamW` (`lr = 1e-3`, `wd = 1e-4`), *backbone* beku.<br>**Tahap 2:** `AdamW` diferensial — ResNet-18 (`lr_backbone = 1e-4`, `lr_head = 5e-4`), EfficientNet-B0 (`lr_backbone = 5e-5`, `lr_head = 3e-4`), `wd = 1e-4` + `ReduceLROnPlateau` (`factor = 0,5`, `patience = 4`, `min_lr = 1e-6`) |
| Batas *epoch* dan penghentian | Tahap 1: 3 *epoch*; Tahap 2: maks. 45 *epoch* (*early stopping* `patience = 8`) | Tahap 1: 3 *epoch*; Tahap 2: maks. 45 *epoch* (*early stopping* `patience = 8`) |
| Pemilihan bobot dan ambang | *Checkpoint* akurasi tertinggi pada `val`; keputusan `argmax` *softmax* | *Checkpoint* akurasi tertinggi pada `val`; keputusan `argmax` *softmax* |

Pemisahan peran ketiga kelompok data diterapkan secara ketat selama siklus eksperimen. Pembaruan gradien bobot jaringan semata-mata dihitung dari 25.120 citra latih. Pada setiap akhir *epoch*, skor kerugian dan akurasi dipantau pada 5.383 citra validasi untuk mengendalikan dua keputusan: penurunan laju belajar oleh `ReduceLROnPlateau` dan penyimpanan berkas *checkpoint* terbaik (`best_*.pt`) setiap kali akurasi validasi melampaui rekor sebelumnya. Karena klasifikasi bersifat multikelas eksklusif, penetapan kelas prediksi menggunakan aturan `argmax` atas distribusi probabilitas *softmax* tanpa penyetelan ambang probabilitas tambahan. Seluruh konfigurasi dan bobot model dikunci setelah pelatihan selesai sebelum dievaluasi pada 5.384 citra uji.

### 2.5 Metrik dan analisis

Metrik utama penelitian ini adalah **akurasi klasifikasi uji (%)**, yang dihitung per citra sebagai persentase citra uji yang kelas prediksinya sama dengan kelas acuan dari total $N_{\text{uji}} = 5.384$ citra. Karena distribusi kelas pada FER2013 sangat timpang—jumlah citra *happy* (1.349 citra uji) hampir 16,5 kali lipat citra *disgust* (82 citra uji)—digunakan dua metrik pendukung tingkat agregat serta metrik per kelas:

1. **Macro-F1 (%)**: rata-rata aritmetika tak-tertimbang dari skor $F_1$ pada seluruh tujuh kelas emosi, $\text{Macro-F1} = \frac{1}{7}\sum_{c=1}^{7} \frac{2 P_c R_c}{P_c + R_c}$, dengan $P_c$ dan $R_c$ berturut-turut menyatakan presisi dan *recall* kelas ke-$c$. Metrik ini memberi bobot setara bagi kelas minoritas dan mayoritas.
2. **Weighted-F1 (%)**: rata-rata skor $F_1$ ketujuh kelas yang ditimbang menurut jumlah sampel acuan (*support*) masing-masing kelas pada data uji.
3. **Skor F1, Presisi, dan *Recall* per kelas (%)**: digunakan untuk memetakan kelas emosi spesifik yang mengalami peningkatan atau penurunan kinerja.

Untuk mengukur beban komputasi, setiap model menerima masukan tensor berdimensi $1 \times 3 \times 224 \times 224$ dan menghasilkan vektor *logit* $1 \times 7$. Kompleksitas ruang diukur melalui total parameter jaringan (dalam juta parameter), sedangkan kompleksitas operasi diukur dalam **GFLOPs per citra** ($10^9$ operasi titik-mengambang per lintasan maju satu tampilan, dengan $\text{FLOPs} = 2 \times \text{MACs}$ pada seluruh lapisan `Conv2d` dan `Linear`; untuk inferensi TTA 5-tampilan, total operasi per citra adalah lima kali GFLOPs satu tampilan). Selain itu, dicatat pula latensi inferensi citra tunggal (`batch = 1`, rata-rata 100 iterasi sesudah 20 iterasi pemanasan) pada GPU yang sama. Selisih kinerja persentase antara model usulan ($b$) dan model pembanding ($a$) dinyatakan dalam **poin persentase** ($b - a$).

### 2.6 Pemilihan contoh dan interpretasi visual

Interpretasi perilaku model dilakukan melalui dua bentuk representasi visual yang dihasilkan secara otomatis dari seluruh kelompok data terkait (`src/evaluate.py`). Pertama, kurva dinamika pelatihan disusun dalam panel ganda berdampingan (kerugian di panel kiri, akurasi di panel kanan) sepanjang seluruh *epoch* pada data latih dan data validasi, dilengkapi garis vertikal putus-putus pada *epoch* $3{,}5$ untuk menandai batas transisi dari pembekuan *backbone* (Tahap 1) menuju *full fine-tuning* (Tahap 2). Kedua, pola salah klasifikasi antarkelas pada keseluruhan 5.384 citra uji divisualisasikan menggunakan matriks konfusi ternormalisasi baris (*row-normalized confusion matrix*), di mana setiap baris menyatakan kelas emosi acuan, setiap kolom menyatakan kelas prediksi, dan intensitas warna biru pada skala $[0{,}00;\ 1{,}00]$ merepresentasikan proporsi citra acuan kelas tersebut yang jatuh ke masing-masing kelas prediksi (sehingga elemen diagonal utama sama dengan nilai *recall* tiap kelas). Visualisasi lokalisasi fitur berbasis peta aktivasi kelas seperti Grad-CAM belum diterapkan pada ruang lingkup eksperimen ini.

---

## 3. Hasil

### 3.1 Hasil validasi dan pemilihan konfigurasi

Dari tiga konfigurasi arsitektur yang dijadwalkan (`VGG-13`, `ResNet-18`, dan `EfficientNet-B0`), ketiganya selesai dilatih penuh selama 48 *epoch* (3 *epoch* Tahap 1 diikuti 45 *epoch* Tahap 2) tanpa terhenti dini oleh aturan *early stopping*, karena akurasi validasi masih mencatat kenaikan bertahap dalam rentang kesabaran 8 *epoch* setelah pemangkasan laju belajar oleh penjadwal `ReduceLROnPlateau`. Perkembangan *loss* dan akurasi pada data latih (25.120 citra) serta data validasi (5.383 citra) untuk ketiga model ditampilkan pada Gambar 2.

![Kurva pelatihan ResNet-18](outputs/training_curves_resnet18.png)
![Kurva pelatihan EfficientNet-B0](outputs/training_curves_efficientnet_b0.png)
![Kurva pelatihan VGG-13](outputs/training_curves_vgg13.png)

*Gambar 2. Perkembangan fungsi kerugian (kiri) dan akurasi (kanan) pada data latih dan data validasi sepanjang 48 epoch untuk ResNet-18 (atas), EfficientNet-B0 (tengah), dan VGG-13 (bawah) dengan aturan prediksi `argmax` softmax. Garis putus-putus vertikal menandai peralihan dari Tahap 1 (head warm-up) ke Tahap 2 (full fine-tuning).*

Berdasarkan Gambar 2, selama Tahap 1 (*epoch* 1–3 ketika *backbone* dibekukan), akurasi validasi ketiga model masih tertahan di rentang 36%–42%, yang mengonfirmasi bahwa fitur konvolusi generik ImageNet-1K belum mampu memisahkan ekspresi wajah tanpa adaptasi bobot *backbone*. Begitu seluruh lapisan dibuka pada awal Tahap 2 (*epoch* 4), akurasi validasi melonjak lebih dari 20 poin persentase dalam enam *epoch* pertama dan melampaui 66% pada *epoch* ke-10. Kerugian validasi mencapai titik terendah pada rentang *epoch* 10–16 (sekitar 1,02–1,04), kemudian merangkak naik perlahan ke kisaran 1,18–1,23 seiring penurunan kerugian latih hingga 0,32–0,46 (akurasi latih akhir mencapai ~98% pada ResNet-18, ~95% pada VGG-13, dan ~93% pada EfficientNet-B0). Meskipun selisih kerugian mengindikasikan mulai terjadinya penghafalan pada sampel latih yang berderau, pemotongan laju belajar oleh `ReduceLROnPlateau`—yang terlihat jelas dari tekukan penurunan tajam *train loss* sekitar *epoch* 26 pada ResNet-18 dan *epoch* 36 pada VGG-13—menstabilkan konvergensi sehingga akurasi validasi tetap mencapai puncaknya di paruh akhir pelatihan, yakni sebesar `70,74%` (*val loss* `1,1719`) pada ResNet-18 sekitar *epoch* 46, `70,15%` (*val loss* `1,1688`) pada EfficientNet-B0 sekitar *epoch* 40, dan `69,16%` (*val loss* `1,2424`) pada VGG-13 sekitar *epoch* 45. Bobot *checkpoint* pada masing-masing puncak akurasi validasi tersebut dipilih sebagai model akhir untuk menjawab pertanyaan penelitian pada data uji.

### 3.2 Hasil pengujian

Pengujian akhir dilakukan pada **5.384 citra uji** dengan aturan keputusan kelas `argmax` atas probabilitas *softmax*, baik untuk inferensi standar satu tampilan maupun inferensi TTA lima tampilan. Perbandingan lengkap kinerja kedua model usulan terhadap model pembanding VGG-13 disajikan pada Tabel 3.

**Tabel 3. Kinerja model pembanding (VGG-13) dan model usulan (ResNet-18 serta EfficientNet-B0) pada 5.384 citra uji**

| Metrik | Pembanding: VGG-13 | Usulan 1: ResNet-18 | Selisih (ResNet-18 − VGG-13) | Usulan 2: EfficientNet-B0 | Selisih (EffNet-B0 − VGG-13) |
|---|---:|---:|---:|---:|---:|
| **Inferensi Standar (1-tampilan)** | | | | | |
| Akurasi uji (%) | 67,98 | 69,87 | +1,89 | **69,99** | **+2,01** |
| Macro-F1 (%) | 66,20 | **68,47** | **+2,27** | 67,79 | +1,59 |
| Weighted-F1 (%) | 67,86 | 69,82 | +1,96 | **69,84** | **+1,98** |
| **Inferensi TTA (5-tampilan)** | | | | | |
| Akurasi uji TTA (%) | 69,58 | **70,82** | **+1,24** | 70,47 | +0,89 |
| Macro-F1 TTA (%) | 67,93 | **69,20** | **+1,27** | 68,46 | +0,53 |
| Weighted-F1 TTA (%) | 69,47 | **70,76** | **+1,29** | 70,37 | +0,90 |
| F1 *angry* TTA (%) ($n=743$) | 61,41 | 62,85 | +1,44 | **63,54** | **+2,13** |
| F1 *disgust* TTA (%) ($n=82$) | 67,19 | **68,57** | **+1,38** | 64,47 | −2,72 |
| F1 *fear* TTA (%) ($n=768$) | 54,92 | 55,62 | +0,70 | **57,53** | **+2,61** |
| F1 *happy* TTA (%) ($n=1.349$) | 87,92 | **89,13** | **+1,21** | 87,68 | −0,24 |
| F1 *neutral* TTA (%) ($n=930$) | 65,78 | **67,89** | **+2,11** | 67,18 | +1,40 |
| F1 *sad* TTA (%) ($n=912$) | 57,58 | **58,83** | **+1,25** | 58,14 | +0,56 |
| F1 *surprise* TTA (%) ($n=600$) | 80,71 | **81,47** | **+0,76** | 80,67 | −0,04 |
| **Kompleksitas & Komputasi** | | | | | |
| Jumlah parameter (juta) | 128,98 | 11,18 | −117,80 | **4,02** | **−124,96** |
| GFLOPs per citra (1-tampilan) | 22,61 | 3,63 | −18,98 | **0,77** | **−21,84** |
| GFLOPs per citra (TTA 5-tampilan) | 113,05 | 18,14 | −94,91 | **3,85** | **−109,20** |

*Catatan: Selisih skor persentase dinyatakan dalam poin persentase (pp). Selisih parameter dan operasi masing-masing mengikuti satuan juta parameter dan GFLOPs.*

Tiga temuan utama menonjol pada Tabel 3. Pertama, kedua model usulan secara konsisten mengungguli VGG-13 baik tanpa maupun dengan TTA: pada inferensi standar, akurasi uji meningkat sebesar `+2,01` poin persentase pada EfficientNet-B0 (dari `67,98%` menjadi `69,99%`) dan `+1,89` poin persentase pada ResNet-18 (`69,87%`), sedangkan pada inferensi TTA 5-tampilan ResNet-18 meraih akurasi tertinggi sebesar `70,82%` (`+1,24` poin persentase di atas VGG-13) sekaligus meningkatkan seluruh tujuh skor F1 per kelas emosi dibandingkan VGG-13. Kedua, keunggulan pada kelas emosi negatif yang paling sulit (*fear* dan *angry*) paling menonjol pada EfficientNet-B0 dengan kenaikan F1 TTA masing-masing sebesar `+2,61` dan `+2,13` poin persentase, meskipun skor F1 pada kelas sangat minoritas *disgust* turun `2,72` poin persentase akibat presisi yang lebih rendah (`70,00%` dibanding `93,48%` pada VGG-13 dan `82,76%` pada ResNet-18) kendati *recall*-nya justru lebih tinggi (`59,76%` dibanding `52,44%` pada VGG-13). Ketiga, peningkatan akurasi tersebut dicapai dengan penghematan komputasi yang sangat besar: beban operasi satu tampilan turun dari `22,61` GFLOPs pada VGG-13 menjadi `3,63` GFLOPs pada ResNet-18 (penurunan relatif `83,95%`) dan `0,77` GFLOPs pada EfficientNet-B0 (penurunan relatif `96,59%`), sehingga bahkan inferensi TTA 5-tampilan pada EfficientNet-B0 (`3,85` GFLOPs) masih hampir enam kali lebih ringan daripada satu tampilan tunggal VGG-13.

### 3.3 Ablasi dan temuan visual

Percobaan ablasi dilakukan dengan mengubah satu komponen saja pada tahap pengujian, yakni mengaktifkan atau menonaktifkan TTA 5-tampilan pada 5.384 citra uji yang sama menggunakan aturan prediksi `argmax` rata-rata probabilitas *softmax*. Penambahan TTA meningkatkan akurasi uji pada ketiga arsitektur, tetapi dengan besar kenaikan yang berbeda: VGG-13 meningkat `+1,60` poin persentase (`67,98%` $\to$ `69,58%`; Macro-F1 naik `+1,73` poin persentase), ResNet-18 meningkat `+0,95` poin persentase (`69,87%` $\to$ `70,82%`; Macro-F1 naik `+0,73` poin persentase), dan EfficientNet-B0 meningkat `+0,48` poin persentase (`69,99%` $\to$ `70,47%`; Macro-F1 naik `+0,67` poin persentase). Pergeseran ini mengubah peringkat antarkedua model usulan: EfficientNet-B0 unggul tipis sebesar `0,12` poin persentase atas ResNet-18 ketika dievaluasi pada satu tampilan tunggal, namun ResNet-18 melampaui EfficientNet-B0 sebesar `0,35` poin persentase ketika kelima tampilan digabungkan.

![Matriks konfusi ResNet-18 TTA](outputs/confusion_matrix_resnet18_tta.png)
![Matriks konfusi EfficientNet-B0 TTA](outputs/confusion_matrix_efficientnet_b0_tta.png)
![Matriks konfusi VGG-13 TTA](outputs/confusion_matrix_vgg13_tta.png)

*Gambar 3. Matriks konfusi ternormalisasi baris pada 5.384 citra uji dengan TTA 5-tampilan untuk ResNet-18 (atas), EfficientNet-B0 (tengah), dan VGG-13 (bawah). Versi standar tanpa TTA tersedia pada `outputs/confusion_matrix_*_std.png`.*

Pemeriksaan visual pada matriks konfusi Gambar 3 memperlihatkan pola keberhasilan dan kegagalan lintas kelas yang konsisten. Pada ketiganya, ekspresi dengan deformasi geometris wajah paling kontras—yakni *happy* (senyum lebar) dan *surprise* (mulut serta mata terbuka lebar)—mencapai proporsi prediksi benar tertinggi, masing-masing sebesar `0,88–0,89` dan `0,80–0,81` pada mode TTA. Sebaliknya, tiga sumber kesalahan terbesar terletak pada kelompok emosi negatif dan netral:
1. **Kebocoran kelas *disgust* ke *angry***: Pada VGG-13 (TTA), `26%` citra acuan *disgust* terprediksi sebagai *angry* dan `15%` sebagai *sad*, sehingga hanya `52%` yang dikenali benar. ResNet-18 dan EfficientNet-B0 menekan kebocoran ke *angry*–*sad* tersebut sehingga proporsi prediksi benar *disgust* naik menjadi `59%` dan `60%`.
2. **Tumpang-tindih *fear* dengan *sad* dan *angry***: Kelas *fear* merupakan kelas tersulit di seluruh model; VGG-13 hanya mengenali `49%` citra *fear* dengan benar karena `21%` salah diklasifikasikan sebagai *sad* dan `10%` sebagai *angry*. ResNet-18 menaikkan pengenalan benar *fear* menjadi `52%`, sedangkan EfficientNet-B0 mencapai `55%` dengan menekan salah prediksi ke *angry* menjadi `8%` dan ke *neutral* menjadi `7%`.
3. **Ambiguitas *sad* terhadap *neutral***: Antara `15%` (ResNet-18) hingga `18%` (VGG-13 dan EfficientNet-B0) citra berlabel *sad* salah diprediksi sebagai ekspresi *neutral*, serta `11%–13%` citra *neutral* terprediksi sebaliknya sebagai *sad*, menunjukkan bahwa ekspresi sedih berintensitas rendah pada resolusi $48\times 48$ sangat menyerupai wajah netral tanpa gerakan otot mencolok.

---

## 4. Pembahasan

### 4.1 Makna temuan utama

Hasil eksperimen menunjukkan bahwa pendekatan *transfer learning* dua tahap pada arsitektur modern yang ringkas (ResNet-18 dan EfficientNet-B0) mampu melampaui akurasi klasifikasi maupun keseimbangan antarkelas (Macro-F1) dari arsitektur klasik berkapasitas besar (VGG-13) pada dataset FER2013 sekaligus menghemat lebih dari 83%–96% operasi komputasi. Bukti terpenting terlihat pada kemampuan ResNet-18 mencapai akurasi `70,82%` dan Macro-F1 `69,20%` (unggul `+1,24` dan `+1,27` poin persentase atas VGG-13 pada TTA) hanya dengan `11,18` juta parameter, serta kemampuan EfficientNet-B0 meraih akurasi satu tampilan tertinggi (`69,99%`) hanya dengan `4,02` juta parameter dan `0,77` GFLOPs. Secara mekanistis, lonjakan akurasi validasi dari $\le 42\%$ pada Tahap 1 menjadi $> 70\%$ pada Tahap 2 membuktikan melalui pengukuran langsung bahwa pembekuan *backbone* pra-latih ImageNet tidak cukup untuk mengenali emosi wajah skala keabuan; pembaruan seluruh filter konvolusi dengan laju belajar *backbone* lima hingga enam kali lebih kecil daripada kepala klasifikasi diperlukan agar detektor tepi tingkat rendah beradaptasi terhadap tekstur wajah yang diperbesar dari $48\times 48$ piksel tanpa merusak representasi awal. Selain itu, penggantian tiga lapisan *fully connected* besar milik VGG-13 dengan *Global Average Pooling* dan sambungan residual pada ResNet-18 membatasi kapasitas penghafalan derau sambil meningkatkan sensitivitas terhadap kelas sulit seperti *disgust* dan *neutral*.

Di samping temuan yang didukung pengukuran langsung tersebut, terdapat dua fenomena yang penjelasannya masih bersifat dugaan dan memerlukan pengujian lanjutan. Pertama, fakta bahwa EfficientNet-B0 memperoleh tambahan akurasi TTA paling kecil (`+0,48` poin persentase dibanding `+1,60` poin persentase pada VGG-13) diduga terjadi karena penimbangan kanal adaptif pada modul *Squeeze-and-Excitation* sudah menghasilkan representasi satu tampilan yang lebih invarian terhadap pergeseran rotasi kecil. Untuk menguji dugaan ini diperlukan ablasi yang mengaktifkan masing-masing dari lima transformasi TTA satu per satu serta menonaktifkan modul SE. Kedua, pada pengukuran waktu dinding inferensi citra tunggal (`batch = 1`) di GPU laptop, VGG-13 justru mencatat latensi `6,83` ms per citra, lebih singkat dibandingkan ResNet-18 (`26,03` ms) dan EfficientNet-B0 (`50,70` ms) walaupun GFLOPs VGG-13 hampir 30 kali lebih besar daripada EfficientNet-B0. Hal ini kemungkinan besar disebabkan oleh *overhead* peluncuran banyak kernel CUDA berurutan (*kernel launch bound*) pada konvolusi *depthwise* dan cabang SE yang dalam tetapi berlebar komputasi kecil saat ukuran *batch* bernilai satu, sedangkan konvolusi rapat berukuran besar pada VGG-13 memaksimalkan paralelisme GPU dalam sedikit pemanggilan kernel. Pengujian kurva *throughput* pada variasi ukuran *batch* (`1` hingga `128`) serta inferensi pada CPU atau mesin *edge* terkompilasi (ONNX/TensorRT) diperlukan untuk memverifikasi batas efisiensi waktu nyata tersebut.

### 4.2 Hubungan dengan penelitian terdahulu dan keterbatasan

Temuan penelitian ini sejalan dengan studi Pecoraro dkk. [6] serta Pham dkk. [5] dalam hal keunggulan keluarga ResNet pra-latih ImageNet atas keluarga VGG pada FER2013, sekaligus memperjelas posisi klaim Khaireddin dan Chen [3] serta Pramerdorfer dan Kampel [2]. Pada kedua studi terdahulu yang melatih jaringan dari awal tanpa prapelatihan eksternal [2], [3], VGG mengungguli ResNet dan mencapai akurasi 72,70%–73,28%. Sebaliknya, ketika prapelatihan ImageNet-1K diterapkan di bawah protokol dua tahap yang seragam pada penelitian ini, ResNet-18 berbalik mengungguli VGG-13 sebesar `1,24–1,89` poin persentase, sementara EfficientNet-B0 (`69,99%` standar; `70,47%` TTA) melampaui akurasi EfficientNet-B2 dua tahap yang dilaporkan Naik dkk. [7] (`68,78%` dengan pelatihan 10 *epoch*) serta melampaui ResNet-50 hasil *fine-tuning* satu tahap pada studi Barkah dan 'Uyun [8] (`64,89%`). Selisih angka akurasi absolut sekitar 2,4 poin persentase di bawah rekor VGG dari awal milik Khaireddin dan Chen [3] (`73,28%`) dapat dijelaskan oleh tiga perbedaan kondisi pengujian: (1) penelitian ini memakai pembagian berstrata 70/15/15 dengan 25.120 citra latih dan 5.384 citra uji tanpa pernah menggabungkan data validasi ke data latih, sedangkan Khaireddin dan Chen melatih model akhir pada gabungan `train + val` (32.298 citra, ~28,6% lebih banyak sampel latih) dan menguji pada 3.589 citra *PrivateTest*; (2) anggaran pelatihan di sini dibatasi 48 *epoch* menggunakan `AdamW` dibandingkan 350 *epoch* menggunakan `SGD + Nesterov` dan *ten-crop* 10-tampilan; serta (3) interpolasi citra $48\times 48$ ke $224\times 224$ memperhalus gradien piksel tajam dibandingkan jaringan yang dirancang khusus pada ukuran $40\times 40$ piksel.

Penelitian ini memiliki tiga keterbatasan yang membatasi jangkauan generalisasinya:
1. **Pengulangan eksperimen tunggal**: Setiap konfigurasi dilatih satu kali pada `seed = 42`, sehingga selisih tipis antarkedua model usulan (`0,12` poin persentase tanpa TTA dan `0,35` poin persentase dengan TTA antara ResNet-18 dan EfficientNet-B0) belum dapat dinyatakan sebagai perbedaan yang signifikan secara statistik, meskipun selisih keduanya terhadap VGG-13 konsisten di semua metrik agregat.
2. **Penanganan ketimpangan kelas dan pengoptimasi alternatif**: Kelas *fear* dan *sad* masih memiliki *recall* di bawah 61% karena kemiripan fitur visual dan ketimpangan distribusi data, sementara pembobotan kelas terpotong (`class_weights`) serta pengoptimasi `SGD + Nesterov` belum diuji dalam matriks ablasi terpisah.
3. **Ketiadaan stratifikasi kondisi visual**: Dataset uji belum dikelompokkan menurut tingkat oklusi wajah, sudut rotasi kepala, atau tingkat kontras pencahayaan, sehingga simpulan penelitian ini dibatasi pada klasifikasi potongan wajah statis beresolusi rendah dengan distribusi kondisi serupa FER2013.

---

## 5. Kesimpulan

Pendekatan *transfer learning* dua tahap menggunakan arsitektur ResNet-18 dan EfficientNet-B0 terbukti mampu melampaui akurasi klasifikasi dan Macro-F1 dari model pembanding VGG-13 pada dataset FER2013 dengan pengurangan jumlah parameter lebih dari 91% serta penghematan operasi komputasi hingga 96,59%. Pada 5.384 citra uji, ResNet-18 dengan TTA lima tampilan memberikan kinerja keseluruhan terbaik sebesar `70,82%` (Macro-F1 `69,20%`, `3,63` GFLOPs per tampilan), sedangkan EfficientNet-B0 memberikan rasio akurasi terhadap biaya operasi tertinggi (`69,99%` tanpa TTA pada `0,77` GFLOPs dan `70,47%` dengan TTA pada `3,85` GFLOPs), yang berimplikasi bahwa arsitektur berat bergaya VGG tidak lagi diperlukan ketika fitur pra-latih diadaptasikan melalui pemanasan kepala klasifikasi dan *fine-tuning* berlaju belajar diferensial. Sebagai langkah lanjutan untuk menjawab keterbatasan penelitian ini, pengujian berikutnya perlu menyertakan pengulangan multi-*seed* pada pembagian resmi ICML untuk menguji signifikansi selisih tipis antara ResNet-18 dan EfficientNet-B0, menguji ablasi pembobotan kelas terpotong beserta pengoptimasi `SGD + Nesterov` guna mengangkat *recall* kelas *fear* dan *disgust*, serta menambahkan analisis Grad-CAM dan pengukuran *throughput* lintas ukuran *batch* pada perangkat *edge*.

---

## Pernyataan tambahan jika diperlukan

Dataset FER2013 yang digunakan dalam penelitian ini tersedia secara terbuka untuk keperluan akademik melalui repositori Kaggle (`msambare/fer2013`). Seluruh kode sumber pengunduhan data (`download_data.py`), prapemrosesan (`src/dataset.py`), pelatihan dua tahap (`src/train.py`), evaluasi beserta perhitungan TTA (`src/evaluate.py`), serta laporan metrik per kelas (`outputs/classification_report_*.csv`) tersimpan di repositori kerja proyek dan dapat direproduksi menggunakan `seed = 42`. Penulis menyatakan tidak terdapat konflik kepentingan maupun pendanaan eksternal dalam penelitian ini.

---

## Daftar pustaka

[1] I. J. Goodfellow *et al.*, “Challenges in representation learning: A report on three machine learning contests,” *Neural Networks*, vol. 64, hlm. 59–63, 2015, doi: 10.1016/j.neunet.2014.09.005.

[2] C. Pramerdorfer dan M. Kampel, “Facial expression recognition using convolutional neural networks: State of the art,” *arXiv preprint arXiv:1612.02903*, 2016, doi: 10.48550/arXiv.1612.02903.

[3] Y. Khaireddin dan Z. Chen, “Facial emotion recognition: State of the art performance on FER2013,” *arXiv preprint arXiv:2105.03588*, 2021, doi: 10.48550/arXiv.2105.03588.

[4] A. Khanzada, C. Bai, dan F. T. Celepcikay, “Facial expression recognition with deep learning,” *arXiv preprint arXiv:2004.11823*, 2020, doi: 10.48550/arXiv.2004.11823.

[5] L. Pham, T. H. Vu, dan T. A. Tran, “Facial expression recognition using residual masking network,” dalam *Proc. 25th International Conference on Pattern Recognition (ICPR)*, Milan, Italia, 2021, hlm. 4513–4519, doi: 10.1109/ICPR48806.2021.9411919.

[6] R. Pecoraro, V. Basile, dan V. Bono, “Local multi-head channel self-attention for facial expression recognition,” *Information*, vol. 13, no. 9, art. 419, 2022, doi: 10.3390/info13090419.

[7] S. Naik, S. Bagayatkar, dan P. Singh, “Facial emotion recognition on FER-2013 using an EfficientNetB2-based approach,” *arXiv preprint arXiv:2601.18228*, 2026, doi: 10.48550/arXiv.2601.18228.

[8] N. M. Barkah dan S. 'Uyun, “Optimization of transfer learning for facial emotion classification on the FER-2013 dataset,” *International Journal of Electrical and Computer Engineering (IJECE)*, vol. 14, 2024.
