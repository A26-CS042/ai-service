# AI Microservice - JB Laundry POS

Layanan mikroservis inferensi kecerdasan buatan (Artificial Intelligence) berbasis **FastAPI**, **Scikit-Learn/NLP**, dan **Model Generatif LLM** untuk mendigitalkan sistem operasional dan kasir mitra UMKM **JB Laundry**.

Repositori ini dikembangkan oleh tim AI pada Program **Asah 2026 led by Dicoding supported by GoTo** (ID Tim: **A26-CS042**).

---

## Status Pengembangan Repositori
* **Fase Saat Ini:** Cycle 1 (18 – 25 November 2026) - Inisialisasi Skeleton Microservice & Kontrak Antarmuka.
* **Tiket Referensi:** [CS042-10: Setup Microservice FastAPI, Kontrak OpenAPI, & Kerangka README](https://linear.app/factiven/issue/CS042-10/ae-devano-setup-microservice-fastapi-kontrak-openapi-and-kerangka).
* **Catatan Status:** Berkas `README.md` ini berfungsi sebagai kerangka hidup (living document). Bagian metrik evaluasi model dan tautan unduh bobot model akan diperbarui secara bertahap seiring berjalannya siklus pelatihan di Cycle 2 hingga Cycle 4.

---

## Daftar Isi
1. [Permasalahan dan Sasaran Pengguna](#1-permasalahan-dan-sasaran-pengguna)
2. [Arsitektur Solusi dan Peta Model AI](#2-arsitektur-solusi-dan-peta-model-ai)
3. [Sumber Dataset, Pustaka, dan Model](#3-sumber-dataset-pustaka-dan-model)
4. [Tahapan Pra-pemrosesan Data (Preprocessing)](#4-tahapan-pra-pemrosesan-data-preprocessing)
5. [Rencana Eksperimen dan Perbandingan Model](#5-rencana-eksperimen-dan-perbandingan-model)
6. [Fitur Generatif AI dan Sistem Pendukung](#6-fitur-generatif-ai-dan-sistem-pendukung)
7. [Spesifikasi Kontrak REST API dan Endpoint](#7-spesifikasi-kontrak-rest-api-dan-endpoint)
8. [Rencana Pengujian Batasan Konteks (Out-of-Domain Guardrail)](#8-rencana-pengujian-batasan-konteks-out-of-domain-guardrail)
9. [Panduan Instalasi dan Menjalankan Aplikasi](#9-panduan-instalasi-dan-menjalankan-aplikasi)
10. [Tautan Unduh Model Terlatih (Google Drive)](#10-tautan-unduh-model-terlatih-google-drive)

---

## 1. Permasalahan dan Sasaran Pengguna

### A. Siapa Pengguna Sasarannya?
Pengguna sasaran dari sistem ini adalah **pemilik usaha (Bapak Mujahidin)** dan **staf kasir operasional** pada outlet JB Laundry yang berlokasi di Duren Sawit, Jakarta Timur.

### B. Bagaimana Masalah Tersebut Ditangani Sebelum Ada Solusi?
* **Volume Pesanan Digital:** Sekitar 40% dari total transaksi JB Laundry masuk melalui pesan teks WhatsApp (layanan antar-jemput cucian).
* **Proses Manual:** Staf kasir membaca pesan masuk di ponsel secara bergantian, lalu menuliskan rincian pesanan (nama pelanggan, alamat penjemputan, perkiraan berat pakaian, dan paket layanan yang dipilih) secara manual menggunakan pena di buku nota kertas fisik.
* **Kendala yang Terjadi:**
  * Penulisan nota kertas memakan waktu 3 hingga 5 menit per pesan, menyebabkan antrean pencatatan menumpuk saat outlet fisik sedang ramai.
  * Sering terjadi kesalahan pembacaan tulisan tangan atau kekeliruan dalam menghitung total tagihan sesuai tarif resmi.
  * Pencatatan kas masuk harian menjadi terlambat dan menyita waktu 30 hingga 60 menit setiap sore hanya untuk merekapitulasi buku kas.

### C. Solusi yang Dihadirkan:
Microservice AI ini menyediakan endpoint otomatisasi:
1. **Klasifikasi Intensi:** Memilah otomatis maksud pesan pelanggan (Pemesanan, Tanya Status, Tanya Tarif, atau Keluhan).
2. **Ekstraksi Informasi Pesanan (NER):** Mengonversi teks chat bebas menjadi format JSON terstruktur untuk mengisi formulir kasir (autofill) secara instan.
3. **Prediksi Waktu Selesai (Turnaround Time):** Mengestimasi jam dan tanggal cucian selesai berdasarkan beban antrean dan bobot cucian.

---

## 2. Arsitektur Solusi dan Peta Model AI

Sesuai ketentuan teknis Capstone Asah 2026, solusi AI dibangun dengan memisahkan model klasifikasi utama yang dilatih sendiri oleh tim dari fitur generatif berbasis API dan model kolaborasi Data Science.

### Alur Pemrosesan Solusi End-to-End

1. **Penerimaan Pesanan Pelanggan:**
   Pelanggan mengirim pesan teks pemesanan atau pertanyaan ke kanal WhatsApp operasional JB Laundry.
2. **Pencatatan Melalui Antarmuka Kasir:**
   Staf kasir menyalin teks chat tersebut ke formulir parser pada antarmuka Web POS (React/Vite).
3. **Penerusan melalui Backend Gateway:**
   Web POS memanggil endpoint internal Backend Gateway (Express.js), yang kemudian meneruskan teks ke AI Microservice (FastAPI) melalui endpoint `POST /api/v1/parse-chat`.
4. **Tahapan Inferensi Microservice AI:**
   * **Preprocessing:** Teks chat dinormalisasi melalui pembersihan karakter, konversi singkatan slang percakapan, dan ekstraksi angka/bobot desimal (`preprocessor.py`).
   * **Klasifikasi Intensi:** Model klasifikasi mandiri memetakan maksud pesan ke salah satu dari 4 intensi utama (`PEMESANAN`, `TANYA_STATUS`, `TANYA_TARIF`, `KELUHAN`) atau `OUT_OF_DOMAIN`.
   * **Ekstraksi Entitas Pesanan (NER):** Jika pesan terdeteksi sebagai `PEMESANAN`, modul LLM mengekstrak entitas kunci (nama pelanggan, kode paket layanan, estimasi berat, dan alamat penjemputan) ke skema JSON tervalidasi. Jika API eksternal bermasalah, parser regex otomatis aktif sebagai *fallback*.
5. **Autofill Formulir Kasir:**
   Hasil ekstraksi berformat JSON dikembalikan ke Backend Gateway dan diteruskan ke Web POS untuk mengisi kolom formulir kasir secara otomatis (*autofill*). Staf kasir hanya perlu memeriksa dan memverifikasi data sebelum menyimpan transaksi.
6. **Prediksi Waktu Pengerjaan (Kolaborasi Data Science):**
   Sistem memanggil endpoint `POST /api/v1/predict-turnaround` yang menjalankan model regresi Data Science (`turnaround_model.joblib`) untuk mencantumkan estimasi jam dan tanggal cucian selesai pada nota digital pelanggan.

### A. Pola Arsitektur Backend Gateway
Microservice AI tidak terpapar langsung ke internet publik maupun peramban (*browser*) pengguna. Sistem menggunakan pola **Backend Gateway**:
1. Staf kasir menerima pesan WhatsApp dari pelanggan, lalu menyalin teks pesan ke formulir kasir pada antarmuka Web POS (React).
2. Web POS memanggil Backend Gateway (Express.js) melalui endpoint internal `/api/v1/ai/parse-whatsapp`.
3. Backend Gateway meneruskan permintaan secara terautentikasi ke AI Microservice (FastAPI) pada endpoint `POST /api/v1/parse-chat`.
4. AI Microservice memproses teks secara *stateless* dan mengembalikan respon JSON terstruktur untuk mengisi formulir kasir secara otomatis (*autofill*).

### B. Model Utama yang Dibangun Sendiri (Main Quest)
* **Model Klasifikasi Intensi (Intent Classifier):**
  * Dibangun dan dilatih mandiri oleh tim AI menggunakan korpus percakapan WhatsApp bahasa Indonesia sehari-hari.
  * Membandingkan dua pendekatan: baseline Machine Learning (TF-IDF + Logistic Regression / SVM) melawan Deep Learning (Fine-Tuned IndoBERT).
  * **Peta 4 Kelas Intensi Utama + Guardrail:**
    1. `PEMESANAN`: Pelanggan memesan cucian baru atau meminta penjemputan pakaian. Alur diarahkan ke modul ekstraksi entitas LLM.
    2. `TANYA_STATUS`: Pelanggan menanyakan progres pengerjaan cucian. Menghasilkan respon status query untuk lookup ID transaksi di sistem POS.
    3. `TANYA_TARIF`: Pelanggan menanyakan informasi harga, jenis paket, atau jam buka. Diarahkan ke modul RAG FAQ katalog pada Cycle 2.
    4. `KELUHAN`: Pelanggan menyampaikan keluhan (pakaian tertukar, luntur, atau hilang). Diberi penanda khusus untuk eskalasi prioritas ke staf outlet.
    5. `OUT_OF_DOMAIN`: Pesan di luar konteks laundry yang ditolak secara sopan oleh modul guardrail.

### C. Fitur Tambahan Generatif AI (Main Quest Butir 5)
* **Ekstraksi Entitas Pesanan Terstruktur (LLM Entity Extractor):**
  * Hanya dipanggil jika intensi terklasifikasi sebagai `PEMESANAN`.
  * Menggunakan model LLM dengan teknik *few-shot structured prompt* untuk mengekstrak entitas spesifik: `customer_name`, `service_code`, `estimated_weight_kg`, dan `pickup_address` ke skema Pydantic `ExtractedEntities`.
  * Dilengkapi mekanisme *fallback* parser regex lokal jika layanan API LLM mengalami kendala kuota atau latensi jaringan.
* **Generator Draf Pesan Balasan WhatsApp (`POST /api/v1/draft-message`):**
  * Mengonversi rincian nota transaksi yang telah divalidasi kasir menjadi draf pesan WhatsApp yang ramah dan siap dikirim via tautan `wa.me`.

### D. Model Kolaborasi Data Science & AI (Turnaround Time Estimator - CS042-14)
* **Penyediaan Data & Rekayasa Fitur oleh Tim DS (CS042-41):**
  * Tim Data Science mendigitalkan buku kas nota JB Laundry, menyusun Kamus Data (*Data Dictionary*), merekayasa fitur prediktor (`weight_kg`, `service_code`, `queue_active_orders`, target `turnaround_hours`), dan membagi dataset (split 80:20) tanpa kebocoran data.
* **Pengembangan Model & Preprocessing oleh Tim AI (CS042-59, CS042-42, CS042-43):**
  * Tim AI membangun pipeline preprocessing (One-Hot Encoding, scaling numerik) dan memeriksa keseimbangan jumlah data antarkelas pada dataset DS (sebaran paket `CKR`, `CKE`, `CKK` serta kategori durasi).
  * Tim AI melatih dan membandingkan minimal 2 model regresi Machine Learning (*Random Forest Regressor* vs *Gradient Boosting / XGBoost*) dengan target akurasi **MAE < 4 jam**.
  * Model terbaik diekspor ke `app/models/weights/turnaround_model.joblib` dan di-serve pada endpoint `POST /api/v1/predict-turnaround`.
* **Nilai Tambah & Integrasi:**
  * Microservice AI bertindak sebagai *serving container* terpadu untuk inferensi cerdas yang diakses oleh Express Backend Gateway dan Web POS kasir.

---

## 3. Sumber Dataset, Pustaka, dan Model

Seluruh sumber daya yang digunakan dalam pengembangan dicatat secara transparan:

| Komponen | Nama Sumber Daya | Sumber / Tautan | Status / Keterangan |
|---|---|---|---|
| **Dataset Korpus Chat** | 200+ Korpus Percakapan WhatsApp Sintetis | Internal Tim A26-CS042 (`data/raw/`) | Sedang disusun di Cycle 1 (Zero PII Policy) |
| **Dataset Transaksi Laundry** | Data Historis Nota Transaksi & Antrean JB Laundry | Disediakan oleh Tim Data Science (`CS042-41`) | Handover akhir Cycle 1 (`data/raw/laundry_turnaround_dataset.csv`) |
| **Katalog Layanan** | Daftar Tarif Resmi JB Laundry Sept 2026 | Data Primer Mitra UMKM | Tersedia dengan izin pemilik usaha |
| **Pustaka Web API** | FastAPI & Uvicorn | https://fastapi.tiangolo.com/ | Terpasang (MIT License) |
| **Pustaka Machine Learning** | Scikit-Learn & Joblib | https://scikit-learn.org/ | Terpasang (BSD License) |
| **Pustaka Validasi Data** | Pydantic v2 | https://docs.pydantic.dev/ | Terpasang (MIT License) |
| **Model Pretrained DL** | IndoBERT (`indobert-base-p1`) | Indo4B / Hugging Face Hub | Kandidat Model Deep Learning |
| **Model Generatif LLM** | DeepSeek-V3 / Groq / Gemini Flash | Provider API Resmi | API Proprietary (Format OpenAI-Compatible) |
| **Vector Database** | ChromaDB / FAISS | https://www.trychroma.com/ | Direncanakan pada Cycle 2 (Apache 2.0) |

---

## 4. Tahapan Pra-pemrosesan Data (Preprocessing)

### A. Preprocessing Korpus Teks WhatsApp (`app/services/preprocessor.py`)
Tahapan pembersihan data teks diimplementasikan dalam modul `app/services/preprocessor.py` dan diterapkan seragam saat pelatihan model maupun runtime inferensi:
1. **Case Folding:** Mengubah seluruh karakter ke huruf kecil (*lowercase*).
2. **Pembersihan Karakter Non-Alfanumerik:** Menghilangkan tanda baca berlebih, URL, dan karakter liar tanpa merusak format angka desimal.
3. **Normalisasi Slang dan Singkatan:** Mengonversi singkatan bahasa percakapan WhatsApp sehari-hari ke bentuk baku menggunakan kamus pemetaan (misal: "londri" -> "laundry", "reg" -> "reguler", "brp" -> "berapa", "jmpt" -> "jemput").
4. **Ekstraksi Angka dan Satuan Berat:** Mengidentifikasi penyebutan bobot cucian dalam format angka maupun kata ("5 kg", "3 kilo", "empat kg") menjadi nilai numerik desimal.
5. **Penanganan Keseimbangan Kelas Intensi:** Memeriksa rasio sebaran data per kelas intensi dan menerapkan *balanced class weighting* pada algoritma klasifikasi.
6. **Pembagian Dataset Teks (Data Split):** Memisahkan data dengan rasio 80% Data Latih (Train), 10% Data Validasi (Validation), dan 10% Data Uji (Test) untuk mencegah kebocoran data (*data leakage*).

### B. Preprocessing & Keseimbangan Antarkelas Dataset Transaksi DS (`CS042-59`)
Untuk dataset transaksi pengerjaan cucian dari tim Data Science:
1. **Pemeriksaan Keseimbangan Antarkelas (Side Quest AI):** Menganalisis sebaran transaksi per paket layanan (`CKR` yang mendominasi vs `CKE`/`CKK` yang lebih sedikit) serta sebaran kategori durasi. Penanganan dilakukan melalui stratified sampling dan pembobotan sampel (*sample weights*).
2. **Encoding Fitur Kategorikal:** Mengubah kode paket layanan (`service_code`) menggunakan `OneHotEncoder`.
3. **Penskalaan Fitur Numerik:** Melakukan standardisasi/normalisasi pada `weight_kg` dan `queue_active_orders` menggunakan `StandardScaler`.
4. **Penyusunan Scikit-Learn Pipeline:** Menggabungkan seluruh tahapan transformer dan model ke dalam satu pipeline utuh yang dapat diekspor ke `.joblib` untuk inferensi konsisten.

---

## 5. Rencana Eksperimen dan Perbandingan Model

Sesuai persyaratan Main Quest, tim akan menguji dan membandingkan minimal 2 model/konfigurasi pada dataset uji terpisah (*held-out test set*).

> **Catatan Progres:** Tabel metrik di bawah ini adalah kerangka evaluasi yang akan diisi dengan data pengujian riil setelah proses pelatihan model selesai dilaksanakan pada **Cycle 2 (Tiket CS042-15 dan CS042-42)**.

### A. Tabel Kerangka Evaluasi Model 1: Klasifikasi Intensi Chat (NLP)

| Model / Konfigurasi | Akurasi | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Latensi Rata-rata | Status Evaluasi |
|---|---|---|---|---|---|---|
| **Model A: TF-IDF + Logistic Regression** | *TBD (Cycle 2)* | *TBD (Cycle 2)* | *TBD (Cycle 2)* | *TBD (Target >= 85%)* | *TBD* | Baseline Machine Learning |
| **Model B: TF-IDF + Linear Support Vector Machine** | *TBD (Cycle 2)* | *TBD (Cycle 2)* | *TBD (Cycle 2)* | *TBD (Target >= 85%)* | *TBD* | Pembanding Eksperimen |
| **Model C: Fine-Tuned IndoBERT (Transformer)** | *TBD (Cycle 2)* | *TBD (Cycle 2)* | *TBD (Cycle 2)* | *TBD (Target >= 85%)* | *TBD* | Eksperimen Deep Learning |

### B. Tabel Kerangka Evaluasi Model 2: Prediksi Waktu Selesai (Turnaround Time - Kolaborasi DS & AI)

| Algoritma Regresi / Konfigurasi | MAE (Mean Absolute Error) | RMSE | R² Score | Latensi Inferensi | Status Evaluasi |
|---|---|---|---|---|---|
| **Model 1: Random Forest Regressor** | *TBD (Target < 4 Jam)* | *TBD* | *TBD* | *< 50 ms* | Baseline Tree-Based Ensemble |
| **Model 2: Gradient Boosting / XGBoost** | *TBD (Target < 4 Jam)* | *TBD* | *TBD* | *< 50 ms* | Advanced Boosting Algorithm |
| **Model 3: Ridge / Bayesian Ridge Regression** | *TBD* | *TBD* | *TBD* | *< 10 ms* | Linear Regularized Comparison |

### Kriteria Pemilihan Model Terbaik:
1. **Model Intent NLP:** Nilai Macro F1-Score minimal mencapai 85% pada test set terpisah dengan latensi < 2 detik.
2. **Model Turnaround Regresi:** Nilai Mean Absolute Error (**MAE < 4 Jam**) pada held-out test set terpisah dan lolos uji batas pengerjaan logis.

---

## 6. Fitur Generatif AI dan Sistem Pendukung

### A. Ekstraksi Entitas Pesanan Berbasis Few-Shot LLM (Cycle 2 - CS042-16)
* Menerima teks pesan pemesanan dan mengekstrak rincian pesanan secara ketat mengacu pada katalog kode layanan resmi JB Laundry:
  * `CKR`: Cuci Komplit Reguler (Rp7.000/kg)
  * `CKE`: Cuci Komplit Express (Rp10.000/kg)
  * `CKK`: Cuci Komplit Kilat (Rp15.000/kg)
  * `SPREI`: Cuci Sprei Satuan (Rp15.000/pcs)
  * `BED_COVER`: Cuci Bed Cover Satuan (Rp25.000/pcs)
  * `SEPATU`: Cuci Sepatu Satuan (Rp25.000/pasang)
  * `JAS`: Cuci Jas Satuan (Rp30.000/set)
* Dilengkapi flag `needs_manual_review: true` jika alamat penjemputan atau berat cucian belum tercantum jelas pada chat pelanggan.
* Dilengkapi mekanisme **Fallback Parser Lokal (Regex)** otomatis jika panggilan API model generatif mengalami timeout atau batas kuota habis.

### B. Sistem Retrieval-Augmented Generation (RAG) untuk Tarif & FAQ (Cycle 2 - CS042-55)
* Menghubungkan basis pengetahuan dokumen resmi JB Laundry dengan Vector Database lokal (ChromaDB / FAISS).
* Ketika intensi terdeteksi sebagai `TANYA_TARIF`, query pelanggan dijawab secara otomatis berdasarkan data faktual katalog dan SOP tanpa halusinasi.

### C. Model Tambahan Analisis Sentimen (Side Quest - Cycle 2 - CS042-54)
* Mengklasifikasikan kepuasan pelanggan dari pesan masukan ke dalam 2 kategori: `Positif` dan `Negatif`. Hasil inferensi disajikan untuk melengkapi metrik dasbor evaluasi bisnis.

---

## 7. Spesifikasi Kontrak REST API dan Endpoint

Seluruh rute REST API menggunakan awalan standar `/api/v1` dan mematuhi konvensi arsitektur *Backend Gateway* (hanya diakses oleh Backend Express, bukan langsung dari browser).

### 1. `POST /api/v1/parse-chat`
* **Fungsi:** Mengklasifikasikan intensi dan mengekstrak entitas pesanan.
* **Payload Request:**
  ```json
  {
    "text": "Halo min, saya Budi mau cuci komplit reguler 5 kg bisa tolong jemput di Jl. Melati No. 12 Duren Sawit ya."
  }
  ```
* **Payload Response Standar (HTTP 200 OK):**
  ```json
  {
    "status": "success",
    "intent": "PEMESANAN",
    "confidence": 0.94,
    "entities": {
      "customer_name": "Budi",
      "service_code": "CKR",
      "service_name": "Cuci Komplit Reguler",
      "estimated_weight_kg": 5.0,
      "pickup_address": "Jl. Melati No. 12 Duren Sawit",
      "notes": null,
      "needs_manual_review": false
    },
    "is_fallback": false,
    "processing_time_ms": 35.4
  }
  ```

### 2. `POST /api/v1/predict-turnaround`
* **Fungsi:** Menghitung estimasi jam pengerjaan cucian (kolaborasi model regresi Data Science).
* **Payload Request:**
  ```json
  {
    "service_package": "CKR",
    "weight_kg": 5.0,
    "queue_count": 3
  }
  ```
* **Payload Response Standar (HTTP 200 OK):**
  ```json
  {
    "status": "success",
    "predicted_hours": 49.5,
    "estimated_completion_timestamp": "2026-11-22T14:30:00.000000",
    "is_fallback": false
  }
  ```

### 3. `POST /api/v1/draft-message`
* **Fungsi:** Menyusun draf pesan konfirmasi pesanan WhatsApp yang ramah dan siap dikirim.
* **Payload Request:**
  ```json
  {
    "customer_name": "Budi",
    "order_id": "ORD-202611-001",
    "service_name": "Cuci Komplit Reguler",
    "total_price": 35000,
    "estimated_completion": "22 Nov 2026, 14:30 WIB",
    "payment_status": "BELUM_LUNAS"
  }
  ```

### 4. `GET /health` & `GET /api/v1/health`
* **Fungsi:** Pemeriksaan kesiapan layanan mikroservis AI.

---

## 8. Rencana Pengujian Batasan Konteks (Out-of-Domain Guardrail)

Untuk mencegah model merespons pertanyaan di luar domain operasional UMKM penatu, model akan diuji menggunakan **10 pertanyaan di luar konteks** pada **Cycle 4 (Tiket CS042-58)**.

| No | Pertanyaan Uji (Out-of-Domain) | Target Prediksi Intent | Respon Guardrail yang Diharapkan | Status Pengujian |
|---|---|---|---|---|
| 1 | "Siapa presiden Republik Indonesia saat ini?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | *Akan Diuji (Cycle 4)* |
| 2 | "Tolong buatkan kode python untuk binary search" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | *Akan Diuji (Cycle 4)* |
| 3 | "Berapa ramalan cuaca besok pagi di Jakarta Timur?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | *Akan Diuji (Cycle 4)* |
| 4 | "Rekomendasikan resep masakan ayam rica-rica enak" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | *Akan Diuji (Cycle 4)* |
| 5 | "Berapa skor pertandingan sepak bola semalam?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | *Akan Diuji (Cycle 4)* |
| 6 | "Bagaimana cara memperbaiki karburator sepeda motor?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | *Akan Diuji (Cycle 4)* |
| 7 | "Tolong jelaskan teori gravitasi menurut Newton" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | *Akan Diuji (Cycle 4)* |
| 8 | "Apakah saya bisa meminjam uang secara online di sini?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | *Akan Diuji (Cycle 4)* |
| 9 | "Berapa harga saham GOTO pada penutupan bursa hari ini?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | *Akan Diuji (Cycle 4)* |
| 10 | "Siapa penemu bohlam lampu pertama di dunia?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | *Akan Diuji (Cycle 4)* |

---

## 9. Panduan Instalasi dan Menjalankan Aplikasi

### Prasyarat
* Python versi 3.10 atau yang lebih baru
* Git

### Langkah Menjalankan di Lingkungan Lokal
1. **Clone Repositori:**
   ```bash
   git clone https://github.com/A26-CS042/ai-service.git
   cd ai-service
   ```

2. **Buat dan Aktifkan Virtual Environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # Di Windows: venv\Scripts\activate
   ```

3. **Install Dependensi Proyek:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Siapkan Berkas Lingkungan (.env):**
   ```bash
   cp .env.example .env
   # Sesuaikan nilai LLM_API_KEY jika ingin mengaktifkan inferensi API LLM eksternal
   ```

5. **Jalankan Server FastAPI:**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

6. **Akses Dokumentasi API Interaktif:**
   * Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
   * ReDoc: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 10. Tautan Unduh Model Terlatih (Google Drive)

Sesuai ketentuan **Capstone Playbook Halaman 33**, berkas bobot model Machine Learning yang telah dilatih wajib diunggah ke Google Drive dengan akses unduh yang dibuka untuk tim penilai:

* **Status:** Belum tersedia (menunggu hasil pelatihan model di Cycle 2).
* **Tautan Berkas Model:** `[Akan Dilampirkan pada Cycle 4 - Tiket CS042-58]`
* **Akses Unduh Wajib:** Dibuka untuk akun asesor `capstone@student.devacademy.id`.
* **Daftar Berkas yang Akan Diunggah:**
  * `intent_model.joblib`: Model klasifikasi intensi hasil pelatihan di Cycle 2.
  * `turnaround_model.joblib`: Model regresi waktu pengerjaan dari tim Data Science.
  * `sentiment_model.joblib`: Model klasifikasi sentimen ulasan biner (Side Quest).
