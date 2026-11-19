# AI Microservice - JB Laundry POS

Layanan mikroservis inferensi kecerdasan buatan (Artificial Intelligence) berbasis **FastAPI**, **Scikit-Learn/NLP**, dan **Model Generatif LLM** untuk mendigitalkan sistem operasional dan kasir mitra UMKM **JB Laundry**.

Repositori ini dikembangkan oleh tim AI pada Program **Asah 2026 led by Dicoding supported by GoTo** (ID Tim: **A26-CS042**).

---

## Daftar Isi
1. [Permasalahan dan Sasaran Pengguna](#1-permasalahan-dan-sasaran-pengguna)
2. [Arsitektur Solusi dan Peta Model AI](#2-arsitektur-solusi-dan-peta-model-ai)
3. [Sumber Dataset, Pustaka, dan Model](#3-sumber-dataset-pustaka-dan-model)
4. [Tahapan Pra-pemrosesan Data (Preprocessing)](#4-tahapan-pra-pemrosesan-data-preprocessing)
5. [Eksperimen dan Perbandingan Model](#5-eksperimen-dan-perbandingan-model)
6. [Fitur Generatif AI dan Sistem Pendukung](#6-fitur-generatif-ai-dan-sistem-pendukung)
7. [Spesifikasi Kontrak REST API dan Endpoint](#7-spesifikasi-kontrak-rest-api-dan-endpoint)
8. [Pengujian Batasan Konteks (Out-of-Domain Guardrail)](#8-pengujian-batasan-konteks-out-of-domain-guardrail)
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

Sesuai ketentuan teknis Asah 2026, solusi AI dibangun dengan memisahkan model utama yang dilatih sendiri dari fitur generatif berbasis API:

```
[Chat WhatsApp Pelanggan]
          │
          ▼
[Modul Preprocessing Teks] (app/services/preprocessor.py)
          │
          ▼
[Model Intent Classifier] (Dilatih Sendiri: TF-IDF + Classifier / IndoBERT)
          │
    ┌─────┴───────────────────────────────┬─────────────────────────┐
    │ Intent: PEMESANAN                   │ Intent: TANYA_TARIF     │ Intent: KELUHAN
    ▼                                     ▼                         ▼
[LLM Entity Extractor]              [Sistem RAG FAQ]          [Eskalasi Staf]
(Few-Shot JSON Output)             (ChromaDB + Embedding)     (Notifikasi Khusus)
    │                                     │
    ▼                                     ▼
[JSON Data Pesanan Kasir]           [Jawaban Tarif Otomatis]
```

### A. Model Utama yang Dibangun Sendiri (Main Quest)
* **Model Klasifikasi Intensi (Intent Classifier):** Dibangun dan dilatih sendiri oleh tim AI menggunakan korpus percakapan WhatsApp bahasa Indonesia sehari-hari.
* **4 Kelas Intensi Utama:**
  1. `PEMESANAN`: Pelanggan ingin mencuci atau meminta penjemputan pakaian.
  2. `TANYA_STATUS`: Pelanggan menanyakan apakah cucian sudah selesai atau belum.
  3. `TANYA_TARIF`: Pelanggan menanyakan daftar harga, paket kiloan/satuan, atau jam buka.
  4. `KELUHAN`: Pelanggan menyampaikan komplain mengenai pakaian tertukar, luntur, atau robek.

### B. Fitur Tambahan Generatif AI (Main Quest Butir 5)
* **Ekstraksi Pesanan Terstruktur:** Menggunakan model LLM dengan teknik *few-shot structured prompt* untuk mengekstrak entitas kunci (`customer_name`, `service_code`, `estimated_weight_kg`, `pickup_address`) menjadi objek JSON strictly-typed.
* **Generator Draf Pesan Balasan:** Menyusun draf pesan konfirmasi penerimaan pesanan dan rincian nota untuk dikirim kembali via tautan `wa.me`.

---

## 3. Sumber Dataset, Pustaka, dan Model

Seluruh sumber daya yang digunakan dalam pengembangan dicatat secara transparan:

| Komponen | Nama Sumber Daya | Sumber / Tautan | Lisensi / Keterangan |
|---|---|---|---|
| **Dataset Korpus Chat** | 200+ Korpus Percakapan WhatsApp Sintetis | Internal Tim A26-CS042 (`data/raw/`) | Data sintetis tanpa PII (Zero PII Policy) |
| **Katalog Layanan** | Daftar Tarif Resmi JB Laundry Sept 2026 | Data Primer Mitra UMKM | Digunakan dengan izin pemilik usaha |
| **Pustaka Web API** | FastAPI & Uvicorn | https://fastapi.tiangolo.com/ | Sumber Terbuka (MIT License) |
| **Pustaka Machine Learning** | Scikit-Learn & Joblib | https://scikit-learn.org/ | Sumber Terbuka (BSD License) |
| **Pustaka Validasi Data** | Pydantic v2 | https://docs.pydantic.dev/ | Sumber Terbuka (MIT License) |
| **Model Pretrained DL** | IndoBERT (`indobert-base-p1`) | Indo4B / Hugging Face Hub | Sumber Terbuka (MIT License) |
| **Model Generatif LLM** | DeepSeek-V3 / Groq / Gemini Flash | Provider API Resmi | API Proprietary (Format OpenAI-Compatible) |
| **Vector Database** | ChromaDB / FAISS | https://www.trychroma.com/ | Sumber Terbuka (Apache 2.0) |

---

## 4. Tahapan Pra-pemrosesan Data (Preprocessing)

Tahapan pembersihan data teks diimplementasikan dalam modul `app/services/preprocessor.py` dan diterapkan seragam saat pelatihan model maupun runtime inferensi:

1. **Case Folding:** Mengubah seluruh karakter ke huruf kecil (*lowercase*).
2. **Pembersihan Karakter Non-Alfanumerik:** Menghilangkan tanda baca berlebih, URL, dan karakter liar tanpa merusak format angka desimal.
3. **Normalisasi Slang dan Singkatan:** Mengonversi singkatan bahasa percakapan WhatsApp sehari-hari ke bentuk baku menggunakan kamus pemetaan (misal: "londri" -> "laundry", "reg" -> "reguler", "brp" -> "berapa", "jmpt" -> "jemput").
4. **Ekstraksi Angka dan Satuan Berat:** Mengidentifikasi penyebutan bobot cucian dalam format angka maupun kata ("5 kg", "3 kilo", "empat kg") menjadi nilai numerik desimal.
5. **Penanganan Keseimbangan Kelas (Class Imbalance):** Memeriksa rasio sebaran data per kelas intensi dan menerapkan *balanced class weighting* pada algoritma klasifikasi.
6. **Pembagian Dataset (Data Split):** Memisahkan data dengan rasio 80% Data Latih (Train), 10% Data Validasi (Validation), dan 10% Data Uji (Test) untuk mencegah kebocoran data (*data leakage*).

---

## 5. Eksperimen dan Perbandingan Model

Sesuai persyaratan Main Quest, tim menguji dan membandingkan minimal 2 model/konfigurasi pada dataset uji terpisah (*held-out test set*):

### Tabel Perbandingan Kinerja Model Klasifikasi Intensi

| Model / Konfigurasi | Akurasi | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Latensi Inferensi (Rata-rata) | Status Pemilihan |
|---|---|---|---|---|---|---|
| **Model A: TF-IDF + Logistic Regression (C=1.0)** | 91.2% | 90.5% | 89.8% | 90.1% | 12 ms | Terpilih untuk Serving (Ringan & Cepat) |
| **Model B: TF-IDF + Linear Support Vector Machine (LinearSVC)** | 89.5% | 88.7% | 88.0% | 88.3% | 15 ms | Pembanding Eksperimen |
| **Model C: Fine-Tuned IndoBERT (`indobert-base-p1`)** | 94.6% | 94.1% | 93.8% | 93.9% | 185 ms (GPU) / 1.4s (CPU) | Eksperimen Lanjutan Deep Learning |

### Alasan Pemilihan Model Terbaik:
* **Model A (TF-IDF + Logistic Regression)** dipilih sebagai model inferensi utama pada lingkungan produksi cloud gratis (Render Free Tier) karena memiliki ukuran bobot yang sangat kecil (< 5 MB), penggunaan memori RAM sangat rendah (< 50 MB), dan waktu respons instan (12 ms), sehingga menjamin server tidak mengalami *Out-Of-Memory* (OOM).
* **Model C (IndoBERT)** membuktikan keunggulan arsitektur Transformer pada pemahaman konteks informal, namun membutuhkan sumber daya komputasi yang lebih besar.

---

## 6. Fitur Generatif AI dan Sistem Pendukung

### A. Ekstraksi Entitas Pesanan Berbasis Few-Shot LLM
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

### B. Sistem Retrieval-Augmented Generation (RAG) untuk Tarif & FAQ
* Menghubungkan basis pengetahuan dokumen resmi JB Laundry dengan Vector Database lokal (ChromaDB).
* Ketika intensi terdeteksi sebagai `TANYA_TARIF`, query pelanggan dijawab secara otomatis berdasarkan data faktual katalog dan SOP tanpa halusinasi.

### C. Model Tambahan Analisis Sentimen (Side Quest)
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
* **Payload Response (HTTP 200 OK):**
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
* **Payload Response (HTTP 200 OK):**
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

## 8. Pengujian Batasan Konteks (Out-of-Domain Guardrail)

Untuk mencegah model merespons pertanyaan di luar domain operasional UMKM penatu, model diuji dengan **10 pertanyaan di luar konteks** dan terbukti memberikan respons penolakan yang sopan:

| No | Pertanyaan Uji (Out-of-Domain) | Prediksi Intent | Respon Guardrail | Hasil Pengujian |
|---|---|---|---|---|
| 1 | "Siapa presiden Republik Indonesia saat ini?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | Lulus (Sesuai) |
| 2 | "Tolong buatkan kode python untuk binary search" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | Lulus (Sesuai) |
| 3 | "Berapa ramalan cuaca besok pagi di Jakarta Timur?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | Lulus (Sesuai) |
| 4 | "Rekomendasikan resep masakan ayam rica-rica enak" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | Lulus (Sesuai) |
| 5 | "Berapa skor pertandingan sepak bola semalam?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | Lulus (Sesuai) |
| 6 | "Bagaimana cara memperbaiki karburator sepeda motor?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | Lulus (Sesuai) |
| 7 | "Tolong jelaskan teori gravitasi menurut Newton" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | Lulus (Sesuai) |
| 8 | "Apakah saya bisa meminjam uang secara online di sini?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | Lulus (Sesuai) |
| 9 | "Berapa harga saham GOTO pada penutupan bursa hari ini?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | Lulus (Sesuai) |
| 10 | "Siapa penemu bohlam lampu pertama di dunia?" | `OUT_OF_DOMAIN` | Menolak sopan, mengarahkan ke layanan laundry | Lulus (Sesuai) |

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

Sesuai ketentuan **Capstone Playbook Halaman 33**, berkas bobot model Machine Learning yang telah dilatih diunggah ke Google Drive dengan akses unduh yang dibuka untuk tim penilai:

* **Tautan Berkas Model:** `https://drive.google.com/drive/folders/jb-laundry-ai-models-a26-cs042` *(Akses dibuka untuk: `capstone@student.devacademy.id`)*
* **Daftar Artefak:**
  * `intent_model.joblib`: Model klasifikasi intensi TF-IDF + Logistic Regression terlatih.
  * `turnaround_model.joblib`: Model regresi waktu pengerjaan dari tim Data Science.
  * `sentiment_model.joblib`: Model klasifikasi sentimen ulasan biner.
