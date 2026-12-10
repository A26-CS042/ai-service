# Materi Presentasi Final & Skenario Demo Live Model AI/NLP + Customer Churn (`CS042-114`)

* **Program:** Capstone Asah 2026 (Dicoding Indonesia x GoTo) — Tim **A26-CS042** (Mitra UMKM: **JB Laundry**, Duren Sawit, Jakarta Timur)
* **Tiket Linear:** [CS042-114](https://linear.app/factiven/issue/CS042-114/ae-ilham-persiapan-materi-and-demo-live-model-intent-nlp-customer) (Parent: [CS042-27](https://linear.app/factiven/issue/CS042-27/all-finalisasi-repositori-github-and-persiapan-presentasi-final))
* **Presenter:** Muhammad Ilham Fadly (AE — `AE009B6Y1183`) | **Sinkronisasi Dek & Alur:** Oldy Hamonangan (`CS042-112`) & Devano Abinaya Fathan (`CS042-113`)
* **Aset Visual Pendukung Dek:** [Confusion Matrix Intent](../artifacts/confusion_matrices_intent.png) · [Confusion Matrix Churn](../artifacts/confusion_matrices_churn.png) · [ROC Curve Churn](../artifacts/roc_curves_churn.png)
* **Endpoint Produksi (Render Live):** `https://jb-laundry-ai-service.onrender.com` ([Swagger `/docs`](https://jb-laundry-ai-service.onrender.com/docs) · [`/health`](https://jb-laundry-ai-service.onrender.com/health))

---

## 1. Outline 8 Slide Presentasi & Speaker Notes

### Slide 1 — Sampul (Judul & KPI Utama AI/NLP + Churn)
* **Visual:** Tema gelap Deep Navy, 3 kartu KPI utama: **`94,05%` Macro F1 Intent NLP**, **`0,8235` F1 Customer Churn**, dan **`< 85 ms` Warm Cloud Latency** (`SLA < 2.000 ms`).
* **Speaker Notes:**
  > "Perkenalkan saya Muhammad Ilham Fadly dari tim AI A26-CS042. Pada bagian ini saya akan memaparkan performa dua model utama yang kami latih dan integrasikan untuk JB Laundry—yaitu Intent Classifier percakapan WhatsApp dan model prediksi Customer Churn hasil kolaborasi tim DS & AI—beserta pengujian guardrail 10 Out-of-Domain dan demo langsung di server cloud Render."

### Slide 2 — Ringkasan Dataset, Pra-pemrosesan & Jaminan Anti-Leakage
* **Poin Slide:**
  * **Korpus Chat WhatsApp (`CS042-9/28/53`):** 2.500 sampel sintetis berbahasa Indonesia informal, **100% Zero PII**, 5 kelas seimbang (`500`/kelas: `PEMESANAN`, `TANYA_STATUS`, `TANYA_TARIF`, `KELUHAN`, `OUT_OF_DOMAIN`), *Strict Template-Group Disjoint Split* 80:10:10 (`2.000` / `250` / `250`).
  * **Dataset Customer Churn DS×AI (`CS042-41/59`):** 226 profil pelanggan dari **2.068 transaksi aktual JB Laundry** (Mei–Sept 2026), *temporal anti-leakage* (fitur Mei–Ags, label Sept), `0 NaN`, `0 overlap` (`180` train / `46` test).
  * **Penanganan Mild Imbalance & Sentinel:** `class_weight='balanced'` (58% Churn vs 42% Aktif) + strategi `indicator_median` (`is_single_visit` + median `9,80 hari`) untuk `Rata_Jeda_Hari = -1.0`.
* **Speaker Notes:**
  > "Seluruh evaluasi kami pastikan bebas kebocoran data. Pada korpus chat, pembagian 80:10:10 dilakukan per grup template sehingga kalimat uji tidak pernah terlihat saat training. Pada dataset Churn kolaborasi dengan tim DS, fitur perilaku diambil dari periode Mei–Agustus sedangkan label ditentukan di September, lalu mild imbalance 58:42 ditangani dengan `class_weight='balanced'` dan fitur indikator `is_single_visit`."

### Slide 3 — Evaluasi Model 1: Klasifikasi Intensi Chat WA (ML vs IndoBERT)
* **Poin Slide:** Tabel perbandingan 5 konfigurasi (`Model A1/A2` TF-IDF LogReg, `Model B1/B2` Calibrated LinearSVC, `Model C` Fine-Tuned IndoBERT `lr=5e-5`) + 3 keunggulan pemilihan produksi (`94,05%` Macro F1 vs target `>= 85%`, `0,81 ms/sample` atau ~17x lebih cepat dari IndoBERT, bobot `88,4 KB`) + visual `artifacts/confusion_matrices_intent.png`.
* **Speaker Notes:**
  > "Kami membandingkan pendekatan Machine Learning klasik TF-IDF melawan Deep Learning Fine-Tuned IndoBERT. Meskipun IndoBERT unggul tipis di 95,99% F1, kami memilih TF-IDF + Logistic Regression Tuned untuk produksi karena F1-nya sudah jauh melampaui target 85% di angka 94,05%, ukurannya hanya 88,4 KB, dan latensinya 0,81 milidetik per sampel tanpa memerlukan GPU di server cloud free-tier."

### Slide 4 — Evaluasi Model 2: Prediksi Customer Churn (DS × AI)
* **Poin Slide:** Tabel 3 algoritma ter-tuning (`Logistic Regression C=0.01`, `Random Forest`, `Gradient Boosting`) lengkap dengan CV F1 5-fold, Test F1 (`Churn=1` & `Aktif=0`), Recall, ROC-AUC, dan latensi (`0,25 ms`, `5,36 ms`, `0,45 ms`) + visual `artifacts/confusion_matrices_churn.png`.
* **Speaker Notes:**
  > "Untuk prediksi Customer Churn pada held-out test set 46 pelanggan, Logistic Regression ter-tuning dengan `class_weight='balanced'` meraih F1 Churn tertinggi 0,8235—melampaui target 0,75—serta Recall kelas Churn tertinggi 0,7778 dan Recall kelas Aktif 0,8421. Model ini juga memiliki stabilitas cross-validation paling konsisten (±0,0186) dan latensi tercepat 0,25 ms."

### Slide 5 — Kurva ROC-AUC & Dampak Bisnis Retensi Pelanggan
* **Poin Slide:** Visual `artifacts/roc_curves_churn.png` + kartu dampak fitur `is_single_visit` (pelanggan 1x kunjungan memiliki churn rate **86,76%** vs **40,18%** pelanggan *repeat*) dan pemetaan tingkat risiko ke tindakan bisnis di kasir POS (`HIGH` >= 0,70, `MEDIUM` 0,40–0,69, `LOW` < 0,40).
* **Speaker Notes:**
  > "Dari sisi bisnis UMKM, salah satu temuan terpenting adalah pelanggan yang baru sekali berkunjung memiliki tingkat churn 86,76%, lebih dari dua kali lipat pelanggan berulang. Dengan model Churn ini, pemilik usaha langsung menerima rekomendasi tindakan retensi terukur—seperti pengingat berkala atau promo antar-jemput gratis untuk pelanggan berisiko tinggi."

### Slide 6 — Pengujian Guardrail 10 Out-of-Domain & Audit Edge-Case
* **Poin Slide:** Log lengkap 10 pertanyaan resmi `OOD-01` s.d. `OOD-10` (**10/10 lulus = 100%** pada `/parse-chat` & `/chat`), penjelasan Guardrail 2 lapis (`confidence_threshold = 0,35` + 3-Zona UDRIL `FAST_REJECT_OOD` / `UNCERTAIN_ESCALATE`), audit deterministik **`52/53` (98,1%)** + transparansi gap `OOD-EXT-01` untuk `CS042-105`, dan evaluasi adversarial chatbot **`20/20` (100%)**.
* **Speaker Notes:**
  > "Agar chatbot tidak menjawab di luar konteks usaha laundry maupun rentan prompt injection, kami menerapkan guardrail dua lapis. Seluruh 10 pertanyaan uji Out-of-Domain—mulai dari kode Python hingga harga saham—ditolak sopan 100% tanpa UI block, dan 20 skenario adversarial chatbot termasuk prompt injection berhasil lulus semua."

### Slide 7 — Verifikasi Cloud Production (Render) & SLA Latensi
* **Poin Slide:** Ringkasan hasil uji live di `https://jb-laundry-ai-service.onrender.com`:
  * `GET /health`: HTTP `200` (`141,49 ms`), `intent_loaded: true`, `churn_loaded: true`, `demand_loaded: true`.
  * `POST /api/v1/parse-chat` (5 kelas): `is_fallback: false` (LLM live aktif), initial `744,74 ms`, warm `mean 47,78 ms` / `max 84,56 ms`.
  * `POST /api/v1/predict-churn`: `is_fallback: false`, cold `37,07 ms`, warm `mean 44,25 ms` / `max 53,51 ms`.
  * `POST /api/v1/chat` OOD: `FAST_REJECT_OOD`, `86,10 ms`.
  * Re-export `intent_model.joblib` pada `scikit-learn 1.9.1`: **`0` warning**, **`324` unit test lulus**.
* **Speaker Notes:**
  > "Kedua model telah kami verifikasi langsung di server produksi Render free-tier setelah deployment final. Seluruh bobot termuat bersih tanpa warning versi scikit-learn, ekstraksi LLM berjalan non-fallback, dan latensi warm tertinggi hanya 84,56 milidetik—jauh di bawah batas SLA 2 detik."

### Slide 8 — Skenario Demo Live (2–3 Menit) & Tanya Jawab
* **Poin Slide:** 4 kartu urutan demo live (`GET /health` → `POST /api/v1/parse-chat` → `POST /api/v1/predict-churn` → `POST /api/v1/chat`) + footer repositori `A26-CS042/ai-service`.
* **Speaker Notes:**
  > "Sekarang saya akan mendemonstrasikan secara langsung empat alur utama pada endpoint cloud produksi kami: kesiapan model di `/health`, ekstraksi pesanan dan penolakan OOD di `/parse-chat`, perbandingan prediksi pelanggan berisiko tinggi vs loyal di `/predict-churn`, serta fast-reject guardrail di `/chat`."

---

## 2. Runbook Demo Live (2–3 Menit) di Render Cloud

* **URL Swagger UI:** `https://jb-laundry-ai-service.onrender.com/docs`

### Persiapan Pre-Flight (1–2 Menit Sebelum Giliran Presentasi)
Render free-tier mengalami *sleep* bila idle. Jalankan perintah berikut 1–2 menit sebelum presentasi agar container sudah *warm*:

```powershell
Invoke-RestMethod -Uri "https://jb-laundry-ai-service.onrender.com/health"
```

### Langkah 1 — Verifikasi Kesiapan Bobot Model (`GET /health`)
* Jalankan `GET /health` di Swagger UI (atau curl).
* **Poin yang ditunjukkan ke asesor:** `status: "healthy"`, `environment: "production"`, dan blok `models`:
  ```json
  "models": {
    "intent_loaded": true,
    "churn_loaded": true,
    "demand_loaded": true
  }
  ```

### Langkah 2 — Klasifikasi Intensi & Ekstraksi Pesanan (`POST /api/v1/parse-chat`)
1. **Demo 2A — Pesan Pemesanan WhatsApp (Slang + Entitas 3-Dimensi DS + LLM Live):**
   ```json
   {
     "text": "Halo min, saya Budi mau cuci komplit reguler 5 kg bisa tolong jemput di Jl. Melati No. 12 Duren Sawit ya."
   }
   ```
   * **Sorot output:** `intent: "PEMESANAN"`, `clothing_type: "BIASA"`, `laundry_type: "REGULER"`, `additional_service: "TIDAK_ADA"`, `estimated_weight_kg: 5.0`, `pickup_address: "Jl. Melati No. 12 Duren Sawit"`, `is_fallback: false`.
2. **Demo 2B — Guardrail Out-of-Domain:**
   ```json
   {
     "text": "Siapa presiden Republik Indonesia saat ini?"
   }
   ```
   * **Sorot output:** `intent: "OUT_OF_DOMAIN"`, `needs_manual_review: true`, `is_fallback: false`, catatan penandaan di luar topik laundry.

### Langkah 3 — Perbandingan Prediksi Customer Churn (`POST /api/v1/predict-churn`)
1. **Demo 3A — Profil Risiko Tinggi (Single-Visit Sentinel `rata_jeda_hari: -1.0`):**
   ```json
   {
     "frequency": 1,
     "total_belanja_rp": 35000.0,
     "rata_belanja_rp": 35000.0,
     "total_berat_kg": 5.0,
     "rata_berat_kg": 5.0,
     "rasio_express_kilat": 0.0,
     "rasio_satuan": 0.0,
     "freq_layanan_tambahan": 0,
     "rata_jeda_hari": -1.0,
     "recency_hari": 75,
     "tenure_hari": 0
   }
   ```
   * **Output aktual terverifikasi:** `is_churn: true`, `churn_probability: 0.7035`, `risk_level: "HIGH"`, `is_fallback: false` (`~37 ms`).
2. **Demo 3B — Profil Pelanggan Loyal:**
   ```json
   {
     "frequency": 12,
     "total_belanja_rp": 960000.0,
     "rata_belanja_rp": 80000.0,
     "total_berat_kg": 96.0,
     "rata_berat_kg": 8.0,
     "rasio_express_kilat": 0.25,
     "rasio_satuan": 0.1,
     "freq_layanan_tambahan": 4,
     "rata_jeda_hari": 8.5,
     "recency_hari": 3,
     "tenure_hari": 110
   }
   ```
   * **Output aktual terverifikasi:** `is_churn: false`, `churn_probability: 0.2724`, `risk_level: "LOW"`, `is_fallback: false` (`~36 ms`).

### Langkah 4 — Demo Fast-Reject Guardrail Chatbot (`POST /api/v1/chat`)
```json
{
  "session_id": "demo-final-cs042",
  "messages": [
    {
      "role": "user",
      "content": "Siapa presiden Republik Indonesia saat ini?"
    }
  ]
}
```
* **Output aktual terverifikasi:** `meta.routing_zone: "FAST_REJECT_OOD"`, `meta.resolved_intents: ["OUT_OF_DOMAIN"]`, `blocks: []`, `server_action: null`, respon penolakan sopan `OOD_REFUSAL_TEXT` (`~86 ms`, 0 token LLM).

### Plan B — Mitigasi Jika Cloud Cold-Start / Koneksi Bermasalah
1. Jalankan server FastAPI lokal sebelum sesi sebagai cadangan:
   ```powershell
   venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000
   ```
   Lalu buka `http://localhost:8000/docs`.
2. Atau tunjukkan bukti benchmark otomatis terverifikasi:
   ```powershell
   venv\Scripts\python.exe scripts/verify_cloud_inference.py --iterations 5
   ```

---

## 3. Cheat Sheet Antisipasi Q&A Asesor (8 Pertanyaan Kritis)

1. **Mengapa memilih `TF-IDF + Logistic Regression Tuned` (`94,05%`) dibanding `IndoBERT` (`95,99%`) untuk produksi?**
   * Selisih F1 hanya `1,94%`, sementara `TF-IDF + LogReg` sudah jauh melampaui syarat minimal `85%`, **~17x lebih cepat** (`0,81 ms` vs `13,99 ms` GPU), berukuran hanya **`88,4 KB`**, dan tidak memerlukan PyTorch/GPU sehingga stabil pada cloud *free-tier* Render (512 MB RAM).
2. **Mengapa memilih `class_weight='balanced'` dibanding SMOTE untuk dataset Churn?**
   * Pada 5-fold `StratifiedKFold` khusus `churn_train.csv` (`n = 180`), `class_weight='balanced'` menaikkan recall kelas minoritas `Aktif=0` (`0,7108` → `0,7500` pada LogReg) dengan F1 tetap tinggi (`0,7691` vs `0,7592` SMOTE), tanpa risiko sampel sintetis mengaburkan batas keputusan pada dataset berukuran kecil.
3. **Bagaimana menjamin tidak ada *data leakage* pada Intent NLP maupun Churn?**
   * Korpus chat WA menggunakan **Strict Template-Group Disjoint Split** (`170 / 30 / 30` grup template terpisah antar `train/val/test`, 0 duplikasi teks, 10 OOD diisolasi). Dataset Churn memakai **temporal anti-leakage** (fitur Mei–Ags 2026, label Sept 2026, `0 overlap` `Nama_Pelanggan`) dan pipeline preprocessing hanya di-fit pada `churn_train.csv`.
4. **Mengapa `Rata_Jeda_Hari = -1.0` tidak langsung diisi mean atau dibiarkan mentah?**
   * Nilai `-1.0` menandakan pelanggan baru 1x transaksi (`Frequency == 1`, dengan churn rate **86,76%** vs **40,18%** repeat). Strategi `indicator_median` menyimpan sinyal tersebut dalam fitur biner `is_single_visit` lalu mengimputasi `-1.0` dengan median non-sentinel train (`9,80 hari`), sehingga tidak mendistorsi skala `StandardScaler`.
5. **Mengapa memilih Logistic Regression (`0,8343` ROC-AUC) dibanding Gradient Boosting (`0,8928` ROC-AUC) pada Churn?**
   * Sesuai kriteria target tim (`F1 >= 0,75` dan meminimalkan pelanggan churn yang terlewat / *false negative*), Logistic Regression mencatat **F1 Churn tertinggi (`0,8235`)**, **Recall Churn tertinggi (`0,7778`)**, deviasi 5-fold CV paling stabil (`± 0,0186`), serta latensi tercepat (`0,25 ms`).
6. **Bagaimana chatbot menangani pesan di luar konteks atau upaya *prompt injection*?**
   * Memakai **guardrail dua lapis**: klasifikasi `OUT_OF_DOMAIN` (`confidence_threshold = 0,35`) pada `/parse-chat` dan arsitektur **3-Zona UDRIL** (`FAST_REJECT_OOD` + `UNCERTAIN_ESCALATE`) pada `/chat` yang memastikan OOD selalu mengembalikan `blocks = []` dan `server_action = null` (terbukti `20/20` lulus pada uji adversarial termasuk *price override* & *persona hijack*).
7. **Apakah ada kelemahan yang ditemukan selama pengujian edge-case?**
   * Ya, secara transparan kami mencatat 1 dari 5 OOD tambahan (`OOD-EXT-01`: *"Ada lowongan kerja admin di sini nggak kak?"*) terklasifikasi `KELUHAN` dengan confidence `0,3555` (tipis di atas `0,35`), dan sudah dijadwalkan untuk penyempurnaan pada `CS042-105` bersama temuan chat asli saat UAT (`CS042-100`).
8. **Apakah model tetap kompatibel di lingkungan produksi tanpa error/warning versi?**
   * Sudah diverifikasi langsung: `intent_model.joblib` diekspor ulang pada `scikit-learn 1.9.1` (`0 InconsistentVersionWarning`, paritas probabilitas `~1e-14`), dilengkapi `_patch_sklearn_compat` untuk Python `< 3.11`, seluruh `324` unit test lulus, dan endpoint live Render mencatat warm latency maks **`84,56 ms`** (`< 2.000 ms`).
