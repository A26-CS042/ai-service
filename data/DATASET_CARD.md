# 📊 Dataset Card: Korpus Chat WhatsApp JB Laundry (Program Asah 2026)

## 1. Ikhtisar Dataset
Korpus ini berisi **2.000 sampel percakapan teks WhatsApp** berbahasa Indonesia informal sehari-hari yang dirancang untuk melatih model klasifikasi intent dan ekstraksi pesanan pada layanan POS UMKM JB Laundry.

* **Total Sampel:** 2.000 percakapan sintetis
* **Kelas Intent:** 4 kelas seimbang (500 sampel per kelas)
* **Privasi Data:** **100% Zero PII** (nama pelanggan, nomor telepon, dan alamat bersifat fiktif)
* **Katalog Layanan:** Mencakup layanan resmi JB Laundry (Kiloan: CKR, CKE, CKK; Satuan: Sprei, Bed Cover, Sepatu, Jas)

---

## 2. Distribusi & Keseimbangan Kelas (*Class Balance*)

| Intent | Train (80%) | Val (10%) | Test (10%) | Total | Persentase |
|---|---|---|---|---|---|
| `PEMESANAN` | 400 | 50 | 50 | **500** | 25.0% |
| `TANYA_STATUS` | 400 | 50 | 50 | **500** | 25.0% |
| `TANYA_TARIF` | 400 | 50 | 50 | **500** | 25.0% |
| `KELUHAN` | 400 | 50 | 50 | **500** | 25.0% |
| **TOTAL** | **1.600** | **200** | **200** | **2.000** | **100.0%** |

> **Catatan Keseimbangan Kelas:** Dataset memiliki distribusi sempurna (perfect balance 25% per kelas) sehingga tidak memerlukan teknik resamping (SMOTE atau under-sampling) pada saat pelatihan model.

---

## 3. Struktur File & Pembagian (*Split*)

```
data/
├── raw/
│   ├── whatsapp_chat_corpus.csv    # 2.000 data mentah (CSV)
│   └── whatsapp_chat_corpus.jsonl  # 2.000 data mentah (JSONL)
└── processed/
    ├── train.csv / train.jsonl     # 1.600 data latih (80%)
    ├── val.csv / val.jsonl         # 200 data validasi (10%)
    └── test.csv / test.jsonl       # 200 data uji independen (10%)
```

---

## 4. Skema Atribut (*Data Schema*)
Setiap baris data memuat kolom berikut:
1. `id`: Pengenal unik percakapan (`CHAT-0001` s.d `CHAT-2000`).
2. `raw_text`: Teks percakapan WhatsApp asli yang memuat ragam slang, singkatan, dan tanda baca.
3. `intent`: Kategori niat percakapan (`PEMESANAN`, `TANYA_STATUS`, `TANYA_TARIF`, `KELUHAN`).
4. `service_code`: Kode layanan JB Laundry (`CKR`, `CKE`, `CKK`, `SPREI`, `BED_COVER`, `SEPATU`, `JAS`).
5. `service_name`: Nama resmi paket layanan.
6. `split`: Penanda partisi data (`train`, `val`, `test`).

---

## 5. Kepatuhan & Pencegahan Kebocoran Data (*Data Leakage Prevention*)
* Pembagian data dilakukan secara **Stratified Split** dengan seed tetap (`seed=42`) sebelum pemodelan dimulai.
* Tidak ada sampel pengujian (*test set*) yang pernah dilihat oleh pipeline pelatihan model.
