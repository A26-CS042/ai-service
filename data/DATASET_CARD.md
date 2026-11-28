# Dataset Card: Korpus Chat WhatsApp JB Laundry (Program Asah 2026)

## 1. Ikhtisar Dataset
Korpus ini berisi **2.500 sampel percakapan teks WhatsApp** berbahasa Indonesia informal sehari-hari yang dirancang untuk melatih model klasifikasi intent (termasuk *Out-of-Domain guardrail*) dan ekstraksi pesanan pada layanan POS UMKM JB Laundry.

* **Total Sampel:** 2.500 percakapan sintetis
* **Kelas Intent:** 5 kelas seimbang (500 sampel per kelas): `PEMESANAN`, `TANYA_STATUS`, `TANYA_TARIF`, `KELUHAN`, `OUT_OF_DOMAIN`
* **Strategi Pembagian Anti-Kebocoran:** **Strict Template-Group Disjoint Split** (46 grup template berbeda per kelas dipartisi terlebih dahulu menjadi 34 grup `train`, 6 grup `val`, dan 6 grup `test` sebelum sampel dibangkitkan).
* **Privasi Data:** **100% Zero PII** (nama pelanggan, nomor nota, dan alamat bersifat fiktif; nol nomor telepon/email nyata).
* **Katalog Layanan:** Mencakup layanan resmi JB Laundry (Kiloan: `CKR`, `CKE`, `CKK`; Satuan: `SPREI`, `BED_COVER`, `SEPATU`, `JAS`). Untuk kelas `OUT_OF_DOMAIN`, kolom `service_code` dan `service_name` bernilai string kosong (`""`).

---

## 2. Distribusi & Keseimbangan Kelas (*Class Balance*)

| Intent | Template Groups (Train/Val/Test) | Train (80%) | Val (10%) | Test (10%) | Total | Persentase |
|---|---|---|---|---|---|---|
| `PEMESANAN` | 34 / 6 / 6 (46) | 400 | 50 | 50 | **500** | 20.0% |
| `TANYA_STATUS` | 34 / 6 / 6 (46) | 400 | 50 | 50 | **500** | 20.0% |
| `TANYA_TARIF` | 34 / 6 / 6 (46) | 400 | 50 | 50 | **500** | 20.0% |
| `KELUHAN` | 34 / 6 / 6 (46) | 400 | 50 | 50 | **500** | 20.0% |
| `OUT_OF_DOMAIN` | 34 / 6 / 6 (46) | 400 | 50 | 50 | **500** | 20.0% |
| **TOTAL** | **170 / 30 / 30 (230)** | **2.000** | **250** | **250** | **2.500** | **100.0%** |

> **Catatan Keseimbangan Kelas:** Dataset memiliki distribusi sempurna (*perfect balance* 20% per kelas) pada seluruh partisi `train`, `val`, dan `test`.

---

## 3. Struktur File & Pembagian (*Split*)

```
data/
├── raw/
│   ├── whatsapp_chat_corpus.csv    # 2.500 data mentah (6 kolom CSV standar)
│   └── whatsapp_chat_corpus.jsonl  # 2.500 data mentah (JSONL + field template_group)
└── processed/
    ├── train.csv / train.jsonl     # 2.000 data latih (80%, 34 template group/kelas)
    ├── val.csv / val.jsonl         # 250 data validasi (10%, 6 template group/kelas)
    └── test.csv / test.jsonl       # 250 data uji independen (10%, 6 template group/kelas)
```

---

## 4. Skema Atribut (*Data Schema*)
Setiap baris CSV memuat 6 kolom standar:
1. `id`: Pengenal unik percakapan (`CHAT-0001` s.d `CHAT-2500`).
2. `raw_text`: Teks percakapan WhatsApp yang memuat ragam slang, typo terkontrol, sapaan/penutup opsional, dan variasi tanda baca.
3. `intent`: Kategori niat percakapan (`PEMESANAN`, `TANYA_STATUS`, `TANYA_TARIF`, `KELUHAN`, `OUT_OF_DOMAIN`).
4. `service_code`: Kode layanan JB Laundry (`CKR`, `CKE`, `CKK`, `SPREI`, `BED_COVER`, `SEPATU`, `JAS`, atau `""` untuk `OUT_OF_DOMAIN`).
5. `service_name`: Nama resmi paket layanan (atau `""` untuk `OUT_OF_DOMAIN`).
6. `split`: Penanda partisi data (`train`, `val`, `test`).

Selain 6 kolom tersebut, file JSONL (`data/raw/whatsapp_chat_corpus.jsonl` dan `data/processed/*.jsonl`) juga menyimpan field `template_group` untuk keperluan audit anti-kebocoran data.

---

## 5. Kepatuhan & Pencegahan Kebocoran Data (*Anti-Leakage Guarantees*)
* **Zero Template-Group Overlap:** Tidak ada `template_group` yang muncul di lebih dari satu split (`train`, `val`, `test` sepenuhnya disjoint).
* **Zero Exact Text Overlap:** Tidak ada `raw_text` duplikat antar split maupun antar kelas.
* **Keragaman Linguistik:** Setiap kelas mencakup variasi formal, casual WhatsApp, pesan singkat, frasa implisit tanpa kata kunci stereotip, serta frasa distraktor lintas-intent. Kelas `OUT_OF_DOMAIN` turut memuat contoh *adversarial keyword-overlap* (mis. paket e-commerce, komplain WiFi, cuci mobil, harga pulsa/saham) agar model mempelajari semantik domain laundry.
* **Isolasi Uji Resmi OOD:** Seluruh 10 pertanyaan uji Out-of-Domain pada `README.md` Section 8 dipastikan tidak muncul pada `train`, `val`, maupun `test`.
