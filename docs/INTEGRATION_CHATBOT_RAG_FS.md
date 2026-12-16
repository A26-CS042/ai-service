# Panduan Integrasi Chatbot Multi-Turn & Dynamic RAG Sync (Tim FS)

Dokumen ini merupakan referensi lengkap bagi tim Full-Stack (**Express Backend Gateway** + **PostgreSQL** + **React Frontend `jb-laundry-pos`**) untuk mengintegrasikan microservice AI (`ai-service`) pada fitur:
1. **Chatbot Pelanggan Multi-Turn** (`POST /api/v1/chat`)
2. **Sinkronisasi Katalog Harga & Knowledge Base Dinamis** (`POST /api/v1/rag/sync`)
3. **Pemantauan Status Indeks RAG** (`GET /api/v1/rag/status`)

> **Aturan Arsitektur Backend Gateway:** Browser/Frontend **tidak boleh** mengakses `ai-service` secara langsung. Seluruh request dari React wajib melewati Express Backend agar `RAG_SYNC_SECRET` aman di sisi server, Express dapat mengeksekusi `server_action` terhadap PostgreSQL, dan Express dapat menangani *self-healing* sinkronisasi saat instance Render baru bangun dari *sleep*.

---

## Daftar Isi
1. [Ringkasan Endpoint & Alias Rute](#1-ringkasan-endpoint--alias-rute)
2. [API Reference: `POST /api/v1/chat`](#2-api-reference-post-apiv1chat)
3. [API Reference: `POST /api/v1/rag/sync`](#3-api-reference-post-apiv1ragsync)
4. [API Reference: `GET /api/v1/rag/status`](#4-api-reference-get-apiv1ragstatus)
5. [Contoh Implementasi di Express (Debounced Sync + Self-Healing)](#5-contoh-implementasi-di-express-debounced-sync--self-healing)
6. [Referensi HTTP Status Code & Error Handling](#6-referensi-http-status-code--error-handling)

---

## 1. Ringkasan Endpoint & Alias Rute

Seluruh endpoint utama tersedia di prefix `/api/v1` dan juga dipasang pada alias `/api/v1/ai/...`, `/api/...`, serta `/api/ai/...` untuk kompatibilitas integrasi Express.

| Endpoint Standar | Alias Kompatibilitas Express | Method | Auth Header | Fungsi |
|---|---|---|---|---|
| `/api/v1/chat` | `/api/v1/ai/chat`, `/api/chat`, `/api/ai/chat` | `POST` | Tidak ada (Gateway-only) | Inferensi chatbot multi-turn (UDRIL + FAISS RAG + UI blocks + `server_action`) |
| `/api/v1/rag/sync` | `/api/v1/ai/rag/sync`, `/api/rag/sync`, `/api/ai/rag/sync` | `POST` | `X-Internal-Secret` | Sinkronisasi katalog harga dan/atau dokumen FAQ dari PostgreSQL ke AI Service |
| `/api/v1/rag/status` | `/api/v1/ai/rag/status`, `/api/rag/status`, `/api/ai/rag/status` | `GET` | Tidak ada (Gateway-only) | Cek sumber KB aktif (`local_json` vs `postgres_express`), jumlah dokumen, dan backend embedding |

---

## 2. API Reference: `POST /api/v1/chat`

Menjalankan pipeline **3-Zone Uncertainty-Driven Cascade (UDRIL)** + **Adaptive Hybrid FAISS RAG** + **LLM Structured Output** terhadap riwayat percakapan `messages[]`.

### A. Request Headers

| Header | Tipe | Wajib | Nilai | Keterangan |
|---|---|---|---|---|
| `Content-Type` | `string` | Ya | `application/json` | Format body JSON |

### B. Request Body (`ChatRequest`)

| Field | Tipe | Wajib | Batasan / Validasi | Default | Keterangan |
|---|---|---|---|---|---|
| `session_id` | `string \| null` | Tidak | `max_length: 128` | `null` | ID sesi percakapan (UUID dari Express/Frontend) untuk pelacakan konteks |
| `messages` | `ChatMessageInput[]` | Ya | `min_length: 1`, `max_length: 50` | - | Riwayat percakapan berurutan dari terlama ke terbaru. Backend mengambil maksimal 8 pesan terakhir sebagai *context window* |
| `messages[].role` | `string` | Ya | `"user"` \| `"assistant"` | - | Peran pengirim pesan. **Pesan terakhir wajib `"user"`** (selain itu -> HTTP `400`) |
| `messages[].content` | `string` | Ya | `min_length: 1`, `max_length: 4000` | - | Isi pesan. **Pesan terakhir tidak boleh kosong/spasi saja** (selain itu -> HTTP `400`) |

### C. Response Body (`200 OK` — `ChatResponse`)

#### Root Fields

| Field | Tipe | Nullable | Keterangan |
|---|---|---|---|
| `status` | `string` | Tidak | Selalu `"success"` jika inferensi berhasil |
| `session_id` | `string \| null` | Ya | Echo `session_id` dari request |
| `message` | `ChatAssistantMessage` | Tidak | Objek balasan asisten beserta UI blocks, metadata, dan quick replies |
| `server_action` | `ServerAction \| null` | Ya | Aksi backend yang harus dieksekusi Express terhadap PostgreSQL sebelum membalas ke frontend |

#### Object `message` (`ChatAssistantMessage`)

| Field | Tipe | Default / Nilai | Keterangan |
|---|---|---|---|
| `role` | `string` | `"assistant"` | Selalu `"assistant"` |
| `text` | `string` | - | Teks balasan dalam Bahasa Indonesia, dijamin **bebas emoji** (`strip_emojis`) |
| `blocks` | `UIBlock[]` | `[]` | Daftar komponen Server-Driven UI untuk dirender di widget chat (bisa 0, 1, atau lebih untuk multi-intent) |
| `meta` | `ChatResponseMeta` | - | Metadata routing, RAG, sumber KB aktif, dan latensi |
| `quick_replies` | `string[]` | `[]` | 0–4 tombol balasan cepat dari sudut pandang user (sudah disaring dari placeholder & duplikasi CTA) |

#### Varian `message.blocks[]` (Discriminated Union by `type`)

1. **`price_table` (`PriceTableBlock`)** — Kartu tabel tarif resmi katalog:

| Field | Tipe | Default | Keterangan |
|---|---|---|---|
| `type` | `string` | `"price_table"` | Diskriminator tipe block |
| `groups` | `PriceTableGroup[]` | - | Kelompok item harga berdasarkan kategori layanan |
| `groups[].items` | `PriceTableItem[]` | - | Daftar layanan dalam kelompok |
| `groups[].items[].label` | `string` | - | Nama layanan (mis. `"Reguler"`, `"Bed cover"`) |
| `groups[].items[].meta` | `string \| null` | `null` | Info estimasi/satuan (mis. `"3 hari"`, `"per pcs"`) |
| `groups[].items[].price` | `string` | - | Harga terformat dari katalog resmi (mis. `"Rp7.000/kg"`) |
| `groups[].items[].highlighted` | `boolean` | `false` | `true` jika item menjadi fokus pertanyaan user (frontend beri highlight) |
| `footnote` | `string` | `"Harga final setelah ditimbang di outlet."` | Catatan kaki di bawah tabel |

2. **`action_card` (`ActionCardBlock`)** — Kartu ajakan buka Form Pick-Up beserta *prefill*:

| Field | Tipe | Default | Keterangan |
|---|---|---|---|
| `type` | `string` | `"action_card"` | Diskriminator tipe block |
| `variant` | `string` | `"pickup_form"` | `"pickup_form"` \| `"whatsapp_handoff"` |
| `title` | `string` | - | Judul kartu (mis. `"Isi Form Pick-Up & Checklist Cucian"`) |
| `description` | `string` | - | Penjelasan singkat di bawah judul |
| `cta_label` | `string` | - | Label tombol CTA (mis. `"Buka Form Pick-Up"`) |
| `action` | `string` | - | Kode aksi frontend (mis. `"OPEN_PICKUP_FORM"`) |
| `prefill` | `ActionCardPrefill \| null` | `null` | Data awal form yang diekstrak dari percakapan (field yang tidak disebut tetap `null`, termasuk saat mode *offline fallback*) |
| `prefill.customer_name` | `string \| null` | `null` | Nama pelanggan jika disebut |
| `prefill.pickup_address` | `string \| null` | `null` | Alamat penjemputan jika disebut |
| `prefill.clothing_type` | `string \| null` | `null` | Enum 3D DS: `"BIASA"` \| `"SATUAN"` \| `"BIASA_SATUAN"` |
| `prefill.laundry_type` | `string \| null` | `null` | Enum 3D DS: `"REGULER"` \| `"EXPRESS"` \| `"KILAT"` \| `"KHUSUS"` |
| `prefill.additional_service` | `string \| null` | `null` | Enum 3D DS: `"TIDAK_ADA"` \| `"SETRIKA"` \| `"SETRIKA_EXPRESS"` \| `"SETRIKA_KILAT"` \| `"TREATMENT"` \| `"LAINNYA"` |
| `prefill.estimated_weight_kg` | `number \| null` | `null` | Perkiraan berat kiloan (`>= 0.0`, `0.0` untuk satuan murni) |
| `prefill.notes` | `string \| null` | `null` | Catatan tambahan pelanggan |

3. **`complaint_card` (`ComplaintCardBlock`)** — Kartu status penerimaan keluhan:

| Field | Tipe | Default | Keterangan |
|---|---|---|---|
| `type` | `string` | `"complaint_card"` | Diskriminator tipe block |
| `title` | `string` | `"Laporan Keluhan Diterima"` | Judul kartu keluhan |
| `description` | `string` | `"Keluhan Kakak sudah tercatat..."` | Pesan konfirmasi kepada pelanggan |
| `order_id` | `string \| null` | `null` | Kode Lacak 8 karakter atau UUID nota terkait keluhan jika disebut (mis. `"JBL7K9M2"`) |
| `status_label` | `string` | `"Diteruskan ke Pemilik Usaha"` | Badge status penanganan |
| `cta_whatsapp` | `boolean` | `true` | Jika `true`, tampilkan tombol shortcut `wa.me` untuk chat admin/pemilik |

#### Object `message.meta` (`ChatResponseMeta`)

| Field | Tipe | Keterangan |
|---|---|---|
| `routing_zone` | `string` | `"FAST_REJECT_OOD"` \| `"FAST_PATH_IN_DOMAIN"` \| `"UNCERTAIN_ESCALATE"` |
| `classifier_top_intent` | `string` | Prediksi teratas model lokal (`PEMESANAN`, `TANYA_STATUS`, `TANYA_TARIF`, `KELUHAN`, `OUT_OF_DOMAIN`) |
| `classifier_confidence` | `number` | Probabilitas prediksi teratas (`0.0`–`1.0`) |
| `classifier_margin` | `number` | Selisih probabilitas top-1 dan top-2 (`p1 - p2`) |
| `classifier_entropy` | `number` | Entropi Shannon ternormalisasi (`0.0`–`1.0`) |
| `resolved_intents` | `string[]` | Intent final hasil adjudikasi: kombinasi dari `SAPAAN`, `TANYA_TARIF`, `INFO_FAQ`, `PEMESANAN`, `TANYA_STATUS`, `KELUHAN`, atau `OUT_OF_DOMAIN` |
| `source_label` | `string` | Badge sumber jawaban siap tampil di UI (mis. `"Info layanan · dijawab otomatis dari daftar harga"`) |
| `rag_used` | `boolean` | `true` jika chunk Knowledge Base diambil untuk turn ini |
| `retrieved_doc_ids` | `string[]` | Daftar `doc_id` yang di-retrieve oleh FAISS RAG |
| `kb_source` | `string` | Sumber KB aktif saat ini (mis. `"local_json"` atau `"postgres_express"`). Gunakan untuk mendeteksi *restart* Render! |
| `is_fallback` | `boolean` | `true` jika model classifier atau LLM sedang memakai jalur *offline fallback* |
| `processing_time_ms` | `number` | Durasi pemrosesan request di AI Service (ms) |

#### Object `server_action` (`ServerAction | null`)

| Field | Tipe | Wajib saat `server_action != null` | Keterangan |
|---|---|---|---|
| `type` | `string` | Ya | `"LOOKUP_ORDER"` \| `"CREATE_COMPLAINT"` |
| `order_id` | `string \| null` | Kondisional | Wajib saat `type === "LOOKUP_ORDER"` (Kode Lacak 8 karakter `"JBLXXXXX"`, contoh `"JBL7K9M2"`, atau UUID dari tautan nota publik); opsional saat `type === "CREATE_COMPLAINT"` |
| `complaint_summary` | `string \| null` | Tidak | Ringkasan keluhan pelanggan bebas emoji (diisi saat `type === "CREATE_COMPLAINT"`) |

**Tindakan di Express Gateway:**
- Jika `server_action.type === "LOOKUP_ORDER"` -> cari pesanan exact berdasarkan `order_id` (`TRACKING_CODE` `JBLXXXXX` dengan alfabet 32 karakter bebas ambigu tanpa `0/O/1/I` mengembalikan status non-PII; `ORDER_ID` UUID mengembalikan ringkasan nota + `receipt_url`; kode nota sekuensial `order_code` `JBL-YYYYMMDD-NNN` tidak digunakan untuk pelacakan publik), lalu sisipkan hasilnya sebagai `server_action_result` ke response Express ke frontend.
- Jika `server_action.type === "CREATE_COMPLAINT"` -> simpan keluhan baru ke tabel keluhan/notifikasi pemilik di PostgreSQL (`order_id`, `complaint_summary`).
- **Jaminan Integritas `ai-service`:** setiap `server_action.order_id` (baik `LOOKUP_ORDER` maupun `CREATE_COMPLAINT`) dinormalisasi ke format kanonik (`JBLXXXXX` uppercase atau UUID lowercase) dan divalidasi harus berasal dari giliran pesan `user` (*user-turn grounding*, anti-halusinasi contoh prompt); nilai yang tidak valid atau tidak pernah disebut pelanggan akan diabaikan (`null`).

### D. Contoh Request & Response (`POST /api/v1/chat`)

**Request (Multi-Intent: Tanya Tarif + Mau Pesan):**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "messages": [
    {
      "role": "user",
      "content": "Harga cuci bed cover berapa? Sekalian dong jemput kiloan 4 kg di Jl. Melati."
    }
  ]
}
```

**Response (`200 OK`):**
```json
{
  "status": "success",
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "message": {
    "role": "assistant",
    "text": "Bisa, Kak. Berikut tarif yang Kakak tanyakan dan silakan lengkapi Form Pick-Up di bawah ya.",
    "blocks": [
      {
        "type": "price_table",
        "groups": [
          {
            "items": [
              {
                "label": "Reguler",
                "meta": "3 hari",
                "price": "Rp7.000/kg",
                "highlighted": false
              }
            ]
          },
          {
            "items": [
              {
                "label": "Bed cover",
                "meta": "per pcs",
                "price": "Rp45.000/pcs",
                "highlighted": true
              }
            ]
          }
        ],
        "footnote": "Harga final setelah ditimbang di outlet."
      },
      {
        "type": "action_card",
        "variant": "pickup_form",
        "title": "Isi Form Pick-Up & Checklist Cucian",
        "description": "Biar jumlah baju & jenis totebag tercatat rapi sebelum dijemput.",
        "cta_label": "Buka Form Pick-Up",
        "action": "OPEN_PICKUP_FORM",
        "prefill": {
          "customer_name": null,
          "pickup_address": "Jl. Melati",
          "clothing_type": "BIASA_SATUAN",
          "laundry_type": "REGULER",
          "additional_service": "TIDAK_ADA",
          "estimated_weight_kg": 4.0,
          "notes": null
        }
      }
    ],
    "meta": {
      "routing_zone": "UNCERTAIN_ESCALATE",
      "classifier_top_intent": "PEMESANAN",
      "classifier_confidence": 0.44,
      "classifier_margin": 0.08,
      "classifier_entropy": 0.84,
      "resolved_intents": ["TANYA_TARIF", "PEMESANAN"],
      "source_label": "Info layanan · dijawab otomatis dari daftar harga",
      "rag_used": true,
      "retrieved_doc_ids": ["kb_tarif_satuan", "kb_tarif_kiloan", "kb_pickup_delivery"],
      "kb_source": "postgres_express",
      "is_fallback": false,
      "processing_time_ms": 910.4
    },
    "quick_replies": [
      "Bisa bayar pakai QRIS?",
      "Buka sampai jam berapa?"
    ]
  },
  "server_action": null
}
```

---

## 3. API Reference: `POST /api/v1/rag/sync`

Menyinkronkan katalog layanan/tarif (tabel `services` PostgreSQL) dan/atau dokumen Knowledge Base ke memori AI Service secara atomik dan membangun ulang indeks FAISS + Voyage AI embedding.

### A. Request Headers

| Header | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `Content-Type` | `string` | Ya | `application/json` |
| `X-Internal-Secret` | `string` | Ya (di non-dev) | Harus sama dengan env `RAG_SYNC_SECRET` di AI Service. **Fail-closed** bila `APP_ENV != "development"` (`503` jika secret belum dikonfigurasi di AI Service, `401` jika header salah/kosong). Hanya opsional di `APP_ENV="development"` bila `RAG_SYNC_SECRET=""` |

### B. Request Body (`RAGSyncRequest`)

> **Aturan Umum:** Minimal **salah satu** dari `catalog`, `documents`, atau `delete_document_ids` wajib disertakan (jika ketiganya `null` -> HTTP `400`).

#### Top-Level Fields

| Field | Tipe | Wajib | Batasan / Nilai | Default | Keterangan |
|---|---|---|---|---|---|
| `catalog` | `CatalogInput \| null` | Tidak | Lihat tabel `CatalogInput` | `null` | Snapshot penuh daftar layanan/harga resmi dari tabel `services`. Selalu mengganti katalog lama secara penuh |
| `documents` | `KnowledgeDocumentInput[] \| null` | Tidak | `min_length: 1`, `max_length: 100`, `id` unik | `null` | Daftar dokumen KB. **Array kosong `[]` ditolak (`422`)** |
| `mode` | `string` | Tidak | `"replace"` \| `"upsert"` | `"replace"` | Mode update khusus `documents`: `"replace"` menimpa seluruh dokumen; `"upsert"` memperbarui by `id` atau menambah tanpa menghapus dokumen lain |
| `delete_document_ids` | `string[] \| null` | Tidak | `min_length: 1`, `max_length: 100`, tiap item `1..64` char unik | `null` | Daftar `doc.id` yang ingin dihapus dari KB (mis. promo kadaluwarsa) |
| `source` | `string` | Tidak | `min_length: 1`, `max_length: 64`, non-whitespace | `"express_sync"` | Penanda asal sinkronisasi (disarankan `"postgres_express"`), ikut tercermin di `/rag/status` dan `meta.kb_source` |

#### Nested Object: `catalog` (`CatalogInput`)

| Field | Tipe | Wajib | Batasan / Validasi | Default | Keterangan |
|---|---|---|---|---|---|
| `footnote` | `string` | Tidak | `min_length: 1`, `max_length: 300`, non-whitespace | `"Harga final setelah ditimbang di outlet."` | Catatan kaki pada blok `price_table` |
| `groups` | `CatalogGroupInput[]` | Ya | `min_length: 1`, `max_length: 20`, `group_id` unik | - | Daftar grup kategori layanan (`groups: []` ditolak `422`) |
| `groups[].group_id` | `string` | Ya | `min_length: 1`, `max_length: 64`, non-whitespace, unik | - | ID grup (mis. `"kiloan"`, `"setrika"`, `"tambahan"`, `"satuan"`) |
| `groups[].group_label` | `string` | Ya | `min_length: 1`, `max_length: 120`, non-whitespace | - | Nama grup tampilan (mis. `"Cuci Komplit Kiloan"`) |
| `groups[].items` | `CatalogItemInput[]` | Ya | `min_length: 1`, `max_length: 50`, `id` unik lintas semua grup | - | Item layanan di grup ini (`items: []` ditolak `422`) |
| `groups[].items[].id` | `string` | Ya | `min_length: 1`, `max_length: 64`, non-whitespace, unik global | - | ID unik layanan (mis. `"reguler"`, `"bed_cover"`) |
| `groups[].items[].label` | `string` | Ya | `min_length: 1`, `max_length: 120`, non-whitespace | - | Nama layanan |
| `groups[].items[].meta` | `string \| null` | Tidak | `max_length: 120` | `null` | Durasi/satuan (mis. `"3 hari"`, `"per pcs"`) |
| `groups[].items[].price` | `string` | Ya | `min_length: 1`, `max_length: 64`, non-whitespace | - | Harga terformat tampil ke user (mis. `"Rp7.000/kg"`) |
| `groups[].items[].price_numeric` | `integer \| null` | Tidak | `>= 0` | `null` | Nilai angka Rupiah mentah |

#### Nested Object: `documents[]` (`KnowledgeDocumentInput`)

| Field | Tipe | Wajib | Batasan / Validasi | Default | Keterangan |
|---|---|---|---|---|---|
| `id` | `string` | Ya | `min_length: 1`, `max_length: 64`, non-whitespace, unik | - | ID dokumen unik (mis. `"kb_promo_ramadan"`) |
| `category` | `string` | Tidak | `min_length: 1`, `max_length: 64`, non-whitespace | `"umum"` | Kategori: `"tarif"`, `"operasional"`, `"pemesanan"`, `"status"`, `"keluhan"`, `"promo"`, atau `"umum"` |
| `title` | `string` | Ya | `min_length: 1`, `max_length: 200`, non-whitespace | - | Judul dokumen KB |
| `content` | `string` | Ya | `min_length: 1`, `max_length: 4000`, non-whitespace | - | Isi fakta dokumen (minimal memuat kata alfanumerik valid untuk TF-IDF) |
| `keywords` | `string[]` | Tidak | `max_length: 30` item, tiap item `1..64` char | `[]` | Kata kunci penguat lexical + semantic search |
| `catalog_ids` | `string[]` | Tidak | `max_length: 50` item, tiap item `1..64` char | `[]` | Daftar `item.id` katalog yang berelasi dengan dokumen ini |

### C. Response Body (`200 OK` — `RAGSyncResponse`)

| Field | Tipe | Keterangan |
|---|---|---|
| `status` | `string` | Selalu `"success"` |
| `source` | `string` | Nilai `source` hasil sync (mis. `"postgres_express"`) |
| `embedding_backend` | `string` | `"hybrid_voyage"` jika Voyage AI aktif & sukses, atau `"local_tfidf"` jika offline/fallback |
| `doc_model` | `string` | Model embedding dokumen aktif (default `"voyage-4-lite"`) |
| `query_model` | `string` | Model embedding query aktif (default `"voyage-4-lite"`) |
| `indexed_documents` | `integer` | Total dokumen yang terindeks di FAISS saat ini |
| `catalog_items` | `integer` | Total item layanan aktif di katalog |
| `cache_hits` | `integer` | Jumlah dokumen yang embedding-nya diambil langsung dari cache SHA-256 (0 API call ke Voyage AI) |
| `api_embedded` | `integer` | Jumlah dokumen baru/berubah yang benar-benar di-embed via API Voyage AI |
| `synced_at` | `string` | Timestamp ISO-8601 UTC sinkronisasi terakhir |

### D. Ringkasan Skenario Penggunaan `/rag/sync`

| Skenario Bisnis | Payload yang Dikirim FS | Efek di AI Service |
|---|---|---|
| **Pemilik ubah harga di POS** *(paling sering)* | `source` + `catalog` saja (tanpa `documents`) | Mengganti katalog, **otomatis men-generate ulang** chunk tarif (`kb_tarif_<group_id>`) agar sinkron dengan harga baru, dan **mempertahankan** semua FAQ non-tarif |
| **Tambah / ubah 1 promo atau FAQ** | `mode: "upsert"` + `documents: [...]` | Jika `id` sudah ada -> timpa versi lama; jika baru -> tambahkan; dokumen lain tetap aman |
| **Hapus promo kadaluwarsa** | `delete_document_ids: ["kb_promo_desember"]` | Menghapus dokumen dengan `id` tersebut dan mem-prune cache embedding-nya (selama masih tersisa minimal 1 dokumen) |
| **Reset penuh seluruh KB dari Express** | `mode: "replace"` + `catalog` + `documents` lengkap | Mengganti seluruh katalog & dokumen dengan snapshot baru dari Express |

### E. Contoh Request & Response (`POST /api/v1/rag/sync`)

**Contoh 1 — Catalog-Only Sync (Update Harga POS, tanpa format prosa):**
```json
{
  "source": "postgres_express",
  "catalog": {
    "footnote": "Harga final setelah ditimbang di outlet.",
    "groups": [
      {
        "group_id": "kiloan",
        "group_label": "Cuci Komplit Kiloan",
        "items": [
          { "id": "reguler", "label": "Reguler", "meta": "3 hari", "price": "Rp7.500/kg", "price_numeric": 7500 },
          { "id": "express", "label": "Express", "meta": "24 jam", "price": "Rp10.000/kg", "price_numeric": 10000 }
        ]
      }
    ]
  }
}
```

**Contoh 2 — Upsert 1 Dokumen Promo Baru (FAQ lain tidak terhapus):**
```json
{
  "source": "postgres_express",
  "mode": "upsert",
  "documents": [
    {
      "id": "kb_promo_ramadan",
      "category": "promo",
      "title": "Promo Cuci Bed Cover Ramadan",
      "content": "Diskon 10% untuk layanan Cuci Satuan Bed Cover setiap Senin sampai Kamis.",
      "keywords": ["promo", "diskon", "bed cover", "ramadan"],
      "catalog_ids": ["bed_cover"]
    }
  ]
}
```

**Response (`200 OK`):**
```json
{
  "status": "success",
  "source": "postgres_express",
  "embedding_backend": "hybrid_voyage",
  "doc_model": "voyage-4-lite",
  "query_model": "voyage-4-lite",
  "indexed_documents": 9,
  "catalog_items": 14,
  "cache_hits": 8,
  "api_embedded": 1,
  "synced_at": "2026-12-02T10:15:30.123456+00:00"
}
```

---

## 4. API Reference: `GET /api/v1/rag/status`

Digunakan oleh Express Gateway atau health monitor untuk memeriksa sumber KB yang sedang aktif di memori AI Service (`local_json` vs `postgres_express`), jumlah dokumen terindeks, dan status backend embedding.

### A. Request

Tidak memerlukan parameter query, header autentikasi, maupun body.

### B. Response Body (`200 OK` — `RAGStatusResponse`)

| Field | Tipe | Contoh Nilai | Keterangan |
|---|---|---|---|
| `status` | `string` | `"healthy"` | Status indeks RAG |
| `source` | `string` | `"postgres_express"` | Sumber KB aktif (`"local_json"` saat cold boot dari file seed, berubah sesuai `source` terakhir `/rag/sync`) |
| `embedding_backend` | `string` | `"hybrid_voyage"` | `"hybrid_voyage"` (Voyage AI + TF-IDF) atau `"local_tfidf"` (fallback lokal) |
| `doc_model` | `string` | `"voyage-4-lite"` | Model embedding untuk dokumen |
| `query_model` | `string` | `"voyage-4-lite"` | Model embedding untuk query user |
| `indexed_documents` | `integer` | `9` | Jumlah dokumen aktif di indeks FAISS |
| `catalog_items` | `integer` | `14` | Jumlah total layanan pada katalog aktif |
| `faiss_enabled` | `boolean` | `true` | `true` jika library `faiss-cpu` aktif |
| `last_synced_at` | `string` | `"2026-12-02T10:15:30.123456+00:00"` | Waktu sinkronisasi/muat terakhir (ISO-8601 UTC) |

**Contoh Response (`200 OK`):**
```json
{
  "status": "healthy",
  "source": "postgres_express",
  "embedding_backend": "hybrid_voyage",
  "doc_model": "voyage-4-lite",
  "query_model": "voyage-4-lite",
  "indexed_documents": 9,
  "catalog_items": 14,
  "faiss_enabled": true,
  "last_synced_at": "2026-12-02T10:15:30.123456+00:00"
}
```

---

## 5. Contoh Implementasi di Express (Debounced Sync + Self-Healing)

```js
// services/aiRagSync.js
const AI_SERVICE_URL = process.env.AI_SERVICE_URL;
const RAG_SYNC_SECRET = process.env.RAG_SYNC_SECRET;

let isCatalogSynced = false;
let syncTimer = null;

async function buildCatalogFromPostgres(db) {
  const rows = await db.query(
    `SELECT id, group_id, group_label, label, meta, price_label, price_numeric
     FROM services
     WHERE is_active = true
     ORDER BY group_order ASC, sort_order ASC`
  );

  const groupsMap = new Map();
  for (const row of rows.rows) {
    if (!groupsMap.has(row.group_id)) {
      groupsMap.set(row.group_id, {
        group_id: row.group_id,
        group_label: row.group_label,
        items: [],
      });
    }
    groupsMap.get(row.group_id).items.push({
      id: row.id,
      label: row.label,
      meta: row.meta || null,
      price: row.price_label,
      price_numeric: row.price_numeric,
    });
  }

  return {
    footnote: "Harga final setelah ditimbang di outlet.",
    groups: Array.from(groupsMap.values()),
  };
}

export async function syncCatalogToAI(db) {
  try {
    const catalog = await buildCatalogFromPostgres(db);
    if (catalog.groups.length === 0) return false;

    const res = await fetch(`${AI_SERVICE_URL}/api/v1/rag/sync`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Internal-Secret": RAG_SYNC_SECRET,
      },
      body: JSON.stringify({ source: "postgres_express", catalog }),
      signal: AbortSignal.timeout(8000),
    });

    if (!res.ok) {
      const errBody = await res.text();
      console.warn(`[AI RAG Sync] Gagal (${res.status}): ${errBody}`);
      isCatalogSynced = false;
      return false;
    }

    isCatalogSynced = true;
    return true;
  } catch (err) {
    console.warn("[AI RAG Sync] Error koneksi ke AI Service:", err.message);
    isCatalogSynced = false;
    return false;
  }
}

// Dipanggil setelah PATCH /api/services/:id berhasil update PostgreSQL (non-blocking)
export function scheduleCatalogSync(db, delayMs = 2500) {
  isCatalogSynced = false;
  clearTimeout(syncTimer);
  syncTimer = setTimeout(() => {
    void syncCatalogToAI(db);
  }, delayMs);
}

// Dipanggil di route POST /api/chat Express Gateway setelah menerima response dari AI Service
export function handleChatMetaSelfHealing(aiResponse, db) {
  const kbSource = aiResponse?.message?.meta?.kb_source;
  if (!isCatalogSynced || kbSource === "local_json") {
    scheduleCatalogSync(db, 100);
  }
}
```

---

## 6. Referensi HTTP Status Code & Error Handling

| Status Code | Endpoint Terkait | Penyebab Umum | Tindakan yang Disarankan di Express |
|---|---|---|---|
| `200 OK` | Semua | Request valid dan berhasil diproses | Tandai `isCatalogSynced = true` (untuk `/rag/sync`); teruskan hasil `/chat` ke frontend |
| `400 Bad Request` | `/chat`, `/rag/sync` | `/chat`: pesan terakhir bukan `"user"` atau spasi-saja. `/rag/sync`: tidak ada `catalog`/`documents`/`delete_document_ids`, dokumen berisi simbol tanpa kata valid, atau sisa dokumen `0` | Periksa input builder sebelum memanggil AI Service |
| `401 Unauthorized` | `/rag/sync` | Header `X-Internal-Secret` kosong atau tidak cocok dengan `RAG_SYNC_SECRET` di AI Service | Samakan environment variable `RAG_SYNC_SECRET` di Express dan AI Service |
| `422 Unprocessable Entity` | `/chat`, `/rag/sync` | `documents: []`, `catalog.groups: []`, duplikasi `id`, panjang field melebihi `max_length`, atau pesan chat `> 50` item / `> 4000` karakter | Cek detail field error pada array `detail[]` di response JSON |
| `503 Service Unavailable` | `/rag/sync`, `/predict-churn`, `/predict-demand` | `/rag/sync`: `APP_ENV` non-dev belum mengonfigurasi `RAG_SYNC_SECRET`. `/predict-churn` & `/predict-demand`: artefak model `.joblib` atau data historis tidak tersedia / gagal inferensi | Pada `/rag/sync`, set `RAG_SYNC_SECRET`. Pada `/predict-churn` & `/predict-demand`, Express menjalankan fallback lokal / baseline DB riil (tanpa angka fiktif) |
