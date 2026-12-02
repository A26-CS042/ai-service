# Panduan Integrasi Chatbot Multi-Turn & Dynamic RAG Sync (Tim FS)

Dokumen ini menjelaskan cara menghubungkan **Express Backend Gateway** dan **Frontend Website (`jb-laundry-pos`)** ke microservice AI (`ai-service`) untuk fitur:
1. **Chatbot Pelanggan Multi-Turn** (`POST /api/v1/chat`)
2. **Sinkronisasi Harga Katalog & Knowledge Base Dinamis** (`POST /api/v1/rag/sync`)
3. **Pemantauan Status Indeks RAG** (`GET /api/v1/rag/status`)

> **Arsitektur Backend Gateway:** Browser/Frontend **tidak boleh** memanggil `ai-service` secara langsung. Seluruh request dari React harus melewati Express Backend terlebih dahulu agar `RAG_SYNC_SECRET` tetap aman dan Express dapat mengeksekusi `server_action` terhadap PostgreSQL.

---

## 1. Daftar Endpoint & Alias Rute

| Endpoint Standar | Alias Kompatibilitas Express | Method | Fungsi |
|---|---|---|---|
| `/api/v1/chat` | `/api/v1/ai/chat`, `/api/chat`, `/api/ai/chat` | `POST` | Inferensi chatbot multi-turn (UDRIL + FAISS RAG + UI blocks + `server_action`) |
| `/api/v1/rag/sync` | `/api/v1/ai/rag/sync`, `/api/rag/sync`, `/api/ai/rag/sync` | `POST` | Sinkronisasi katalog harga dan/atau dokumen FAQ dari PostgreSQL ke AI Service |
| `/api/v1/rag/status` | `/api/v1/ai/rag/status`, `/api/rag/status`, `/api/ai/rag/status` | `GET` | Cek sumber KB aktif (`local_json` vs `postgres_express`), jumlah dokumen, dan backend embedding |

---

## 2. Chatbot Multi-Turn (`POST /api/v1/chat`)

### A. Request Payload

```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "messages": [
    {
      "role": "user",
      "content": "Pak, cuci express 24 jam per kilo berapa?"
    },
    {
      "role": "assistant",
      "content": "Bisa, Kak. Berikut tarif layanan yang Kakak tanyakan:"
    },
    {
      "role": "user",
      "content": "Oke mau pesan 4 kg, jemput di Jl. Melati No. 4"
    }
  ]
}
```

**Batas Validasi Input:**
- `session_id`: opsional, maksimal `128` karakter.
- `messages`: wajib diisi (`1`–`50` pesan). Pesan terakhir **harus** memiliki `role: "user"` dan `content` tidak kosong (panjang `1`–`4000` karakter per pesan).

### B. Response Payload (`200 OK`)

```json
{
  "status": "success",
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "message": {
    "role": "assistant",
    "text": "Siap, Kak. Lokasi penjemputan sudah saya siapkan—silakan lengkapi form pick-up di bawah ya.",
    "blocks": [
      {
        "type": "action_card",
        "variant": "pickup_form",
        "title": "Isi Form Pick-Up & Checklist Cucian",
        "description": "Biar jumlah baju & jenis totebag tercatat rapi sebelum dijemput.",
        "cta_label": "Buka Form Pick-Up",
        "action": "OPEN_PICKUP_FORM",
        "prefill": {
          "customer_name": null,
          "pickup_address": "Jl. Melati No. 4",
          "clothing_type": "BIASA",
          "laundry_type": "EXPRESS",
          "additional_service": "TIDAK_ADA",
          "estimated_weight_kg": 4.0,
          "notes": null
        }
      }
    ],
    "meta": {
      "routing_zone": "UNCERTAIN_ESCALATE",
      "classifier_top_intent": "PEMESANAN",
      "classifier_confidence": 0.68,
      "classifier_margin": 0.45,
      "classifier_entropy": 0.51,
      "resolved_intents": ["PEMESANAN"],
      "source_label": "Pemesanan · dijawab otomatis",
      "rag_used": true,
      "retrieved_doc_ids": ["kb_pickup_delivery"],
      "kb_source": "postgres_express",
      "is_fallback": false,
      "processing_time_ms": 842.15
    },
    "quick_replies": [
      "Bisa bayar pakai QRIS?",
      "Buka sampai jam berapa?"
    ]
  },
  "server_action": null
}
```

### C. Cara Menangani `blocks[]` di Frontend (Server-Driven UI)

AI Service dapat mengembalikan `0`, `1`, atau lebih block di `message.blocks[]` (misalnya pada multi-intent):

1. **`type: "price_table"`**
   - Render tabel harga per `groups[].items[]` (`label`, `meta`, `price`).
   - Item dengan `highlighted: true` beri warna sorotan agar fokus pertanyaan pelanggan langsung terlihat.
   - Tampilkan `footnote` di bagian bawah tabel (misal `"Harga final setelah ditimbang di outlet."`).
2. **`type: "action_card"`**
   - Render tombol CTA (`cta_label`, misal `"Buka Form Pick-Up"`).
   - Saat diklik, buka modal/drawer Form Pick-Up dan isi otomatis nilai awal form dari objek `prefill` (`customer_name`, `pickup_address`, `clothing_type`, `laundry_type`, `additional_service`, `estimated_weight_kg`, `notes`).
3. **`type: "complaint_card"`**
   - Render kartu konfirmasi penerimaan keluhan dengan `title`, `description`, `status_label`, serta `order_id` jika ada.
   - Jika `cta_whatsapp: true`, tampilkan tombol shortcut `wa.me` untuk eskalasi langsung ke admin/pemilik.

### D. Cara Menangani `server_action` di Express Gateway

Sebelum mengembalikan response ke browser, Express perlu memeriksa `aiRes.server_action`:

- **`server_action.type === "LOOKUP_ORDER"`**:
  - Query tabel pesanan di PostgreSQL menggunakan `order_id` (misal `"JB-205"`) dan/atau `customer_name`.
  - Lampirkan hasil lookup (status cucian, estimasi selesai, total tagihan) ke response Express untuk ditampilkan di chat widget.
- **`server_action.type === "CREATE_COMPLAINT"`**:
  - Simpan record keluhan baru ke tabel keluhan/notifikasi pemilik di PostgreSQL memakai `order_id` dan `complaint_summary`, agar pemilik outlet (Bapak Mujahidin) langsung melihat laporan di dashboard POS.

---

## 3. Sinkronisasi Harga & Knowledge Base (`POST /api/v1/rag/sync`)

### A. Aturan Keamanan (`X-Internal-Secret` & Fail-Closed)

- Set environment variable yang sama pada Express dan AI Service:
  ```env
  RAG_SYNC_SECRET="<random-secret-minimal-32-karakter>"
  ```
- Pada AI Service di environment non-development (`APP_ENV=production` / `staging`), endpoint `/api/v1/rag/sync` bersifat **fail-closed**:
  - Jika `RAG_SYNC_SECRET` kosong di server AI -> mengembalikan **HTTP `503 Service Unavailable`**.
  - Jika header `X-Internal-Secret` tidak dikirim atau salah -> mengembalikan **HTTP `401 Unauthorized`**.
- Hanya pada `APP_ENV=development` dengan `RAG_SYNC_SECRET=""` endpoint boleh diakses tanpa secret untuk memudahkan pengujian lokal.

### B. Alur Update Harga dari Dashboard POS (Cukup Kirim `catalog`)

Tim FS **tidak perlu merangkai teks prosa RAG secara manual**. Saat pemilik UMKM mengubah harga layanan di POS:

```
Pemilik ubah harga -> Express UPDATE tabel services -> Express return 200 OK ke POS
                                                   -> Background sync kirim catalog[] ke AI
```

Ketika AI Service menerima payload yang hanya berisi `catalog` (tanpa `documents`):
1. Katalog harga (`price_table` dan ringkasan prompt LLM) langsung diperbarui.
2. AI Service **otomatis men-generate ulang chunk dokumen tarif** (`kb_tarif_<group_id>`) dari `catalog` terbaru sehingga harga di retrieval RAG tidak pernah ketinggalan atau bentrok.
3. Seluruh dokumen FAQ non-tarif (`kb_operasional`, `kb_pembayaran`, `kb_pickup_delivery`, `kb_lacak_status`, `kb_keluhan_garansi`, dan promo) **tetap dipertahankan**.
4. Berkat SHA-256 cache per dokumen, hanya grup yang harganya berubah yang di-embed ulang ke Voyage AI.

**Contoh Payload Catalog-Only Sync:**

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
          {
            "id": "reguler",
            "label": "Reguler",
            "meta": "3 hari",
            "price": "Rp7.000/kg",
            "price_numeric": 7000
          },
          {
            "id": "express",
            "label": "Express",
            "meta": "24 jam",
            "price": "Rp10.000/kg",
            "price_numeric": 10000
          }
        ]
      }
    ]
  }
}
```

### C. Mode Update `documents`: `replace` vs `upsert` + `delete_document_ids`

Jika Express juga mengelola dokumen FAQ atau promo dinamis, gunakan kombinasi berikut agar tidak terjadi duplikasi atau kehilangan FAQ bawaan:

| Skenario | `mode` | Field yang Dikirim | Efek di AI Service |
|---|---|---|---|
| Update harga dari tabel `services` | *(abaikan)* | `catalog` saja | Mengganti snapshot `catalog` + auto-regenerate chunk tarif; FAQ lama aman |
| Tambah / ubah 1–2 promo atau FAQ tanpa menghapus FAQ lain | `"upsert"` | `documents` (+ opsional `catalog`) | Timpa dokumen jika `id` sudah ada; tambah jika `id` baru; dokumen lain tetap ada |
| Hapus promo yang sudah kedaluwarsa | *(opsional)* | `delete_document_ids: ["kb_promo_desember"]` | Menghapus dokumen dengan `id` tersebut dan membersihkan cache embedding lama |
| Kirim ulang seluruh snapshot KB (tarif + semua FAQ) | `"replace"` | `catalog` + `documents` lengkap | Mengganti seluruh daftar dokumen dengan snapshot baru dari Express |

**Contoh `upsert` promo baru tanpa menimpa FAQ lain:**

```json
{
  "source": "postgres_express",
  "mode": "upsert",
  "documents": [
    {
      "id": "kb_promo_ramadan",
      "category": "promo",
      "title": "Promo Cuci Bed Cover Ramadan",
      "content": "Diskon 10% untuk layanan Cuci Satuan Bed Cover setiap hari Senin sampai Kamis.",
      "keywords": ["promo", "diskon", "bed cover", "ramadan"],
      "catalog_ids": ["bed_cover"]
    }
  ]
}
```

---

## 4. Contoh Implementasi di Express (Debounced Sync + Self-Healing Render)

Karena indeks RAG berada di memori `ai-service`, instance **Render Free Tier** yang sempat *sleep* lalu bangun akan kembali ke seed `app/data/knowledge_base.json` (`kb_source: "local_json"`). Gunakan pola berikut di Express agar data PostgreSQL selalu tersinkron otomatis:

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

// Dipanggil di route POST /api/chat Express Gateway
export function handleChatMetaSelfHealing(aiResponse, db) {
  const kbSource = aiResponse?.message?.meta?.kb_source;
  if (!isCatalogSynced || kbSource === "local_json") {
    scheduleCatalogSync(db, 100);
  }
}
```

---

## 5. Batas Payload & Kode Error API

### Batas Validasi `POST /api/v1/rag/sync`

- `catalog.groups`: `1`–`20` grup, `group_id` unik (`1`–`64` karakter).
- `catalog.groups[].items`: `1`–`50` item per grup, `id` unik di seluruh katalog (`1`–`64` karakter), `price_numeric >= 0`.
- `documents`: `1`–`100` dokumen per request (`documents: []` ditolak), `id` unik (`1`–`64` karakter), `title` max `200` karakter, `content` max `4000` karakter.
- `delete_document_ids`: `1`–`100` ID unik.
- Seluruh field string wajib tidak boleh kosong atau berisi spasi saja.

### Referensi HTTP Status Code

| Status Code | Penyebab Umum | Tindakan di Express |
|---|---|---|
| `200 OK` | Sinkronisasi atau inferensi chat berhasil | Tandai `isCatalogSynced = true` |
| `400 Bad Request` | Payload tidak menyertakan `catalog`/`documents`/`delete_document_ids`, teks dokumen tidak memiliki token alfabet/angka valid, atau hasil sync menyisakan 0 dokumen | Periksa builder payload sebelum kirim ulang |
| `401 Unauthorized` | Header `X-Internal-Secret` kosong atau tidak cocok dengan `RAG_SYNC_SECRET` di AI Service | Samakan env `RAG_SYNC_SECRET` di kedua layanan |
| `422 Unprocessable Entity` | `documents: []`, `catalog.groups: []`, duplikasi `id`, melebihi `max_length`, atau pesan chat > 4000 karakter / > 50 item | Periksa detail field error di `detail[]` |
| `503 Service Unavailable` | `APP_ENV` AI Service bukan `"development"`, tetapi `RAG_SYNC_SECRET` belum diset di environment server AI | Set `RAG_SYNC_SECRET` pada dashboard Render AI Service |
