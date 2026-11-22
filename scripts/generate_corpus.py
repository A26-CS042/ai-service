"""
Script Generator Dataset Korpus Chat WhatsApp JB Laundry (Program Asah 2026 - A26-CS042)
========================================================================================
Menghasilkan 2.000 sampel percakapan WhatsApp sintetis bahasa Indonesia realistis (Zero PII):
  - 4 Label Utama: PEMESANAN, TANYA_STATUS, TANYA_TARIF, KELUHAN (500 sampel per kelas)
  - Variasi katalog: CKR, CKE, CKK, SPREI, BED_COVER, SEPATU, JAS
  - Variasi slang, typo, singkatan, salam, format alamat & nama fiktif
  - Pembagian stratified train/val/test split (80:10:10 -> 1600 train, 200 val, 200 test)
  - Ekspor ke CSV dan JSONL di data/raw/ dan data/processed/

Author: Muhammad Ilham Fadly (AE) & Devano Abinaya Fathan (AE)
Issue: CS042-9 & CS042-28 & CS042-29
"""

import csv
import json
import os
import random
from typing import Any, Dict, List, Set

# Set random seed untuk reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# ========================================================================
# Kumpulan Komponen Kalimat & Bank Kata (Zero PII & Variasi Bahasa)
# ========================================================================

GREETINGS = [
    "halo min", "halo mas", "halo mbak", "pagi min", "selamat pagi min",
    "siang mas", "selamat siang jb laundry", "sore min", "selamat sore",
    "malam min", "halo jb laundry", "permisi min", "assalamualaikum min",
    "min", "mas", "mbak", "halo kak", "siang kak", "pagi kak", "halo",
    "slmt pagi min", "pgi min", "siang mas", "mlm min", "halo admin",
]

POLITE_PREFIX = [
    "mau tanya dong,", "mau tanya,", "nanya dong min,", "bisa tolong,",
    "numpang tanya,", "tolong dibantu,", "bisa minta tolong,",
    "mau info dong,", "punten min,", "mohon info,", "",
]

CLOSINGS = [
    "makasih ya min", "terima kasih mas", "thanks min", "tengkyu ya",
    "makasih banyak", "mohon infonya ya", "ditunggu responnya",
    "makasih min 🙏", "ditunggu kabarnya ya mas", "tks", "thx min",
    "makasi ya", "terima kasih banyak 🙏", "suwun min", "",
]

FICTITIOUS_NAMES = [
    "Budi", "Dewi", "Siti", "Andi", "Rizky", "Rina", "Agus", "Putri",
    "Fajar", "Lestari", "Hendra", "Nurul", "Bambang", "Wulan", "Bayu",
    "Maya", "Eko", "Dian", "Dimas", "Aulia", "Surya", "Indah", "Aris",
    "Fitri", "Gilang", "Tika", "Reza", "Sari", "Ilham", "Nabila",
    "Doni", "Ratna", "Yusuf", "Ayu", "Faisal", "Melati", "Aditya",
]

STREET_NAMES = [
    "Jl. Melati No. 12", "Jl. Mawar No. 45", "Jl. Anggrek No. 8",
    "Jl. Flamboyan No. 19", "Jl. Dahlia No. 3", "Jl. Kenanga No. 27",
    "Gg. Kancil RT 02/05 No. 7", "Gg. Kelinci RT 04/01",
    "Komplek Griya Asri Blok B3 No. 10", "Perumahan Taman Indah Blok C2",
    "Jl. Cempaka Putih No. 15", "Jl. Teratai Indah No. 22",
    "Kosan Putri Jl. Mawar 4", "Kosan Putra Hijau Jl. Merbabu 11",
    "Apartemen Green View Tower A No. 502", "Jl. Kebon Jeruk No. 33",
    "Gg. Melati 2 No. 8B", "Jl. Nusa Indah Blok D No. 6",
]

WEIGHT_NUMERICAL = [
    "2 kg", "2.5 kg", "3 kg", "3,5 kg", "4 kg", "4.5 kg", "5 kg",
    "5.5 kg", "6 kg", "7 kg", "8 kg", "10 kg", "12 kg", "15 kg",
    "2kg", "3kg", "4kg", "5kg", "6kg", "7kg", "8kg", "10kg",
]

WEIGHT_WORDS = [
    "dua kg", "dua kilo", "tiga kg", "tiga kilo", "empat kg", "empat kilo",
    "lima kg", "lima kilo", "enam kg", "tujuh kg", "delapan kilo", "sepuluh kg",
    "dua setengah kilo", "tiga setengah kg", "satu setengah kilo",
]

SERVICE_PACKAGES = [
    {"code": "CKR", "name": "Cuci Komplit Reguler", "terms": ["reguler", "reg", "cuci komplit reguler", "paket biasa", "standar", "cuci gosok reguler"]},
    {"code": "CKE", "name": "Cuci Komplit Express", "terms": ["express", "ekspres", "cuci express", "cuci komplit express", "paket express 1 hari"]},
    {"code": "CKK", "name": "Cuci Komplit Kilat", "terms": ["kilat", "cuci kilat", "cuci komplit kilat", "paket kilat 6 jam", "klt", "urgent kilat"]},
    {"code": "SPREI", "name": "Cuci Sprei", "terms": ["sprei", "seprei", "sprai", "cuci sprei", "sprei single", "sprei king size"]},
    {"code": "BED_COVER", "name": "Cuci Bed Cover", "terms": ["bed cover", "bedcover", "badcover", "selimut tebal", "cuci bedcover jumbo"]},
    {"code": "SEPATU", "name": "Cuci Sepatu", "terms": ["sepatu", "sepatu sneakers", "cuci sepatu", "sepatu kerja", "sepatu olahraga"]},
    {"code": "JAS", "name": "Cuci Jas", "terms": ["jas", "jas kerja", "cuci jas", "blazer", "setelan jas"]},
]

NOTE_IDS = [f"{n:04d}" for n in range(101, 999)]

# ========================================================================
# 1. Generator Kelas PEMESANAN (500 Sampel)
# ========================================================================

def generate_pemesanan_samples(target_count: int = 500) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    seen_texts: Set[str] = set()

    order_intents = [
        # Antar jemput / pickup
        ("mau pesan antar jemput {service} sekitar {weight}, alamat di {addr} a.n {name}", True),
        ("tolong jemput cucian {service} {weight} ya di {addr}, atas nama {name}", True),
        ("bisa pickup {service} hari ini? ada sekitar {weight} di {addr} nama {name}", True),
        ("min tolong kirim kurir jemput {service} {weight} ke {addr} an {name}", True),
        ("mau order cuci {service} {weight}, bisa ambil ke {addr}?", True),
        ("jemput laundry dong min, {service} {weight} di {addr}", True),
        ("min jmpt cucian saya ya {service} ada {weight} di {addr} an {name}", True),
        ("bisa ambil cucian {service} {weight} skrg gak di {addr}? nama saya {name}", True),
        ("min ada {service} {weight} mau dicuci, tolong dijemput di {addr}", True),
        ("mau laundry {service} sekitar {weight}, alamatnya di {addr} tolong dijemput ya", True),
        ("bisa tolong pickup {service} {weight} di {addr}? atas nama {name}", True),
        ("order laundry dong min, paket {service} {weight} jemput di {addr}", True),
        # Drop off / walk-in
        ("saya mau antar cucian {service} sekitar {weight} ke outlet, buka jam berapa ya?", False),
        ("nanti sore saya bawa {service} {weight} ke toko ya min", False),
        ("min mau nitip cuci {service} ada {weight}, ini langsung bawa ke outlet kan?", False),
        ("bisa cuci {service} {weight}? nanti siang saya anter sendiri ke laundry", False),
        ("mau drop off {service} {weight} nih min, tokonya msh buka?", False),
        # Tanpa alamat langsung tapi order
        ("mau cuci {service} dong min sekitar {weight}, bisa selesai kapan?", False),
        ("min tolong dong order {service} ada {weight}, jemputan ada jam brp?", False),
        ("pesan {service} {weight} ya min tolong diproses", False),
    ]

    unit_item_orders = [
        ("mau cuci {service} {count} buah tolong jemput di {addr} an {name}", True),
        ("min ada {service} {count} lembar mau dicuci express, alamat {addr} nama {name}", True),
        ("bisa cuci satuan {service} {count} pcs? jemput di {addr}", True),
        ("tolong laundry {service} {count} pasang ya min di {addr} an {name}", True),
        ("min order cuci {service} {count} potong, bisa diambil hari ini di {addr}?", True),
        ("mau cuci {service} {count} biji nih min, tolong jemput ya di {addr}", True),
    ]

    while len(samples) < target_count:
        greet = random.choice(GREETINGS)
        closing = random.choice(CLOSINGS)
        pkg = random.choice(SERVICE_PACKAGES)
        term = random.choice(pkg["terms"])
        name = random.choice(FICTITIOUS_NAMES)
        addr = random.choice(STREET_NAMES)

        is_unit = pkg["code"] in ["SPREI", "BED_COVER", "SEPATU", "JAS"]
        weight_val = None

        if is_unit and random.random() < 0.6:
            tmpl, has_meta = random.choice(unit_item_orders)
            count = random.choice(["1", "2", "3", "4", "dua", "tiga"])
            body = tmpl.format(service=term, count=count, addr=addr, name=name)
        else:
            tmpl, has_meta = random.choice(order_intents)
            if random.random() < 0.3:
                w_str = random.choice(WEIGHT_WORDS)
            else:
                w_str = random.choice(WEIGHT_NUMERICAL)
            body = tmpl.format(service=term, weight=w_str, addr=addr, name=name)

        parts = [p for p in [greet, body, closing] if p]
        full_text = " ".join(parts).strip()

        # Normalisasi spasi
        full_text = " ".join(full_text.split())

        if full_text in seen_texts:
            continue

        seen_texts.add(full_text)
        samples.append({
            "raw_text": full_text,
            "intent": "PEMESANAN",
            "service_code": pkg["code"],
            "service_name": pkg["name"],
        })

    return samples

# ========================================================================
# 2. Generator Kelas TANYA_STATUS (500 Sampel)
# ========================================================================

def generate_tanya_status_samples(target_count: int = 500) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    seen_texts: Set[str] = set()

    status_templates = [
        "cucian atas nama {name} nomor nota {nota} sudah selesai belum ya?",
        "mau tanya nota {nota} atas nama {name} apa sudah beres?",
        "cucian saya no nota {nota} kira-kira kapan bisa diambil ya?",
        "halo min, nota {nota} a.n {name} udah siap diambil belum ya?",
        "cucian no {nota} apa sudah selesai disetrika?",
        "apakah laundry atas nama {name} nota {nota} sudah bisa diambil hari ini?",
        "mau cek status cucian nota {nota} min, udah selesai blm?",
        "min, cucian {service} saya kemarin nota {nota} udah beres belum?",
        "cek nota {nota} dong min, udah siap dianter belum?",
        "pesanan atas nama {name} no nota {nota} kapan diantar ya?",
        "min nota {nota} atas nama {name} udah selesai dicuci apa belum ya?",
        "cucian saya kemarin yg {weight} nomor nota {nota} udah selesai mas?",
        "mau tanya status orderan no nota {nota} an {name} dong min",
        "nota {nota} udah beres belum mas? mau saya ambil sore ini",
        "halo mas, apakah cucian {service} nota {nota} sudah selesai?",
        "cucian no nota {nota} udah siap diambil sekarang belum ya min?",
        "mau tanya progress cucian nota {nota} atas nama {name} min",
        "min cucian saya yg diantar kemarin nota {nota} udah selesai blm?",
        "tolong cek nota {nota} min, janjinya siang ini selesai apa sudah siap?",
        "apakah cucian nomor nota {nota} sudah ready min?",
        "min nota {nota} udah kelar belum ya? kalau sudah mau saya jemput ke toko",
        "halo min mau tanya laundry nota {nota} an {name} apa udah siap?",
        "baju saya nota {nota} udah wangi dan selesai disetrika blm ya min?",
        "cek nota {nota} dong min, udah diantar kurir belum?",
        "min tolong cek dong nota {nota} kira kira selesai jam berapa ya?",
    ]

    while len(samples) < target_count:
        greet = random.choice(GREETINGS)
        closing = random.choice(CLOSINGS)
        name = random.choice(FICTITIOUS_NAMES)
        nota = random.choice(NOTE_IDS)
        pkg = random.choice(SERVICE_PACKAGES)
        term = random.choice(pkg["terms"])
        weight = random.choice(WEIGHT_NUMERICAL)
        tmpl = random.choice(status_templates)

        body = tmpl.format(name=name, nota=nota, service=term, weight=weight)
        parts = [p for p in [greet, body, closing] if p]
        full_text = " ".join(" ".join(parts).split())

        if full_text in seen_texts:
            continue

        seen_texts.add(full_text)
        samples.append({
            "raw_text": full_text,
            "intent": "TANYA_STATUS",
            "service_code": pkg["code"],
            "service_name": pkg["name"],
        })

    return samples

# ========================================================================
# 3. Generator Kelas TANYA_TARIF (500 Sampel)
# ========================================================================

def generate_tanya_tarif_samples(target_count: int = 500) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    seen_texts: Set[str] = set()

    pricing_templates = [
        "mau tanya tarif cuci {service} berapa ya per kilo?",
        "berapa biaya cuci {service} di jb laundry?",
        "ongkir antar jemput ke {addr} berapa ya min?",
        "kalo mau cuci {service} harganya berapaan ya min?",
        "pricelist cuci kiloan sama satuan ada min?",
        "mau nanya harga cuci {service} {count} biji berapa ya?",
        "tarif cuci {service} per kg berapa mas? minimal berapa kilo?",
        "kalo cuci express 1 hari selesai kena biaya berapa per kg?",
        "biaya laundry {service} ukuran besar berapa min?",
        "min mau nanya kalo cuci kiloan reguler sama kilat beda harganya berapa?",
        "apakah ada promo atau diskon untuk cuci {service} min?",
        "ongkos kirim pickup daerah sekitar {addr} kena berapa ya?",
        "berapa tarif cuci {service} ya min? ada daftar harganya?",
        "min mau tanya harga cuci satuan untuk {service} berapaan?",
        "kalo cucian sekitar {weight} paket {service} total biayanya berapa ya?",
        "mau tanya pricelist lengkap jb laundry dong min",
        "cuci komplit {service} per kg nya kena berapa ya mas?",
        "min kalo jemput ke {addr} gratis ongkir apa bayar lagi?",
        "harga cuci bersih setrika {service} berapaan ya min?",
        "mau tanya biaya cuci {service} dan berapa lama pengerjaannya ya?",
        "bisa minta daftar harga cuci kiloan dan satuan jb laundry min?",
        "kalo cuci {service} ada minimal berat gak min?",
        "berapa harga cuci {service} per lembar / pasang min?",
        "min tarif laundry {service} berapa ya? mau ngitung budget dulu",
        "kalo nyuci {service} {weight} habis berapa ya kira kira min?",
    ]

    while len(samples) < target_count:
        greet = random.choice(GREETINGS)
        closing = random.choice(CLOSINGS)
        pkg = random.choice(SERVICE_PACKAGES)
        term = random.choice(pkg["terms"])
        addr = random.choice(STREET_NAMES)
        weight = random.choice(WEIGHT_NUMERICAL)
        count = random.choice(["1", "2", "3", "sepasang", "selembar"])
        tmpl = random.choice(pricing_templates)

        body = tmpl.format(service=term, addr=addr, weight=weight, count=count)
        parts = [p for p in [greet, body, closing] if p]
        full_text = " ".join(" ".join(parts).split())

        if full_text in seen_texts:
            continue

        seen_texts.add(full_text)
        samples.append({
            "raw_text": full_text,
            "intent": "TANYA_TARIF",
            "service_code": pkg["code"],
            "service_name": pkg["name"],
        })

    return samples

# ========================================================================
# 4. Generator Kelas KELUHAN (500 Sampel)
# ========================================================================

def generate_keluhan_samples(target_count: int = 500) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    seen_texts: Set[str] = set()

    complaint_templates = [
        "min kok baju saya ada yang kelunturan warna merah ya di nota {nota}?",
        "halo mas, pas saya cek di rumah ada 1 kaos yang hilang di nota {nota} atas nama {name}",
        "cucian nota {nota} pas dibuka masih bau apek min, tolong dicuci ulang dong",
        "kecewa nih min, janjinya jam 2 siang beres tapi nota {nota} sampai sekarang belum selesai",
        "celana jeans saya di nota {nota} ada noda minyak yang belum hilang min, padahal kemarin sudah dibilang",
        "kancing kemeja kerja saya copot 2 biji pas disetrika di nota {nota}, tolong lebih teliti",
        "min baju saya ketuker sama punya orang lain nih di nota {nota}, bukan ukuran saya",
        "cucian saya di nota {nota} kok kusut banget ya mas? kayak gak disetrika",
        "min kurir jemputannya gak datang-datang dari tadi, padahal janjinya jam 10 pagi",
        "halo jb laundry, nota {nota} bajunya ada yang robek di bagian lengan, ini gimana pertanggungjawabannya?",
        "min noda di kerah baju putih nota {nota} masih kotor banget, bisa dicuci ulang gak?",
        "pakaian saya kurang 2 potong di nota {nota} an {name}, tolong dicek di outlet",
        "kemarin bilangnya paket express 1 hari selesai, kok ini udah 2 hari nota {nota} belum kelar?",
        "cucian {service} saya di nota {nota} masih agak basah dan bau lembab min",
        "min ini baju anak saya kenapa luntur parah ya di nota {nota}? kecewa banget",
        "kok nota {nota} tagihannya beda sama kesepakatan awal ya min? katanya gratis ongkir",
        "min tolong dong ada jilbab sutra saya yang rusak pinggirannya di nota {nota}",
        "baju putih saya di nota {nota} jadi agak kekuningan min, tolong dicek deterjennya",
        "cucian saya tertukar min, di nota {nota} ada baju orang lain yang masuk ke plastik saya",
        "katanya selesai kemarin sore nota {nota}, pas saya datang ke outlet malah belum disetrika",
        "min sprei saya di nota {nota} ada robek kecil di sudutnya, kemarin sebelum dicuci masih utuh",
        "sepatu saya di nota {nota} warnanya pudar setelah dicuci min, gimana ini solusinya?",
        "min baju batik saya di nota {nota} luntur ke kemeja putih, tolong pertanggungjawabannya",
        "cucian nota {nota} aromanya kurang wangi dan masih terasa kotor min",
        "min kurir pengantarannya salah alamat kirim nota {nota}, tolong segera dihubungi kurirnya",
    ]

    while len(samples) < target_count:
        greet = random.choice(GREETINGS)
        closing = random.choice(CLOSINGS)
        nota = random.choice(NOTE_IDS)
        name = random.choice(FICTITIOUS_NAMES)
        pkg = random.choice(SERVICE_PACKAGES)
        term = random.choice(pkg["terms"])
        tmpl = random.choice(complaint_templates)

        body = tmpl.format(nota=nota, name=name, service=term)
        parts = [p for p in [greet, body, closing] if p]
        full_text = " ".join(" ".join(parts).split())

        if full_text in seen_texts:
            continue

        seen_texts.add(full_text)
        samples.append({
            "raw_text": full_text,
            "intent": "KELUHAN",
            "service_code": pkg["code"],
            "service_name": pkg["name"],
        })

    return samples

# ========================================================================
# Main Generation & Split Logic
# ========================================================================

def main():
    print("[1/5] Memulai generasi 500 sampel per kelas intent...")
    pemesanan = generate_pemesanan_samples(500)
    print(f"      - PEMESANAN  : {len(pemesanan)} sampel unik")
    tanya_status = generate_tanya_status_samples(500)
    print(f"      - TANYA_STATUS: {len(tanya_status)} sampel unik")
    tanya_tarif = generate_tanya_tarif_samples(500)
    print(f"      - TANYA_TARIF : {len(tanya_tarif)} sampel unik")
    keluhan = generate_keluhan_samples(500)
    print(f"      - KELUHAN     : {len(keluhan)} sampel unik")

    all_samples: List[Dict[str, Any]] = []
    train_samples: List[Dict[str, Any]] = []
    val_samples: List[Dict[str, Any]] = []
    test_samples: List[Dict[str, Any]] = []

    # Stratified split 80:10:10 (400 train, 50 val, 50 test per class)
    for class_samples in [pemesanan, tanya_status, tanya_tarif, keluhan]:
        random.shuffle(class_samples)
        train_part = class_samples[:400]
        val_part = class_samples[400:450]
        test_part = class_samples[450:500]

        for s in train_part:
            s["split"] = "train"
        for s in val_part:
            s["split"] = "val"
        for s in test_part:
            s["split"] = "test"

        train_samples.extend(train_part)
        val_samples.extend(val_part)
        test_samples.extend(test_part)
        all_samples.extend(class_samples)

    # Acak urutan gabungan
    random.shuffle(all_samples)
    random.shuffle(train_samples)
    random.shuffle(val_samples)
    random.shuffle(test_samples)

    # Assign ID unik
    for idx, s in enumerate(all_samples, start=1):
        s["id"] = f"CHAT-{idx:04d}"

    print(f"[2/5] Distribusi Dataset:")
    print(f"      - Total Korpus: {len(all_samples)} sampel")
    print(f"      - Train (80%) : {len(train_samples)} sampel (400 per kelas)")
    print(f"      - Val   (10%) : {len(val_samples)} sampel (50 per kelas)")
    print(f"      - Test  (10%) : {len(test_samples)} sampel (50 per kelas)")

    # Buat direktori output
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # [3/5] Simpan data/raw (JSONL & CSV)
    raw_jsonl_path = "data/raw/whatsapp_chat_corpus.jsonl"
    raw_csv_path = "data/raw/whatsapp_chat_corpus.csv"

    with open(raw_jsonl_path, "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    fields = ["id", "raw_text", "intent", "service_code", "service_name", "split"]
    with open(raw_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in all_samples:
            writer.writerow({k: s.get(k, "") for k in fields})

    print(f"[3/5] Data Raw tersimpan di:")
    print(f"      - {raw_jsonl_path}")
    print(f"      - {raw_csv_path}")

    # [4/5] Simpan data/processed (train, val, test JSONL & CSV)
    splits = [
        ("train", train_samples),
        ("val", val_samples),
        ("test", test_samples),
    ]

    for name, data_part in splits:
        jsonl_path = f"data/processed/{name}.jsonl"
        csv_path = f"data/processed/{name}.csv"

        with open(jsonl_path, "w", encoding="utf-8") as f:
            for s in data_part:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for s in data_part:
                writer.writerow({k: s.get(k, "") for k in fields})

    print("[4/5] Data Processed tersimpan di data/processed/ (train/val/test .jsonl & .csv)")

    # [5/5] Buat Dokumentasi Dataset Card
    card_path = "data/DATASET_CARD.md"
    with open(card_path, "w", encoding="utf-8") as f:
        f.write("""# 📊 Dataset Card: Korpus Chat WhatsApp JB Laundry (Program Asah 2026)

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
""")

    print(f"[5/5] Dataset Card berhasil dibuat di: {card_path}")
    print("\n[SELESAI] Generasi dataset 2.000 sampel tuntas 100%!")

if __name__ == "__main__":
    main()
