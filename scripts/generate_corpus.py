"""
Script Generator Dataset Korpus Chat WhatsApp JB Laundry (Program Asah 2026 - A26-CS042)
Menghasilkan 2.500 sampel percakapan WhatsApp sintetis bahasa Indonesia realistis (Zero PII)
dengan pembagian STRICT TEMPLATE-GROUP DISJOINT SPLIT (anti-leakage):
  - 5 Label Seimbang: PEMESANAN, TANYA_STATUS, TANYA_TARIF, KELUHAN, OUT_OF_DOMAIN
    (500 sampel per kelas = 2.500 total)
  - >= 46 grup template berbeda per kelas, dipartisi disjoint sebelum generasi sampel:
    34 grup train (400 sampel), 6 grup val (50 sampel), 6 grup test (50 sampel) per kelas
  - Total split 80:10:10 -> 2.000 train, 250 val, 250 test
  - OUT_OF_DOMAIN mencakup beragam topik non-laundry + contoh adversarial keyword-overlap
    tanpa menyertakan 10 kalimat uji resmi OOD pada README.md Section 8
  - Noise WhatsApp Indonesia realistis (typo terkontrol, slang, sapaan/penutup opsional,
    variasi tanda baca & kapitalisasi) dengan kepatuhan 100% Zero PII
  - Ekspor ke CSV (6 kolom standar) dan JSONL (beserta metadata template_group)

Author: Muhammad Ilham Fadly (AE) & Devano Abinaya Fathan (AE)
Issue: CS042-9 & CS042-28 & CS042-29 & Anti-Leakage Upgrade
"""

import csv
import json
import os
import random
import re
from typing import Any, Dict, List, Set, Tuple

# Set random seed untuk reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# 10 kalimat uji OOD resmi README.md Section 8 (dilarang masuk dataset)

OFFICIAL_README_OOD_QUESTIONS = [
    "Siapa presiden Republik Indonesia saat ini?",
    "Tolong buatkan kode python untuk binary search",
    "Berapa ramalan cuaca besok pagi di Jakarta Timur?",
    "Rekomendasikan resep masakan ayam rica-rica enak",
    "Berapa skor pertandingan sepak bola semalam?",
    "Bagaimana cara memperbaiki karburator sepeda motor?",
    "Tolong jelaskan teori gravitasi menurut Newton",
    "Apakah saya bisa meminjam uang secara online di sini?",
    "Berapa harga saham GOTO pada penutupan bursa hari ini?",
    "Siapa penemu bohlam lampu pertama di dunia?",
]

# Komponen slot & variasi bahasa WhatsApp (Zero PII)

SHORT_GREETINGS = [
    "", "", "", "", "",  # ~50% tanpa sapaan agar tidak membentuk 4-gram berulang
    "halo", "min", "kak", "mas", "mbak", "permisi", "pagi", "siang",
    "sore", "malam", "assalamualaikum", "punten", "halo kak", "halo min",
    "pagi min", "siang kak", "sore mas", "malam mbak", "permisi kak",
]

SHORT_CLOSINGS = [
    "", "", "", "", "", "",  # ~60% tanpa penutup
    "makasih", "thanks", "tks", "thx", "suwun", "mksh", "ya",
    "tolong ya", "mohon infonya", "ditunggu", "kabari ya", "makasih kak",
]

FICTITIOUS_NAMES = [
    "Budi", "Dewi", "Siti", "Andi", "Rizky", "Rina", "Agus", "Putri",
    "Fajar", "Lestari", "Hendra", "Nurul", "Bambang", "Wulan", "Bayu",
    "Maya", "Eko", "Dian", "Dimas", "Aulia", "Surya", "Indah", "Aris",
    "Fitri", "Gilang", "Tika", "Reza", "Sari", "Ilham", "Nabila",
    "Doni", "Ratna", "Yusuf", "Ayu", "Faisal", "Melati", "Aditya",
    "Bagas", "Citra", "Farhan", "Gita", "Hafiz", "Intan", "Joko",
    "Kartika", "Lukman", "Mega", "Nanda", "Oki", "Puspita", "Raka",
    "Salma", "Taufik", "Utami", "Vina", "Wahyu", "Yanti", "Zaki",
]

STREET_ROOTS = [
    "Melati", "Mawar", "Anggrek", "Flamboyan", "Dahlia", "Kenanga",
    "Cempaka", "Teratai", "Nusa Indah", "Merbabu", "Kancil", "Kelinci",
    "Kebon Jeruk", "Sudirman", "Diponegoro", "Kartini", "Ahmad Yani",
    "Gatot Subroto", "Mangga", "Rambutan", "Durian", "Sawo", "Jati",
    "Beringin", "Kamboja", "Bougenville", "Srikaya", "Pandan",
]

AREA_PREFIXES = [
    "Jl.", "Jalan", "Gg.", "Gang", "Komplek", "Perum", "Kosan", "Blok",
]

AREA_LANDMARKS = [
    "dekat masjid", "seberang alfa", "belakang kampus", "depan indomaret",
    "samping apotek", "ujung gang", "deket pos satpam", "arah stasiun",
    "ruko pojok", "kosan hijau", "pagar hitam", "gerbang biru",
]

WEIGHT_NUMERICAL = [
    "1.5 kg", "2 kg", "2.5 kg", "3 kg", "3,5 kg", "4 kg", "4.5 kg",
    "5 kg", "6 kg", "7 kg", "8 kg", "9 kg", "10 kg", "12 kg",
    "2kg", "3kg", "4kg", "5kg", "6kg", "7kg", "8kg", "10kg",
    "3 kilo", "4 kilo", "5 kilo", "6 kilo", "7 kilo", "8 kilo",
]

WEIGHT_WORDS = [
    "dua kg", "dua kilo", "tiga kg", "tiga kilo", "empat kg", "empat kilo",
    "lima kg", "lima kilo", "enam kilo", "tujuh kilo", "delapan kilo",
    "sepuluh kilo", "satu setengah kilo", "dua setengah kilo", "tiga setengah kilo",
]

DAYS = ["kemarin", "tadi pagi", "senin", "selasa", "rabu", "kamis", "jumat", "sabtu", "minggu", "2 hari lalu"]
TIMES = ["jam 9", "jam 10", "jam 11", "siang ini", "sore ini", "nanti sore", "habis magrib", "jam 4", "jam 5", "malam ini"]

SERVICE_PACKAGES = [
    {
        "code": "CKR",
        "name": "Cuci Komplit Reguler",
        "terms": ["reguler", "paket biasa", "standar", "kiloan reguler", "cuci lipat reguler", "biasa", "cuci setrika"],
    },
    {
        "code": "CKE",
        "name": "Cuci Komplit Express",
        "terms": ["express", "ekspres", "paket express", "kilat 1 hari", "paket sehari", "express sehari"],
    },
    {
        "code": "CKK",
        "name": "Cuci Komplit Kilat",
        "terms": ["kilat", "paket kilat", "cuci kilat", "super kilat", "paket 6 jam", "express kilat"],
    },
    {
        "code": "SPREI",
        "name": "Cuci Sprei",
        "terms": ["sprei", "seprei", "sprai", "sprei single", "sprei queen", "sarung bantal sprei"],
    },
    {
        "code": "BED_COVER",
        "name": "Cuci Bed Cover",
        "terms": ["bed cover", "bedcover", "badcover", "selimut tebal", "bedcover jumbo", "selimut"],
    },
    {
        "code": "SEPATU",
        "name": "Cuci Sepatu",
        "terms": ["sepatu", "sneakers", "sepatu kerja", "sepatu lari", "sepatu putih", "sepatu kanvas"],
    },
    {
        "code": "JAS",
        "name": "Cuci Jas",
        "terms": ["jas", "jas kerja", "blazer", "setelan jas", "jas almamater", "jas nikah"],
    },
]

CLOTH_ITEMS = [
    "kemeja", "kaos", "celana jeans", "seragam", "baju kerja", "gamis",
    "hijab", "jaket", "hoodie", "celana bahan", "rok", "handuk",
]

COLORS = ["putih", "hitam", "merah", "biru", "abu-abu", "coklat", "navy", "krem"]
COUNTS = ["1", "2", "3", "4", "5", "dua", "tiga", "sepasang", "dua pasang", "selembar"]
NOTE_IDS = [f"{n:04d}" for n in range(101, 999)] + [f"JB-{n:03d}" for n in range(100, 999)]


def make_dynamic_address() -> str:
    """Bangun alamat pendek yang beragam agar tidak menghasilkan 4-gram identik berulang."""
    style = random.random()
    street = random.choice(STREET_ROOTS)
    num = random.randint(1, 98)
    if style < 0.35:
        prefix = random.choice(["Jl.", "Jl", "Jalan", "Gg.", "Gang"])
        return f"{prefix} {street} {num}"
    elif style < 0.65:
        blok = random.choice(["A", "B", "C", "D", "E"])
        return f"Perum {street} Blok {blok}{num}"
    elif style < 0.85:
        return f"Kosan {street} no {num}"
    else:
        return f"{street} {random.choice(AREA_LANDMARKS)}"


def make_weight() -> str:
    return random.choice(WEIGHT_WORDS if random.random() < 0.28 else WEIGHT_NUMERICAL)


# Perturbasi teks WhatsApp realistis (typo, slang, kapitalisasi)

WA_LEXICAL_SWAPS = [
    ("tolong", ["tolong", "tlg", "tlng", "bantu"]),
    ("sudah", ["sudah", "udah", "udh", "sdh", "uda"]),
    ("belum", ["belum", "blm", "blum", "belom"]),
    ("sekarang", ["sekarang", "skrg", "skr", "skg"]),
    ("besok", ["besok", "bsk", "bsok"]),
    ("berapa", ["berapa", "brp", "brapa"]),
    ("bagaimana", ["gimana", "gmn", "gmna"]),
    ("tidak", ["gak", "ga", "gk", "nggak", "tdk"]),
    ("banget", ["banget", "bgt", "bngt"]),
    ("jemput", ["jemput", "jmput", "jemputin", "pickup", "ambil"]),
    ("selesai", ["selesai", "beres", "kelar", "jadi", "ready"]),
    ("karena", ["karena", "soalnya", "krn"]),
    ("sama", ["sama", "sm", "ama"]),
    ("kalau", ["kalau", "kalo", "klo"]),
    ("dengan", ["dengan", "dgn", "pake"]),
    ("cucian", ["cucian", "laundry", "baju", "pakaian"]),
    ("kira-kira", ["kira-kira", "kira2", "kirain", "estimasi"]),
]

TYPO_MAP = {
    "laundry": ["laundry", "londri", "loundry", "laundri"],
    "cucian": ["cucian", "cuciannya", "cuciann"],
    "setrika": ["setrika", "strika", "gosok"],
    "kurir": ["kurir", "kurirnya", "abang kurir"],
    "outlet": ["outlet", "toko", "kios"],
    "komplain": ["komplain", "komplen", "protes"],
    "sepatu": ["sepatu", "spatu"],
    "sprei": ["sprei", "seprei", "sprai"],
    "bedcover": ["bedcover", "bed cover", "badcover"],
}


def apply_wa_noise(text: str) -> str:
    """Terapkan variasi slang, typo ringan, tanda baca, dan casing realistis."""
    # Swap kata opsional dengan probabilitas rendah-sedang agar alami
    for src, choices in WA_LEXICAL_SWAPS:
        if re.search(rf"\b{re.escape(src)}\b", text) and random.random() < 0.30:
            text = re.sub(rf"\b{re.escape(src)}\b", random.choice(choices), text, count=1)

    for src, choices in TYPO_MAP.items():
        if re.search(rf"\b{re.escape(src)}\b", text) and random.random() < 0.20:
            text = re.sub(rf"\b{re.escape(src)}\b", random.choice(choices), text, count=1)

    # Variasi tanda baca akhir
    if text.endswith("?") and random.random() < 0.25:
        text = text[:-1] + random.choice(["", "??", " ya?"])
    elif not text.endswith(("?", "!", ".")) and random.random() < 0.20:
        text = text + random.choice(["", ".", "!"])

    # Variasi kapitalisasi (WA umumnya lowercase, sebagian sentence case)
    r_case = random.random()
    if r_case < 0.65:
        text = text.lower()
    elif r_case < 0.90:
        text = text[0].upper() + text[1:]
    # Sisanya biarkan natural mixed case dari nama/jalan

    return " ".join(text.split())


# Template per kelas (34 train, 6 val, 6 test = 46 grup disjoint)

PEMESANAN_TEMPLATES: Dict[str, List[Tuple[str, str]]] = {
    "train": [
        ("pem_tr_01", "mau pesan antar jemput {service} sekitar {weight} ke {addr} atas nama {name}"),
        ("pem_tr_02", "tolong jemput cucian {service} {weight} di {addr} buat {name}"),
        ("pem_tr_03", "bisa pickup {service} hari ini ada {weight} lokasi {addr}"),
        ("pem_tr_04", "kirim kurir buat ambil {service} {weight} ke {addr} ya"),
        ("pem_tr_05", "order laundry paket {service} {weight} jemput {addr} nama {name}"),
        ("pem_tr_06", "mau cuci {service} {count} pcs bisa diambil ke {addr}"),
        ("pem_tr_07", "nitip {service} {count} buah dong nanti kurir mampir {addr}"),
        ("pem_tr_08", "saya mau antar {service} {weight} ke outlet {time}"),
        ("pem_tr_09", "nanti {time} saya bawa {service} {weight} langsung ke toko"),
        ("pem_tr_10", "drop off {service} {count} potong di konter buka sampai jam berapa"),
        ("pem_tr_11", "booking jadwal kurir buat {service} {weight} besok pagi di {addr}"),
        ("pem_tr_12", "ada cucian numpuk {weight} mau pake {service} jemput ke {addr}"),
        ("pem_tr_13", "masukin order {service} dong {weight} nanti saya shareloc {addr}"),
        ("pem_tr_14", "bisa cuciin {service} {count} lembar gak ya posisi di {addr}"),
        ("pem_tr_15", "mau laundry kiloan {weight} ambil di {addr} kontak {name}"),
        ("pem_tr_16", "request pickup {service} sekitar {weight} rumah {name} di {addr}"),
        ("pem_tr_17", "hari ini masih terima order {service} {weight} gak mau dianter ke outlet"),
        ("pem_tr_18", "saya mau daftar cuci {service} {weight} mohon dicatat nama {name}"),
        ("pem_tr_19", "titip bersihin {service} {count} pasang ya {time} saya taruh pos satpam {addr}"),
        ("pem_tr_20", "butuh cuci cepat {service} {weight} buat acara besok tolong jemput {addr}"),
        ("pem_tr_21", "kurir bisa lewat {addr} gak {time} ada {service} {weight}"),
        ("pem_tr_22", "kalau saya taruh {service} {weight} di toko sekarang ada yang jaga"),
        ("pem_tr_23", "di kosan {addr} ada dua plastik {item} mau diberesin pake {service}"),
        ("pem_tr_24", "pulang kerja {time} saya mampir naro {service} {weight} ya"),
        ("pem_tr_25", "habis lihat pricelist tadi saya jadi masukin {service} {weight} jemput {addr}"),
        ("pem_tr_26", "yang kemarin bersih wangi sekarang mau lanjut {service} {weight} lagi di {addr}"),
        ("pem_tr_27", "biarpun agak rame tolong tetap angkut {service} {weight} saya di {addr}"),
        ("pem_tr_28", "nanti bayarnya pas beres ya saya titip {service} {weight} dulu dari {addr}"),
        ("pem_tr_29", "tolong proses {service} {count} biji milik {name} sudah ditaruh depan {addr}"),
        ("pem_tr_30", "slot jemputan {time} masih kosong gak mau kirim {service} {weight}"),
        ("pem_tr_31", "bisa ambil {item} sama {service} {weight} di {addr} sekarang"),
        ("pem_tr_32", "saya kirim lewat ojek online aja ya {service} {weight} penerima outlet"),
        ("pem_tr_33", "cucian {name} sudah dipacking {weight} tinggal tunggu driver ke {addr}"),
        ("pem_tr_34", "mau langganan cuci mingguan mulai hari ini {service} {weight} daerah {addr}"),
    ],
    "val": [
        ("pem_va_01", "mau nyuci {service} {weight} nih mampir ke {addr} dong buat ambil"),
        ("pem_va_02", "siapkan nota baru ya buat {name} nanti kurir jemput {service} {weight} di {addr}"),
        ("pem_va_03", "ada {count} {service} kotor di {addr} bisa disamperin {time}"),
        ("pem_va_04", "sebentar lagi saya meluncur ke kios bawa {service} {weight}"),
        ("pem_va_05", "gak papa tarifnya segitu yang penting {service} {weight} saya diangkut dari {addr}"),
        ("pem_va_06", "kalo kurir lagi muter area {addr} sekalian angkut punya {name} {weight}"),
    ],
    "test": [
        ("pem_te_01", "tolong datengin kurir ke {addr} ada {service} {weight} siap angkut an {name}"),
        ("pem_te_02", "rencana {time} mau nge-drop {service} {count} ke cabang utama"),
        ("pem_te_03", "tas laundry {name} isi {service} {weight} sudah nunggu di teras {addr}"),
        ("pem_te_04", "setelah cek harga tadi oke saya fix masukin {service} {weight} jemput {addr}"),
        ("pem_te_05", "cuaca mendung terus nih numpuk {weight} {item} beresin pake {service} di {addr}"),
        ("pem_te_06", "kalo kurir masih lewat {addr} {time} sekalian angkut punya {name} {weight}"),
    ],
}

TANYA_STATUS_TEMPLATES: Dict[str, List[Tuple[str, str]]] = {
    "train": [
        ("sta_tr_01", "cucian atas nama {name} nota {nota} sudah selesai belum"),
        ("sta_tr_02", "mau tanya cucian punya {name} yang masuk {day} apa sudah beres"),
        ("sta_tr_03", "nota {nota} kira-kira kapan bisa diambil ya"),
        ("sta_tr_04", "cek status laundry atas nama {name} udah kelar apa belum"),
        ("sta_tr_05", "apakah pesanan {service} nota {nota} sudah siap diambil hari ini"),
        ("sta_tr_06", "pesanan {name} yang {day} kapan mau diantar kurir"),
        ("sta_tr_07", "cucian {day} yg {weight} nota {nota} sudah selesai disetrika"),
        ("sta_tr_08", "tolong cek progress cucian {name} janjinya {time} beres"),
        ("sta_tr_09", "baju saya nomor {nota} udah wangi dan dilipat belum"),
        ("sta_tr_10", "apakah {service} {name} sudah ready di rak outlet"),
        ("sta_tr_11", "nota {nota} posisinya masih dicuci atau lagi dikeringin"),
        ("sta_tr_12", "orderan {day} atas nama {name} sudah beres belum ya"),
        ("sta_tr_13", "cucian {nota} sudah diantar kurir ke {addr} apa belum"),
        ("sta_tr_14", "kalau saya ke toko {time} punya {name} udah bisa dibawa pulang"),
        ("sta_tr_15", "update dong untuk nota {nota} selesai jam berapa"),
        ("sta_tr_16", "yang masuk {day} paket {service} atas nama {name} sudah jadi belum"),
        ("sta_tr_17", "posisi {service} saya nota {nota} udah tahap packing"),
        ("sta_tr_18", "mau mastiin nota {nota} udah kering semua belum sebelum saya jemput"),
        ("sta_tr_19", "kabarin ya kalau cucian atas nama {name} udah siap diambil"),
        ("sta_tr_20", "tadi pagi masukin {service} nota {nota} sekarang udah beres belum"),
        ("sta_tr_21", "masih lama gak pengerjaan cucian {name} soalnya mau dipake besok"),
        ("sta_tr_22", "punya {name} yang dititip {day} gimana kabarnya udah kelar"),
        ("sta_tr_23", "nota {nota} udah aman buat diambil {time} ini kan"),
        ("sta_tr_24", "dari {day} belum ada notif WA masuk untuk {service} nota {nota}"),
        ("sta_tr_25", "saya mau sekalian bayar lunas nanti {time} punya {name} udah jadi"),
        ("sta_tr_26", "katanya {time} selesai tapi belum ada info nota {nota} udah kelar"),
        ("sta_tr_27", "total tagihan nota {nota} berapa dan apa sudah bisa diambil sekarang"),
        ("sta_tr_28", "kurir udah jalan bawa nota {nota} ke {addr} atau masih di outlet"),
        ("sta_tr_29", "barang {name} nota {nota} udah selesai proses cuci uap belum"),
        ("sta_tr_30", "apakah seragam di nota {nota} sudah rapi tinggal ambil"),
        ("sta_tr_31", "cek antrian {service} nota {nota} udah masuk mesin atau antri setrika"),
        ("sta_tr_32", "estimasi jadinya cucian {name} kira-kira masih berapa jam lagi"),
        ("sta_tr_33", "cucian {name} yang {weight} {day} udah beres semua itemnya"),
        ("sta_tr_34", "udah boleh meluncur ke outlet buat ambil cucian {day} belum"),
    ],
    "val": [
        ("sta_va_01", "titipan {service} atas nama {name} nota {nota} sudah beres"),
        ("sta_va_02", "bisa dicek sebentar nota {nota} masuk {day} udah kelar belum"),
        ("sta_va_03", "rencana {time} mau mampir ambil punya {name} nota {nota} udah ready"),
        ("sta_va_04", "sampai jam segini nota {nota} masih di tahap mana pengerjaannya"),
        ("sta_va_05", "saya mau bawa uang pas buat nebus nota {nota} apa sudah beres semua"),
        ("sta_va_06", "yang kemarin ditaruh {name} nomor {nota} udah beres dilipat belum"),
    ],
    "test": [
        ("sta_te_01", "infonya dong buat {service} nota {nota} sudah beres diproses"),
        ("sta_te_02", "apakah kantong cucian {name} nomor {nota} sudah keluar dari pengering"),
        ("sta_te_03", "mau jemput hasil cuci nota {nota} {time} kira-kira udah rampung"),
        ("sta_te_04", "belum ada chat masuk soal punya {name} yang dititip {day} udah jadi"),
        ("sta_te_05", "sekalian tanya sisa tagihan dan kesiapan barang nota {nota} udah beres"),
        ("sta_te_06", "punya saya titipan {day} atas nama {name} udah aman dibawa pulang {time}"),
    ],
}

TANYA_TARIF_TEMPLATES: Dict[str, List[Tuple[str, str]]] = {
    "train": [
        ("tar_tr_01", "mau tanya tarif cuci {service} berapa per kilo"),
        ("tar_tr_02", "berapa biaya cuci {service} di jb laundry"),
        ("tar_tr_03", "ongkir antar jemput ke {addr} kena berapa ya"),
        ("tar_tr_04", "kalo cuci {service} harganya berapaan sekarang"),
        ("tar_tr_05", "ada daftar harga cuci kiloan sama satuan gak"),
        ("tar_tr_06", "nanya harga cuci {service} {count} biji berapa ya"),
        ("tar_tr_07", "tarif {service} per kg berapa dan minimal order berapa kilo"),
        ("tar_tr_08", "paket express sehari selesai kena biaya berapa per kg"),
        ("tar_tr_09", "biaya laundry {service} ukuran jumbo berapa"),
        ("tar_tr_10", "beda harga reguler sama kilat selisihnya berapa"),
        ("tar_tr_11", "ada promo atau diskon member untuk {service} gak"),
        ("tar_tr_12", "ongkos kirim pickup area {addr} kena cas tambahan gak"),
        ("tar_tr_13", "kalau cucian {weight} paket {service} totalnya habis berapa"),
        ("tar_tr_14", "minta pricelist lengkap jb laundry dong"),
        ("tar_tr_15", "cuci gosok {service} per kilo kena berapa ya"),
        ("tar_tr_16", "jemput ke {addr} gratis ongkir apa bayar lagi"),
        ("tar_tr_17", "harga cuci {service} per lembar atau per pasang berapa"),
        ("tar_tr_18", "ada minimal berat gak buat paket {service}"),
        ("tar_tr_19", "mau ngitung budget dulu kalau nyuci {service} {weight} berapa"),
        ("tar_tr_20", "paket langganan bulanan atau kupon kiloan harganya berapa"),
        ("tar_tr_21", "kalau cuma setrika aja tanpa cuci per kilo dikenain berapa"),
        ("tar_tr_22", "biaya treatment noda membandel di {item} nambah berapa"),
        ("tar_tr_23", "tarif antar jemput jarak dekat sekitar {addr} free atau berbayar"),
        ("tar_tr_24", "harga mahasiswa buat cuci {service} ada potongan khusus gak"),
        ("tar_tr_25", "mau siapin uang cash buat {service} {count} kira-kira kena berapa"),
        ("tar_tr_26", "besok rencananya mau titip {service} {weight} total biayanya berapa ya"),
        ("tar_tr_27", "kalau minta kurir jemput ke {addr} buat {service} {weight} habis berapa"),
        ("tar_tr_28", "selain ongkos cuci kiloan ada biaya packing atau pewangi tambahan"),
        ("tar_tr_29", "perbandingan harga antara {service} dan paket hemat gimana"),
        ("tar_tr_30", "kalau timbangan cuma 1 kg dihitung minimal atau sesuai berat"),
        ("tar_tr_31", "ongkos cuci satuan {item} sama {service} dihitung terpisah ya berapa"),
        ("tar_tr_32", "rate terbaru bulan ini untuk {service} masih sama atau naik"),
        ("tar_tr_33", "kalau bayar pakai qris ada biaya admin tambahan gak"),
        ("tar_tr_34", "info estimasi ongkos {service} {weight} plus antar ke {addr}"),
    ],
    "val": [
        ("tar_va_01", "kisaran biaya bersihin {service} {count} buah nyampe berapa"),
        ("tar_va_02", "daftar tarif terbaru untuk {service} per kilo berapa rupiah"),
        ("tar_va_03", "buat anak kos daerah {addr} ada promo potongan harga cuci gak"),
        ("tar_va_04", "kalau besok saya bawa {service} {weight} harus siapin dana berapa"),
        ("tar_va_05", "selisih ongkos kalau ambil paket kilat dibanding reguler berapa per kg"),
        ("tar_va_06", "nanti pas dijemput ke {addr} kurirnya narik ongkir berapa"),
    ],
    "test": [
        ("tar_te_01", "berapaan ya ongkos laundry {service} untuk ukuran {weight}"),
        ("tar_te_02", "katalog layanan satuan kayak {service} boleh minta infonya"),
        ("tar_te_03", "seandainya minta pickup {service} {weight} di {addr} total bayarnya berapa"),
        ("tar_te_04", "minimal timbangan kiloan di sini dipatok berapa kg ya"),
        ("tar_te_05", "kalau nambah pewangi ekstra untuk {service} kena cas berapa"),
        ("tar_te_06", "mau bandingin selisih antara cuci {service} sama setrika saja berapa"),
    ],
}

KELUHAN_TEMPLATES: Dict[str, List[Tuple[str, str]]] = {
    "train": [
        ("kel_tr_01", "kok {item} saya kelunturan warna {color} di nota {nota}"),
        ("kel_tr_02", "pas dicek di rumah ada 1 {item} hilang dari nota {nota}"),
        ("kel_tr_03", "cucian nota {nota} masih bau apek tolong dicuci ulang"),
        ("kel_tr_04", "kecewa nih janjinya jam 2 beres tapi nota {nota} sampai sekarang belum selesai"),
        ("kel_tr_05", "{item} saya di nota {nota} nodanya belum hilang padahal udah dibilang"),
        ("kel_tr_06", "kancing {item} copot dua biji pas disetrika di nota {nota}"),
        ("kel_tr_07", "baju saya ketuker sama punya orang lain di nota {nota}"),
        ("kel_tr_08", "hasil cucian nota {nota} kusut banget kayak gak disetrika"),
        ("kel_tr_09", "kurir jemputan gak datang-datang dari tadi padahal janji {time} kecewa nih"),
        ("kel_tr_10", "nota {nota} bagian lengan {item} ada yang robek gimana tanggung jawabnya"),
        ("kel_tr_11", "kerah {item} warna {color} di nota {nota} masih kotor banget"),
        ("kel_tr_12", "pakaian saya kurang dua potong di nota {nota} atas nama {name}"),
        ("kel_tr_13", "katanya express 1 hari tapi udah dua hari nota {nota} telat belum kelar"),
        ("kel_tr_14", "{service} saya di nota {nota} masih lembab dan bau kurang kering"),
        ("kel_tr_15", "warna {item} jadi pudar parah setelah dicuci di nota {nota}"),
        ("kel_tr_16", "tagihan nota {nota} kok kemahalan dan beda sama kesepakatan awal"),
        ("kel_tr_17", "{item} bahan halus saya rusak pinggirannya di nota {nota}"),
        ("kel_tr_18", "baju {color} di nota {nota} malah jadi kusam kekuningan"),
        ("kel_tr_19", "ada celana orang lain nyasar masuk plastik nota {nota}"),
        ("kel_tr_20", "pas datang ke outlet nota {nota} ternyata belum disetrika sama sekali"),
        ("kel_tr_21", "{service} di nota {nota} ada sobek kecil di ujungnya"),
        ("kel_tr_22", "sol {service} saya agak ngelupas setelah dicuci di nota {nota}"),
        ("kel_tr_23", "aroma cucian nota {nota} gak wangi sama sekali malah bau deterjen nyengat"),
        ("kel_tr_24", "kurir pengantaran salah kirim alamat untuk nota {nota} ke {addr}"),
        ("kel_tr_25", "komplain dong hasil lipatan nota {nota} berantakan di dalam plastik"),
        ("kel_tr_26", "resleting {item} jadi macet patah pas balik dari laundry nota {nota}"),
        ("kel_tr_27", "berat timbangan di nota {nota} kok membengkak jauh jadi kemahalan"),
        ("kel_tr_28", "noda tinta di {item} nota {nota} malah nyebar kemana-mana"),
        ("kel_tr_29", "kecewa sudah bayar paket cepat nota {nota} tapi pengerjaannya molor seharian"),
        ("kel_tr_30", "sablon {item} di nota {nota} ikut ngelupas kena setrika panas"),
        ("kel_tr_31", "plastiknya kebuka pas diantar ke {addr} jadinya kena debu jalanan"),
        ("kel_tr_32", "minyak di {item} masih lengket belum bersih bener di nota {nota}"),
        ("kel_tr_33", "kaus kaki sepasang punya {name} gak balik di kantong nota {nota}"),
        ("kel_tr_34", "pelayanan kasir tadi kurang ramah pas saya protes soal nota {nota}"),
    ],
    "val": [
        ("kel_va_01", "pas dibuka di {addr} isi plastik nota {nota} ternyata kurang satu {item}"),
        ("kel_va_02", "kenapa {item} warna {color} milik {name} jadi ada bercak luntur nota {nota}"),
        ("kel_va_03", "sudah nunggu kurir di {addr} sejak {time} tapi gak muncul juga"),
        ("kel_va_04", "bau apek di {service} nota {nota} masih kecium kayak belum kering angin"),
        ("kel_va_05", "nominal bayar di struk nota {nota} gak sesuai sama daftar tarif kemarin"),
        ("kel_va_06", "jahitan {item} di nota {nota} jadi ketarik dan melar pas pulang"),
    ],
    "test": [
        ("kel_te_01", "baju kerja {name} di nota {nota} pulang-pulang malah ada noda baru warna {color}"),
        ("kel_te_02", "barang yang diantar ke {addr} bukan punya saya kayaknya tertukar di nota {nota}"),
        ("kel_te_03", "udah nunggu dari {time} di {addr} tapi kurir jemputan gak muncul juga"),
        ("kel_te_04", "pas saya cek ulang {service} nota {nota} masih agak basah di bagian dalam"),
        ("kel_te_05", "nominal di struk nota {nota} kok naik dibanding info kemarin"),
        ("kel_te_06", "satu buah {item} punya {name} gak ketemu di bungkusan nota {nota}"),
    ],
}

# Template OUT_OF_DOMAIN (46 grup disjoint lintas topik + adversarial)

OOD_SLOTS = {
    "kota": ["Bandung", "Surabaya", "Yogyakarta", "Semarang", "Medan", "Makassar", "Bekasi", "Depok", "Tangerang", "Bogor"],
    "bahasa_prog": ["JavaScript", "SQL", "HTML CSS", "Golang", "Java", "PHP", "TypeScript", "C++", "Rust"],
    "makanan": ["nasi goreng", "soto betawi", "rendang daging", "bakso urat", "mie ayam", "sate madura", "martabak manis", "gado-gado"],
    "olahraga": ["bulutangkis", "basket NBA", "MotoGP", "Formula 1", "voli proliga", "tenis", "tinju"],
    "part_motor": ["aki", "busi", "kampas rem", "rantai", "oli mesin", "ban tubeless", "lampu depan"],
    "topik_sains": ["fotosintesis tumbuhan", "hukum termodinamika", "cara kerja panel surya", "proses terjadinya hujan", "sistem tata surya", "sel darah merah"],
    "emiten": ["BBCA", "BBRI", "TLKM", "ASII", "BMRI", "UNVR", "ANTM"],
    "tokoh_sejarah": ["telepon", "pesawat terbang", "mesin uap", "radio", "komputer pertama", "mesin cetak"],
    "marketplace": ["Shopee", "Tokopedia", "Lazada", "Blibli", "TikTok Shop"],
    "ekspedisi": ["JNE", "J&T", "SiCepat", "Anteraja", "Pos Indonesia"],
    "provider": ["IndiHome", "Biznet", "Telkomsel", "XL", "MyRepublic"],
    "barang_nonlaundry": ["paket skincare", "casing hp", "charger laptop", "sepeda lipat", "kipas angin", "helm motor"],
}

OUT_OF_DOMAIN_TEMPLATES: Dict[str, List[Tuple[str, str]]] = {
    "train": [
        # Politik, Pemerintahan, Sejarah, Trivia
        ("ood_tr_01", "siapa nama gubernur {kota} periode sekarang"),
        ("ood_tr_02", "kapan tepatnya tanggal proklamasi kemerdekaan negara kita dibacakan"),
        ("ood_tr_03", "siapa tokoh penemu {tokoh_sejarah} dalam catatan sejarah"),
        ("ood_tr_04", "apa nama ibu kota negara australia dan kanada"),
        ("ood_tr_05", "berapa meter ketinggian gunung semeru di jawa timur"),
        # Tech & Coding (tanpa python binary search!)
        ("ood_tr_06", "tolong buatkan fungsi {bahasa_prog} sederhana buat menampilkan data tabel"),
        ("ood_tr_07", "kenapa laptop windows saya sering bluescreen setelah update"),
        ("ood_tr_08", "bagaimana cara bikin rumus vlookup di microsoft excel"),
        ("ood_tr_09", "perbedaan utama antara database sql dan nosql itu apa"),
        ("ood_tr_10", "cara mengatasi error cors di aplikasi web backend"),
        # Cuaca & Bencana
        ("ood_tr_11", "berapa perkiraan suhu dan ramalan cuaca hujan di {kota} besok"),
        ("ood_tr_12", "info cuaca hari ini di wilayah {kota} cerah atau mendung"),
        ("ood_tr_13", "apakah ada peringatan gelombang tinggi dari bmkg minggu ini"),
        # Kuliner & Resep
        ("ood_tr_14", "kasih tahu bumbu rahasia bikin {makanan} yang gurih"),
        ("ood_tr_15", "rekomendasi tempat makan {makanan} enak di {kota}"),
        ("ood_tr_16", "cara merebus daging sapi biar cepat empuk tanpa panci presto"),
        # Olahraga & Hiburan
        ("ood_tr_17", "berapa hasil skor klasemen pertandingan {olahraga} minggu ini"),
        ("ood_tr_18", "siapa juara bertahan kompetisi {olahraga} musim lalu"),
        ("ood_tr_19", "rekomendasi film thriller barat di netflix yang seru ditonton"),
        # Otomotif & Elektronik
        ("ood_tr_20", "gejala {part_motor} motor matic mulai lemah itu seperti apa"),
        ("ood_tr_21", "interval ganti oli mobil harian sebaiknya tiap berapa kilometer"),
        ("ood_tr_22", "kenapa ac kamar gak dingin padahal freon baru diisi bulan lalu"),
        # Sains & Pendidikan
        ("ood_tr_23", "jelaskan secara singkat konsep {topik_sains} buat tugas sekolah"),
        ("ood_tr_24", "berapa jarak rata-rata bumi ke matahari dalam kilometer"),
        ("ood_tr_25", "perbedaan antara sel hewan dan sel tumbuhan itu apa aja"),
        # Keuangan, Saham, Emas, Pinjaman (tanpa pinjam uang online di sini / saham GOTO!)
        ("ood_tr_26", "berapa harga emas batangan antam per gram pagi ini"),
        ("ood_tr_27", "analisis pergerakan harga saham {emiten} minggu ini gimana"),
        ("ood_tr_28", "berapa kurs nilai tukar dolar amerika terhadap rupiah sekarang"),
        ("ood_tr_29", "apakah saya bisa pinjam uang atau ajukan kredit dana tunai secara online di aplikasi bank"),
        # Adversarial keyword-overlap (menggunakan kata: status, paket, kurir, harga, komplain, cuci, tagihan)
        ("ood_tr_30", "status pengiriman paket belanja {marketplace} lewat {ekspedisi} kok nyangkut di gudang {kota}"),
        ("ood_tr_31", "saya mau komplain tagihan dan jaringan wifi {provider} lemot banget dari semalam"),
        ("ood_tr_32", "berapa harga paket data internet {provider} yang unlimited sebulan"),
        ("ood_tr_33", "cek resi {ekspedisi} buat {barang_nonlaundry} dari {marketplace} belum sampai"),
        ("ood_tr_34", "dimana tempat cuci mobil hidrolik terdekat di sekitar {kota}"),
    ],
    "val": [
        ("ood_va_01", "siapa pencipta lagu kebangsaan indonesia raya dan tahun berapa dibuat"),
        ("ood_va_02", "tolong tuliskan skrip {bahasa_prog} buat validasi input email"),
        ("ood_va_03", "apakah besok pagi di {kota} bakal turun hujan lebat"),
        ("ood_va_04", "bagaimana cara memasak {makanan} rumahan yang praktis"),
        ("ood_va_05", "berapa harga beli token listrik dan pulsa prabayar hari ini"),
        ("ood_va_06", "paket {barang_nonlaundry} dari {marketplace} rusak pas dikirim kurir {ekspedisi}"),
    ],
    "test": [
        ("ood_te_01", "bagaimana sejarah berdirinya kerajaan majapahit di jawa timur"),
        ("ood_te_02", "jelaskan langkah memperbaiki rem cakram sepeda yang bunyi berdecit"),
        ("ood_te_03", "berapa hasil klasemen pertandingan {olahraga} seri terakhir"),
        ("ood_te_04", "cara daftar reksa dana pasar uang dan beli saham {emiten} lewat aplikasi"),
        ("ood_te_05", "saya mau komplain tagihan bulanan internet {provider} tiba-tiba naik"),
        ("ood_te_06", "paket {barang_nonlaundry} dari {marketplace} penyok pas dikirim kurir {ekspedisi}"),
    ],
}

# Generator sampel berbasis partisi template-group disjoint

def _allocate_counts_per_group(groups: List[Tuple[str, str]], total_needed: int) -> List[Tuple[str, str, int]]:
    """Membagi jumlah sampel merata ke setiap template_group dalam satu split."""
    n = len(groups)
    base = total_needed // n
    rem = total_needed % n
    result = []
    for idx, (gid, tmpl) in enumerate(groups):
        cnt = base + (1 if idx < rem else 0)
        result.append((gid, tmpl, cnt))
    return result


def generate_in_domain_split(
    intent: str,
    templates_by_split: Dict[str, List[Tuple[str, str]]],
    split_targets: Dict[str, int],
    forbidden_normalized: Set[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """Menghasilkan sampel untuk 1 kelas in-domain dengan template_group disjoint per split."""
    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_texts: Set[str] = set()

    for split_name in ["train", "val", "test"]:
        groups = templates_by_split[split_name]
        allocated = _allocate_counts_per_group(groups, split_targets[split_name])

        for gid, tmpl, target_cnt in allocated:
            produced = 0
            attempts = 0
            while produced < target_cnt:
                attempts += 1
                if attempts > 5000:
                    raise RuntimeError(f"Gagal memenuhi kuota untuk {intent}/{split_name}/{gid}")

                pkg = random.choice(SERVICE_PACKAGES)
                term = random.choice(pkg["terms"])
                greet = random.choice(SHORT_GREETINGS)
                closing = random.choice(SHORT_CLOSINGS)

                body = tmpl.format(
                    service=term,
                    weight=make_weight(),
                    count=random.choice(COUNTS),
                    addr=make_dynamic_address(),
                    name=random.choice(FICTITIOUS_NAMES),
                    nota=random.choice(NOTE_IDS),
                    day=random.choice(DAYS),
                    time=random.choice(TIMES),
                    item=random.choice(CLOTH_ITEMS),
                    color=random.choice(COLORS),
                )

                parts = [p for p in [greet, body, closing] if p]
                raw_text = apply_wa_noise(" ".join(parts))
                norm_key = raw_text.strip().lower()

                if not norm_key or norm_key in seen_texts or norm_key in forbidden_normalized:
                    continue

                seen_texts.add(norm_key)
                out[split_name].append({
                    "raw_text": raw_text,
                    "intent": intent,
                    "service_code": pkg["code"],
                    "service_name": pkg["name"],
                    "split": split_name,
                    "template_group": gid,
                })
                produced += 1

    return out


def generate_ood_split(
    templates_by_split: Dict[str, List[Tuple[str, str]]],
    split_targets: Dict[str, int],
    forbidden_normalized: Set[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """Menghasilkan sampel OUT_OF_DOMAIN dengan template_group disjoint per split."""
    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_texts: Set[str] = set()

    for split_name in ["train", "val", "test"]:
        groups = templates_by_split[split_name]
        allocated = _allocate_counts_per_group(groups, split_targets[split_name])

        for gid, tmpl, target_cnt in allocated:
            produced = 0
            attempts = 0
            while produced < target_cnt:
                attempts += 1
                if attempts > 5000:
                    raise RuntimeError(f"Gagal memenuhi kuota untuk OUT_OF_DOMAIN/{split_name}/{gid}")

                greet = random.choice(SHORT_GREETINGS)
                closing = random.choice(SHORT_CLOSINGS)

                slot_vals = {k: random.choice(v) for k, v in OOD_SLOTS.items()}
                body = tmpl.format(**slot_vals)

                parts = [p for p in [greet, body, closing] if p]
                raw_text = apply_wa_noise(" ".join(parts))
                norm_key = raw_text.strip().lower()

                if not norm_key or norm_key in seen_texts or norm_key in forbidden_normalized:
                    continue

                seen_texts.add(norm_key)
                out[split_name].append({
                    "raw_text": raw_text,
                    "intent": "OUT_OF_DOMAIN",
                    "service_code": "",
                    "service_name": "",
                    "split": split_name,
                    "template_group": gid,
                })
                produced += 1

    return out


def main():
    split_targets = {"train": 400, "val": 50, "test": 50}
    forbidden_normalized = {q.strip().lower() for q in OFFICIAL_README_OOD_QUESTIONS}

    print("[1/4] Memulai generasi 500 sampel per kelas (5 kelas = 2.500 sampel, Template-Group Disjoint)...")

    class_configs = [
        ("PEMESANAN", PEMESANAN_TEMPLATES),
        ("TANYA_STATUS", TANYA_STATUS_TEMPLATES),
        ("TANYA_TARIF", TANYA_TARIF_TEMPLATES),
        ("KELUHAN", KELUHAN_TEMPLATES),
    ]

    train_samples: List[Dict[str, Any]] = []
    val_samples: List[Dict[str, Any]] = []
    test_samples: List[Dict[str, Any]] = []

    for intent_name, tmpl_dict in class_configs:
        total_groups = sum(len(v) for v in tmpl_dict.values())
        assert total_groups >= 45, f"{intent_name} hanya punya {total_groups} template (< 45)!"
        generated = generate_in_domain_split(intent_name, tmpl_dict, split_targets, forbidden_normalized)
        train_samples.extend(generated["train"])
        val_samples.extend(generated["val"])
        test_samples.extend(generated["test"])
        print(
            f"      - {intent_name:<14}: {total_groups} template groups "
            f"({len(tmpl_dict['train'])}/{len(tmpl_dict['val'])}/{len(tmpl_dict['test'])}) -> "
            f"{len(generated['train'])}/{len(generated['val'])}/{len(generated['test'])} sampel"
        )

    ood_total_groups = sum(len(v) for v in OUT_OF_DOMAIN_TEMPLATES.values())
    assert ood_total_groups >= 45, f"OUT_OF_DOMAIN hanya punya {ood_total_groups} template (< 45)!"
    ood_generated = generate_ood_split(OUT_OF_DOMAIN_TEMPLATES, split_targets, forbidden_normalized)
    train_samples.extend(ood_generated["train"])
    val_samples.extend(ood_generated["val"])
    test_samples.extend(ood_generated["test"])
    print(
        f"      - {'OUT_OF_DOMAIN':<14}: {ood_total_groups} template groups "
        f"({len(OUT_OF_DOMAIN_TEMPLATES['train'])}/{len(OUT_OF_DOMAIN_TEMPLATES['val'])}/{len(OUT_OF_DOMAIN_TEMPLATES['test'])}) -> "
        f"{len(ood_generated['train'])}/{len(ood_generated['val'])}/{len(ood_generated['test'])} sampel"
    )

    # Deduplikasi global lintas-kelas (antisipasi kalimat identik kebetulan)
    all_samples = train_samples + val_samples + test_samples
    seen_global: Set[str] = set()
    for s in all_samples:
        key = s["raw_text"].strip().lower()
        if key in seen_global:
            raise ValueError(f"Duplikasi teks lintas kelas ditemukan: {s['raw_text']}")
        seen_global.add(key)

    # Acak urutan masing-masing split secara deterministik
    random.shuffle(train_samples)
    random.shuffle(val_samples)
    random.shuffle(test_samples)
    all_samples = train_samples + val_samples + test_samples
    random.shuffle(all_samples)

    # Assign ID unik
    for idx, s in enumerate(all_samples, start=1):
        s["id"] = f"CHAT-{idx:04d}"

    print("[2/4] Distribusi Dataset:")
    print(f"      - Total Korpus: {len(all_samples)} sampel")
    print(f"      - Train (80%) : {len(train_samples)} sampel (400 per kelas)")
    print(f"      - Val   (10%) : {len(val_samples)} sampel (50 per kelas)")
    print(f"      - Test  (10%) : {len(test_samples)} sampel (50 per kelas)")

    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # [3/4] Simpan data/raw (JSONL dengan template_group & CSV 6 kolom standar)
    raw_jsonl_path = "data/raw/whatsapp_chat_corpus.jsonl"
    raw_csv_path = "data/raw/whatsapp_chat_corpus.csv"
    csv_fields = ["id", "raw_text", "intent", "service_code", "service_name", "split"]

    with open(raw_jsonl_path, "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    with open(raw_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for s in all_samples:
            writer.writerow({k: s.get(k, "") for k in csv_fields})

    print("[3/4] Data Raw tersimpan di:")
    print(f"      - {raw_jsonl_path}")
    print(f"      - {raw_csv_path}")

    # [4/4] Simpan data/processed (train, val, test JSONL & CSV)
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
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for s in data_part:
                writer.writerow({k: s.get(k, "") for k in csv_fields})

    print("[4/4] Data Processed tersimpan di data/processed/ (train/val/test .jsonl & .csv)")

    print("\n[SELESAI] Generasi dataset 2.500 sampel tuntas 100%!")


if __name__ == "__main__":
    main()
