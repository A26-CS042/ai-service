"""
Unit Test Integritas Dataset Korpus WhatsApp (CS042-9 & CS042-28 & CS042-29)
Memverifikasi kepatuhan acceptance criteria:
  - 2.500 sampel unik (500 sampel per 5 kelas intent seimbang)
  - Pembagian Template-Group Disjoint Split 80:10:10 (Train: 2000, Val: 250, Test: 250)
  - Zero raw-text overlap & Zero template_group overlap antar split
  - Tidak ada 10 pertanyaan uji resmi OOD README.md pada split manapun
  - Kepatuhan Zero PII & skema IntentEnum + 6 kolom CSV standar
"""

import csv
import json
import os
import re
from app.schemas.chat import IntentEnum


DATA_RAW_JSONL = "data/raw/whatsapp_chat_corpus.jsonl"
DATA_RAW_CSV = "data/raw/whatsapp_chat_corpus.csv"
DATA_TRAIN_JSONL = "data/processed/train.jsonl"
DATA_VAL_JSONL = "data/processed/val.jsonl"
DATA_TEST_JSONL = "data/processed/test.jsonl"
DATA_TRAIN_CSV = "data/processed/train.csv"
DATA_VAL_CSV = "data/processed/val.csv"
DATA_TEST_CSV = "data/processed/test.csv"

EXPECTED_INTENTS = {
    "PEMESANAN",
    "TANYA_STATUS",
    "TANYA_TARIF",
    "KELUHAN",
    "OUT_OF_DOMAIN",
}

EXPECTED_CSV_COLUMNS = [
    "id",
    "raw_text",
    "intent",
    "service_code",
    "service_name",
    "split",
]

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


def _load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_dataset_files_exist():
    """Memverifikasi file dataset mentah dan terproses ada di disk."""
    for path in [
        DATA_RAW_JSONL,
        DATA_RAW_CSV,
        DATA_TRAIN_JSONL,
        DATA_VAL_JSONL,
        DATA_TEST_JSONL,
        DATA_TRAIN_CSV,
        DATA_VAL_CSV,
        DATA_TEST_CSV,
        "data/DATASET_CARD.md",
    ]:
        assert os.path.exists(path), f"File {path} tidak ditemukan!"


def test_csv_schema_exact_columns():
    """Memverifikasi seluruh file CSV memiliki tepat 6 kolom standar."""
    for path in [DATA_RAW_CSV, DATA_TRAIN_CSV, DATA_VAL_CSV, DATA_TEST_CSV]:
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            assert header == EXPECTED_CSV_COLUMNS, f"Kolom {path} tidak sesuai: {header}"


def test_total_samples_and_class_balance():
    """Memverifikasi total 2.500 sampel dan tiap 5 kelas memiliki tepat 500 sampel."""
    records = _load_jsonl(DATA_RAW_JSONL)
    assert len(records) == 2500

    counts: dict[str, int] = {}
    for r in records:
        intent = r["intent"]
        counts[intent] = counts.get(intent, 0) + 1
        if intent == "OUT_OF_DOMAIN":
            assert r["service_code"] == "", "OUT_OF_DOMAIN harus memiliki service_code=''"
            assert r["service_name"] == "", "OUT_OF_DOMAIN harus memiliki service_name=''"

    assert set(counts.keys()) == EXPECTED_INTENTS
    for intent, count in counts.items():
        assert count == 500, f"Intent {intent} memiliki {count} sampel, harus tepat 500!"


def test_stratified_split_ratios():
    """Memverifikasi rasio pembagian dataset 80:10:10 (2000:250:250) dan 400:50:50 per kelas."""
    train = _load_jsonl(DATA_TRAIN_JSONL)
    val = _load_jsonl(DATA_VAL_JSONL)
    test = _load_jsonl(DATA_TEST_JSONL)

    assert len(train) == 2000
    assert len(val) == 250
    assert len(test) == 250

    for split_data, exp_per_class in [(train, 400), (val, 50), (test, 50)]:
        counts: dict[str, int] = {}
        for r in split_data:
            c = r["intent"]
            counts[c] = counts.get(c, 0) + 1
        for intent in EXPECTED_INTENTS:
            assert counts.get(intent, 0) == exp_per_class


def test_no_data_leakage_between_splits():
    """Memverifikasi zero raw-text overlap dan zero template_group overlap antar split."""
    raw_records = _load_jsonl(DATA_RAW_JSONL)

    groups_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    texts_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    groups_per_intent: dict[str, set[str]] = {intent: set() for intent in EXPECTED_INTENTS}

    for r in raw_records:
        split = r["split"]
        assert "template_group" in r and r["template_group"], "template_group wajib ada di JSONL!"
        groups_by_split[split].add(r["template_group"])
        texts_by_split[split].add(r["raw_text"].strip().lower())
        groups_per_intent[r["intent"]].add(r["template_group"])

    # Zero raw-text overlap
    assert len(texts_by_split["train"] & texts_by_split["val"]) == 0, "Overlap teks train vs val!"
    assert len(texts_by_split["train"] & texts_by_split["test"]) == 0, "Overlap teks train vs test!"
    assert len(texts_by_split["val"] & texts_by_split["test"]) == 0, "Overlap teks val vs test!"

    # Zero template_group overlap across splits
    assert len(groups_by_split["train"] & groups_by_split["val"]) == 0, "Overlap template_group train vs val!"
    assert len(groups_by_split["train"] & groups_by_split["test"]) == 0, "Overlap template_group train vs test!"
    assert len(groups_by_split["val"] & groups_by_split["test"]) == 0, "Overlap template_group val vs test!"

    # Minimal 45 template_group unik per kelas
    for intent, gset in groups_per_intent.items():
        assert len(gset) >= 45, f"Intent {intent} hanya punya {len(gset)} template_group (< 45)!"


def test_official_readme_ood_questions_excluded():
    """Memverifikasi 10 pertanyaan uji OOD README.md tidak muncul di split manapun."""
    records = _load_jsonl(DATA_RAW_JSONL)
    corpus_texts = {r["raw_text"].strip().lower() for r in records}
    corpus_alnum = {re.sub(r"[^a-z0-9\s]", "", r["raw_text"].lower()).strip() for r in records}

    for q in OFFICIAL_README_OOD_QUESTIONS:
        q_low = q.strip().lower()
        q_alnum = re.sub(r"[^a-z0-9\s]", "", q_low).strip()
        assert q_low not in corpus_texts, f"Kalimat uji README OOD bocor ke dataset: {q}"
        assert q_alnum not in corpus_alnum, f"Near-duplicate README OOD bocor ke dataset: {q}"


def test_zero_pii_compliance():
    """Memverifikasi tidak ada nomor telepon nyata (+62 / 08xx berdigit panjang) atau email."""
    records = _load_jsonl(DATA_RAW_JSONL)
    email_re = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+")
    phone_re = re.compile(r"(\+62|08)[0-9]{8,13}")

    for r in records:
        text = r["raw_text"]
        assert not email_re.search(text), f"Ditemukan potensi email pada: {text}"
        assert not phone_re.search(text), f"Ditemukan potensi nomor telepon asli pada: {text}"


def test_intents_match_schema_enum():
    """Memverifikasi seluruh label sesuai dengan IntentEnum di app.schemas.chat."""
    records = _load_jsonl(DATA_RAW_JSONL)
    valid_intents = {e.value for e in IntentEnum}
    for r in records:
        assert r["intent"] in valid_intents, f"Intent {r['intent']} tidak valid!"
