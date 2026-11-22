"""
Unit Test Integritas Dataset Korpus WhatsApp (CS042-9 & CS042-28 & CS042-29)
=============================================================================
Memverifikasi kepatuhan acceptance criteria:
  - 2.000 sampel unik (500 sampel per 4 kelas intent)
  - Distribusi seimbang sempurna (Zero Class Imbalance)
  - Pembagian Stratified Split 80:10:10 (Train: 1600, Val: 200, Test: 200)
  - Pencegahan kebocoran data (Data Leakage Prevention - Zero Text Overlap)
  - Kepatuhan Zero PII
"""

import json
import os
import re
import pytest
from app.schemas.chat import IntentEnum


DATA_RAW_JSONL = "data/raw/whatsapp_chat_corpus.jsonl"
DATA_RAW_CSV = "data/raw/whatsapp_chat_corpus.csv"
DATA_TRAIN_JSONL = "data/processed/train.jsonl"
DATA_VAL_JSONL = "data/processed/val.jsonl"
DATA_TEST_JSONL = "data/processed/test.jsonl"


def test_dataset_files_exist():
    """Memverifikasi file dataset mentah dan terproses ada di disk."""
    for path in [
        DATA_RAW_JSONL,
        DATA_RAW_CSV,
        DATA_TRAIN_JSONL,
        DATA_VAL_JSONL,
        DATA_TEST_JSONL,
        "data/processed/train.csv",
        "data/processed/val.csv",
        "data/processed/test.csv",
        "data/DATASET_CARD.md",
    ]:
        assert os.path.exists(path), f"File {path} tidak ditemukan!"


def test_total_samples_and_class_balance():
    """Memverifikasi total 2.000 sampel dan tiap kelas memiliki tepat 500 sampel."""
    with open(DATA_RAW_JSONL, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    assert len(records) == 2000

    counts = {}
    for r in records:
        intent = r["intent"]
        counts[intent] = counts.get(intent, 0) + 1

    expected_intents = {"PEMESANAN", "TANYA_STATUS", "TANYA_TARIF", "KELUHAN"}
    assert set(counts.keys()) == expected_intents

    for intent, count in counts.items():
        assert count == 500, f"Intent {intent} memiliki {count} sampel, harus tepat 500!"


def test_stratified_split_ratios():
    """Memverifikasi rasio pembagian dataset 80:10:10 (1600:200:200)."""
    with open(DATA_TRAIN_JSONL, "r", encoding="utf-8") as f:
        train = [json.loads(line) for line in f]
    with open(DATA_VAL_JSONL, "r", encoding="utf-8") as f:
        val = [json.loads(line) for line in f]
    with open(DATA_TEST_JSONL, "r", encoding="utf-8") as f:
        test = [json.loads(line) for line in f]

    assert len(train) == 1600
    assert len(val) == 200
    assert len(test) == 200

    # Periksa distribusi per kelas pada tiap split
    for split_data, exp_per_class in [(train, 400), (val, 50), (test, 50)]:
        counts = {}
        for r in split_data:
            c = r["intent"]
            counts[c] = counts.get(c, 0) + 1
        for intent in ["PEMESANAN", "TANYA_STATUS", "TANYA_TARIF", "KELUHAN"]:
            assert counts.get(intent, 0) == exp_per_class


def test_no_data_leakage_between_splits():
    """Memverifikasi tidak ada overlap teks antara train, val, dan test."""
    def load_texts(path):
        with open(path, "r", encoding="utf-8") as f:
            return set(json.loads(line)["raw_text"].strip().lower() for line in f)

    train_texts = load_texts(DATA_TRAIN_JSONL)
    val_texts = load_texts(DATA_VAL_JSONL)
    test_texts = load_texts(DATA_TEST_JSONL)

    assert len(train_texts.intersection(val_texts)) == 0, "Ada kebocoran antara train dan val!"
    assert len(train_texts.intersection(test_texts)) == 0, "Ada kebocoran antara train dan test!"
    assert len(val_texts.intersection(test_texts)) == 0, "Ada kebocoran antara val dan test!"


def test_zero_pii_compliance():
    """Memverifikasi tidak ada nomor telepon nyata (+62 / 08xx berdigit panjang) atau email."""
    with open(DATA_RAW_JSONL, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    email_re = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+")
    phone_re = re.compile(r"(\+62|08)[0-9]{8,13}")

    for r in records:
        text = r["raw_text"]
        assert not email_re.search(text), f"Ditemukan potensi email pada: {text}"
        assert not phone_re.search(text), f"Ditemukan potensi nomor telepon asli pada: {text}"


def test_intents_match_schema_enum():
    """Memverifikasi seluruh label sesuai dengan IntentEnum di app.schemas.chat."""
    with open(DATA_RAW_JSONL, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    valid_intents = {e.value for e in IntentEnum}
    for r in records:
        assert r["intent"] in valid_intents, f"Intent {r['intent']} tidak valid!"
