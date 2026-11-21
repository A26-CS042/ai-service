"""
Modul Preprocessing Teks Tepat Guna
====================================
Pipeline pembersihan, normalisasi, dan tokenisasi teks chat WhatsApp
untuk domain laundry JB Laundry.

Digunakan konsisten pada:
  - Pelatihan model intent (Machine Learning / Deep Learning)
  - Inferensi runtime di FastAPI (serving & offline fallbacks)

Issue: CS042-53
Author: Muhammad Ilham Fadly (AE)
Reviewer: Devano Abinaya Fathan (AE)
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Optional, Tuple

from app.data.slang_dict import SLANG_DICT


# ========================================================================
# Peta kata angka bahasa Indonesia -> numerik
# ========================================================================

_WORD_TO_NUM: dict[str, int | float | None] = {
    "nol": 0,
    "satu": 1,
    "se": 1,
    "dua": 2,
    "tiga": 3,
    "empat": 4,
    "lima": 5,
    "enam": 6,
    "tujuh": 7,
    "delapan": 8,
    "sembilan": 9,
    "sepuluh": 10,
    "sebelas": 11,
    "seratus": 100,
    "seribu": 1_000,
    "belas": None,   # modifier
    "puluh": None,   # modifier
    "ratus": None,   # modifier
    "ribu": None,    # modifier
    "setengah": 0.5,
}


def _parse_indonesian_number(text: str) -> float | None:
    """Mengonversi teks kata angka Indonesia menjadi float.

    Mendukung bentuk-bentuk:
      - Satuan: "satu", "dua", ..., "sembilan"
      - Belasan: "sebelas", "dua belas", ..., "sembilan belas"
      - Puluhan: "sepuluh", "dua puluh", "dua puluh lima", ...
      - Ratusan: "seratus", "dua ratus", "seratus lima puluh", ...
      - Setengah: "setengah" -> 0.5
      - Campuran: "satu setengah" -> 1.5

    Returns:
        float jika berhasil di-parse, None jika tidak dikenali.
    """
    text = text.strip().lower()
    if not text:
        return None

    # Shortcut: "setengah" standalone
    if text == "setengah":
        return 0.5

    tokens = text.split()

    # Handle "X setengah" -> X + 0.5
    has_half = False
    if "setengah" in tokens:
        has_half = True
        tokens = [t for t in tokens if t != "setengah"]

    if not tokens and has_half:
        return 0.5

    result = 0.0
    current = 0.0

    i = 0
    while i < len(tokens):
        token = tokens[i]

        if token == "se":
            current = 1
        elif token == "belas":
            current = current + 10
        elif token == "puluh":
            current = current * 10
        elif token == "ratus":
            if current == 0:
                current = 1
            current = current * 100
        elif token == "ribu":
            if current == 0:
                current = 1
            current = current * 1000
        elif token in _WORD_TO_NUM and _WORD_TO_NUM[token] is not None:
            val = _WORD_TO_NUM[token]
            if isinstance(val, (int, float)):
                current += val
        else:
            return None
        i += 1

    result += current
    if has_half:
        result += 0.5

    return result if result > 0 or has_half else None


# ========================================================================
# Regex pattern untuk ekstraksi berat
# ========================================================================

# Daftar satuan berat yang dikenali
_WEIGHT_UNITS = {
    "kg": "kg",
    "kilo": "kg",
    "kilogram": "kg",
    "gram": "gram",
    "gr": "gram",
    "g": "gram",
    "ons": "ons",
}

# Pattern: angka (opsional desimal) + spasi opsional + satuan
_WEIGHT_PATTERN_NUMERIC = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(" + "|".join(_WEIGHT_UNITS.keys()) + r")\b",
    re.IGNORECASE,
)

# Pattern untuk kata angka Indonesia diikuti satuan
_WORD_NUMBER_TOKENS = "|".join(
    k for k, v in _WORD_TO_NUM.items() if v is not None
)
_WEIGHT_PATTERN_WORD = re.compile(
    r"\b((?:(?:" + _WORD_NUMBER_TOKENS + r")(?:\s+|$))+)"
    r"\s*(" + "|".join(_WEIGHT_UNITS.keys()) + r")\b",
    re.IGNORECASE,
)


def extract_weights(text: str) -> list[dict[str, Any]]:
    """Ekstrak semua pola berat dari teks.

    Args:
        text: Teks input mentah.

    Returns:
        List of dict berisi:
          - "raw": string mentah yang cocok
          - "value": angka numerik (float)
          - "unit": satuan yang dinormalisasi ("kg", "gram", "ons")
    """
    text_lower = text.lower()
    results: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()

    # 1) Match angka numerik + satuan
    for m in _WEIGHT_PATTERN_NUMERIC.finditer(text_lower):
        raw = m.group(0).strip()
        value_str = m.group(1).replace(",", ".")
        unit_raw = m.group(2).lower()
        unit = _WEIGHT_UNITS.get(unit_raw, unit_raw)
        results.append({
            "raw": raw,
            "value": float(value_str),
            "unit": unit,
        })
        seen_spans.add((m.start(), m.end()))

    # 2) Match kata angka + satuan
    for m in _WEIGHT_PATTERN_WORD.finditer(text_lower):
        span = (m.start(), m.end())
        if any(s[0] <= span[0] < s[1] or s[0] < span[1] <= s[1] for s in seen_spans):
            continue
        word_part = m.group(1).strip()
        unit_raw = m.group(2).lower()
        unit = _WEIGHT_UNITS.get(unit_raw, unit_raw)
        value = _parse_indonesian_number(word_part)
        if value is not None:
            results.append({
                "raw": m.group(0).strip(),
                "value": value,
                "unit": unit,
            })

    return results


# ========================================================================
# Pipeline Preprocessing
# ========================================================================

class TextPreprocessor:
    """Pipeline preprocessing teks chat WhatsApp domain laundry.

    Pipeline steps:
      1. Unicode normalization (NFC)
      2. Case folding (lowercase)
      3. URL removal
      4. Pembersihan karakter non-alfanumerik / simbol
      5. Whitespace normalization & strip
      6. Normalisasi slang/singkatan menggunakan kamus
      7. (Opsional) Tokenisasi

    Args:
        custom_slang: Dict tambahan slang untuk override/extend default.
        keep_numbers: Apakah mempertahankan angka (default: True).
        keep_punctuation: Karakter tanda baca yang dipertahankan.
    """

    # Backward-compatible attributes
    SLANG_MAP = SLANG_DICT
    WORD_TO_NUMBER = {
        "satu": "1",
        "dua": "2",
        "tiga": "3",
        "empat": "4",
        "lima": "5",
        "enam": "6",
        "tujuh": "7",
        "delapan": "8",
        "sembilan": "9",
        "sepuluh": "10",
    }

    def __init__(
        self,
        custom_slang: dict[str, str] | None = None,
        keep_numbers: bool = True,
        keep_punctuation: str = "",
    ) -> None:
        self._slang_dict: dict[str, str] = {**SLANG_DICT}
        if custom_slang:
            self._slang_dict.update(custom_slang)

        self._keep_numbers = keep_numbers
        self._keep_punct_set = set(keep_punctuation)

        allowed = re.escape(keep_punctuation)
        if keep_numbers:
            self._clean_re = re.compile(rf"[^a-z0-9\s{allowed}]")
        else:
            self._clean_re = re.compile(rf"[^a-z\s{allowed}]")

        self._url_re = re.compile(r"https?://\S+|www\.\S+")
        self._multi_space_re = re.compile(r"\s+")

    # ---- Individual Steps ----

    @staticmethod
    def unicode_normalize(text: str) -> str:
        """Normalisasi Unicode ke bentuk NFC."""
        return unicodedata.normalize("NFC", text)

    @staticmethod
    def case_fold(text: str) -> str:
        """Lowercase seluruh teks."""
        return text.lower()

    def clean_chars(self, text: str) -> str:
        """Hapus URL dan karakter non-alfanumerik yang tidak diperlukan."""
        cleaned = self._url_re.sub(" ", text)
        return self._clean_re.sub(" ", cleaned)

    def clean_text(self, text: str) -> str:
        """Alias backward-compatible untuk pembersihan teks dasar."""
        if not text:
            return ""
        text = self.unicode_normalize(text)
        text = self.case_fold(text)
        cleaned = self.clean_chars(text)
        return self.normalize_whitespace(cleaned)

    def normalize_whitespace(self, text: str) -> str:
        """Normalisasi whitespace (multiple -> single) dan strip."""
        return self._multi_space_re.sub(" ", text).strip()

    def normalize_slang(self, text: str) -> str:
        """Normalisasi kata slang/singkatan berdasarkan kamus per-token."""
        tokens = text.split()
        normalized = []
        for token in tokens:
            replacement = self._slang_dict.get(token, token)
            if replacement:
                normalized.append(replacement)
        return " ".join(normalized)

    def tokenize(self, text: str) -> list[str]:
        """Tokenisasi sederhana berbasis whitespace."""
        return text.split()

    # ---- Full Pipeline ----

    def preprocess(self, text: str) -> str:
        """Jalankan full preprocessing pipeline pada teks."""
        if not text:
            return ""
        text = self.unicode_normalize(text)
        text = self.case_fold(text)
        text = self.clean_chars(text)
        text = self.normalize_whitespace(text)
        text = self.normalize_slang(text)
        text = self.normalize_whitespace(text)
        return text

    def preprocess_and_tokenize(self, text: str) -> list[str]:
        """Preprocessing + tokenisasi sekaligus."""
        cleaned = self.preprocess(text)
        return self.tokenize(cleaned)

    def extract_weight_kg(self, text: str) -> Optional[float]:
        """Ekstrak estimasi berat kiloan dari teks chat (misal: '5 kg', '5kg', 'lima kilo').

        Backward-compatible dengan layanan inferensi & fallback.
        """
        weights = extract_weights(text)
        for w in weights:
            if w["unit"] == "kg":
                return float(w["value"])
            elif w["unit"] == "gram":
                return round(float(w["value"]) / 1000.0, 2)
            elif w["unit"] == "ons":
                return round(float(w["value"]) / 10.0, 2)
        return None

    def preprocess_pipeline(self, text: str) -> Tuple[str, Optional[float]]:
        """Pipeline terpadu: mengembalikan teks bersih ternormalisasi dan berat kg jika ada.

        Kompatibel penuh dengan FastAPI router, intent_classifier, dan offline_fallback.
        """
        normalized = self.preprocess(text)
        weight = self.extract_weight_kg(text)
        return normalized, weight

    def preprocess_with_weights(self, text: str) -> dict[str, Any]:
        """Preprocessing + ekstraksi semua bobot sekaligus."""
        cleaned = self.preprocess(text)
        tokens = self.tokenize(cleaned)
        weights = extract_weights(text)
        return {
            "cleaned_text": cleaned,
            "tokens": tokens,
            "weights": weights,
        }


# ========================================================================
# Singleton default instance untuk kemudahan import
# ========================================================================

_default_preprocessor: TextPreprocessor | None = None


def get_preprocessor(**kwargs: Any) -> TextPreprocessor:
    """Dapatkan singleton TextPreprocessor instance."""
    global _default_preprocessor
    if _default_preprocessor is None:
        _default_preprocessor = TextPreprocessor(**kwargs)
    return _default_preprocessor


preprocessor: TextPreprocessor = get_preprocessor()


def preprocess(text: str) -> str:
    """Shortcut: preprocess teks menggunakan default preprocessor."""
    return get_preprocessor().preprocess(text)


def preprocess_and_tokenize(text: str) -> list[str]:
    """Shortcut: preprocess + tokenize menggunakan default preprocessor."""
    return get_preprocessor().preprocess_and_tokenize(text)


def preprocess_with_weights(text: str) -> dict[str, Any]:
    """Shortcut: preprocess + extract weights."""
    return get_preprocessor().preprocess_with_weights(text)
