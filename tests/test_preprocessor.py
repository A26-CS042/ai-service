"""
Unit Tests untuk Modul Preprocessing Teks (CS042-53)
Menguji seluruh acceptance criteria:
  1. Case folding, pembersihan karakter, whitespace strip
  2. Normalisasi kamus slang/singkatan WhatsApp
  3. Ekstraksi pola satuan berat (numerik & kata angka)
  4. Reusability modul (import & singleton)
"""

import pytest

from app.services.preprocessor import (
    TextPreprocessor,
    extract_weights,
    preprocess,
    preprocess_and_tokenize,
    preprocess_with_weights,
    _parse_indonesian_number,
)


# Fixtures

@pytest.fixture
def preprocessor():
    """Instance TextPreprocessor default."""
    return TextPreprocessor()


@pytest.fixture
def preprocessor_custom():
    """Instance dengan kamus slang tambahan."""
    return TextPreprocessor(custom_slang={"mantul": "mantap betul"})


# 1. Case folding, pembersihan karakter, whitespace

class TestCaseFoldingAndCleaning:
    """AC-1: Case folding, pembersihan karakter, dan whitespace strip."""

    def test_case_folding(self, preprocessor):
        assert preprocessor.case_fold("HALO Mas Bro") == "halo mas bro"

    def test_case_fold_mixed(self, preprocessor):
        assert preprocessor.case_fold("LaUnDrY 5KG") == "laundry 5kg"

    def test_clean_special_chars(self, preprocessor):
        result = preprocessor.preprocess("Halo!!! Mau cuci... @baju #celana??")
        assert "@" not in result
        assert "#" not in result
        assert "!" not in result
        assert "?" not in result

    def test_whitespace_normalization(self, preprocessor):
        result = preprocessor.preprocess("  banyak   spasi    di   sini  ")
        assert result == "banyak spasi di sini"

    def test_newline_and_tabs(self, preprocessor):
        result = preprocessor.preprocess("baris satu\nbaris dua\tbaris tiga")
        assert "\n" not in result
        assert "\t" not in result
        assert "baris satu baris dua baris tiga" == result

    def test_unicode_normalization(self, preprocessor):
        # Composed vs decomposed unicode
        text_nfd = "café"  # e + combining accent
        text_nfc = "café"  # single precomposed char
        assert preprocessor.unicode_normalize(text_nfd) == preprocessor.unicode_normalize(text_nfc)

    def test_numbers_preserved_by_default(self, preprocessor):
        result = preprocessor.preprocess("5 kg baju dan 3 celana")
        assert "5" in result
        assert "3" in result

    def test_empty_string(self, preprocessor):
        assert preprocessor.preprocess("") == ""

    def test_only_special_chars(self, preprocessor):
        assert preprocessor.preprocess("!!!@@@###") == ""

    def test_emoji_removed(self, preprocessor):
        result = preprocessor.preprocess("mau cuci baju 👕👗 5 kg")
        assert "👕" not in result
        assert "👗" not in result
        assert "5" in result


# 2. Normalisasi slang / singkatan WhatsApp

class TestSlangNormalization:
    """AC-2: Normalisasi kamus slang/singkatan WhatsApp umum."""

    @pytest.mark.parametrize("slang,expected", [
        ("brp", "berapa"),
        ("gmn", "bagaimana"),
        ("gak", "tidak"),
        ("udh", "sudah"),
        ("blm", "belum"),
        ("bsk", "besok"),
        ("skrg", "sekarang"),
        ("yg", "yang"),
        ("dgn", "dengan"),
        ("tp", "tapi"),
    ])
    def test_common_slang(self, preprocessor, slang, expected):
        result = preprocessor.preprocess(slang)
        assert result == expected

    @pytest.mark.parametrize("slang,expected", [
        ("ongkir", "ongkos kirim"),
        ("tf", "transfer"),
        ("byr", "bayar"),
        ("hrg", "harga"),
    ])
    def test_transaction_slang(self, preprocessor, slang, expected):
        result = preprocessor.preprocess(slang)
        assert result == expected

    @pytest.mark.parametrize("slang,expected", [
        ("londri", "laundry"),
        ("strika", "setrika"),
        ("sprei", "sprei"),
        ("kiloan", "kiloan"),
        ("jmpt", "jemput"),
        ("ekspres", "express"),
    ])
    def test_laundry_domain_slang(self, preprocessor, slang, expected):
        result = preprocessor.preprocess(slang)
        assert result == expected

    def test_full_sentence_slang(self, preprocessor):
        raw = "Brp ongkir klo mau nyuci 5kg sprei ekspres?"
        result = preprocessor.preprocess(raw)
        assert "berapa" in result
        assert "ongkos kirim" in result
        assert "kalau" in result
        assert "mencuci" in result
        assert "express" in result

    def test_laughter_removed(self, preprocessor):
        result = preprocessor.preprocess("oke wkwkwk siap haha")
        # wkwkwk dan haha should be removed (mapped to empty string)
        assert "wkwkwk" not in result
        assert "haha" not in result
        assert "oke" in result

    def test_custom_slang_override(self, preprocessor_custom):
        result = preprocessor_custom.preprocess("mantul")
        assert result == "mantap betul"

    def test_slang_does_not_replace_substrings(self, preprocessor):
        """Pastikan 'ga' tidak mengganti substring dari kata 'garam'."""
        result = preprocessor.preprocess("garam")
        assert result == "garam"

    def test_multi_word_phrase_replacement(self, preprocessor):
        """Review Devano: Dukungan normalisasi frasa multi-kata seperti 'pick up' dan 'bed cover'."""
        result = preprocessor.preprocess("mau pick up bed cover ya")
        assert "jemput" in result
        assert "bedcover" in result

    def test_mnt_is_minta(self, preprocessor):
        """Review Devano: Pastikan 'mnt' tetap 'minta'."""
        assert preprocessor.preprocess("mnt tolong") == "minta tolong"

    def test_mnts_is_menit(self, preprocessor):
        """Review Devano: Singkatan menit menggunakan 'mnts'."""
        assert preprocessor.preprocess("tunggu 5 mnts") == "tunggu 5 menit"

    def test_siap_preserved(self, preprocessor):
        assert preprocessor.preprocess("cucian sudah siap") == "cucian sudah siap"

    @pytest.mark.parametrize(
        "slang,expected",
        [
            ("ekspress", "express"),
            ("mw", "mau"),
            ("nnti", "nanti"),
            ("sklian", "sekalian"),
            ("dpan", "depan"),
            ("pnya", "punya"),
            ("krudung", "kerudung"),
            ("trmksh", "terima kasih"),
            ("kmrn", "kemarin"),
            ("gausah", "tidak usah"),
            ("gpp", "tidak apa apa"),
            ("taro", "taruh"),
            ("punten", "permisi"),
            ("isa", "bisa"),
            ("nda", "tidak"),
            ("soale", "karena"),
            ("tak titipin", "saya titip"),
        ],
    )
    def test_uat_real_chat_slang(self, preprocessor, slang, expected):
        """CS042-105: Normalisasi slang & typo nyata hasil uji chat UAT JB Laundry."""
        assert preprocessor.preprocess(slang) == expected

    def test_numeric_reduplication_normalization_preserves_weights(self, preprocessor):
        """CS042-105: Reduplikasi angka 2 dinormalisasi aman tanpa merusak satuan berat."""
        raw = "baju2 putih2 sama lipetan2nya 2kg dan 5 kg"
        cleaned = preprocessor.preprocess(raw)
        assert "baju" in cleaned
        assert "putih" in cleaned
        assert "lipetan" in cleaned
        assert "2kg" in cleaned
        assert "5 kg" in cleaned

    def test_tak_javanese_pronoun_preserved_outside_tak_titipin(self, preprocessor):
        """CS042-105: Kata Jawa 'tak' (saya) tidak dibalik menjadi 'tidak'."""
        cleaned = preprocessor.preprocess("Pak cuciannya tak taruh depan pintu ya")
        assert "tak" in cleaned.split()
        assert "tidak" not in cleaned.split()
        assert preprocessor.preprocess("tak titipin") == "saya titip"


# 3. Ekstraksi pola satuan berat

class TestWeightExtraction:
    """AC-3: Penanganan ekstraksi pola satuan berat."""

    def test_numeric_kg_no_space(self):
        weights = extract_weights("5kg pakaian")
        assert len(weights) == 1
        assert weights[0]["value"] == 5.0
        assert weights[0]["unit"] == "kg"

    def test_numeric_kg_with_space(self):
        weights = extract_weights("5 kg pakaian")
        assert len(weights) == 1
        assert weights[0]["value"] == 5.0
        assert weights[0]["unit"] == "kg"

    def test_numeric_decimal_comma(self):
        weights = extract_weights("2,5 kg")
        assert len(weights) == 1
        assert weights[0]["value"] == 2.5
        assert weights[0]["unit"] == "kg"

    def test_numeric_decimal_dot(self):
        weights = extract_weights("2.5 kg")
        assert len(weights) == 1
        assert weights[0]["value"] == 2.5

    def test_kilo_alias(self):
        weights = extract_weights("5 kilo cucian")
        assert len(weights) == 1
        assert weights[0]["unit"] == "kg"

    def test_kilogram_full(self):
        weights = extract_weights("5 kilogram")
        assert len(weights) == 1
        assert weights[0]["unit"] == "kg"

    def test_gram_unit(self):
        weights = extract_weights("500 gram detergen")
        assert len(weights) == 1
        assert weights[0]["value"] == 500.0
        assert weights[0]["unit"] == "gram"

    def test_multiple_weights(self):
        weights = extract_weights("2,5 kg baju dan 500 gram selimut")
        assert len(weights) == 2
        assert weights[0]["value"] == 2.5
        assert weights[0]["unit"] == "kg"
        assert weights[1]["value"] == 500.0
        assert weights[1]["unit"] == "gram"

    def test_word_number_lima_kg(self):
        weights = extract_weights("lima kg cucian")
        assert len(weights) == 1
        assert weights[0]["value"] == 5.0
        assert weights[0]["unit"] == "kg"

    def test_word_number_dua_kilo(self):
        weights = extract_weights("dua kilo baju")
        assert len(weights) == 1
        assert weights[0]["value"] == 2.0
        assert weights[0]["unit"] == "kg"

    def test_word_number_sepuluh_kg(self):
        weights = extract_weights("sepuluh kg")
        assert len(weights) == 1
        assert weights[0]["value"] == 10.0

    def test_word_number_dua_belas_kg(self):
        """Review Devano: Pastikan 'belas' tidak dikecualikan dari regex."""
        weights = extract_weights("dua belas kg pakaian")
        assert len(weights) == 1
        assert weights[0]["value"] == 12.0
        assert weights[0]["unit"] == "kg"

    def test_word_number_dua_puluh_kg(self):
        """Review Devano: Pastikan 'puluh' terdeteksi oleh regex."""
        weights = extract_weights("dua puluh kg baju")
        assert len(weights) == 1
        assert weights[0]["value"] == 20.0
        assert weights[0]["unit"] == "kg"

    def test_word_number_lima_ratus_gram(self):
        """Review Devano: Pastikan 'ratus' terdeteksi oleh regex."""
        weights = extract_weights("lima ratus gram deterjen")
        assert len(weights) == 1
        assert weights[0]["value"] == 500.0
        assert weights[0]["unit"] == "gram"

    def test_word_number_seratus_dua_puluh_kg(self):
        weights = extract_weights("seratus dua puluh kg")
        assert len(weights) == 1
        assert weights[0]["value"] == 120.0
        assert weights[0]["unit"] == "kg"

    def test_word_number_dua_ratus_lima_puluh_kg(self):
        weights = extract_weights("dua ratus lima puluh kg")
        assert len(weights) == 1
        assert weights[0]["value"] == 250.0
        assert weights[0]["unit"] == "kg"

    def test_word_number_seribu_lima_ratus_gram(self):
        weights = extract_weights("seribu lima ratus gram sprei")
        assert len(weights) == 1
        assert weights[0]["value"] == 1500.0
        assert weights[0]["unit"] == "gram"

    def test_word_number_dua_setengah_kilo(self):
        weights = extract_weights("dua setengah kilo")
        assert len(weights) == 1
        assert weights[0]["value"] == 2.5
        assert weights[0]["unit"] == "kg"

    def test_no_weight(self):
        weights = extract_weights("mau cuci baju aja")
        assert len(weights) == 0


class TestIndonesianNumberParser:
    """Test konversi kata angka Indonesia ke numerik."""

    @pytest.mark.parametrize("word,expected", [
        ("satu", 1),
        ("dua", 2),
        ("tiga", 3),
        ("empat", 4),
        ("lima", 5),
        ("enam", 6),
        ("tujuh", 7),
        ("delapan", 8),
        ("sembilan", 9),
    ])
    def test_satuan(self, word, expected):
        assert _parse_indonesian_number(word) == expected

    def test_sepuluh(self):
        assert _parse_indonesian_number("sepuluh") == 10

    def test_sebelas(self):
        assert _parse_indonesian_number("sebelas") == 11

    def test_dua_belas(self):
        assert _parse_indonesian_number("dua belas") == 12

    def test_dua_puluh(self):
        assert _parse_indonesian_number("dua puluh") == 20

    def test_dua_puluh_lima(self):
        assert _parse_indonesian_number("dua puluh lima") == 25

    def test_seratus(self):
        assert _parse_indonesian_number("seratus") == 100

    def test_seratus_dua_puluh(self):
        """Review Devano: seratus dua puluh harus 120, bukan 1020."""
        assert _parse_indonesian_number("seratus dua puluh") == 120

    def test_seratus_dua_puluh_lima(self):
        assert _parse_indonesian_number("seratus dua puluh lima") == 125

    def test_dua_ratus_lima_puluh(self):
        """Review Devano: dua ratus lima puluh harus 250, bukan 2050."""
        assert _parse_indonesian_number("dua ratus lima puluh") == 250

    def test_lima_ratus(self):
        assert _parse_indonesian_number("lima ratus") == 500

    def test_seribu(self):
        assert _parse_indonesian_number("seribu") == 1000

    def test_seribu_lima_ratus(self):
        """Review Devano: seribu lima ratus harus 1500, bukan 100500."""
        assert _parse_indonesian_number("seribu lima ratus") == 1500

    def test_dua_ribu_lima_ratus(self):
        assert _parse_indonesian_number("dua ribu lima ratus") == 2500

    def test_dua_belas_ribu_lima_ratus(self):
        assert _parse_indonesian_number("dua belas ribu lima ratus") == 12500

    def test_setengah(self):
        assert _parse_indonesian_number("setengah") == 0.5

    def test_satu_setengah(self):
        assert _parse_indonesian_number("satu setengah") == 1.5

    def test_empty_string(self):
        assert _parse_indonesian_number("") is None

    def test_unknown_word(self):
        assert _parse_indonesian_number("kucing") is None


# 4. Tokenisasi

class TestTokenization:
    """Test tokenisasi teks."""

    def test_basic_tokenize(self, preprocessor):
        tokens = preprocessor.tokenize("mau cuci baju lima kg")
        assert tokens == ["mau", "cuci", "baju", "lima", "kg"]

    def test_preprocess_and_tokenize(self, preprocessor):
        tokens = preprocessor.preprocess_and_tokenize("Mau CUCI baju 5kg")
        assert isinstance(tokens, list)
        assert all(t == t.lower() for t in tokens)
        assert "5kg" in tokens or ("5" in tokens and "kg" in tokens)


# 5. Integrasi pipeline lengkap

class TestFullPipeline:
    """Test integrasi end-to-end pipeline preprocessing."""

    def test_full_pipeline_chat_message(self, preprocessor):
        raw = "Halo mas, mau tanya brp ongkir utk cuci 5kg sprei?? 🙏🙏"
        result = preprocessor.preprocess_with_weights(raw)

        assert "cleaned_text" in result
        assert "tokens" in result
        assert "weights" in result

        cleaned = result["cleaned_text"]
        assert cleaned == cleaned.lower()
        assert "berapa" in cleaned
        assert "ongkos kirim" in cleaned
        assert "🙏" not in cleaned

        weights = result["weights"]
        assert len(weights) >= 1
        assert weights[0]["value"] == 5.0
        assert weights[0]["unit"] == "kg"

    def test_full_pipeline_complex(self, preprocessor):
        raw = "Bs jmpt gk bsk? Ada lima kilo cucian + 2,5 kg sprei, mau yg ekspres"
        result = preprocessor.preprocess_with_weights(raw)

        cleaned = result["cleaned_text"]
        assert "bisa" in cleaned
        assert "jemput" in cleaned
        assert "tidak" in cleaned
        assert "besok" in cleaned
        assert "express" in cleaned

        # Should extract both weights
        weights = result["weights"]
        values = [w["value"] for w in weights]
        assert 5.0 in values
        assert 2.5 in values

    def test_shortcut_preprocess_function(self):
        """Test module-level shortcut functions."""
        result = preprocess("Brp ongkir 5kg?")
        assert isinstance(result, str)
        assert "berapa" in result

    def test_shortcut_tokenize_function(self):
        tokens = preprocess_and_tokenize("Mau cuci baju")
        assert isinstance(tokens, list)
        assert len(tokens) > 0

    def test_shortcut_weights_function(self):
        result = preprocess_with_weights("5 kg baju")
        assert "weights" in result
        assert len(result["weights"]) == 1


# 6. Edge cases

class TestEdgeCases:
    """Test edge cases dan boundary conditions."""

    def test_all_slang_sentence(self, preprocessor):
        raw = "gw mau tf byr ongkir brp ya"
        result = preprocessor.preprocess(raw)
        assert "saya" in result
        assert "transfer" in result
        assert "bayar" in result
        assert "ongkos kirim" in result
        assert "berapa" in result

    def test_repeated_words(self, preprocessor):
        raw = "oke oke oke siap siap"
        result = preprocessor.preprocess(raw)
        assert "oke" in result

    def test_very_long_text(self, preprocessor):
        raw = "cuci " * 1000
        result = preprocessor.preprocess(raw)
        assert len(result) > 0

    def test_only_numbers(self, preprocessor):
        result = preprocessor.preprocess("12345")
        assert result == "12345"

    def test_mixed_language(self, preprocessor):
        raw = "I want laundry 5kg please"
        result = preprocessor.preprocess(raw)
        assert "5" in result
        assert "laundry" in result
