import re
from typing import Optional, Tuple


class TextPreprocessor:
    """
    Modul pembersihan dan normalisasi teks chat WhatsApp bahasa Indonesia sehari-hari.
    Digunakan konsisten pada pipeline pelatihan model intent maupun runtime inferensi.
    """

    # Kamus normalisasi slang, singkatan, dan istilah WhatsApp lazim
    SLANG_MAP = {
        "londri": "laundry",
        "landri": "laundry",
        "cuciin": "cuci",
        "nyuci": "cuci",
        "brp": "berapa",
        "brapa": "berapa",
        "brapaan": "berapa",
        "dmn": "dimana",
        "dmna": "dimana",
        "kpn": "kapan",
        "gmn": "gimana",
        "jg": "juga",
        "sy": "saya",
        "km": "kamu",
        "lu": "kamu",
        "gua": "saya",
        "gw": "saya",
        "aq": "saya",
        "ongkir": "ongkos kirim",
        "jmpt": "jemput",
        "anter": "antar",
        "anterin": "antar",
        "reg": "reguler",
        "exp": "express",
        "klt": "kilat",
        "baju": "pakaian",
        "pke": "pakai",
        "pake": "pakai",
        "bisa": "bisa",
        "bs": "bisa",
        "bsh": "bisa",
        "sdh": "sudah",
        "udh": "sudah",
        "udah": "sudah",
        "blm": "belum",
        "blom": "belum",
        "beneran": "benar",
        "trs": "terus",
        "makasi": "terima kasih",
        "makasih": "terima kasih",
        "thx": "terima kasih",
        "tengkyu": "terima kasih",
        "komplen": "keluhan",
        "rusak": "keluhan rusak",
        "luntur": "keluhan luntur",
        "ilang": "keluhan hilang",
    }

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

    def clean_text(self, text: str) -> str:
        """Membersihkan karakter khusus dan whitespace berlebih."""
        if not text:
            return ""
        # Case folding
        cleaned = text.lower().strip()
        # Hilangkan URL jika ada
        cleaned = re.sub(r"https?://\S+|www\.\S+", "", cleaned)
        # Hilangkan karakter selain huruf, angka, spasi, dan tanda baca dasar
        cleaned = re.sub(r"[^\w\s.,-]", " ", cleaned)
        # Normalisasi spasi ganda
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def normalize_slang(self, text: str) -> str:
        """Mengganti kata singkatan dan slang berdasarkan kamus."""
        cleaned = self.clean_text(text)
        tokens = cleaned.split()
        normalized_tokens = [self.SLANG_MAP.get(token, token) for token in tokens]
        return " ".join(normalized_tokens)

    def extract_weight_kg(self, text: str) -> Optional[float]:
        """Mengekstrak estimasi berat kiloan dari teks chat (misal: '5 kg', '5kg', '3,5 kilo')."""
        lower = text.lower()
        # Normalisasi angka berbentuk kata ("lima kg" -> "5 kg")
        for word, num in self.WORD_TO_NUMBER.items():
            lower = re.sub(rf"\b{word}\s*(?:kilo|kg)\b", f"{num} kg", lower)

        match = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:kg|kilo|kilogram)\b", lower)
        if match:
            raw_val = match.group(1).replace(",", ".")
            try:
                val = float(raw_val)
                if val > 0:
                    return val
            except ValueError:
                pass
        return None

    def preprocess_pipeline(self, text: str) -> Tuple[str, Optional[float]]:
        """Pipeline terpadu: mengembalikan teks bersih ternormalisasi dan berat kg jika ditemukan."""
        normalized = self.normalize_slang(text)
        weight = self.extract_weight_kg(text)
        return normalized, weight


preprocessor = TextPreprocessor()
