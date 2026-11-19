import json
import re
from typing import Optional, Tuple
from app.core.config import settings
from app.schemas.chat import ExtractedEntities
from app.services.preprocessor import preprocessor


class LLMService:
    """
    Adapter layanan model generatif LLM.
    Menggunakan format klien OpenAI-compatible agar fleksibel berganti provider
    (DeepSeek, Groq, atau Gemini) melalui variabel lingkungan .env.
    Dilengkapi fallback parser berbasis aturan lokal jika API key belum diisi atau offline.
    """

    def __init__(self):
        self.api_key = settings.LLM_API_KEY
        self.base_url = settings.LLM_BASE_URL
        self.model_name = settings.LLM_MODEL_NAME
        self.timeout = settings.LLM_TIMEOUT_SECONDS
        self.client = None

        if self.api_key:
            try:
                from openai import OpenAI

                self.client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=self.timeout,
                )
            except Exception as e:
                print(f"[LLMService Warning] Gagal inisialisasi client OpenAI: {e}")
                self.client = None

    def extract_order_entities(self, raw_text: str) -> Tuple[ExtractedEntities, bool]:
        """
        Mengekstrak entitas pesanan dari teks chat menjadi objek ExtractedEntities.
        Mengembalikan tuple: (ExtractedEntities, is_fallback)
        """
        # 1. Jika client LLM aktif, jalankan few-shot prompt ke API LLM
        if self.client is not None:
            try:
                system_prompt = (
                    "Anda adalah asisten AI kasir JB Laundry (Duren Sawit, Jakarta Timur). "
                    "Tugas Anda mengekstrak entitas pesanan laundry dari pesan WhatsApp pelanggan "
                    "ke dalam format JSON murni tanpa markdown/penjelasan tambahan.\n"
                    "Katalog layanan JB Laundry:\n"
                    "- CKR: Cuci Komplit Reguler (3 hari, Rp7.000/kg)\n"
                    "- CKE: Cuci Komplit Express (24 jam, Rp10.000/kg)\n"
                    "- CKK: Cuci Komplit Kilat (12 jam, Rp15.000/kg)\n"
                    "- SPREI: Cuci Sprei Satuan (Rp15.000/pcs)\n"
                    "- BED_COVER: Cuci Bed Cover Satuan (Rp25.000/pcs)\n"
                    "- SEPATU: Cuci Sepatu Satuan (Rp25.000/pasang)\n"
                    "- JAS: Cuci Jas Satuan (Rp30.000/set)\n\n"
                    "Format JSON yang wajib dihasilkan:\n"
                    "{\n"
                    '  "customer_name": string atau null,\n'
                    '  "service_code": "CKR" | "CKE" | "CKK" | "SPREI" | "BED_COVER" | "SEPATU" | "JAS" atau null,\n'
                    '  "service_name": string atau null,\n'
                    '  "estimated_weight_kg": float atau null,\n'
                    '  "pickup_address": string atau null,\n'
                    '  "notes": string atau null,\n'
                    '  "needs_manual_review": boolean\n'
                    "}"
                )

                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": (
                                "Contoh:\n"
                                "Pesan: Halo kak, saya Rian mau laundry reguler 4 kg jemput di Jl. Radin Inten No. 4 ya.\n"
                                "JSON: {\"customer_name\": \"Rian\", \"service_code\": \"CKR\", \"service_name\": \"Cuci Komplit Reguler\", \"estimated_weight_kg\": 4.0, \"pickup_address\": \"Jl. Radin Inten No. 4\", \"notes\": null, \"needs_manual_review\": false}\n\n"
                                f"Ekstrak pesan berikut:\n{raw_text}"
                            ),
                        },
                    ],
                    temperature=0.1,
                    max_tokens=300,
                )

                raw_content = response.choices[0].message.content.strip()
                # Bersihkan pembungkus markdown codeblock jika model menyertakannya
                if raw_content.startswith("```"):
                    raw_content = re.sub(r"^```(?:json)?\s*", "", raw_content)
                    raw_content = re.sub(r"\s*```$", "", raw_content)

                data = json.loads(raw_content)
                entities = ExtractedEntities(**data)
                return entities, False

            except Exception as err:
                print(f"[LLMService Error] Panggilan API LLM gagal: {err}. Mengaktifkan fallback lokal.")

        # 2. Local Fallback Parser berbasis Regex & Aturan Kata Kunci
        return self._local_fallback_parser(raw_text), True

    def _local_fallback_parser(self, text: str) -> ExtractedEntities:
        """Fallback parser lokal deterministik menggunakan regex dan pemindaian teks."""
        lower = text.lower()
        _, weight = preprocessor.preprocess_pipeline(text)

        service_code = "CKR"
        service_name = "Cuci Komplit Reguler"

        if "kilat" in lower:
            service_code = "CKK"
            service_name = "Cuci Komplit Kilat"
        elif "express" in lower or "cepat" in lower:
            service_code = "CKE"
            service_name = "Cuci Komplit Express"
        elif "bed cover" in lower or "bedcover" in lower:
            service_code = "BED_COVER"
            service_name = "Cuci Bed Cover"
        elif "sprei" in lower:
            service_code = "SPREI"
            service_name = "Cuci Sprei"
        elif "sepatu" in lower:
            service_code = "SEPATU"
            service_name = "Cuci Sepatu"
        elif "jas" in lower:
            service_code = "JAS"
            service_name = "Cuci Jas"

        # Deteksi nama sederhana jika ada pola "nama saya X" atau "atas nama X"
        customer_name = None
        name_match = re.search(r"(?:nama\s+saya|atas\s+nama|nama)\s+([A-Za-z]+)", text, re.IGNORECASE)
        if name_match:
            customer_name = name_match.group(1).title()

        # Deteksi alamat sederhana jika ada pola "jl" atau "jalan"
        pickup_address = None
        addr_match = re.search(r"(?:jl\.|jalan|alamat)\s+([^,.\n]+)", text, re.IGNORECASE)
        if addr_match:
            pickup_address = addr_match.group(0).strip()

        needs_review = weight is None or customer_name is None

        return ExtractedEntities(
            customer_name=customer_name or "Pelanggan WhatsApp (Verifikasi Staf)",
            service_code=service_code,
            service_name=service_name,
            estimated_weight_kg=weight or 3.0,
            pickup_address=pickup_address,
            notes="Dihasilkan oleh fallback parser lokal.",
            needs_manual_review=needs_review,
        )

    def generate_draft_message(
        self,
        customer_name: str,
        service_name: str,
        total_price: int,
        estimated_completion: str,
        order_id: Optional[str] = None,
        payment_status: str = "BELUM_LUNAS",
    ) -> str:
        """Membuat draf teks konfirmasi WhatsApp ramah khas UMKM JB Laundry."""
        order_ref = f" (No. Nota: {order_id})" if order_id else ""
        payment_note = (
            "Sudah Lunas (Terima kasih!)"
            if payment_status == "LUNAS"
            else "Dapat dibayar via Cash / QRIS / Transfer BCA saat pengambilan/pengantaran"
        )

        template = (
            f"Halo Kak {customer_name}! Terima kasih sudah mempercayakan pakaiannya di JB Laundry{order_ref}.\n\n"
            f"Rincian Pesanan:\n"
            f"- Layanan: {service_name}\n"
            f"- Total Tagihan: Rp{total_price:,}\n"
            f"- Status Pembayaran: {payment_note}\n"
            f"- Estimasi Selesai: {estimated_completion}\n\n"
            f"Jika ada pertanyaan atau perubahan jadwal antar-jemput, silakan balas pesan ini ya Kak. Terima kasih!"
        )
        return template


llm_service = LLMService()
