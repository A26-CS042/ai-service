import json
import re
from typing import Optional, Tuple
from app.core.config import settings
from app.schemas.chat import ExtractedEntities
from app.services.fallbacks.offline_fallback import regex_order_extraction_fallback


class LLMService:
    """
    Adapter layanan model generatif LLM untuk ekstraksi entitas pesanan dan draf pesan.
    Mendukung API OpenAI-compatible (DeepSeek, Groq, atau Gemini).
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
                print(f"[LLMService Error] Gagal inisialisasi client API LLM: {e}")
                self.client = None

    def extract_order_entities(self, raw_text: str) -> Tuple[ExtractedEntities, bool]:
        """
        Mengekstrak rincian pesanan dari teks chat menggunakan model generatif LLM.
        Mengembalikan tuple: (ExtractedEntities, is_fallback)
        """
        # TODO(CS042-16): Devano - Finalisasi prompt few-shot dan guardrail ekstraksi JSON
        if self.client is not None:
            try:
                system_prompt = (
                    "Anda adalah asisten AI kasir JB Laundry (Duren Sawit, Jakarta Timur). "
                    "Tugas Anda mengekstrak entitas pesanan laundry dari pesan WhatsApp pelanggan "
                    "ke dalam format JSON murni tanpa markdown/penjelasan tambahan.\n"
                    "Model layanan 3-dimensi JB Laundry (selaras dataset DS):\n"
                    "1. clothing_type:\n"
                    "   - BIASA: cucian kiloan pakaian sehari-hari\n"
                    "   - SATUAN: barang satuan non-kiloan (sprei, bed cover, sepatu, jas, selimut, gorden; tarif sesuai nota)\n"
                    "   - BIASA_SATUAN: campuran cucian kiloan dan satuan\n"
                    "2. laundry_type:\n"
                    "   - REGULER: Cuci Komplit Reguler (3 hari, Rp7.000/kg)\n"
                    "   - EXPRESS: Cuci Komplit Express (24 jam, Rp10.000/kg)\n"
                    "   - KILAT: Cuci Komplit Kilat (12 jam, Rp12.000/kg)\n"
                    "   - KHUSUS: layanan non-cuci (khusus jasa setrika/gosok saja)\n"
                    "3. additional_service:\n"
                    "   - TIDAK_ADA: tanpa layanan tambahan\n"
                    "   - SETRIKA: jasa setrika/gosok (Rp6.000/kg jika berdiri sendiri dengan laundry_type=KHUSUS)\n"
                    "   - SETRIKA_EXPRESS: setrika express (Rp8.000/kg, laundry_type=KHUSUS)\n"
                    "   - SETRIKA_KILAT: setrika kilat (Rp10.000/kg, laundry_type=KHUSUS)\n"
                    "   - TREATMENT: penanganan noda/khusus (+Rp10.000/nota)\n"
                    "   - LAINNYA: layanan minor lain (cuci kering Rp5.000/kg, cuci lipat, plastik, charge)\n\n"
                    "Format JSON yang wajib dihasilkan:\n"
                    "{\n"
                    '  "customer_name": string atau null,\n'
                    '  "clothing_type": "BIASA" | "SATUAN" | "BIASA_SATUAN" atau null,\n'
                    '  "laundry_type": "REGULER" | "EXPRESS" | "KILAT" | "KHUSUS" atau null,\n'
                    '  "additional_service": "TIDAK_ADA" | "SETRIKA" | "SETRIKA_EXPRESS" | "SETRIKA_KILAT" | "TREATMENT" | "LAINNYA" atau null,\n'
                    '  "service_name": string ringkas (misal "Biasa - Reguler") atau null,\n'
                    '  "estimated_weight_kg": float atau null (0.0 jika murni SATUAN),\n'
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
                                "JSON: {\"customer_name\": \"Rian\", \"clothing_type\": \"BIASA\", \"laundry_type\": \"REGULER\", \"additional_service\": \"TIDAK_ADA\", \"service_name\": \"Biasa - Reguler\", \"estimated_weight_kg\": 4.0, \"pickup_address\": \"Jl. Radin Inten No. 4\", \"notes\": null, \"needs_manual_review\": false}\n\n"
                                f"Ekstrak pesan berikut:\n{raw_text}"
                            ),
                        },
                    ],
                    temperature=0.1,
                    max_tokens=300,
                )

                raw_content = response.choices[0].message.content.strip()
                if raw_content.startswith("```"):
                    raw_content = re.sub(r"^```(?:json)?\s*", "", raw_content)
                    raw_content = re.sub(r"\s*```$", "", raw_content)

                data = json.loads(raw_content)
                entities = ExtractedEntities(**data)
                return entities, False

            except Exception as err:
                print(f"[LLMService Error] Panggilan API LLM gagal: {err}. Beralih ke fallback.")

        # Jika API LLM belum diaktifkan atau gagal, gunakan parser darurat
        entities = regex_order_extraction_fallback(raw_text)
        return entities, True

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
        # TODO(CS042-56): Devano - Integrasikan generator pesan LLM dengan variasi nada ramah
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
