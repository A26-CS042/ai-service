import json
import re
from typing import Any, Optional, Tuple
from urllib.parse import quote
from app.core.config import settings
from app.schemas.chat import (
    AdditionalServiceEnum,
    ClothingTypeEnum,
    ExtractedEntities,
    LaundryTypeEnum,
)
from app.schemas.draft import GeneratedDraftMessage
from app.services.fallbacks.offline_fallback import (
    _build_service_name,
    format_rupiah,
    regex_order_extraction_fallback,
    static_draft_message_fallback,
)

ORDER_EXTRACTION_SYSTEM_PROMPT = (
    "Anda adalah asisten AI kasir JB Laundry (Duren Sawit, Jakarta Timur). "
    "Tugas Anda mengekstrak entitas pesanan laundry dari pesan WhatsApp pelanggan "
    "sesuai schema Pydantic ExtractedEntities dengan akurat tanpa mengarang informasi.\n\n"
    "Model layanan 3-dimensi resmi JB Laundry:\n"
    "1. clothing_type:\n"
    "   - BIASA: cucian kiloan pakaian sehari-hari\n"
    "   - SATUAN: barang satuan non-kiloan (sprei, bed cover, sepatu, jas, selimut, gorden)\n"
    "   - BIASA_SATUAN: campuran cucian kiloan dan barang satuan\n"
    "2. laundry_type:\n"
    "   - REGULER: Cuci Komplit Reguler (3 hari, Rp7.000/kg)\n"
    "   - EXPRESS: Cuci Komplit Express (24 jam, Rp10.000/kg)\n"
    "   - KILAT: Cuci Komplit Kilat (12 jam, Rp12.000/kg)\n"
    "   - KHUSUS: layanan non-cuci (khusus jasa setrika/gosok saja)\n"
    "3. additional_service:\n"
    "   - TIDAK_ADA: tanpa layanan tambahan\n"
    "   - SETRIKA: jasa setrika/gosok (Rp6.000/kg dengan laundry_type=KHUSUS, atau tambahan setrika)\n"
    "   - SETRIKA_EXPRESS: setrika express (Rp8.000/kg, laundry_type=KHUSUS)\n"
    "   - SETRIKA_KILAT: setrika kilat (Rp10.000/kg, laundry_type=KHUSUS)\n"
    "   - TREATMENT: penanganan noda membandel/khusus (+Rp10.000/nota)\n"
    "   - LAINNYA: layanan minor lain (cuci kering Rp5.000/kg, cuci lipat, plastik, charge)\n\n"
    "Aturan ekstraksi & guardrail:\n"
    "- Jika data tidak disebutkan eksplisit, isi null (jangan menebak nama atau berat kiloan).\n"
    "- Untuk SATUAN murni, isi estimated_weight_kg dengan 0.0.\n"
    "- Set needs_manual_review=true jika pesan ambigu, nama/berat/layanan belum lengkap, atau mencakup item SATUAN/BIASA_SATUAN.\n"
    "- Untuk chat pelanggan langganan yang menitipkan cucian di lokasi singkat (mis. 'di pos', 'pos satpam Komplek X', 'depan pintu rumah'), masukkan lokasi tersebut ke pickup_address, isi clothing_type='BIASA' jika cucian umum/tidak menyebut barang satuan, dan catat ciri kantong/tas serta instruksi khusus (cuci pisah, gantung, foto bon) di field notes."
)

ORDER_EXTRACTION_FEW_SHOT_MESSAGES = [
    {
        "role": "user",
        "content": "Halo kak, saya Rian mau laundry reguler 4 kg jemput di Jl. Radin Inten No. 4 ya.",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "customer_name": "Rian",
                "clothing_type": "BIASA",
                "laundry_type": "REGULER",
                "additional_service": "TIDAK_ADA",
                "service_name": "Biasa - Reguler",
                "estimated_weight_kg": 4.0,
                "pickup_address": "Jl. Radin Inten No. 4",
                "notes": None,
                "needs_manual_review": False,
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "Atas nama Ayu mau cuci bed cover 1 sama sprei 2, tolong ambil di Jl. Pahlawan Revolusi No. 10.",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "customer_name": "Ayu",
                "clothing_type": "SATUAN",
                "laundry_type": "REGULER",
                "additional_service": "TIDAK_ADA",
                "service_name": "Satuan - Reguler",
                "estimated_weight_kg": 0.0,
                "pickup_address": "Jl. Pahlawan Revolusi No. 10",
                "notes": "Item satuan: bed cover 1, sprei 2",
                "needs_manual_review": True,
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "Min ini Tania, mau setrika express aja 5 kg ya, anter jemput gak usah saya drop sendiri.",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "customer_name": "Tania",
                "clothing_type": "BIASA",
                "laundry_type": "KHUSUS",
                "additional_service": "SETRIKA_EXPRESS",
                "service_name": "Biasa - Khusus (+ Setrika Express)",
                "estimated_weight_kg": 5.0,
                "pickup_address": None,
                "notes": "Pelanggan drop sendiri ke outlet",
                "needs_manual_review": False,
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "Halo min mau laundry dong, baju numpuk banget nih bisa jemput?",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "customer_name": None,
                "clothing_type": "BIASA",
                "laundry_type": None,
                "additional_service": None,
                "service_name": None,
                "estimated_weight_kg": None,
                "pickup_address": None,
                "notes": "Permintaan jemput tanpa rincian nama, layanan, berat, dan alamat",
                "needs_manual_review": True,
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "Pagi pak, maaf laundry saya titip di pos satpam Komplek Melati ya, yang tas biru. Terima kasih",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "customer_name": None,
                "clothing_type": "BIASA",
                "laundry_type": None,
                "additional_service": None,
                "service_name": None,
                "estimated_weight_kg": None,
                "pickup_address": "Pos satpam Komplek Melati",
                "notes": "Cucian dititipkan di pos satpam dalam tas biru",
                "needs_manual_review": True,
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "Pak ka Rina mw laundry lagi, kantongnya ad di dpan pintu rumah, minta yg ekspress ya pak. Baju putih dan kemeja tolong digantung, bon foto kirim ke sini.",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "customer_name": "Rina",
                "clothing_type": "BIASA",
                "laundry_type": "EXPRESS",
                "additional_service": "TIDAK_ADA",
                "service_name": "Biasa - Express",
                "estimated_weight_kg": None,
                "pickup_address": "Depan pintu rumah",
                "notes": "Baju putih dan kemeja digantung; kirim foto bon",
                "needs_manual_review": True,
            },
            ensure_ascii=False,
        ),
    },
]

DRAFT_MESSAGE_SYSTEM_PROMPT = (
    "Anda adalah asisten kasir yang ramah, sopan, dan profesional untuk JB Laundry "
    "(Duren Sawit, Jakarta Timur). Tugas Anda menyusun draf pesan konfirmasi pesanan WhatsApp "
    "yang hangat, jelas, dan siap langsung dikirim ke pelanggan.\n\n"
    "Aturan wajib:\n"
    "- Gunakan bahasa Indonesia yang ramah dan sopan dengan sapaan 'Halo Kak <nama>'.\n"
    "- Cantumkan secara akurat seluruh data input tanpa mengubah angka atau mengarang informasi tambahan: "
    "nama pelanggan, nomor nota (jika tersedia), jenis layanan, total tagihan (format Rupiah seperti Rp35.000), "
    "status pembayaran (jika LUNAS ucapkan terima kasih; jika BELUM_LUNAS informasikan opsi bayar via Cash / QRIS / Transfer BCA), "
    "dan estimasi selesai persis sesuai input.\n"
    "- Zero-Emoji Policy: DILARANG menggunakan emoji atau emotikon Unicode apa pun.\n"
    "- Buat pesan ringkas (maksimal 10 baris), terstruktur rapi menggunakan bullet '- ', dan langsung berupa "
    "teks pesan siap kirim tanpa kalimat pengantar seperti 'Berikut draf pesannya:'."
)

DRAFT_MESSAGE_FEW_SHOT_MESSAGES = [
    {
        "role": "user",
        "content": json.dumps(
            {
                "customer_name": "Budi",
                "order_id": "ORD-202611-001",
                "service_name": "Cuci Komplit Reguler",
                "total_price": 35000,
                "formatted_total_price": "Rp35.000",
                "estimated_completion": "23 Nov 2026, 17:00 WIB",
                "payment_status": "BELUM_LUNAS",
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "draft_text": (
                    "Halo Kak Budi! Terima kasih sudah mempercayakan cuciannya di JB Laundry (No. Nota: ORD-202611-001).\n\n"
                    "Berikut rincian pesanan Kakak:\n"
                    "- Layanan: Cuci Komplit Reguler\n"
                    "- Total Tagihan: Rp35.000\n"
                    "- Status Pembayaran: Belum Lunas (dapat dibayar via Cash / QRIS / Transfer BCA saat pengambilan atau pengantaran)\n"
                    "- Estimasi Selesai: 23 Nov 2026, 17:00 WIB\n\n"
                    "Jika ada pertanyaan atau perubahan jadwal antar-jemput, silakan balas pesan ini ya Kak. Terima kasih!"
                )
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": json.dumps(
            {
                "customer_name": "Ayu",
                "order_id": None,
                "service_name": "Satuan - Reguler",
                "total_price": 45000,
                "formatted_total_price": "Rp45.000",
                "estimated_completion": "24 Nov 2026, 15:00 WIB",
                "payment_status": "LUNAS",
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "draft_text": (
                    "Halo Kak Ayu! Terima kasih sudah mempercayakan cuciannya di JB Laundry.\n\n"
                    "Berikut rincian pesanan Kakak:\n"
                    "- Layanan: Satuan - Reguler\n"
                    "- Total Tagihan: Rp45.000\n"
                    "- Status Pembayaran: Sudah Lunas (Terima kasih!)\n"
                    "- Estimasi Selesai: 24 Nov 2026, 15:00 WIB\n\n"
                    "Jika ada kebutuhan tambahan atau penyesuaian jadwal, silakan balas pesan ini ya Kak. Terima kasih!"
                )
            },
            ensure_ascii=False,
        ),
    },
]

EMOJI_PATTERN = re.compile(
    r"[\U0001F300-\U0001FAFF\U0001F1E6-\U0001F1FF\U00002600-\U000027BF\U0000FE0F\U0000200D]+"
)


def strip_emojis(text: str) -> str:
    """Menghapus emoji Unicode dan merapikan spasi berlebih tanpa merusak baris baru."""
    without_emoji = EMOJI_PATTERN.sub("", text)
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in without_emoji.splitlines()]
    return "\n".join(lines).strip()


def build_wa_link(phone_number: Optional[str], draft_text: str) -> Optional[str]:
    """Membentuk tautan deep link wa.me dengan normalisasi nomor Indonesia (+62)."""
    if not phone_number:
        return None

    digits = re.sub(r"\D", "", phone_number)
    if digits.startswith("00"):
        digits = digits[2:]

    if len(digits) < 8:
        return None

    if digits.startswith("62"):
        pass
    elif digits.startswith("0"):
        digits = f"62{digits[1:]}"
    elif digits.startswith("8"):
        digits = f"62{digits}"

    return f"https://wa.me/{digits}?text={quote(draft_text, safe='')}"


class LLMService:
    """
    Adapter layanan model generatif LLM berbasis Instructor untuk ekstraksi entitas pesanan
    (tervalidasi Pydantic) dan draf pesan konfirmasi WhatsApp.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        mode_name: Optional[str] = None,
        max_retries: Optional[int] = None,
        timeout: Optional[int] = None,
        client: Optional[Any] = None,
    ):
        self.api_key = settings.LLM_API_KEY if api_key is None else api_key
        self.model_name = settings.LLM_MODEL if model_name is None else model_name
        self.mode_name = settings.LLM_MODE if mode_name is None else mode_name
        self.max_retries = settings.LLM_MAX_RETRIES if max_retries is None else max_retries
        self.timeout = settings.LLM_TIMEOUT_SECONDS if timeout is None else timeout
        self.client = client

        if self.client is None and self.api_key:
            try:
                import instructor

                mode = getattr(instructor.Mode, self.mode_name.upper(), instructor.Mode.JSON)
                self.client = instructor.from_provider(
                    self.model_name,
                    api_key=self.api_key,
                    mode=mode,
                    timeout=self.timeout,
                )
            except Exception as e:
                print(f"[LLMService Error] Gagal inisialisasi client API LLM: {e}")
                self.client = None

    @staticmethod
    def _apply_entity_guardrails(entities: ExtractedEntities) -> ExtractedEntities:
        """Menormalkan field turunan dan memastikan flag review manual aktif untuk input ambigu/satuan."""
        updates = {}

        if entities.clothing_type == ClothingTypeEnum.SATUAN and entities.estimated_weight_kg is None:
            updates["estimated_weight_kg"] = 0.0

        if (
            not entities.service_name
            and entities.clothing_type is not None
            and entities.laundry_type is not None
            and entities.additional_service is not None
        ):
            updates["service_name"] = _build_service_name(
                entities.clothing_type,
                entities.laundry_type,
                entities.additional_service,
            )

        incomplete_or_ambiguous = (
            entities.needs_manual_review
            or not entities.customer_name
            or entities.clothing_type is None
            or entities.laundry_type is None
            or entities.clothing_type in (ClothingTypeEnum.SATUAN, ClothingTypeEnum.BIASA_SATUAN)
            or (
                entities.clothing_type == ClothingTypeEnum.BIASA
                and entities.estimated_weight_kg is None
            )
        )
        if incomplete_or_ambiguous and not entities.needs_manual_review:
            updates["needs_manual_review"] = True

        return entities.model_copy(update=updates) if updates else entities

    def extract_order_entities(self, raw_text: str) -> Tuple[ExtractedEntities, bool]:
        """
        Mengekstrak rincian pesanan dari teks chat menggunakan Instructor + Pydantic.
        Mengembalikan tuple: (ExtractedEntities, is_fallback)
        """
        if self.client is not None:
            try:
                entities = self.client.create(
                    response_model=ExtractedEntities,
                    max_retries=self.max_retries,
                    temperature=0.1,
                    messages=[
                        {"role": "system", "content": ORDER_EXTRACTION_SYSTEM_PROMPT},
                        *ORDER_EXTRACTION_FEW_SHOT_MESSAGES,
                        {"role": "user", "content": raw_text},
                    ],
                )
                return self._apply_entity_guardrails(entities), False
            except Exception as err:
                print(f"[LLMService Error] Panggilan API LLM gagal: {err}. Beralih ke fallback.")

        # Jika API LLM belum diaktifkan atau gagal, gunakan parser darurat
        entities = regex_order_extraction_fallback(raw_text)
        return entities, True

    @staticmethod
    def _clean_and_validate_draft_text(
        raw_draft: str,
        customer_name: str,
        service_name: str,
        total_price: int,
        estimated_completion: str,
        order_id: Optional[str],
    ) -> Optional[str]:
        """Membersihkan emoji/format berlebih dan memvalidasi fakta wajib pesanan pada draf LLM."""
        cleaned = raw_draft.strip()
        if cleaned.startswith("```") and cleaned.endswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", cleaned).strip()
        if (cleaned.startswith('"') and cleaned.endswith('"')) or (
            cleaned.startswith("'") and cleaned.endswith("'")
        ):
            cleaned = cleaned[1:-1].strip()

        cleaned = strip_emojis(cleaned)
        if len(cleaned) < 20:
            return None

        cleaned_lower = cleaned.lower()
        if customer_name.strip().lower() not in cleaned_lower:
            return None

        if service_name.strip() and service_name.strip().lower() not in cleaned_lower:
            return None

        if estimated_completion.strip() and estimated_completion.strip().lower() not in cleaned_lower:
            return None

        price_numbers = {
            str(total_price),
            f"{total_price:,}",
            f"{total_price:,}".replace(",", "."),
        }
        numbers_alt = "|".join(
            re.escape(num) for num in sorted(price_numbers, key=len, reverse=True)
        )
        rupiah_pattern = re.compile(
            rf"(?i)\b(?:rp\.?|idr)\s*(?:{numbers_alt})(?:,00|,-)?(?!\d|[.,]\d)"
        )
        if not rupiah_pattern.search(cleaned):
            return None

        if order_id and order_id.strip() and order_id.strip().lower() not in cleaned_lower:
            return None

        return cleaned

    def generate_draft_message(
        self,
        customer_name: str,
        service_name: str,
        total_price: int,
        estimated_completion: str,
        order_id: Optional[str] = None,
        payment_status: str = "BELUM_LUNAS",
    ) -> Tuple[str, bool]:
        """
        Membuat draf teks konfirmasi WhatsApp ramah khas UMKM JB Laundry via LLM,
        dengan fallback template statis jika API LLM tidak tersedia atau gagal.
        Mengembalikan tuple: (draft_text, is_fallback)
        """
        normalized_payment = (payment_status or "BELUM_LUNAS").strip().upper()
        normalized_order_id = order_id.strip() if order_id and order_id.strip() else None

        if self.client is not None:
            user_payload = {
                "customer_name": customer_name,
                "order_id": normalized_order_id,
                "service_name": service_name,
                "total_price": total_price,
                "formatted_total_price": format_rupiah(total_price),
                "estimated_completion": estimated_completion,
                "payment_status": normalized_payment,
            }
            try:
                result = self.client.create(
                    response_model=GeneratedDraftMessage,
                    max_retries=self.max_retries,
                    temperature=0.4,
                    messages=[
                        {"role": "system", "content": DRAFT_MESSAGE_SYSTEM_PROMPT},
                        *DRAFT_MESSAGE_FEW_SHOT_MESSAGES,
                        {
                            "role": "user",
                            "content": json.dumps(user_payload, ensure_ascii=False),
                        },
                    ],
                )
                validated = self._clean_and_validate_draft_text(
                    raw_draft=result.draft_text,
                    customer_name=customer_name,
                    service_name=service_name,
                    total_price=total_price,
                    estimated_completion=estimated_completion,
                    order_id=normalized_order_id,
                )
                if validated is not None:
                    return validated, False
                print(
                    "[LLMService Warning] Draf pesan LLM tidak lolos validasi fakta. Beralih ke fallback."
                )
            except Exception as err:
                print(
                    f"[LLMService Error] Gagal membuat draf pesan via LLM: {err}. Beralih ke fallback."
                )

        fallback_text = static_draft_message_fallback(
            customer_name=customer_name,
            service_name=service_name,
            total_price=total_price,
            estimated_completion=estimated_completion,
            order_id=normalized_order_id,
            payment_status=normalized_payment,
        )
        return fallback_text, True


llm_service = LLMService()
