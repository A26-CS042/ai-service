import json
from typing import Any, Optional, Tuple
from app.core.config import settings
from app.schemas.chat import (
    AdditionalServiceEnum,
    ClothingTypeEnum,
    ExtractedEntities,
    LaundryTypeEnum,
)
from app.services.fallbacks.offline_fallback import (
    _build_service_name,
    regex_order_extraction_fallback,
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
    "- Set needs_manual_review=true jika pesan ambigu, nama/berat/layanan belum lengkap, atau mencakup item SATUAN/BIASA_SATUAN."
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
]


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
