from unittest.mock import MagicMock
from urllib.parse import unquote
import pytest
from pydantic import ValidationError
from app.schemas.chat import (
    AdditionalServiceEnum,
    ClothingTypeEnum,
    ExtractedEntities,
    LaundryTypeEnum,
)
from app.schemas.draft import GeneratedDraftMessage
from app.services.llm_service import (
    DRAFT_MESSAGE_FEW_SHOT_MESSAGES,
    DRAFT_MESSAGE_SYSTEM_PROMPT,
    EMOJI_PATTERN,
    LLMService,
    ORDER_EXTRACTION_FEW_SHOT_MESSAGES,
    ORDER_EXTRACTION_SYSTEM_PROMPT,
    build_wa_link,
)


def test_llm_service_without_api_key_uses_fallback():
    """Jika LLM_API_KEY kosong, extract_order_entities harus jatuh ke regex fallback."""
    service = LLMService(api_key="")
    assert service.client is None

    entities, is_fallback = service.extract_order_entities(
        "Nama saya Rian, mau laundry kilat 3 kg jemput di Jl. Radin Inten No. 4"
    )
    assert is_fallback is True
    assert isinstance(entities, ExtractedEntities)
    assert entities.customer_name == "Rian"
    assert entities.laundry_type == LaundryTypeEnum.KILAT
    assert entities.estimated_weight_kg == 3.0


def test_llm_service_extracts_entities_with_mocked_instructor():
    """Memastikan pemanggilan Instructor mengirim prompt few-shot dan schema ExtractedEntities."""
    expected = ExtractedEntities(
        customer_name="Dina",
        clothing_type=ClothingTypeEnum.BIASA,
        laundry_type=LaundryTypeEnum.EXPRESS,
        additional_service=AdditionalServiceEnum.TREATMENT,
        service_name="Biasa - Express (+ Treatment)",
        estimated_weight_kg=4.5,
        pickup_address="Jl. Duren Sawit No. 8",
        notes="Ada noda kopi di kemeja",
        needs_manual_review=False,
    )
    mock_client = MagicMock()
    mock_client.create.return_value = expected

    service = LLMService(api_key="dummy-key", max_retries=2, client=mock_client)
    entities, is_fallback = service.extract_order_entities(
        "Halo kak saya Dina mau laundry express 4.5 kg ada noda kopi jemput Jl. Duren Sawit No. 8"
    )

    assert is_fallback is False
    assert entities == expected

    call_kwargs = mock_client.create.call_args.kwargs
    assert call_kwargs["response_model"] is ExtractedEntities
    assert call_kwargs["max_retries"] == 2
    assert call_kwargs["temperature"] == 0.1
    messages = call_kwargs["messages"]
    assert messages[0] == {"role": "system", "content": ORDER_EXTRACTION_SYSTEM_PROMPT}
    assert len(messages) == 1 + len(ORDER_EXTRACTION_FEW_SHOT_MESSAGES) + 1
    assert messages[-1]["role"] == "user"


def test_llm_service_guardrails_force_manual_review_for_ambiguous_or_satuan():
    """Guardrail wajib menandai needs_manual_review=True untuk SATUAN atau data tidak lengkap."""
    satuan_raw = ExtractedEntities(
        customer_name="Ayu",
        clothing_type=ClothingTypeEnum.SATUAN,
        laundry_type=LaundryTypeEnum.REGULER,
        additional_service=AdditionalServiceEnum.TIDAK_ADA,
        service_name=None,
        estimated_weight_kg=None,
        needs_manual_review=False,
    )
    mock_client = MagicMock()
    mock_client.create.return_value = satuan_raw

    service = LLMService(api_key="dummy-key", client=mock_client)
    entities, is_fallback = service.extract_order_entities("Nama saya Ayu mau cuci bed cover")

    assert is_fallback is False
    assert entities.estimated_weight_kg == 0.0
    assert entities.service_name == "Satuan - Reguler"
    assert entities.needs_manual_review is True

    ambiguous_raw = ExtractedEntities(
        customer_name=None,
        clothing_type=ClothingTypeEnum.BIASA,
        laundry_type=LaundryTypeEnum.REGULER,
        additional_service=AdditionalServiceEnum.TIDAK_ADA,
        estimated_weight_kg=None,
        needs_manual_review=False,
    )
    mock_client.create.return_value = ambiguous_raw
    entities_ambiguous, _ = service.extract_order_entities("Mau laundry kiloan dong")
    assert entities_ambiguous.needs_manual_review is True


def test_llm_service_falls_back_on_api_exception():
    """Jika Instructor melempar error/timeout, layanan tetap aman kembali ke regex fallback."""
    mock_client = MagicMock()
    mock_client.create.side_effect = TimeoutError("API timeout")

    service = LLMService(api_key="dummy-key", client=mock_client)
    entities, is_fallback = service.extract_order_entities(
        "Atas nama Tania mau gosok express 4 kg"
    )

    assert is_fallback is True
    assert entities.laundry_type == LaundryTypeEnum.KHUSUS
    assert entities.additional_service == AdditionalServiceEnum.SETRIKA_EXPRESS
    assert entities.estimated_weight_kg == 4.0


def test_extracted_entities_pydantic_schema_consistency():
    """Memastikan schema ExtractedEntities menolak enum di luar katalog 3-dimensi DS."""
    valid = ExtractedEntities(
        customer_name="Budi",
        clothing_type="BIASA",
        laundry_type="KILAT",
        additional_service="TIDAK_ADA",
        estimated_weight_kg=3.0,
    )
    assert valid.clothing_type == ClothingTypeEnum.BIASA
    assert valid.laundry_type == LaundryTypeEnum.KILAT

    with pytest.raises(ValidationError):
        ExtractedEntities(laundry_type="SUPER_KILAT")


def test_generate_draft_message_without_api_key_uses_fallback():
    """Jika LLM_API_KEY kosong, generate_draft_message memakai template fallback tanpa emoji."""
    service = LLMService(api_key="")

    draft_unpaid, is_fallback = service.generate_draft_message(
        customer_name="Budi",
        order_id="ORD-202611-001",
        service_name="Cuci Komplit Reguler",
        total_price=35000,
        estimated_completion="23 Nov 2026, 17:00 WIB",
        payment_status="BELUM_LUNAS",
    )
    assert is_fallback is True
    assert "Budi" in draft_unpaid
    assert "ORD-202611-001" in draft_unpaid
    assert "Rp35.000" in draft_unpaid
    assert "Cash / QRIS / Transfer BCA" in draft_unpaid
    assert EMOJI_PATTERN.search(draft_unpaid) is None

    draft_paid, is_fallback_paid = service.generate_draft_message(
        customer_name="Ayu",
        service_name="Satuan - Reguler",
        total_price=45000,
        estimated_completion="24 Nov 2026, 15:00 WIB",
        payment_status="LUNAS",
    )
    assert is_fallback_paid is True
    assert "Ayu" in draft_paid
    assert "Rp45.000" in draft_paid
    assert "Sudah Lunas" in draft_paid
    assert "No. Nota" not in draft_paid
    assert EMOJI_PATTERN.search(draft_paid) is None


def test_generate_draft_message_with_mocked_instructor():
    """Memastikan Instructor mengirim prompt draf few-shot dan schema GeneratedDraftMessage."""
    expected_text = (
        "Halo Kak Budi! Terima kasih sudah laundry di JB Laundry (No. Nota: ORD-202611-001).\n\n"
        "Rincian pesanan:\n"
        "- Layanan: Cuci Komplit Reguler\n"
        "- Total Tagihan: Rp35.000\n"
        "- Estimasi Selesai: 23 Nov 2026, 17:00 WIB"
    )
    mock_client = MagicMock()
    mock_client.create.return_value = GeneratedDraftMessage(draft_text=expected_text)

    service = LLMService(api_key="dummy-key", max_retries=2, client=mock_client)
    draft, is_fallback = service.generate_draft_message(
        customer_name="Budi",
        order_id="ORD-202611-001",
        service_name="Cuci Komplit Reguler",
        total_price=35000,
        estimated_completion="23 Nov 2026, 17:00 WIB",
        payment_status="BELUM_LUNAS",
    )

    assert is_fallback is False
    assert draft == expected_text

    call_kwargs = mock_client.create.call_args.kwargs
    assert call_kwargs["response_model"] is GeneratedDraftMessage
    assert call_kwargs["max_retries"] == 2
    assert call_kwargs["temperature"] == 0.4
    messages = call_kwargs["messages"]
    assert messages[0] == {"role": "system", "content": DRAFT_MESSAGE_SYSTEM_PROMPT}
    assert len(messages) == 1 + len(DRAFT_MESSAGE_FEW_SHOT_MESSAGES) + 1
    assert messages[-1]["role"] == "user"


def test_generate_draft_message_strips_emojis_from_llm_output():
    """Zero-emoji guardrail wajib menghapus emoji dari output LLM tanpa gagal."""
    mock_client = MagicMock()
    mock_client.create.return_value = GeneratedDraftMessage(
        draft_text="Halo Kak Budi! 😊 Layanan Cuci Komplit Reguler Rp35.000 selesai 23 Nov 2026, 17:00 WIB ✨"
    )

    service = LLMService(api_key="dummy-key", client=mock_client)
    draft, is_fallback = service.generate_draft_message(
        customer_name="Budi",
        service_name="Cuci Komplit Reguler",
        total_price=35000,
        estimated_completion="23 Nov 2026, 17:00 WIB",
    )

    assert is_fallback is False
    assert EMOJI_PATTERN.search(draft) is None
    assert "Budi" in draft
    assert "Rp35.000" in draft


def test_generate_draft_message_falls_back_on_api_exception():
    """Jika panggilan API LLM gagal/timeout, generate_draft_message beralih ke fallback."""
    mock_client = MagicMock()
    mock_client.create.side_effect = TimeoutError("API timeout")

    service = LLMService(api_key="dummy-key", client=mock_client)
    draft, is_fallback = service.generate_draft_message(
        customer_name="Sari",
        order_id="ORD-202611-099",
        service_name="Biasa - Express",
        total_price=50000,
        estimated_completion="24 Nov 2026, 10:00 WIB",
        payment_status="LUNAS",
    )

    assert is_fallback is True
    assert "Sari" in draft
    assert "ORD-202611-099" in draft
    assert "Rp50.000" in draft


def test_generate_draft_message_falls_back_when_llm_drops_required_facts():
    """Jika LLM menghilangkan fakta wajib (nama/nominal/nota), guardrail memicu fallback statis."""
    mock_client = MagicMock()
    # Tidak mencantumkan nominal total_price dan order_id
    mock_client.create.return_value = GeneratedDraftMessage(
        draft_text="Halo Kak Budi! Pesanan Anda sedang kami proses di JB Laundry ya."
    )

    service = LLMService(api_key="dummy-key", client=mock_client)
    draft, is_fallback = service.generate_draft_message(
        customer_name="Budi",
        order_id="ORD-202611-001",
        service_name="Cuci Komplit Reguler",
        total_price=35000,
        estimated_completion="23 Nov 2026, 17:00 WIB",
    )

    assert is_fallback is True
    assert "ORD-202611-001" in draft
    assert "Rp35.000" in draft


def test_generate_draft_message_falls_back_when_llm_drops_service_or_eta():
    """Jika LLM menghilangkan/mengubah service_name atau estimated_completion, guardrail memicu fallback."""
    mock_client = MagicMock()
    service = LLMService(api_key="dummy-key", client=mock_client)

    # Hilangkan/ubah service_name
    mock_client.create.return_value = GeneratedDraftMessage(
        draft_text=(
            "Halo Kak Budi! Pesanan Anda Rp35.000 akan selesai pada 23 Nov 2026, 17:00 WIB."
        )
    )
    draft_no_service, is_fallback_service = service.generate_draft_message(
        customer_name="Budi",
        service_name="Cuci Komplit Reguler",
        total_price=35000,
        estimated_completion="23 Nov 2026, 17:00 WIB",
    )
    assert is_fallback_service is True
    assert "Cuci Komplit Reguler" in draft_no_service

    # Hilangkan/ubah estimated_completion
    mock_client.create.return_value = GeneratedDraftMessage(
        draft_text=(
            "Halo Kak Budi! Layanan Cuci Komplit Reguler Rp35.000 akan selesai besok sore."
        )
    )
    draft_no_eta, is_fallback_eta = service.generate_draft_message(
        customer_name="Budi",
        service_name="Cuci Komplit Reguler",
        total_price=35000,
        estimated_completion="23 Nov 2026, 17:00 WIB",
    )
    assert is_fallback_eta is True
    assert "23 Nov 2026, 17:00 WIB" in draft_no_eta


def test_generate_draft_message_price_validation_avoids_false_positive():
    """Validasi nominal wajib berformat Rupiah agar angka tanggal/nota tidak false positive."""
    mock_client = MagicMock()
    service = LLMService(api_key="dummy-key", client=mock_client)

    # total_price=0 tanpa "Rp0" tidak boleh lolos hanya karena angka 0 di nota/tanggal
    mock_client.create.return_value = GeneratedDraftMessage(
        draft_text=(
            "Halo Kak Budi! Nota ORD-202611-001 layanan Cuci Komplit Reguler "
            "estimasi selesai 23 Nov 2026, 17:00 WIB."
        )
    )
    _, is_fallback_zero_missing = service.generate_draft_message(
        customer_name="Budi",
        order_id="ORD-202611-001",
        service_name="Cuci Komplit Reguler",
        total_price=0,
        estimated_completion="23 Nov 2026, 17:00 WIB",
    )
    assert is_fallback_zero_missing is True

    # total_price=0 dengan "Rp0" harus lolos
    mock_client.create.return_value = GeneratedDraftMessage(
        draft_text=(
            "Halo Kak Budi! Nota ORD-202611-001 layanan Cuci Komplit Reguler "
            "total Rp0 estimasi selesai 23 Nov 2026, 17:00 WIB."
        )
    )
    _, is_fallback_zero_present = service.generate_draft_message(
        customer_name="Budi",
        order_id="ORD-202611-001",
        service_name="Cuci Komplit Reguler",
        total_price=0,
        estimated_completion="23 Nov 2026, 17:00 WIB",
    )
    assert is_fallback_zero_present is False

    # total_price=35 tidak boleh false positive terhadap "Rp35.000"
    mock_client.create.return_value = GeneratedDraftMessage(
        draft_text=(
            "Halo Kak Budi! Layanan Cuci Komplit Reguler total Rp35.000 "
            "selesai 23 Nov 2026, 17:00 WIB."
        )
    )
    _, is_fallback_partial = service.generate_draft_message(
        customer_name="Budi",
        service_name="Cuci Komplit Reguler",
        total_price=35,
        estimated_completion="23 Nov 2026, 17:00 WIB",
    )
    assert is_fallback_partial is True

    # Spasi setelah "Rp" dan tanda titik di akhir kalimat tetap valid
    mock_client.create.return_value = GeneratedDraftMessage(
        draft_text=(
            "Halo Kak Budi! Layanan Cuci Komplit Reguler selesai 23 Nov 2026, 17:00 WIB "
            "dengan tagihan Rp 35.000."
        )
    )
    _, is_fallback_spaced = service.generate_draft_message(
        customer_name="Budi",
        service_name="Cuci Komplit Reguler",
        total_price=35000,
        estimated_completion="23 Nov 2026, 17:00 WIB",
    )
    assert is_fallback_spaced is False


def test_build_wa_link_normalization():
    """Memverifikasi normalisasi nomor Indonesia (+62) dan URL-encoding untuk tautan wa.me."""
    message = "Halo Kak Budi!\nTotal: Rp35.000"
    link_local = build_wa_link("0812-3456-7890", message)
    link_intl = build_wa_link("+62 812 3456 7890", message)
    link_plain_62 = build_wa_link("6281234567890", message)
    link_intl_00 = build_wa_link("006281234567890", message)
    link_intl_00_sep = build_wa_link("0062 812-3456-7890", message)
    link_no_zero = build_wa_link("81234567890", message)

    assert link_local is not None and link_local.startswith("https://wa.me/6281234567890?text=")
    assert link_intl == link_local
    assert link_plain_62 == link_local
    assert link_intl_00 == link_local
    assert link_intl_00_sep == link_local
    assert link_no_zero == link_local
    assert unquote(link_local.split("?text=", 1)[1]) == message

    assert build_wa_link(None, message) is None
    assert build_wa_link("", message) is None
    assert build_wa_link("123", message) is None
    assert build_wa_link("00123456", message) is None
