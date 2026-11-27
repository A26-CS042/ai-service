from unittest.mock import MagicMock
import pytest
from pydantic import ValidationError
from app.schemas.chat import (
    AdditionalServiceEnum,
    ClothingTypeEnum,
    ExtractedEntities,
    LaundryTypeEnum,
)
from app.services.llm_service import (
    LLMService,
    ORDER_EXTRACTION_FEW_SHOT_MESSAGES,
    ORDER_EXTRACTION_SYSTEM_PROMPT,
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
