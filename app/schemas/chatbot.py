from typing import Annotated, List, Literal, Optional, Union
from pydantic import BaseModel, Field, field_validator
from app.schemas.chat import (
    AdditionalServiceEnum,
    ClothingTypeEnum,
    LaundryTypeEnum,
)


class ChatMessageInput(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    session_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="ID sesi percakapan (UUID dari Express/Frontend) untuk pelacakan konteks.",
    )
    messages: List[ChatMessageInput] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Riwayat pesan percakapan berurutan, diakhiri pesan terbaru dari user.",
    )

    @field_validator("messages")
    @classmethod
    def validate_messages(cls, value: List[ChatMessageInput]) -> List[ChatMessageInput]:
        if not value:
            raise ValueError("Daftar messages tidak boleh kosong.")
        return value


class PriceTableItem(BaseModel):
    label: str
    meta: Optional[str] = None
    price: str
    highlighted: bool = False


class PriceTableGroup(BaseModel):
    items: List[PriceTableItem]


class PriceTableBlock(BaseModel):
    type: Literal["price_table"] = "price_table"
    groups: List[PriceTableGroup]
    footnote: str = "Harga final setelah ditimbang di outlet."


class ActionCardPrefill(BaseModel):
    customer_name: Optional[str] = None
    pickup_address: Optional[str] = None
    clothing_type: Optional[ClothingTypeEnum] = None
    laundry_type: Optional[LaundryTypeEnum] = None
    additional_service: Optional[AdditionalServiceEnum] = None
    estimated_weight_kg: Optional[float] = Field(default=None, ge=0.0)
    notes: Optional[str] = None


class ActionCardBlock(BaseModel):
    type: Literal["action_card"] = "action_card"
    variant: Literal["pickup_form", "whatsapp_handoff"] = "pickup_form"
    title: str
    description: str
    cta_label: str
    action: str
    prefill: Optional[ActionCardPrefill] = None


class ComplaintCardBlock(BaseModel):
    type: Literal["complaint_card"] = "complaint_card"
    title: str = "Laporan Keluhan Diterima"
    description: str = (
        "Keluhan Kakak sudah tercatat dan akan segera ditindaklanjuti oleh pemilik JB Laundry."
    )
    order_id: Optional[str] = None
    status_label: str = "Diteruskan ke Pemilik Usaha"
    cta_whatsapp: bool = True


UIBlock = Annotated[
    Union[PriceTableBlock, ActionCardBlock, ComplaintCardBlock],
    Field(discriminator="type"),
]


class ServerAction(BaseModel):
    type: Literal["LOOKUP_ORDER", "CREATE_COMPLAINT"]
    order_id: Optional[str] = None
    customer_name: Optional[str] = None
    complaint_summary: Optional[str] = None


class ChatResponseMeta(BaseModel):
    routing_zone: str
    classifier_top_intent: str
    classifier_confidence: float
    classifier_margin: float
    classifier_entropy: float
    resolved_intents: List[str]
    source_label: str
    rag_used: bool
    retrieved_doc_ids: List[str] = Field(default_factory=list)
    kb_source: str = "local_json"
    is_fallback: bool = False
    processing_time_ms: float


class ChatAssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    text: str
    blocks: List[UIBlock] = Field(default_factory=list)
    meta: ChatResponseMeta
    quick_replies: List[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    status: str = "success"
    session_id: Optional[str] = None
    message: ChatAssistantMessage
    server_action: Optional[ServerAction] = None


ResolvedIntentLiteral = Literal[
    "SAPAAN",
    "TANYA_TARIF",
    "INFO_FAQ",
    "PEMESANAN",
    "TANYA_STATUS",
    "KELUHAN",
    "OUT_OF_DOMAIN",
]


class LLMChatbotDecision(BaseModel):
    """Output terstruktur LLM untuk adjudikasi multi-turn, multi-intent, dan UI blocks."""

    reply_text: str = Field(
        ...,
        description="Teks balasan ramah dalam Bahasa Indonesia tanpa emoji dan tanpa menyebut harga palsu.",
    )
    resolved_intents: List[ResolvedIntentLiteral] = Field(
        ...,
        description="Daftar semua intent yang aktif pada pesan user terbaru (bisa lebih dari satu untuk multi-intent).",
    )
    show_price_table_service_ids: List[str] = Field(
        default_factory=list,
        description="Daftar service ID resmi dari katalog untuk dirender menjadi blok price_table.",
    )
    highlighted_service_ids: List[str] = Field(
        default_factory=list,
        description="Subset service ID yang secara khusus ditanyakan user untuk diberi highlight.",
    )
    show_pickup_form: bool = Field(
        default=False,
        description="True jika user ingin memesan laundry / pick-up (bukan sekadar tanya harga atau menolak pesan).",
    )
    pickup_prefill: Optional[ActionCardPrefill] = Field(
        default=None,
        description="Data prefill Form Pick-Up yang diekstrak dari percakapan (jangan mengarang data yang tidak disebut).",
    )
    trigger_order_lookup: bool = Field(
        default=False,
        description=(
            "True hanya jika user menanyakan status cucian dan sudah menyebutkan kode nota utuh "
            "(format JBL-YYYYMMDD-NNN) atau UUID nota. Jangan aktifkan jika hanya nama pelanggan yang disebut."
        ),
    )
    order_lookup_id: Optional[str] = Field(
        default=None,
        description="Kode nota utuh (contoh: JBL-20261208-001) atau UUID nota jika disebut pengguna.",
    )
    order_lookup_name: Optional[str] = Field(
        default=None,
        description="Deprecated: pelacakan status publik tidak menggunakan nama pelanggan; selalu isi null.",
    )
    trigger_complaint_escalation: bool = Field(
        default=False,
        description="True jika user menyampaikan keluhan/komplain layanan JB Laundry.",
    )
    complaint_summary: Optional[str] = Field(
        default=None,
        description="Ringkasan singkat keluhan pelanggan untuk diteruskan ke pemilik usaha.",
    )
    complaint_order_id: Optional[str] = Field(
        default=None,
        description="Kode nota terkait keluhan jika disebutkan (contoh: JBL-20261208-001).",
    )
    quick_replies: List[str] = Field(
        default_factory=list,
        description="2-4 saran tombol balasan cepat yang relevan untuk langkah berikutnya.",
    )
