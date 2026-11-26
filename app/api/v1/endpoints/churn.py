import os
from fastapi import APIRouter, status
from app.core.config import settings
from app.schemas.churn import ChurnRequest, ChurnResponse
from app.services.fallbacks.offline_fallback import static_churn_fallback

router = APIRouter()


def _build_retention_guidance(probability: float) -> tuple[str, str]:
    """Menentukan tingkat risiko dan rekomendasi retensi dari probabilitas churn."""
    if probability >= 0.7:
        return (
            "HIGH",
            "Kirim pesan promo atau voucher diskon khusus via WhatsApp untuk menarik transaksi ulang.",
        )
    if probability >= 0.4:
        return (
            "MEDIUM",
            "Kirim pengingat layanan berkala dan tawarkan opsi antar-jemput gratis.",
        )
    return (
        "LOW",
        "Pertahankan kualitas layanan dan ketepatan waktu pengerjaan cucian.",
    )


@router.post(
    "/predict-churn",
    response_model=ChurnResponse,
    status_code=status.HTTP_200_OK,
    summary="Prediksi Risiko Churn Pelanggan (Kolaborasi DS & AI)",
    description=(
        "Menyajikan hasil prediksi model klasifikasi Machine Learning (target F1-Score >= 0.75) "
        "untuk mendeteksi pelanggan berisiko berhenti berlangganan berdasarkan 11 fitur perilaku transaksi DS."
    ),
)
async def predict_churn(payload: ChurnRequest) -> ChurnResponse:
    # TODO(CS042-14): Tim DS & AI - Ekspor pipeline klasifikasi churn (.joblib)
    # ke file: app/models/weights/churn_model.joblib
    model_path = settings.CHURN_MODEL_PATH

    # 1. Jalankan inferensi jika model dari kolaborasi DS & AI sudah tersedia
    if os.path.exists(model_path):
        try:
            import joblib

            model = joblib.load(model_path)
            input_features = [
                [
                    payload.frequency,
                    payload.total_belanja_rp,
                    payload.rata_belanja_rp,
                    payload.total_berat_kg,
                    payload.rata_berat_kg,
                    payload.rasio_express_kilat,
                    payload.rasio_satuan,
                    payload.freq_layanan_tambahan,
                    payload.rata_jeda_hari,
                    payload.recency_hari,
                    payload.tenure_hari,
                ]
            ]

            if hasattr(model, "predict_proba"):
                proba = float(model.predict_proba(input_features)[0][1])
            else:
                pred = int(model.predict(input_features)[0])
                proba = 1.0 if pred == 1 else 0.0

            proba = round(max(0.0, min(1.0, proba)), 4)
            is_churn = proba >= 0.5
            risk_level, recommended_action = _build_retention_guidance(proba)

            return ChurnResponse(
                status="success",
                is_churn=is_churn,
                churn_probability=proba,
                risk_level=risk_level,
                recommended_action=recommended_action,
                is_fallback=False,
            )
        except Exception as err:
            print(f"[Churn Error] Gagal inferensi model DS: {err}. Mengaktifkan fallback.")

    # 2. Alihkan ke fallback heuristik RFM jika berkas model belum tersedia
    is_churn, proba, risk_level, recommended_action = static_churn_fallback(
        payload.recency_hari, payload.frequency, payload.total_belanja_rp
    )

    return ChurnResponse(
        status="success",
        is_churn=is_churn,
        churn_probability=proba,
        risk_level=risk_level,
        recommended_action=recommended_action,
        is_fallback=True,
    )
