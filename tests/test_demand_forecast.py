import pandas as pd
import pytest

from app.services.demand_forecast import (
    DemandForecastService,
    DemandModelUnavailableError,
    InvalidHistoryError,
)


def _sample_history(days: int = 21) -> pd.DataFrame:
    dates = pd.date_range("2026-11-01", periods=days, freq="D")
    return pd.DataFrame(
        {
            "Tanggal": dates.strftime("%Y-%m-%d"),
            "Total_Berat_kg": [70.0 + (i % 7) * 5.0 for i in range(days)],
            "Total_Transaksi": [12 + (i % 7) for i in range(days)],
            "Total_Omzet_Rp": [700000.0 + (i % 7) * 50000.0 for i in range(days)],
        }
    )


def test_forecast_with_custom_history():
    service = DemandForecastService()
    history_df = _sample_history(21)
    source, is_fallback, items = service.forecast(n_days=5, history_df=history_df)
    assert source == "database_payload"
    assert is_fallback is False
    assert len(items) == 5
    assert items[0]["Tanggal"] == "2026-11-22"
    assert items[0]["Total_Berat_kg"] > 0
    assert items[0]["Total_Transaksi"] > 0
    assert items[0]["Total_Omzet_Rp"] > 0


def test_forecast_rejects_short_history():
    service = DemandForecastService()
    short_df = _sample_history(10)
    with pytest.raises(InvalidHistoryError):
        service.forecast(n_days=3, history_df=short_df)


def test_forecast_rejects_invalid_history_date():
    service = DemandForecastService()
    bad_df = _sample_history(14)
    bad_df.loc[0, "Tanggal"] = "29-11-2026"
    with pytest.raises(InvalidHistoryError):
        service.forecast(n_days=3, history_df=bad_df)


def test_forecast_missing_model_raises_unavailable_error(tmp_path):
    missing_model = tmp_path / "missing.joblib"
    service = DemandForecastService(model_path=missing_model)
    with pytest.raises(DemandModelUnavailableError):
        service.forecast(n_days=4)

    missing_history = tmp_path / "missing_history.csv"
    service_no_hist = DemandForecastService(history_path=missing_history)
    with pytest.raises(DemandModelUnavailableError):
        service_no_hist.forecast(n_days=3)


def test_forecast_with_as_of_parameter():
    service = DemandForecastService()
    source, is_fallback, items = service.forecast(n_days=2, as_of="2026-10-01")
    assert source == "default_csv"
    assert is_fallback is False
    assert len(items) == 2
    assert items[0]["Tanggal"] == "2026-10-02"


def test_forecast_rejects_early_as_of():
    service = DemandForecastService()
    with pytest.raises(InvalidHistoryError):
        service.forecast(n_days=2, as_of="2026-09-20")


def test_forecast_matches_without_closed_day_rows():
    service = DemandForecastService()
    _, _, full_items = service.forecast(n_days=7)
    hist_no_closed = service.default_history[
        service.default_history["Total_Transaksi"] > 0
    ].copy()
    _, _, trimmed_items = service.forecast(n_days=7, history_df=hist_no_closed)
    assert full_items == trimmed_items
