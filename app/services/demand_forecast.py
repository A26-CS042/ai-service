"""
Modul Service Inferensi Model Demand Forecasting Harian (CS042-78)
===================================================================
Memuat bundle model Demand Forecasting terlatih (.joblib) dari Tim DS (CS042-65/66/68)
dan menyediakan inferensi multi-horizon 1-7 hari untuk ``POST /api/v1/predict-demand``.
Logika feature engineering dan persiapan riwayat diselaraskan dengan ``models/forecasting/predict.py``
di repositori ``A26-CS042/data-science``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn

from app.core.config import settings
from app.services.fallbacks.offline_fallback import static_demand_fallback

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_HORIZON = 7


class InvalidHistoryError(ValueError):
    """Dilemparkan ketika riwayat historis atau parameter as_of tidak valid."""


def _resolve_path(path_value: str | Path) -> Path:
    """Resolve relative paths cleanly whether run from repo root or tests."""
    path = Path(path_value)
    if path.is_absolute() or path.exists():
        return path
    candidate = PROJECT_ROOT / path
    if candidate.exists():
        return candidate
    return path


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def build_features(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Membangun fitur kalender, lag mingguan, dan rolling sesuai predict.py & notebook."""
    f = frame[["Tanggal"]].copy()
    gaps = f["Tanggal"].diff().dropna().dt.days
    if not (gaps == 1).all():
        raise ValueError(
            "Tanggal harus harian kontinu (selisih 1 hari). Gunakan prepare_history() dulu."
        )

    y = frame[target]
    d = f["Tanggal"].dt

    # Fitur kalender
    f["dow"] = d.day_of_week
    f["is_weekend"] = (d.day_of_week >= 5).astype(int)
    f["day_of_month"] = d.day
    f["is_gajian"] = ((d.day >= 25) | (d.day <= 3)).astype(int)
    f["dow_sin"] = np.sin(2 * np.pi * d.day_of_week / 7)
    f["dow_cos"] = np.cos(2 * np.pi * d.day_of_week / 7)

    # Paket H7 (valid hingga 7 hari ke depan)
    f["lag_7"] = y.shift(7)
    f["lag_14"] = y.shift(14)
    f["lag_21"] = y.shift(21)
    f["same_dow_mean"] = f[["lag_7", "lag_14", "lag_21"]].mean(axis=1)
    f["roll7_mean_s7"] = y.shift(7).rolling(7, min_periods=3).mean()
    f["roll7_std_s7"] = y.shift(7).rolling(7, min_periods=3).std()

    # Paket H1 (tambahan khusus prediksi besok)
    f["lag_1"] = y.shift(1)
    f["lag_2"] = y.shift(2)
    f["roll7_mean_s1"] = y.shift(1).rolling(7, min_periods=3).mean()
    return f


class DemandForecastService:
    """Layanan inferensi prediksi beban cucian, transaksi, dan omzet harian."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        history_path: str | Path | None = None,
    ) -> None:
        raw_model_path = (
            settings.DEMAND_FORECAST_MODEL_PATH if model_path is None else model_path
        )
        raw_history_path = (
            settings.DEMAND_HISTORY_PATH if history_path is None else history_path
        )
        self.model_path = _resolve_path(raw_model_path)
        self.history_path = _resolve_path(raw_history_path)
        self.bundle: Optional[Dict[str, Any]] = None
        self.default_history: Optional[pd.DataFrame] = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if self.model_path.exists():
            try:
                loaded = joblib.load(self.model_path)
                if isinstance(loaded, dict) and "models" in loaded and "features" in loaded:
                    trained_with = loaded.get("sklearn_version")
                    if trained_with and trained_with != sklearn.__version__:
                        warnings.warn(
                            f"Model dilatih dengan scikit-learn {trained_with}, runtime memakai {sklearn.__version__}.",
                            RuntimeWarning,
                        )
                    for pipe in loaded["models"].values():
                        imp = getattr(pipe, "named_steps", {}).get("imp")
                        if imp is not None and not hasattr(imp, "_fill_dtype"):
                            imp._fill_dtype = imp.statistics_.dtype
                    self.bundle = loaded
                    print(
                        f"[DemandForecastService] Model berhasil dimuat dari {_display_path(self.model_path)}"
                    )
                else:
                    print(
                        "[DemandForecastService Warning] Format bundle model tidak sesuai; mode fallback aktif."
                    )
            except Exception as err:
                print(
                    f"[DemandForecastService Error] Gagal memuat model ({err}); mode fallback aktif."
                )
        else:
            print(
                f"[DemandForecastService Warning] File model tidak ditemukan di {_display_path(self.model_path)}; mode fallback aktif."
            )

        if self.history_path.exists():
            try:
                self.default_history = pd.read_csv(
                    self.history_path, parse_dates=["Tanggal"]
                )
            except Exception as err:
                print(
                    f"[DemandForecastService Warning] Gagal memuat default history CSV ({err})."
                )

    def _prepare_history(
        self, history_df: pd.DataFrame, as_of_dt: Optional[pd.Timestamp] = None
    ) -> pd.DataFrame:
        assert self.bundle is not None
        targets: List[str] = self.bundle["targets"]
        treat_zero_as_closed: bool = self.bundle.get("treat_zero_as_closed", True)

        hist = history_df[["Tanggal"] + targets].copy()
        hist["Tanggal"] = pd.to_datetime(
            hist["Tanggal"], format="%Y-%m-%d", errors="raise"
        ).dt.normalize()
        hist = hist.drop_duplicates("Tanggal", keep="last").sort_values("Tanggal")

        if treat_zero_as_closed and "Total_Transaksi" in hist.columns:
            hist.loc[hist["Total_Transaksi"] == 0, targets] = np.nan

        hist = hist.set_index("Tanggal").asfreq("D")

        if as_of_dt is not None:
            if as_of_dt < hist.index.max():
                raise InvalidHistoryError(
                    "as_of lebih awal dari tanggal terakhir riwayat."
                )
            hist = hist.reindex(
                pd.date_range(hist.index.min(), as_of_dt, name="Tanggal")
            )

        return hist.reset_index()

    def _predict_horizon(
        self, hist: pd.DataFrame, n_days: int
    ) -> List[Dict[str, Any]]:
        assert self.bundle is not None
        models = self.bundle["models"]
        features = self.bundle["features"]
        targets = self.bundle["targets"]
        resid_q = self.bundle["resid_q"]

        future_dates = pd.date_range(
            hist["Tanggal"].max() + pd.Timedelta(days=1), periods=n_days, freq="D"
        )
        ext = pd.concat([hist, pd.DataFrame({"Tanggal": future_dates})], ignore_index=True)

        out = pd.DataFrame({"Tanggal": future_dates.strftime("%Y-%m-%d")})
        out.insert(1, "Hari", future_dates.day_name())

        for tgt in targets:
            feat = build_features(ext[["Tanggal", tgt]], tgt).iloc[-n_days:]
            pred = models[tgt].predict(feat[features])
            lo, hi = resid_q[tgt]

            out[tgt] = np.round(np.clip(pred, 0, None), 1)
            out[f"{tgt}_low"] = np.round(np.clip(pred + lo, 0, None), 1)
            out[f"{tgt}_high"] = np.round(np.clip(pred + hi, 0, None), 1)

        return out.to_dict(orient="records")

    def _build_fallback_horizon(
        self, last_date: pd.Timestamp, n_days: int
    ) -> List[Dict[str, Any]]:
        future_dates = pd.date_range(
            last_date + pd.Timedelta(days=1), periods=n_days, freq="D"
        )
        items: List[Dict[str, Any]] = []
        for dt in future_dates:
            kg, orders, revenue = static_demand_fallback(dt.weekday())
            items.append(
                {
                    "Tanggal": dt.strftime("%Y-%m-%d"),
                    "Hari": dt.day_name(),
                    "Total_Berat_kg": kg,
                    "Total_Berat_kg_low": round(max(0.0, kg - 20.0), 1),
                    "Total_Berat_kg_high": round(kg + 12.0, 1),
                    "Total_Transaksi": orders,
                    "Total_Transaksi_low": round(max(0.0, orders - 4.0), 1),
                    "Total_Transaksi_high": round(orders + 4.0, 1),
                    "Total_Omzet_Rp": revenue,
                    "Total_Omzet_Rp_low": round(max(0.0, revenue - 230000.0), 1),
                    "Total_Omzet_Rp_high": round(revenue + 290000.0, 1),
                }
            )
        return items

    def forecast(
        self,
        n_days: int = 7,
        history_df: Optional[pd.DataFrame] = None,
        as_of: Optional[str] = None,
    ) -> Tuple[str, bool, List[Dict[str, Any]]]:
        """Menghasilkan ramalan permintaan harian 1-7 hari ke depan."""
        max_horizon = (
            int(self.bundle.get("max_horizon", MAX_HORIZON))
            if self.bundle is not None
            else MAX_HORIZON
        )
        if not 1 <= n_days <= max_horizon:
            raise InvalidHistoryError(
                f"n_days harus bernilai antara 1 hingga {max_horizon}."
            )

        as_of_dt: Optional[pd.Timestamp] = None
        if as_of is not None:
            try:
                as_of_dt = pd.to_datetime(
                    as_of, format="%Y-%m-%d", errors="raise"
                ).normalize()
            except (ValueError, TypeError) as err:
                raise InvalidHistoryError(
                    "Format as_of tidak valid. Gunakan format YYYY-MM-DD."
                ) from err

        if history_df is not None:
            if len(history_df) < 14:
                raise InvalidHistoryError(
                    "Minimal diperlukan 14 hari (disarankan 21 hari) data historis agar fitur lag mingguan akurat."
                )
            try:
                parsed_dates = pd.to_datetime(
                    history_df["Tanggal"], format="%Y-%m-%d", errors="raise"
                ).dt.normalize()
            except (ValueError, TypeError) as err:
                raise InvalidHistoryError(
                    "Format kolom Tanggal pada history tidak valid. Gunakan format YYYY-MM-DD."
                ) from err
            active_df = history_df
            source = "database_payload"
            last_date = as_of_dt if as_of_dt is not None else parsed_dates.max()
        elif self.default_history is not None:
            active_df = self.default_history
            source = "default_csv"
            last_date = (
                as_of_dt
                if as_of_dt is not None
                else pd.to_datetime(active_df["Tanggal"]).max().normalize()
            )
        else:
            last_date = (
                as_of_dt if as_of_dt is not None else pd.Timestamp.today().normalize()
            )
            return "fallback", True, self._build_fallback_horizon(last_date, n_days)

        if self.bundle is None:
            return "fallback", True, self._build_fallback_horizon(last_date, n_days)

        prepared = self._prepare_history(active_df, as_of_dt=as_of_dt)
        if len(prepared) < 14:
            raise InvalidHistoryError("Riwayat minimal 14 hari.")

        try:
            items = self._predict_horizon(prepared, n_days=n_days)
            return source, False, items
        except Exception as err:
            print(
                f"[DemandForecastService Error] Gagal inferensi ({err}); mengaktifkan fallback."
            )
            return "fallback", True, self._build_fallback_horizon(last_date, n_days)


demand_forecast_service = DemandForecastService()
