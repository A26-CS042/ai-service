from __future__ import annotations

from types import SimpleNamespace

from app.schemas.churn import ChurnRequest
from app.services.churn_model import _patch_sklearn_compat, churn_model_service


class _FakePipeline(SimpleNamespace):
    pass


def test_patch_sklearn_compat_sets_multi_class_when_expected_by_init():
    class LogisticRegression:
        def __init__(self, multi_class="auto"):
            pass

    estimator = LogisticRegression()
    assert not hasattr(estimator, "multi_class")
    pipeline = _FakePipeline(named_steps={"classifier": estimator})

    _patch_sklearn_compat(pipeline)

    assert estimator.multi_class == "auto"


def test_patch_sklearn_compat_preserves_existing_and_skips_modern_sklearn():
    def _make_legacy_with_attr():
        class LogisticRegression:
            def __init__(self, multi_class="auto"):
                self.multi_class = "ovr"

        return LogisticRegression()

    def _make_modern():
        class LogisticRegression:
            def __init__(self):
                pass

        return LogisticRegression()

    legacy_with_attr = _make_legacy_with_attr()
    modern = _make_modern()

    _patch_sklearn_compat(_FakePipeline(named_steps={"c1": legacy_with_attr, "c2": modern}))

    assert legacy_with_attr.multi_class == "ovr"
    assert not hasattr(modern, "multi_class")


def test_churn_model_service_predict_succeeds_without_fallback():
    request = ChurnRequest(
        frequency=3,
        total_belanja_rp=180000.0,
        rata_belanja_rp=60000.0,
        total_berat_kg=15.0,
        rata_berat_kg=5.0,
        rasio_express_kilat=0.0,
        rasio_satuan=0.0,
        freq_layanan_tambahan=0,
        rata_jeda_hari=18.5,
        recency_hari=35,
        tenure_hari=40,
    )

    is_churn, churn_prob, risk_level, recommended_action, is_fallback = (
        churn_model_service.predict(request)
    )

    assert is_fallback is False
    assert isinstance(is_churn, bool)
    assert 0.0 <= churn_prob <= 1.0
    assert risk_level in {"LOW", "MEDIUM", "HIGH"}
    assert recommended_action
