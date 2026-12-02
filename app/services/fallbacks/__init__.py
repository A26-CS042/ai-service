from app.services.fallbacks.offline_fallback import (
    rule_based_intent_fallback,
    regex_order_extraction_fallback,
    static_churn_fallback,
    static_demand_fallback,
)

__all__ = [
    "rule_based_intent_fallback",
    "regex_order_extraction_fallback",
    "static_churn_fallback",
    "static_demand_fallback",
]
