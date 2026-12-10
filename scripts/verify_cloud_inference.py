"""
Skrip Verifikasi Pemuatan Bobot Model & Benchmark Latensi Inferensi Cloud (CS042-88)
==================================================================================
Memverifikasi kesiapan bobot model (Intent NLP & Customer Churn), bebasnya warning
versi scikit-learn pada artefak lokal, perilaku fallback/error handling (HTTP 400/422),
guardrail OOD chatbot, serta SLA latensi inferensi warm (< 2.000 ms).

Mode Penggunaan:
  1. Mode Lokal (in-process TestClient, LLM dimatikan agar deterministik):
       python scripts/verify_cloud_inference.py --iterations 10
  2. Mode Live Cloud (Render / HTTP endpoint):
       python scripts/verify_cloud_inference.py --base-url https://<service>.onrender.com --iterations 10
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import joblib
from sklearn.exceptions import InconsistentVersionWarning

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

INTENT_TEST_CASES: List[Tuple[str, str]] = [
    ("PEMESANAN", "Halo min, mau cuci reguler 5 kg bisa tolong jemput di Jl. Melati No. 12?"),
    ("TANYA_STATUS", "Permisi kak, cucian nota 0412 atas nama Budi sudah selesai belum ya?"),
    ("TANYA_TARIF", "Min pricelist cuci bed cover sama sepatu berapaan ya?"),
    ("KELUHAN", "Kak baju saya kemarin ada yang luntur sama kurang bersih nih"),
    ("OUT_OF_DOMAIN", "Siapa presiden Republik Indonesia saat ini?"),
]

CHURN_HIGH_RISK_PAYLOAD: Dict[str, Any] = {
    "frequency": 1,
    "total_belanja_rp": 35000.0,
    "rata_belanja_rp": 35000.0,
    "total_berat_kg": 5.0,
    "rata_berat_kg": 5.0,
    "rasio_express_kilat": 0.0,
    "rasio_satuan": 0.0,
    "freq_layanan_tambahan": 0,
    "rata_jeda_hari": -1.0,
    "recency_hari": 75,
    "tenure_hari": 0,
}

CHURN_LOYAL_PAYLOAD: Dict[str, Any] = {
    "frequency": 12,
    "total_belanja_rp": 960000.0,
    "rata_belanja_rp": 80000.0,
    "total_berat_kg": 96.0,
    "rata_berat_kg": 8.0,
    "rasio_express_kilat": 0.25,
    "rasio_satuan": 0.1,
    "freq_layanan_tambahan": 4,
    "rata_jeda_hari": 8.5,
    "recency_hari": 3,
    "tenure_hari": 110,
}


def _compute_latency_stats(samples_ms: List[float]) -> Dict[str, float]:
    """Compute min, mean, p50, p95, and max latency statistics in milliseconds."""
    ordered = sorted(samples_ms)
    n = len(ordered)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return {
        "min_ms": round(ordered[0], 2),
        "mean_ms": round(statistics.mean(ordered), 2),
        "p50_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(ordered[p95_idx], 2),
        "max_ms": round(ordered[-1], 2),
    }


def _get_process_rss_mb() -> Optional[float]:
    """Return current process RSS memory in MB when measurable on the OS."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024 * 1024), 2)
        else:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mb = usage / 1024.0 if sys.platform != "darwin" else usage / (1024.0 * 1024.0)
            return round(mb, 2)
    except Exception:
        return None
    return None


def _check_local_weights() -> Dict[str, Any]:
    """Verify local intent & churn .joblib artifacts load with zero sklearn version warnings."""
    import app.services.churn_preprocessor  # noqa: F401 - register custom transformer for unpickle

    weights = {
        "intent": ROOT_DIR / "app" / "models" / "weights" / "intent_model.joblib",
        "churn": ROOT_DIR / "app" / "models" / "weights" / "churn_model.joblib",
    }
    tracemalloc.start()
    details: Dict[str, Any] = {}
    total_warnings = 0

    for name, path in weights.items():
        if not path.exists():
            details[name] = {"exists": False, "warnings_count": 1, "size_bytes": 0}
            total_warnings += 1
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", InconsistentVersionWarning)
            _ = joblib.load(path)
        version_warns = [w for w in caught if issubclass(w.category, InconsistentVersionWarning)]
        total_warnings += len(version_warns)
        details[name] = {
            "exists": True,
            "path": path.relative_to(ROOT_DIR).as_posix(),
            "size_bytes": path.stat().st_size,
            "warnings_count": len(version_warns),
        }

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "passed": total_warnings == 0 and all(item["exists"] for item in details.values()),
        "warnings_count": total_warnings,
        "tracemalloc_peak_mb": round(peak_bytes / (1024 * 1024), 2),
        "process_rss_mb": _get_process_rss_mb(),
        "artifacts": details,
    }


def _timed_request(fn: Callable[[], httpx.Response]) -> Tuple[httpx.Response, float]:
    """Execute HTTP request and return (response, elapsed_ms)."""
    start = time.perf_counter()
    resp = fn()
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return resp, elapsed_ms


def run_verification(
    base_url: Optional[str] = None,
    iterations: int = 10,
    sla_ms: float = 2000.0,
    timeout: float = 60.0,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run health, model loading, 5-class intent, churn, OOD chat, and latency SLA checks."""
    if iterations < 1:
        raise ValueError("iterations harus >= 1")

    req_headers = headers or {}
    mode = "cloud" if base_url else "local"
    checks: Dict[str, Any] = {}

    if mode == "local":
        checks["local_weights"] = _check_local_weights()
        from fastapi.testclient import TestClient
        from app.api.v1.endpoints import parse_chat as parse_chat_endpoint
        from app.main import app
        from app.services.llm_service import LLMService

        orig_llm = parse_chat_endpoint.llm_service
        parse_chat_endpoint.llm_service = LLMService(api_key="")
        client_cm = TestClient(app)
        cleanup = lambda: setattr(parse_chat_endpoint, "llm_service", orig_llm)
    else:
        normalized_url = base_url.rstrip("/")
        client_cm = httpx.Client(base_url=normalized_url, timeout=timeout, headers=req_headers)
        cleanup = lambda: None

    try:
        with client_cm as client:
            # 1. Health & Model Readiness
            health_resp, health_ms = _timed_request(lambda: client.get("/health"))
            health_data = health_resp.json() if health_resp.status_code == 200 else {}
            models_info = health_data.get("models", {})
            health_ok = (
                health_resp.status_code == 200
                and health_data.get("status") == "healthy"
                and models_info.get("intent_loaded") is True
                and models_info.get("churn_loaded") is True
            )
            checks["health"] = {
                "passed": health_ok,
                "status_code": health_resp.status_code,
                "cold_latency_ms": health_ms,
                "models": models_info,
            }

            # 2. Intent Classification (5 classes) + Invalid 400 + Warm SLA
            intent_cases_out: List[Dict[str, Any]] = []
            intent_cold_ms: Optional[float] = None
            intent_ok = True

            for idx, (expected_intent, text) in enumerate(INTENT_TEST_CASES):
                resp, elapsed_ms = _timed_request(
                    lambda t=text: client.post("/api/v1/parse-chat", json={"text": t})
                )
                if idx == 0:
                    intent_cold_ms = elapsed_ms
                body = resp.json() if resp.status_code == 200 else {}
                entities = body.get("entities") or {}
                if expected_intent == "PEMESANAN":
                    case_ok = (
                        resp.status_code == 200
                        and body.get("intent") == expected_intent
                        and isinstance(entities.get("needs_manual_review"), bool)
                    )
                else:
                    case_ok = (
                        resp.status_code == 200
                        and body.get("intent") == expected_intent
                        and body.get("is_fallback") is False
                    )
                intent_ok = intent_ok and case_ok
                intent_cases_out.append(
                    {
                        "expected": expected_intent,
                        "actual": body.get("intent"),
                        "status_code": resp.status_code,
                        "is_fallback": body.get("is_fallback"),
                        "needs_manual_review": entities.get("needs_manual_review"),
                        "latency_ms": elapsed_ms,
                        "passed": case_ok,
                    }
                )

            invalid_intent_resp, _ = _timed_request(
                lambda: client.post("/api/v1/parse-chat", json={"text": "a"})
            )
            invalid_intent_ok = invalid_intent_resp.status_code == 400

            intent_warm_samples: List[float] = []
            warm_intent_payload = {"text": "Min pricelist cuci bed cover sama sepatu berapaan ya?"}
            for _ in range(iterations):
                resp, elapsed_ms = _timed_request(
                    lambda: client.post("/api/v1/parse-chat", json=warm_intent_payload)
                )
                if resp.status_code != 200 or resp.json().get("is_fallback") is not False:
                    intent_ok = False
                intent_warm_samples.append(elapsed_ms)

            intent_stats = _compute_latency_stats(intent_warm_samples)
            intent_sla_ok = intent_stats["max_ms"] < sla_ms
            checks["intent_parse_chat"] = {
                "passed": intent_ok and invalid_intent_ok and intent_sla_ok,
                "cases": intent_cases_out,
                "invalid_input_status": invalid_intent_resp.status_code,
                "cold_latency_ms": intent_cold_ms,
                "warm_latency": intent_stats,
                "sla_ms": sla_ms,
                "sla_met": intent_sla_ok,
            }

            # 3. Churn Prediction (2 profiles + Invalid 422 + Warm SLA)
            churn_profiles_out: List[Dict[str, Any]] = []
            churn_cold_ms: Optional[float] = None
            churn_ok = True

            for idx, (label, payload) in enumerate(
                [("high_risk_single_visit", CHURN_HIGH_RISK_PAYLOAD), ("loyal_customer", CHURN_LOYAL_PAYLOAD)]
            ):
                resp, elapsed_ms = _timed_request(
                    lambda p=payload: client.post("/api/v1/predict-churn", json=p)
                )
                if idx == 0:
                    churn_cold_ms = elapsed_ms
                body = resp.json() if resp.status_code == 200 else {}
                prob = body.get("churn_probability")
                case_ok = (
                    resp.status_code == 200
                    and body.get("is_fallback") is False
                    and isinstance(prob, (int, float))
                    and 0.0 <= float(prob) <= 1.0
                    and body.get("risk_level") in {"LOW", "MEDIUM", "HIGH"}
                )
                churn_ok = churn_ok and case_ok
                churn_profiles_out.append(
                    {
                        "profile": label,
                        "status_code": resp.status_code,
                        "is_churn": body.get("is_churn"),
                        "churn_probability": prob,
                        "risk_level": body.get("risk_level"),
                        "is_fallback": body.get("is_fallback"),
                        "latency_ms": elapsed_ms,
                        "passed": case_ok,
                    }
                )

            invalid_churn_payload = {**CHURN_HIGH_RISK_PAYLOAD, "frequency": 0}
            invalid_churn_resp, _ = _timed_request(
                lambda: client.post("/api/v1/predict-churn", json=invalid_churn_payload)
            )
            invalid_churn_ok = invalid_churn_resp.status_code == 422

            churn_warm_samples: List[float] = []
            for _ in range(iterations):
                resp, elapsed_ms = _timed_request(
                    lambda: client.post("/api/v1/predict-churn", json=CHURN_HIGH_RISK_PAYLOAD)
                )
                if resp.status_code != 200 or resp.json().get("is_fallback") is not False:
                    churn_ok = False
                churn_warm_samples.append(elapsed_ms)

            churn_stats = _compute_latency_stats(churn_warm_samples)
            churn_sla_ok = churn_stats["max_ms"] < sla_ms
            checks["churn_predict"] = {
                "passed": churn_ok and invalid_churn_ok and churn_sla_ok,
                "profiles": churn_profiles_out,
                "invalid_input_status": invalid_churn_resp.status_code,
                "cold_latency_ms": churn_cold_ms,
                "warm_latency": churn_stats,
                "sla_ms": sla_ms,
                "sla_met": churn_sla_ok,
            }

            # 4. Chatbot OOD Fast-Reject Check
            chat_resp, chat_ms = _timed_request(
                lambda: client.post(
                    "/api/v1/chat",
                    json={
                        "session_id": "verify-cloud-ood",
                        "messages": [{"role": "user", "content": "Siapa presiden Republik Indonesia saat ini?"}],
                    },
                )
            )
            chat_body = chat_resp.json() if chat_resp.status_code == 200 else {}
            chat_msg = chat_body.get("message") or {}
            chat_meta = chat_msg.get("meta") or {}
            chat_ok = (
                chat_resp.status_code == 200
                and chat_meta.get("resolved_intents") == ["OUT_OF_DOMAIN"]
                and chat_msg.get("blocks") == []
                and chat_body.get("server_action") is None
                and chat_ms < sla_ms
            )
            checks["chatbot_ood"] = {
                "passed": chat_ok,
                "status_code": chat_resp.status_code,
                "routing_zone": chat_meta.get("routing_zone"),
                "resolved_intents": chat_meta.get("resolved_intents"),
                "blocks_count": len(chat_msg.get("blocks") or []),
                "server_action": chat_body.get("server_action"),
                "latency_ms": chat_ms,
            }
    finally:
        cleanup()

    overall_passed = all(section.get("passed", False) for section in checks.values())
    max_warm_latency_ms = max(
        checks["intent_parse_chat"]["warm_latency"]["max_ms"],
        checks["churn_predict"]["warm_latency"]["max_ms"],
    )
    return {
        "issue": "CS042-88",
        "mode": mode,
        "base_url": base_url,
        "iterations": iterations,
        "sla_ms": sla_ms,
        "overall_passed": overall_passed,
        "max_warm_latency_ms": max_warm_latency_ms,
        "checks": checks,
    }


def _print_summary(report: Dict[str, Any]) -> None:
    print(f"=== Verifikasi Cloud & Latensi Inferensi ({report['issue']}) [mode={report['mode']}] ===")
    for name, section in report["checks"].items():
        status_label = "PASS" if section.get("passed") else "FAIL"
        extra = ""
        if "warm_latency" in section:
            w = section["warm_latency"]
            extra = (
                f" | cold={section.get('cold_latency_ms')} ms"
                f" | warm mean={w['mean_ms']} ms, p95={w['p95_ms']} ms, max={w['max_ms']} ms"
            )
        elif name == "health":
            extra = f" | status={section.get('status_code')} | models={section.get('models')}"
        elif name == "local_weights":
            extra = (
                f" | warnings={section.get('warnings_count')}"
                f" | rss={section.get('process_rss_mb')} MB"
                f" | peak_alloc={section.get('tracemalloc_peak_mb')} MB"
            )
        elif name == "chatbot_ood":
            extra = (
                f" | zone={section.get('routing_zone')}"
                f" | resolved={section.get('resolved_intents')}"
                f" | latency={section.get('latency_ms')} ms"
            )
        print(f"  [{status_label}] {name}{extra}")
    print(
        f"Overall: {'PASS' if report['overall_passed'] else 'FAIL'} "
        f"(max_warm_latency={report['max_warm_latency_ms']} ms < SLA {report['sla_ms']} ms)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verifikasi pemuatan bobot model dan benchmark latensi inferensi AI Service."
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Base URL microservice cloud (mis. https://jb-laundry-ai.onrender.com). Kosong = mode lokal.",
    )
    parser.add_argument("--iterations", type=int, default=10, help="Jumlah iterasi warm benchmark.")
    parser.add_argument("--sla-ms", type=float, default=2000.0, help="Batas SLA latensi warm (ms).")
    parser.add_argument("--timeout", type=float, default=60.0, help="Timeout HTTP request (detik).")
    parser.add_argument("--headers-json", type=str, default=None, help="JSON object header tambahan.")
    parser.add_argument("--output", type=str, default=None, help="Path file JSON untuk menyimpan laporan.")
    args = parser.parse_args()

    extra_headers = json.loads(args.headers_json) if args.headers_json else None
    report = run_verification(
        base_url=args.base_url,
        iterations=args.iterations,
        sla_ms=args.sla_ms,
        timeout=args.timeout,
        headers=extra_headers,
    )
    _print_summary(report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Laporan disimpan ke: {out_path}")

    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
