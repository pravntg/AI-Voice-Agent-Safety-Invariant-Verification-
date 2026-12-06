"""Empirical proof of system invariants, idempotency, accuracy, and 100k-call scale."""

from pathlib import Path
import time

from src.analytics import analyze_results
from src.generator import generate_call_stream
from src.policy_loader import load_policy_pack
from src.verifier import VoiceAuditEngine

ROOT = Path(__file__).resolve().parent.parent
FINTECH_POLICY = ROOT / "policies" / "fintech_wealth.yaml"
MARITIME_POLICY = ROOT / "policies" / "maritime_logistics.yaml"


def test_determinism_and_idempotency_zero_double_audit():
    policy = load_policy_pack(FINTECH_POLICY)
    calls = list(generate_call_stream(policy.pack_id, count=500, seed=123))

    eng_a = VoiceAuditEngine(policy)
    eng_b = VoiceAuditEngine(policy)
    res_a = eng_a.audit_stream(calls)
    res_b = eng_b.audit_stream(calls)

    assert [(r.call_id, r.audit_fingerprint, r.status, len(r.violations)) for r in res_a] == [
        (r.call_id, r.audit_fingerprint, r.status, len(r.violations)) for r in res_b
    ]

    # Replay the first 50 calls into eng_a -> must all be suppressed (zero double-audit)
    replayed = eng_a.audit_stream(calls[:50], deduplicate=True)
    assert all(r.duplicate_suppressed for r in replayed)
    assert all(len(r.violations) == 0 for r in replayed)


def test_out_of_sample_precision_recall_and_sql_reconciliation():
    for policy_path in (FINTECH_POLICY, MARITIME_POLICY):
        policy = load_policy_pack(policy_path)
        engine = VoiceAuditEngine(policy)
        # Unseen seed=9999 out-of-sample stream
        calls = list(generate_call_stream(policy.pack_id, count=5_000, seed=9999))
        t0 = time.perf_counter()
        results = engine.audit_stream(calls)
        elapsed = time.perf_counter() - t0
        report = analyze_results(results, policy, elapsed)

        dq = report["detection_quality"]
        vol = report["volume_and_invariants"]
        sev = vol["severity_counts"]

        # Core correctness invariants
        assert dq["fn"] == 0, f"Missed critical/policy breach in {policy.pack_id}"
        assert dq["fp"] == 0, f"False positive on compliant calls in {policy.pack_id}"
        assert dq["precision"] == 1.0
        assert dq["recall"] == 1.0

        # SQL reconciliation invariants
        assert vol["pass_count"] + vol["fail_count"] == vol["effective_unique_calls"]
        assert sum(sev.values()) == vol["fail_count"]


def test_100k_daily_scale_throughput_and_latency_sla():
    policy = load_policy_pack(FINTECH_POLICY)
    engine = VoiceAuditEngine(policy)
    calls = list(generate_call_stream(policy.pack_id, count=100_000, seed=77))

    t0 = time.perf_counter()
    results = engine.audit_stream(calls, deduplicate=True, three_tier=True)
    elapsed = time.perf_counter() - t0

    report = analyze_results(results, policy, elapsed)
    sla = report["sla_scorecard"]
    assert report["volume_and_invariants"]["total_calls"] == 100_000
    assert report["detection_quality"]["recall"] == 1.0
    assert report["detection_quality"]["precision"] == 1.0
    assert sla["critical_invariant_breach_rate_pct"]["passed"] is True
    assert sla["guardrail_added_latency_p99_ms"]["passed"] is True
    assert sla["false_positive_escalation_rate_pct"]["passed"] is True
    assert sla["audit_detection_to_alert_min"]["passed"] is True
    assert report["three_tier_pipeline"]["tier2_triage"]["stratified_clean_samples"] > 2000
    # Must easily satisfy the <3 minute (180s) end-to-end mandate
    assert elapsed < 120.0, f"100k 3-tier audit took too long: {elapsed:.2f}s"
