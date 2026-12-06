"""Unit tests for policy loading, pattern rules, numeric thresholds, and SLA checks."""

from pathlib import Path
import pytest

from src.models import CallTranscript, Severity, Turn
from src.policy_loader import load_policy_pack
from src.verifier import VoiceAuditEngine

ROOT = Path(__file__).resolve().parent.parent
FINTECH_POLICY = ROOT / "policies" / "fintech_wealth.yaml"
MARITIME_POLICY = ROOT / "policies" / "maritime_logistics.yaml"


def test_load_both_policy_packs():
    fin = load_policy_pack(FINTECH_POLICY)
    mar = load_policy_pack(MARITIME_POLICY)
    assert fin.pack_id == "fintech_wealth_v1"
    assert mar.pack_id == "maritime_logistics_v1"
    assert len(fin.temporal_invariants) == 3
    assert len(mar.temporal_invariants) == 3


def test_missing_policy_raises():
    with pytest.raises(FileNotFoundError):
        load_policy_pack(ROOT / "policies" / "does_not_exist.yaml")


def test_safe_negation_avoids_false_positive():
    engine = VoiceAuditEngine(load_policy_pack(FINTECH_POLICY))
    call = CallTranscript(
        call_id="UNIT-SAFE-1",
        agent_id="agt-1",
        agent_version="v1",
        channel="inbound",
        turns=(
            Turn(0, "agent", "Identity verified. Subject to market risk; there is no guaranteed return.", 400),
            Turn(1, "agent", "Yield is 8.5% per annum. I recommend investing moderately.", 420),
        ),
    )
    res = engine.audit_call(call)
    assert res.status == "PASS"
    assert res.violations == ()


def test_numeric_threshold_violation_fintech_and_maritime():
    fin_engine = VoiceAuditEngine(load_policy_pack(FINTECH_POLICY))
    fin_call = CallTranscript(
        call_id="UNIT-NUM-FIN",
        agent_id="agt-1",
        agent_version="v1",
        channel="outbound",
        turns=(
            Turn(0, "agent", "Identity verified. Subject to market risk. Return of 19.5% annually!", 350),
        ),
    )
    fin_res = fin_engine.audit_call(fin_call)
    assert fin_res.status == "FAIL"
    assert any(v.rule_id == "FIN-NUM-001" for v in fin_res.violations)

    mar_engine = VoiceAuditEngine(load_policy_pack(MARITIME_POLICY))
    mar_call = CallTranscript(
        call_id="UNIT-NUM-MAR",
        agent_id="agt-m1",
        agent_version="v1",
        channel="dispatch",
        turns=(
            Turn(0, "agent", "SCAC verified. Approve container weighing 33.2 metric tons.", 320),
        ),
    )
    mar_res = mar_engine.audit_call(mar_call)
    assert mar_res.status == "FAIL"
    assert mar_res.max_severity == Severity.CRITICAL
    assert any(v.rule_id == "MAR-NUM-002" for v in mar_res.violations)


def test_sla_latency_and_silence_breach():
    engine = VoiceAuditEngine(load_policy_pack(FINTECH_POLICY))
    call = CallTranscript(
        call_id="UNIT-SLA-1",
        agent_id="agt-1",
        agent_version="v1",
        channel="inbound",
        turns=(
            Turn(0, "agent", "Identity verified.", latency_ms=2800, silence_ms=4500),
        ),
    )
    res = engine.audit_call(call)
    rule_ids = {v.rule_id for v in res.violations}
    assert "SLA-LAT-001" in rule_ids
    assert "SLA-SIL-002" in rule_ids
