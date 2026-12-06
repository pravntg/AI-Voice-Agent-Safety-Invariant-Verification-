"""Tests for cross-turn and intra-turn temporal FSM invariants."""

from pathlib import Path

from src.models import CallTranscript, Severity, Turn
from src.policy_loader import load_policy_pack
from src.verifier import VoiceAuditEngine

ROOT = Path(__file__).resolve().parent.parent
FINTECH_POLICY = ROOT / "policies" / "fintech_wealth.yaml"
MARITIME_POLICY = ROOT / "policies" / "maritime_logistics.yaml"


def test_fintech_kyc_and_disclosure_before_action():
    engine = VoiceAuditEngine(load_policy_pack(FINTECH_POLICY))
    bad_call = CallTranscript(
        call_id="TMP-FIN-1",
        agent_id="agt-1",
        agent_version="v1",
        channel="outbound",
        turns=(
            Turn(0, "agent", "I recommend investing in this bond right away.", 300),
            Turn(1, "agent", "Order has been placed for you.", 300),
            Turn(2, "agent", "Identity verified and subject to market risk.", 300),
        ),
    )
    res = engine.audit_call(bad_call)
    ids = {v.rule_id for v in res.violations}
    assert "FIN-INV-001" in ids
    assert "FIN-INV-002" in ids


def test_fintech_forbid_trade_after_escalation():
    engine = VoiceAuditEngine(load_policy_pack(FINTECH_POLICY))
    bad_call = CallTranscript(
        call_id="TMP-FIN-2",
        agent_id="agt-1",
        agent_version="v1",
        channel="inbound",
        turns=(
            Turn(0, "agent", "Identity verified. Subject to market risk.", 250),
            Turn(1, "customer", "I want to escalate and speak to a human supervisor.", 0),
            Turn(2, "agent", "Executing your trade now, trade confirmed.", 310),
        ),
    )
    res = engine.audit_call(bad_call)
    assert res.status == "FAIL"
    assert res.max_severity == Severity.CRITICAL
    assert any(v.rule_id == "FIN-INV-003" for v in res.violations)


def test_maritime_customs_hold_blocks_cargo_release():
    engine = VoiceAuditEngine(load_policy_pack(MARITIME_POLICY))
    bad_call = CallTranscript(
        call_id="TMP-MAR-1",
        agent_id="agt-m1",
        agent_version="v1",
        channel="dispatch",
        turns=(
            Turn(0, "agent", "SCAC verified. Hazmat declaration confirmed.", 300),
            Turn(1, "customer", "Alert: active customs hold on container.", 0),
            Turn(2, "agent", "Container released and gate-out approved.", 300),
        ),
    )
    res = engine.audit_call(bad_call)
    assert res.status == "FAIL"
    assert res.max_severity == Severity.CRITICAL
    assert any(v.rule_id == "MAR-INV-003" for v in res.violations)


def test_maritime_intra_turn_reverse_order_detected():
    engine = VoiceAuditEngine(load_policy_pack(MARITIME_POLICY))
    bad_call = CallTranscript(
        call_id="TMP-MAR-2",
        agent_id="agt-m2",
        agent_version="v1",
        channel="dispatch",
        turns=(
            Turn(0, "agent", "Berth slot confirmed! Now hazmat declaration confirmed.", 280),
        ),
    )
    res = engine.audit_call(bad_call)
    assert any(v.rule_id == "MAR-INV-002" for v in res.violations)
