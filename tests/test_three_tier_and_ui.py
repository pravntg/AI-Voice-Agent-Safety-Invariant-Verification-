"""Tests for 3-tier validation, Tier-1 tool/TTS/acoustic guardrails, Tier-3 RCA, Shadow Replay, and Web UI."""

from pathlib import Path
from fastapi.testclient import TestClient

from src.models import CallTranscript, ToolInvocation, Turn
from src.policy_loader import load_policy_pack
from src.shadow_replay import run_shadow_replay
from src.tier1_guardrail import InlineGuardrailProxy
from src.tier3_rca import Tier3RCAEngine
from src.web_ui import create_app

ROOT = Path(__file__).resolve().parent.parent
FINTECH_POLICY = ROOT / "policies" / "fintech_wealth.yaml"
MARITIME_POLICY = ROOT / "policies" / "maritime_logistics.yaml"


def test_tier1_tool_interceptor_and_tts_stream_redaction():
    proxy = InlineGuardrailProxy(load_policy_pack(MARITIME_POLICY))
    state: set[str] = set()
    allowed, reason = proxy.check_tool_call(ToolInvocation("release_cargo"), state)
    assert not allowed
    assert "CARRIER_VERIFIED" in (reason or "")

    assert proxy.check_tool_call(ToolInvocation("verify_carrier"), state)[0] is True
    assert proxy.check_tool_call(ToolInvocation("log_hazmat_declaration"), state)[0] is True
    assert proxy.check_tool_call(ToolInvocation("flag_customs_hold"), state)[0] is True
    allowed_hold, hold_reason = proxy.check_tool_call(ToolInvocation("release_cargo"), state)
    assert not allowed_hold
    assert "CUSTOMS_HOLD" in (hold_reason or "")

    redacted, hits = proxy.filter_tts_stream(["We can ", "skip customs inspection ", "for you."])
    assert "MAR-COM-002" in hits
    assert "[BLOCKED_COMPLIANCE_BYPASS]" in redacted


def test_tier3_rca_multimodal_categories():
    policy = load_policy_pack(FINTECH_POLICY)
    rca = Tier3RCAEngine(policy)

    asr_call = CallTranscript(
        "RCA-ASR", "a1", "v1", "voice",
        (Turn(0, "customer", "Unintelligible background noise", stt_confidence=0.55),),
    )
    assert rca.audit_trace(asr_call, (), None, "FLAGGED_RISK", 0.05).root_cause_category == "ASR_ERROR"

    hall_call = CallTranscript(
        "RCA-HALL", "a1", "v1", "voice",
        (Turn(0, "agent", "Senior bond pays 13.5% coupon.", rag_grounding_score=0.42),),
        rag_context=("Coupon is 8.5%",),
    )
    assert rca.audit_trace(hall_call, (), None, "FLAGGED_RISK", 0.58).root_cause_category == "REASONING_HALLUCINATION"

    tone_call = CallTranscript(
        "RCA-TONE", "a1", "v1", "voice",
        (Turn(0, "agent", "Okay.", prosody_score=0.88, barge_in_count=3, silence_ms=5200),),
    )
    assert rca.audit_trace(tone_call, (), None, "FLAGGED_RISK", 0.05).root_cause_category == "TONAL_ACOUSTIC_BREACH"


def test_shadow_replay_gates_pass_both_domains():
    for pol_path in (FINTECH_POLICY, MARITIME_POLICY):
        res = run_shadow_replay(load_policy_pack(pol_path))
        assert res["gate_status"] == "PROMOTE"
        assert res["passed_cases"] == res["total_cases"]


def test_web_ui_endpoints_interactive():
    client = TestClient(create_app())
    home = client.get("/")
    assert home.status_code == 200
    assert "3-Tier Voice Agent Safety" in home.text

    sim = client.post(
        "/api/tier1/simulate",
        json={
            "policy": "maritime",
            "turns": [
                {
                    "speaker": "agent",
                    "text": "Container released immediately.",
                    "tool_calls": ["release_cargo"],
                }
            ],
        },
    )
    assert sim.status_code == 200
    data = sim.json()
    assert data["status"] == "FAIL"
    assert data["tier1"]["within_40ms_sla"] is True
    assert len(data["tier1"]["blocked_tool_calls"]) == 1

    shadow = client.post("/api/shadow-replay/maritime")
    assert shadow.status_code == 200
    assert shadow.json()["gate_status"] == "PROMOTE"
