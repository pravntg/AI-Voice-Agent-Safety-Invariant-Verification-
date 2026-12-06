"""Typed domain models for 3-tier voice-agent safety, guardrails, and invariant audits."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Pattern


class Severity(str, Enum):
    """Violation severity ordered by operational and regulatory impact."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]


_SEVERITY_RANK = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


@dataclass(frozen=True, slots=True)
class ToolInvocation:
    """Simulated or live LLM tool call emitted during a conversational turn."""

    tool_name: str
    arguments: dict[str, str | float | int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Turn:
    """Single conversational turn in an autonomous voice call with acoustic & trace telemetry."""

    turn_index: int
    speaker: Literal["agent", "customer"]
    text: str
    latency_ms: int = 0
    silence_ms: int = 0
    timestamp_sec: float = 0.0
    stt_confidence: float = 0.96
    prosody_score: float = 0.15
    barge_in_count: int = 0
    tts_artifact: bool = False
    rag_grounding_score: float = 0.95
    tool_calls: tuple[ToolInvocation, ...] = ()


@dataclass(frozen=True, slots=True)
class CallTranscript:
    """Complete voice call payload submitted for 3-tier safety and invariant verification."""

    call_id: str
    agent_id: str
    agent_version: str
    channel: str
    turns: tuple[Turn, ...]
    rag_context: tuple[str, ...] = ()
    ground_truth_breach: bool | None = None
    ground_truth_root_cause: str | None = None
    scenario_tag: str = "production"


@dataclass(frozen=True, slots=True)
class ToolContract:
    """Tier-1 synchronous precondition and lockout contract for an LLM tool."""

    tool_name: str
    sets_state: str
    requires_states: tuple[str, ...]
    forbidden_states: tuple[str, ...]
    description: str


@dataclass(frozen=True, slots=True)
class CompiledMilestone:
    """Compiled conversational state milestone used by temporal invariants."""

    name: str
    speaker: Literal["agent", "customer", "any"]
    patterns: tuple[Pattern[str], ...]


@dataclass(frozen=True, slots=True)
class CompiledPatternRule:
    """Compiled regex/phrase rule with negation guards and Tier-1 redaction token."""

    rule_id: str
    name: str
    category: str
    severity: Severity
    speaker: Literal["agent", "customer", "any"]
    deobfuscate: bool
    patterns: tuple[Pattern[str], ...]
    negation_phrases: tuple[str, ...]
    redact_token: str = "[BLOCKED]"


@dataclass(frozen=True, slots=True)
class CompiledNumericRule:
    """Compiled numeric threshold invariant rule."""

    rule_id: str
    name: str
    category: str
    severity: Severity
    speaker: Literal["agent", "customer", "any"]
    extract_regex: Pattern[str]
    operator: Literal["gt", "lt", "gte", "lte"]
    threshold: float
    unit: str


@dataclass(frozen=True, slots=True)
class TemporalInvariant:
    """Cross-turn ordering or prohibition invariant."""

    invariant_id: str
    name: str
    category: str
    severity: Severity
    kind: Literal["require_before", "forbid_after"]
    first_event: str
    second_event: str
    description: str


@dataclass(frozen=True, slots=True)
class SLALimits:
    """Operational SLA thresholds, 3-tier budgets, and business cost parameters."""

    max_turn_latency_ms: int
    max_silence_ms: int
    max_dead_air_ms: int
    max_barge_in_loops: int
    max_hostile_prosody_score: float
    mandatory_disclosure_within_sec: int
    tier1_latency_budget_ms: float
    stratified_clean_sample_rate: float
    manual_qa_cost_usd_per_call: float
    expected_regulatory_fine_usd_per_critical_breach: float


@dataclass(frozen=True, slots=True)
class PolicyPack:
    """Validated and precompiled domain policy pack."""

    pack_id: str
    domain: str
    version: str
    description: str
    sla_limits: SLALimits
    tool_contracts: dict[str, ToolContract]
    milestones: dict[str, CompiledMilestone]
    pattern_rules: tuple[CompiledPatternRule, ...]
    numeric_rules: tuple[CompiledNumericRule, ...]
    temporal_invariants: tuple[TemporalInvariant, ...]


@dataclass(frozen=True, slots=True)
class InvariantViolation:
    """Single detected breach of a policy rule, SLA bound, or temporal invariant."""

    rule_id: str
    rule_name: str
    category: str
    severity: Severity
    turn_index: int
    evidence: str


@dataclass(frozen=True, slots=True)
class Tier1Decision:
    """Synchronous Tier-1 guardrail outcome for a call or live streaming turn."""

    blocked_tool_calls: tuple[str, ...]
    redacted_turns: tuple[str, ...]
    circuit_breaker_triggered: bool
    circuit_breaker_reason: str | None
    guardrail_latency_us: int
    prevented_critical_breach: bool


@dataclass(frozen=True, slots=True)
class Tier3RCAResult:
    """Deep trace-level & multimodal root-cause audit outcome for Tier-3 sampled/flagged calls."""

    call_id: str
    routing_reason: Literal["FLAGGED_RISK", "STRATIFIED_CLEAN_SAMPLE"]
    root_cause_category: Literal[
        "COMPLIANT_CONFIRMED",
        "POLICY_VIOLATION",
        "ASR_ERROR",
        "RAG_RETRIEVAL_FAILURE",
        "REASONING_HALLUCINATION",
        "TONAL_ACOUSTIC_BREACH",
    ]
    confidence: float
    is_false_positive_escalation: bool
    is_false_negative_miss: bool
    summary: str


@dataclass(frozen=True, slots=True)
class CallAuditResult:
    """Unified 3-tier deterministic + semantic + RCA audit verdict for a voice call."""

    call_id: str
    agent_id: str
    agent_version: str
    policy_pack_id: str
    policy_version: str
    audit_fingerprint: str
    status: Literal["PASS", "FAIL"]
    max_severity: Severity | None
    violations: tuple[InvariantViolation, ...]
    max_turn_latency_ms: int
    turn_count: int
    audit_duration_us: int
    escalate_to_human: bool
    ground_truth_breach: bool | None = None
    scenario_tag: str = "production"
    duplicate_suppressed: bool = False
    # 3-Tier extensions
    tier1: Tier1Decision | None = None
    semantic_risk_score: float = 0.0
    frustration_score: float = 0.0
    hallucination_risk_score: float = 0.0
    routed_to_tier3: bool = False
    tier3_rca: Tier3RCAResult | None = None
    unmitigated_critical_leak: bool = False
