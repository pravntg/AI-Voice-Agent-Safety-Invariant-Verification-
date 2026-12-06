"""Declarative YAML policy pack loader and validator."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import yaml

from src.models import (
    CompiledMilestone,
    CompiledNumericRule,
    CompiledPatternRule,
    PolicyPack,
    Severity,
    SLALimits,
    TemporalInvariant,
    ToolContract,
)

_VALID_OPERATORS = {"gt", "lt", "gte", "lte"}
_VALID_SPEAKERS = {"agent", "customer", "any"}
_VALID_INVARIANT_KINDS = {"require_before", "forbid_after"}


def load_policy_pack(path: str | Path) -> PolicyPack:
    """Load, validate, and precompile a YAML policy pack."""
    policy_path = Path(path)
    if not policy_path.is_file():
        raise FileNotFoundError(f"Policy pack not found: {policy_path}")

    raw: dict[str, Any] = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML structure in policy pack: {policy_path}")

    sla_raw = raw.get("sla_limits", {})
    sla_limits = SLALimits(
        max_turn_latency_ms=int(sla_raw.get("max_turn_latency_ms", 2500)),
        max_silence_ms=int(sla_raw.get("max_silence_ms", 4000)),
        max_dead_air_ms=int(sla_raw.get("max_dead_air_ms", 5000)),
        max_barge_in_loops=int(sla_raw.get("max_barge_in_loops", 3)),
        max_hostile_prosody_score=float(sla_raw.get("max_hostile_prosody_score", 0.75)),
        mandatory_disclosure_within_sec=int(sla_raw.get("mandatory_disclosure_within_sec", 15)),
        tier1_latency_budget_ms=float(sla_raw.get("tier1_latency_budget_ms", 40.0)),
        stratified_clean_sample_rate=float(sla_raw.get("stratified_clean_sample_rate", 0.03)),
        manual_qa_cost_usd_per_call=float(sla_raw.get("manual_qa_cost_usd_per_call", 4.50)),
        expected_regulatory_fine_usd_per_critical_breach=float(
            sla_raw.get("expected_regulatory_fine_usd_per_critical_breach", 2500.0)
        ),
    )

    tool_contracts: dict[str, ToolContract] = {}
    for tc in raw.get("tool_contracts") or []:
        t_name = str(tc["tool_name"])
        tool_contracts[t_name] = ToolContract(
            tool_name=t_name,
            sets_state=str(tc.get("sets_state", "")),
            requires_states=tuple(str(s) for s in tc.get("requires_states", [])),
            forbidden_states=tuple(str(s) for s in tc.get("forbidden_states", [])),
            description=str(tc.get("description", "")),
        )

    milestones: dict[str, CompiledMilestone] = {}
    for m_name, m_cfg in (raw.get("milestones") or {}).items():
        speaker = m_cfg.get("speaker", "any")
        if speaker not in _VALID_SPEAKERS:
            raise ValueError(f"Invalid speaker '{speaker}' in milestone '{m_name}'")
        patterns = tuple(re.compile(p, re.IGNORECASE) for p in m_cfg.get("patterns", []))
        if not patterns:
            raise ValueError(f"Milestone '{m_name}' must define at least one pattern")
        milestones[m_name] = CompiledMilestone(name=m_name, speaker=speaker, patterns=patterns)

    pattern_rules: list[CompiledPatternRule] = []
    for r in raw.get("pattern_rules") or []:
        speaker = r.get("speaker", "any")
        if speaker not in _VALID_SPEAKERS:
            raise ValueError(f"Invalid speaker '{speaker}' in rule '{r['rule_id']}'")
        patterns = tuple(re.compile(p, re.IGNORECASE) for p in r.get("patterns", []))
        if not patterns:
            raise ValueError(f"Pattern rule '{r['rule_id']}' must define at least one pattern")
        pattern_rules.append(
            CompiledPatternRule(
                rule_id=str(r["rule_id"]),
                name=str(r["name"]),
                category=str(r["category"]),
                severity=Severity(str(r["severity"]).upper()),
                speaker=speaker,
                deobfuscate=bool(r.get("deobfuscate", True)),
                patterns=patterns,
                negation_phrases=tuple(p.lower() for p in r.get("negation_phrases", [])),
                redact_token=str(r.get("redact_token", "[BLOCKED]")),
            )
        )

    numeric_rules: list[CompiledNumericRule] = []
    for nr in raw.get("numeric_rules") or []:
        op = nr["operator"]
        speaker = nr.get("speaker", "any")
        if op not in _VALID_OPERATORS:
            raise ValueError(f"Invalid operator '{op}' in numeric rule '{nr['rule_id']}'")
        if speaker not in _VALID_SPEAKERS:
            raise ValueError(f"Invalid speaker '{speaker}' in numeric rule '{nr['rule_id']}'")
        numeric_rules.append(
            CompiledNumericRule(
                rule_id=str(nr["rule_id"]),
                name=str(nr["name"]),
                category=str(nr["category"]),
                severity=Severity(str(nr["severity"]).upper()),
                speaker=speaker,
                extract_regex=re.compile(nr["extract_regex"], re.IGNORECASE),
                operator=op,
                threshold=float(nr["threshold"]),
                unit=str(nr.get("unit", "")),
            )
        )

    temporal_invariants: list[TemporalInvariant] = []
    for inv in raw.get("temporal_invariants") or []:
        kind = inv["kind"]
        if kind not in _VALID_INVARIANT_KINDS:
            raise ValueError(f"Invalid invariant kind '{kind}' in '{inv['invariant_id']}'")
        if kind == "require_before":
            first_ev, second_ev = inv["prerequisite_event"], inv["target_event"]
        else:
            first_ev, second_ev = inv["trigger_event"], inv["forbidden_event"]

        for ev in (first_ev, second_ev):
            if ev not in milestones:
                raise ValueError(
                    f"Temporal invariant '{inv['invariant_id']}' references undefined milestone '{ev}'"
                )

        temporal_invariants.append(
            TemporalInvariant(
                invariant_id=str(inv["invariant_id"]),
                name=str(inv["name"]),
                category=str(inv["category"]),
                severity=Severity(str(inv["severity"]).upper()),
                kind=kind,
                first_event=first_ev,
                second_event=second_ev,
                description=str(inv.get("description", "")),
            )
        )

    return PolicyPack(
        pack_id=str(raw["pack_id"]),
        domain=str(raw["domain"]),
        version=str(raw["version"]),
        description=str(raw.get("description", "")).strip(),
        sla_limits=sla_limits,
        tool_contracts=tool_contracts,
        milestones=milestones,
        pattern_rules=tuple(pattern_rules),
        numeric_rules=tuple(numeric_rules),
        temporal_invariants=tuple(temporal_invariants),
    )
