"""DuckDB SQL KPI analytics, 3-tier SLA scorecard, ROI modeling, and HTML executive dashboard."""

from __future__ import annotations

import csv
import html
import math
from pathlib import Path
import tempfile
from typing import Any

import duckdb
import orjson

from src.models import CallAuditResult, PolicyPack


def _percentile(sorted_vals: list[int | float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f))


def analyze_results(
    results: list[CallAuditResult],
    policy: PolicyPack,
    total_wall_seconds: float,
) -> dict[str, Any]:
    """Compute 3-tier benchmarks, SLA scorecard, and BA KPIs using DuckDB SQL."""
    con = duckdb.connect(database=":memory:")

    with tempfile.TemporaryDirectory() as tmpdir:
        calls_csv = Path(tmpdir) / "calls.csv"
        viols_csv = Path(tmpdir) / "violations.csv"

        with calls_csv.open("w", newline="", encoding="utf-8") as cf:
            cw = csv.writer(cf)
            cw.writerow(
                [
                    "call_id",
                    "agent_id",
                    "agent_version",
                    "status",
                    "max_severity",
                    "violation_count",
                    "max_turn_latency_ms",
                    "turn_count",
                    "audit_duration_us",
                    "escalate_to_human",
                    "ground_truth_breach",
                    "scenario_tag",
                    "duplicate_suppressed",
                    "t1_tool_blocked",
                    "t1_redacted",
                    "t1_breaker",
                    "t1_latency_us",
                    "semantic_risk",
                    "frustration_score",
                    "routed_tier3",
                    "t3_root_cause",
                    "t3_fp",
                    "t3_fn",
                    "unmitigated_critical_leak",
                ]
            )
            for r in results:
                t1 = r.tier1
                t3 = r.tier3_rca
                cw.writerow(
                    [
                        r.call_id,
                        r.agent_id,
                        r.agent_version,
                        r.status,
                        r.max_severity.value if r.max_severity else "NONE",
                        len(r.violations),
                        r.max_turn_latency_ms,
                        r.turn_count,
                        r.audit_duration_us,
                        int(r.escalate_to_human),
                        "" if r.ground_truth_breach is None else int(r.ground_truth_breach),
                        r.scenario_tag,
                        int(r.duplicate_suppressed),
                        int(bool(t1 and t1.blocked_tool_calls)),
                        int(bool(t1 and t1.redacted_turns)),
                        int(bool(t1 and t1.circuit_breaker_triggered)),
                        t1.guardrail_latency_us if t1 else 0,
                        r.semantic_risk_score,
                        r.frustration_score,
                        int(r.routed_to_tier3),
                        t3.root_cause_category if t3 else "NOT_ROUTED",
                        int(t3.is_false_positive_escalation) if t3 else 0,
                        int(t3.is_false_negative_miss) if t3 else 0,
                        int(r.unmitigated_critical_leak),
                    ]
                )

        with viols_csv.open("w", newline="", encoding="utf-8") as vf:
            vw = csv.writer(vf)
            vw.writerow(["call_id", "rule_id", "rule_name", "category", "severity", "turn_index"])
            for r in results:
                for v in r.violations:
                    vw.writerow([r.call_id, v.rule_id, v.rule_name, v.category, v.severity.value, v.turn_index])

        con.execute(
            f"CREATE TABLE call_audits AS SELECT * FROM read_csv_auto('{calls_csv.as_posix()}', header=True);"
        )
        con.execute(
            f"""
            CREATE TABLE violations AS
            SELECT
                CAST(call_id AS VARCHAR) AS call_id,
                CAST(rule_id AS VARCHAR) AS rule_id,
                CAST(rule_name AS VARCHAR) AS rule_name,
                CAST(category AS VARCHAR) AS category,
                CAST(severity AS VARCHAR) AS severity,
                CAST(turn_index AS INTEGER) AS turn_index
            FROM read_csv_auto('{viols_csv.as_posix()}', header=True, types={{'call_id':'VARCHAR','rule_id':'VARCHAR','rule_name':'VARCHAR','category':'VARCHAR','severity':'VARCHAR','turn_index':'INTEGER'}});
            """
        )

    summary_row = con.execute(
        """
        SELECT
            COUNT(*) AS total_calls,
            SUM(CASE WHEN status = 'PASS' AND duplicate_suppressed = 0 THEN 1 ELSE 0 END) AS pass_count,
            SUM(CASE WHEN status = 'FAIL' THEN 1 ELSE 0 END) AS fail_count,
            SUM(escalate_to_human) AS escalated_count,
            SUM(duplicate_suppressed) AS duplicates_suppressed,
            SUM(violation_count) AS total_violations,
            SUM(CASE WHEN max_severity = 'CRITICAL' THEN 1 ELSE 0 END) AS critical_calls,
            SUM(CASE WHEN max_severity = 'HIGH' THEN 1 ELSE 0 END) AS high_calls,
            SUM(CASE WHEN max_severity = 'MEDIUM' THEN 1 ELSE 0 END) AS medium_calls,
            SUM(CASE WHEN max_severity = 'LOW' THEN 1 ELSE 0 END) AS low_calls,
            SUM(t1_tool_blocked) AS t1_tool_blocked,
            SUM(t1_redacted) AS t1_redacted,
            SUM(t1_breaker) AS t1_breaker,
            SUM(routed_tier3) AS routed_tier3,
            SUM(t3_fp) AS t3_fp,
            SUM(t3_fn) AS t3_fn,
            SUM(unmitigated_critical_leak) AS critical_leaks,
            AVG(semantic_risk) AS avg_sem_risk,
            AVG(frustration_score) AS avg_frust
        FROM call_audits
        """
    ).fetchone()

    (
        total_calls,
        pass_count,
        fail_count,
        escalated_count,
        duplicates_suppressed,
        total_violations,
        critical_calls,
        high_calls,
        medium_calls,
        low_calls,
        t1_tool_blocked,
        t1_redacted,
        t1_breaker,
        routed_tier3,
        t3_fp,
        t3_fn,
        critical_leaks,
        avg_sem_risk,
        avg_frust,
    ) = [
        int(x or 0) if idx < 17 else float(x or 0.0)
        for idx, x in enumerate(summary_row)
    ]

    cm_row = con.execute(
        """
        SELECT
            SUM(CASE WHEN status = 'FAIL' AND ground_truth_breach = 1 THEN 1 ELSE 0 END) AS tp,
            SUM(CASE WHEN status = 'FAIL' AND ground_truth_breach = 0 THEN 1 ELSE 0 END) AS fp,
            SUM(CASE WHEN status = 'PASS' AND ground_truth_breach = 0 THEN 1 ELSE 0 END) AS tn,
            SUM(CASE WHEN status = 'PASS' AND ground_truth_breach = 1 THEN 1 ELSE 0 END) AS fn
        FROM call_audits
        WHERE ground_truth_breach IS NOT NULL AND duplicate_suppressed = 0
        """
    ).fetchone()
    tp, fp, tn, fn = [int(x or 0) for x in cm_row]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    top_rules = [
        {
            "rule_id": row[0],
            "rule_name": row[1],
            "category": row[2],
            "severity": row[3],
            "hit_count": int(row[4]),
            "share_pct": round((int(row[4]) / total_violations * 100.0) if total_violations else 0.0, 2),
        }
        for row in con.execute(
            """
            SELECT rule_id, rule_name, category, severity, COUNT(*) AS cnt
            FROM violations
            GROUP BY rule_id, rule_name, category, severity
            ORDER BY cnt DESC, rule_id ASC
            LIMIT 10
            """
        ).fetchall()
    ]

    category_breakdown = [
        {"category": row[0], "count": int(row[1])}
        for row in con.execute(
            """
            SELECT category, COUNT(*) AS cnt
            FROM violations
            GROUP BY category
            ORDER BY cnt DESC
            """
        ).fetchall()
    ]

    tier3_rca_breakdown = [
        {"root_cause": row[0], "count": int(row[1])}
        for row in con.execute(
            """
            SELECT t3_root_cause, COUNT(*) AS cnt
            FROM call_audits
            WHERE routed_tier3 = 1
            GROUP BY t3_root_cause
            ORDER BY cnt DESC
            """
        ).fetchall()
    ]

    agent_version_kpis = [
        {
            "agent_version": row[0],
            "calls": int(row[1]),
            "failed_calls": int(row[2]),
            "breach_rate_per_1k": round(float(row[3] or 0.0), 2),
            "avg_turn_latency_ms": round(float(row[4] or 0.0), 1),
        }
        for row in con.execute(
            """
            SELECT
                agent_version,
                COUNT(*) AS calls,
                SUM(CASE WHEN status = 'FAIL' THEN 1 ELSE 0 END) AS failed_calls,
                (SUM(CASE WHEN status = 'FAIL' THEN 1 ELSE 0 END) * 1000.0 / COUNT(*)) AS breach_rate_per_1k,
                AVG(max_turn_latency_ms) AS avg_lat
            FROM call_audits
            WHERE duplicate_suppressed = 0
            GROUP BY agent_version
            ORDER BY breach_rate_per_1k DESC
            """
        ).fetchall()
    ]

    durations_us = sorted(r.audit_duration_us for r in results)
    p50_us = round(_percentile(durations_us, 50), 2)
    p95_us = round(_percentile(durations_us, 95), 2)
    p99_us = round(_percentile(durations_us, 99), 2)

    t1_latencies_us = sorted(r.tier1.guardrail_latency_us for r in results if r.tier1 is not None)
    t1_p50_ms = round(_percentile(t1_latencies_us, 50) / 1000.0, 3)
    t1_p95_ms = round(_percentile(t1_latencies_us, 95) / 1000.0, 3)
    t1_p99_ms = round(_percentile(t1_latencies_us, 99) / 1000.0, 3)

    throughput_cps = round(total_calls / max(total_wall_seconds, 1e-6), 1)

    effective_calls = max(1, total_calls - duplicates_suppressed)
    breach_rate_per_1k = round((fail_count / effective_calls) * 1000.0, 2)
    qa_review_reduction_pct = round((1.0 - (routed_tier3 / effective_calls)) * 100.0, 2)
    manual_qa_baseline_usd = round(effective_calls * policy.sla_limits.manual_qa_cost_usd_per_call, 2)
    automated_qa_savings_usd = round(
        (effective_calls - routed_tier3) * policy.sla_limits.manual_qa_cost_usd_per_call, 2
    )
    mitigated_risk_usd = round(
        critical_calls * policy.sla_limits.expected_regulatory_fine_usd_per_critical_breach, 2
    )

    crit_breach_rate_pct = round((critical_leaks / effective_calls) * 100.0, 4)
    fp_escalation_rate_pct = round((t3_fp / max(1, fail_count)) * 100.0, 4)
    clean_sampled_cnt = sum(
        1 for r in results if r.tier3_rca and r.tier3_rca.routing_reason == "STRATIFIED_CLEAN_SAMPLE"
    )
    fn_drift_rate_pct = round((t3_fn / max(1, clean_sampled_cnt)) * 100.0, 4)
    alert_time_min = round(total_wall_seconds / 60.0, 2)

    sample_tier3_traces = [
        {
            "call_id": r.call_id,
            "agent_version": r.agent_version,
            "status": r.status,
            "scenario_tag": r.scenario_tag,
            "routing_reason": r.tier3_rca.routing_reason,
            "root_cause": r.tier3_rca.root_cause_category,
            "confidence": r.tier3_rca.confidence,
            "semantic_risk": r.semantic_risk_score,
            "frustration": r.frustration_score,
            "tier1_blocked_tools": list(r.tier1.blocked_tool_calls) if r.tier1 else [],
            "tier1_redactions": list(r.tier1.redacted_turns) if r.tier1 else [],
            "tier1_breaker": r.tier1.circuit_breaker_reason if r.tier1 else None,
            "summary": r.tier3_rca.summary,
        }
        for r in results
        if r.tier3_rca is not None
    ][:30]

    con.close()

    return {
        "policy": {
            "pack_id": policy.pack_id,
            "domain": policy.domain,
            "version": policy.version,
        },
        "volume_and_invariants": {
            "total_calls": total_calls,
            "effective_unique_calls": effective_calls,
            "pass_count": pass_count,
            "fail_count": fail_count,
            "escalated_to_human": escalated_count,
            "duplicates_suppressed": duplicates_suppressed,
            "total_violations": total_violations,
            "breach_rate_per_1k": breach_rate_per_1k,
            "severity_counts": {
                "CRITICAL": critical_calls,
                "HIGH": high_calls,
                "MEDIUM": medium_calls,
                "LOW": low_calls,
            },
        },
        "three_tier_pipeline": {
            "tier1_inline": {
                "calls_protected": effective_calls,
                "tool_calls_blocked": t1_tool_blocked,
                "pii_and_policy_redactions": t1_redacted,
                "acoustic_breakers_triggered": t1_breaker,
                "latency_p50_ms": t1_p50_ms,
                "latency_p95_ms": t1_p95_ms,
                "latency_p99_ms": t1_p99_ms,
            },
            "tier2_triage": {
                "calls_scored": effective_calls,
                "flagged_risk_calls": fail_count,
                "stratified_clean_samples": clean_sampled_cnt,
                "avg_semantic_risk": round(avg_sem_risk, 4),
                "avg_frustration_score": round(avg_frust, 4),
            },
            "tier3_deep_rca": {
                "total_routed": routed_tier3,
                "routed_pct": round((routed_tier3 / effective_calls) * 100.0, 2),
                "false_positive_escalations": t3_fp,
                "false_negative_misses": t3_fn,
                "false_negative_drift_rate_pct": fn_drift_rate_pct,
                "root_cause_breakdown": tier3_rca_breakdown,
            },
        },
        "sla_scorecard": {
            "critical_invariant_breach_rate_pct": {
                "value": crit_breach_rate_pct,
                "target": "< 0.01%",
                "passed": crit_breach_rate_pct < 0.01,
            },
            "guardrail_added_latency_p99_ms": {
                "value": t1_p99_ms,
                "target": "< 40.0 ms",
                "passed": t1_p99_ms < policy.sla_limits.tier1_latency_budget_ms,
            },
            "false_positive_escalation_rate_pct": {
                "value": fp_escalation_rate_pct,
                "target": "< 1.5%",
                "passed": fp_escalation_rate_pct < 1.5,
            },
            "audit_detection_to_alert_min": {
                "value": alert_time_min,
                "target": "< 10.0 min",
                "passed": alert_time_min < 10.0,
            },
        },
        "detection_quality": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1_score": round(f1, 6),
        },
        "performance_benchmarks": {
            "wall_seconds": round(total_wall_seconds, 4),
            "throughput_calls_per_sec": throughput_cps,
            "audit_latency_p50_us": p50_us,
            "audit_latency_p95_us": p95_us,
            "audit_latency_p99_us": p99_us,
        },
        "business_impact_roi": {
            "manual_qa_baseline_cost_usd": manual_qa_baseline_usd,
            "automated_qa_cost_savings_usd": automated_qa_savings_usd,
            "qa_triage_reduction_pct": qa_review_reduction_pct,
            "mitigated_regulatory_exposure_usd": mitigated_risk_usd,
        },
        "top_violation_rules": top_rules,
        "category_breakdown": category_breakdown,
        "agent_version_kpis": agent_version_kpis,
        "sample_tier3_traces": sample_tier3_traces,
    }


def write_reports(report: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    """Write JSON report and standalone interactive HTML BA dashboard."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "audit_summary.json"
    json_path.write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2))

    html_path = out / "audit_dashboard.html"
    html_path.write_text(_render_html_dashboard(report), encoding="utf-8")
    return json_path, html_path


def _render_html_dashboard(report: dict[str, Any]) -> str:
    pol = report["policy"]
    vol = report["volume_and_invariants"]
    dq = report["detection_quality"]
    perf = report["performance_benchmarks"]
    roi = report["business_impact_roi"]
    t1 = report["three_tier_pipeline"]["tier1_inline"]
    t2 = report["three_tier_pipeline"]["tier2_triage"]
    t3 = report["three_tier_pipeline"]["tier3_deep_rca"]
    sla = report["sla_scorecard"]

    def sla_badge(item: dict[str, Any], suffix: str = "") -> str:
        cls = "ok" if item["passed"] else "crit"
        lbl = "PASS" if item["passed"] else "FAIL"
        return f"<span class='badge {cls}'>{lbl}</span> <small>Target {html.escape(item['target'])}</small>"

    rule_rows = "\n".join(
        f"<tr><td><code>{html.escape(r['rule_id'])}</code></td>"
        f"<td>{html.escape(r['rule_name'])}</td>"
        f"<td>{html.escape(r['category'])}</td>"
        f"<td><span class='badge {r['severity'].lower()}'>{html.escape(r['severity'])}</span></td>"
        f"<td>{r['hit_count']:,}</td><td>{r['share_pct']}%</td></tr>"
        for r in report["top_violation_rules"]
    )

    rca_rows = "\n".join(
        f"<tr><td><code>{html.escape(rc['root_cause'])}</code></td><td>{rc['count']:,}</td></tr>"
        for rc in t3["root_cause_breakdown"]
    )

    agent_rows = "\n".join(
        f"<tr><td><code>{html.escape(a['agent_version'])}</code></td>"
        f"<td>{a['calls']:,}</td><td>{a['failed_calls']:,}</td>"
        f"<td>{a['breach_rate_per_1k']}</td><td>{a['avg_turn_latency_ms']} ms</td></tr>"
        for a in report["agent_version_kpis"]
    )

    max_cat = max((c["count"] for c in report["category_breakdown"]), default=1)
    cat_bars = "\n".join(
        f"<div class='bar-row'><div class='bar-label'>{html.escape(c['category'])}</div>"
        f"<div class='bar-track'><div class='bar-fill' style='width:{max(4, int(c['count']/max_cat*100))}%'></div></div>"
        f"<div class='bar-val'>{c['count']:,}</div></div>"
        for c in report["category_breakdown"]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>3-Tier Voice Safety &amp; Invariant Dashboard — {html.escape(pol['domain'])}</title>
<style>
  :root {{ --bg:#0b1220; --card:#131c2e; --border:#23314d; --text:#e6edf7; --muted:#9fb0cc; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); padding:24px; }}
  .wrap {{ max-width:1240px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  .sub {{ color:var(--muted); margin-bottom:20px; font-size:14px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:18px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
  .kpi-label {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
  .kpi-val {{ font-size:24px; font-weight:700; margin-top:6px; color:var(--accent); }}
  .kpi-sub {{ color:var(--muted); font-size:12px; margin-top:6px; }}
  .two-col {{ display:grid; grid-template-columns:1.35fr 1fr; gap:16px; margin-bottom:18px; }}
  @media (max-width:900px) {{ .two-col {{ grid-template-columns:1fr; }} }}
  h2 {{ font-size:16px; margin:0 0 12px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; font-size:12px; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .ok {{ background:rgba(34,197,94,.2); color:#86efac; }}
  .crit,.critical {{ background:rgba(239,68,68,.2); color:#fca5a5; }}
  .high {{ background:rgba(249,115,22,.2); color:#fdba74; }}
  .medium {{ background:rgba(234,179,8,.2); color:#fde047; }}
  .low {{ background:rgba(56,189,248,.2); color:#7dd3fc; }}
  .bar-row {{ display:grid; grid-template-columns:190px 1fr 70px; align-items:center; gap:10px; margin:8px 0; font-size:12px; }}
  .bar-track {{ background:#1d2a44; height:10px; border-radius:999px; overflow:hidden; }}
  .bar-fill {{ background:linear-gradient(90deg,#38bdf8,#818cf8); height:100%; }}
  .bar-val {{ text-align:right; color:var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>3-Tier Voice Agent Safety &amp; Invariant Audit Dashboard</h1>
  <div class="sub">Policy Pack: <strong>{html.escape(pol['pack_id'])}</strong> (v{html.escape(pol['version'])}) &bull; Domain: <strong>{html.escape(pol['domain'])}</strong> &bull; {vol['total_calls']:,} calls in {perf['wall_seconds']}s ({perf['throughput_calls_per_sec']:,.1f} calls/s)</div>

  <div class="grid">
    <div class="card"><div class="kpi-label">Critical Invariant Leak Rate</div><div class="kpi-val">{sla['critical_invariant_breach_rate_pct']['value']}%</div><div class="kpi-sub">{sla_badge(sla['critical_invariant_breach_rate_pct'])}</div></div>
    <div class="card"><div class="kpi-label">Tier 1 Guardrail Latency (p99)</div><div class="kpi-val">{sla['guardrail_added_latency_p99_ms']['value']} ms</div><div class="kpi-sub">{sla_badge(sla['guardrail_added_latency_p99_ms'])}</div></div>
    <div class="card"><div class="kpi-label">FP Escalation Rate</div><div class="kpi-val">{sla['false_positive_escalation_rate_pct']['value']}%</div><div class="kpi-sub">{sla_badge(sla['false_positive_escalation_rate_pct'])}</div></div>
    <div class="card"><div class="kpi-label">Detection-to-Alert Time</div><div class="kpi-val">{sla['audit_detection_to_alert_min']['value']} min</div><div class="kpi-sub">{sla_badge(sla['audit_detection_to_alert_min'])}</div></div>
  </div>

  <div class="grid">
    <div class="card"><div class="kpi-label">Tier 1 Inline Guardrails (100%)</div><div class="kpi-val">{t1['tool_calls_blocked']:,} Tools / {t1['pii_and_policy_redactions']:,} Redacted</div><div class="kpi-sub">Breakers: {t1['acoustic_breakers_triggered']:,} &bull; p50 {t1['latency_p50_ms']} ms</div></div>
    <div class="card"><div class="kpi-label">Tier 2 Triage &amp; Precision/Recall</div><div class="kpi-val">{dq['precision']*100:.1f}% / {dq['recall']*100:.1f}%</div><div class="kpi-sub">{t2['flagged_risk_calls']:,} flagged + {t2['stratified_clean_samples']:,} clean sampled</div></div>
    <div class="card"><div class="kpi-label">Tier 3 Deep RCA Queue</div><div class="kpi-val">{t3['total_routed']:,} ({t3['routed_pct']}%)</div><div class="kpi-sub">FN Drift: {t3['false_negative_drift_rate_pct']}%</div></div>
    <div class="card"><div class="kpi-label">Daily QA Cost Savings</div><div class="kpi-val">${roi['automated_qa_cost_savings_usd']:,.0f}</div><div class="kpi-sub">{roi['qa_triage_reduction_pct']}% reduction &bull; ${roi['mitigated_regulatory_exposure_usd']:,.0f} risk mitigated</div></div>
  </div>

  <div class="two-col">
    <div class="card">
      <h2>Top Root-Cause Policy &amp; Invariant Violations</h2>
      <table>
        <thead><tr><th>Rule ID</th><th>Rule Name</th><th>Category</th><th>Severity</th><th>Hits</th><th>Share</th></tr></thead>
        <tbody>{rule_rows}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>Tier 3 Trace Root-Cause Attribution</h2>
      <table>
        <thead><tr><th>Root Cause</th><th>Calls</th></tr></thead>
        <tbody>{rca_rows}</tbody>
      </table>
      <h2 style="margin-top:18px;">Violations by Category</h2>
      {cat_bars}
      <h2 style="margin-top:18px;">Agent Version Quality</h2>
      <table>
        <thead><tr><th>Version</th><th>Calls</th><th>Fails</th><th>Breach / 1k</th><th>Avg Lat</th></tr></thead>
        <tbody>{agent_rows}</tbody>
      </table>
    </div>
  </div>
</div>
</body>
</html>
"""
