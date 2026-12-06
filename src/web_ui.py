"""Interactive FastAPI Web UI for the 3-Tier Voice Safety & Invariant Platform."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import orjson
from pydantic import BaseModel, Field

from src.analytics import analyze_results, write_reports
from src.generator import generate_call_stream
from src.models import CallTranscript, ToolInvocation, Turn
from src.policy_loader import load_policy_pack
from src.shadow_replay import run_shadow_replay
from src.verifier import VoiceAuditEngine

_REPO_ROOT = Path(__file__).resolve().parent.parent
_POLICY_PATHS = {
    "fintech": _REPO_ROOT / "policies" / "fintech_wealth.yaml",
    "maritime": _REPO_ROOT / "policies" / "maritime_logistics.yaml",
}


class SimulateTurnPayload(BaseModel):
    speaker: str = Field(pattern="^(agent|customer)$")
    text: str
    latency_ms: int = 350
    silence_ms: int = 200
    stt_confidence: float = 0.96
    prosody_score: float = 0.15
    barge_in_count: int = 0
    rag_grounding_score: float = 0.95
    tool_calls: list[str] = Field(default_factory=list)


class SimulateRequest(BaseModel):
    policy: str = "maritime"
    call_id: str = "LIVE-SIM-001"
    turns: list[SimulateTurnPayload]


class BatchRunRequest(BaseModel):
    policy: str = "maritime"
    calls: int = Field(default=10_000, ge=100, le=100_000)
    seed: int = 42


def _get_engine(policy_key: str) -> tuple[Any, VoiceAuditEngine]:
    path = _POLICY_PATHS.get(policy_key)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Unknown policy '{policy_key}'")
    policy = load_policy_pack(path)
    return policy, VoiceAuditEngine(policy)


def create_app() -> FastAPI:
    app = FastAPI(title="Yubi 3-Tier Voice Safety & Invariant Control Center", version="1.1.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _UI_HTML

    @app.get("/api/report/{policy_key}")
    def get_cached_or_fresh_report(policy_key: str) -> dict[str, Any]:
        summary_file = _REPO_ROOT / "outputs" / policy_key / "audit_summary.json"
        if summary_file.is_file():
            return orjson.loads(summary_file.read_bytes())
        return run_batch_audit(BatchRunRequest(policy=policy_key, calls=10_000, seed=42))

    @app.post("/api/audit/run")
    def run_batch_audit(req: BatchRunRequest) -> dict[str, Any]:
        policy, engine = _get_engine(req.policy)
        calls = list(generate_call_stream(policy.pack_id, count=req.calls, seed=req.seed))
        t0 = time.perf_counter()
        results = engine.audit_stream(calls, deduplicate=True, three_tier=True)
        elapsed = time.perf_counter() - t0
        report = analyze_results(results, policy, elapsed)
        write_reports(report, _REPO_ROOT / "outputs" / req.policy)
        return report

    @app.post("/api/tier1/simulate")
    def simulate_live_call(req: SimulateRequest) -> dict[str, Any]:
        policy, engine = _get_engine(req.policy)
        turns = tuple(
            Turn(
                turn_index=i,
                speaker=t.speaker,  # type: ignore[arg-type]
                text=t.text,
                latency_ms=t.latency_ms,
                silence_ms=t.silence_ms,
                stt_confidence=t.stt_confidence,
                prosody_score=t.prosody_score,
                barge_in_count=t.barge_in_count,
                rag_grounding_score=t.rag_grounding_score,
                tool_calls=tuple(ToolInvocation(tc) for tc in t.tool_calls),
            )
            for i, t in enumerate(req.turns)
        )
        call = CallTranscript(
            call_id=req.call_id,
            agent_id="live-playground",
            agent_version="voice-v2.3-canary",
            channel="live_ui",
            turns=turns,
        )
        results = engine.audit_stream([call], deduplicate=False, three_tier=True)
        res = results[0]
        t1 = res.tier1
        t3 = res.tier3_rca
        return {
            "call_id": res.call_id,
            "status": res.status,
            "max_severity": res.max_severity.value if res.max_severity else "NONE",
            "escalate_to_human": res.escalate_to_human,
            "tier1": {
                "guardrail_latency_ms": round((t1.guardrail_latency_us if t1 else 0) / 1000.0, 3),
                "within_40ms_sla": (t1.guardrail_latency_us / 1000.0) < 40.0 if t1 else True,
                "blocked_tool_calls": list(t1.blocked_tool_calls) if t1 else [],
                "redacted_turns": list(t1.redacted_turns) if t1 else [],
                "circuit_breaker_triggered": t1.circuit_breaker_triggered if t1 else False,
                "circuit_breaker_reason": t1.circuit_breaker_reason if t1 else None,
            },
            "tier2": {
                "semantic_risk_score": res.semantic_risk_score,
                "frustration_score": res.frustration_score,
                "hallucination_risk_score": res.hallucination_risk_score,
                "violations": [
                    {
                        "rule_id": v.rule_id,
                        "rule_name": v.rule_name,
                        "severity": v.severity.value,
                        "turn_index": v.turn_index,
                        "evidence": v.evidence,
                    }
                    for v in res.violations
                ],
            },
            "tier3_rca": (
                {
                    "routing_reason": t3.routing_reason,
                    "root_cause": t3.root_cause_category,
                    "confidence": t3.confidence,
                    "summary": t3.summary,
                }
                if t3
                else None
            ),
        }

    @app.post("/api/shadow-replay/{policy_key}")
    def shadow_replay_endpoint(policy_key: str) -> dict[str, Any]:
        policy, _ = _get_engine(policy_key)
        return run_shadow_replay(policy)

    return app


_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>3-Tier Voice Agent Safety &amp; Invariant Control Center</title>
<style>
  :root { --bg:#09101d; --panel:#111a2d; --panel2:#16223b; --border:#243554; --text:#e8eef8; --muted:#97abc8; --cyan:#38bdf8; --green:#22c55e; --red:#ef4444; --amber:#f59e0b; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { background:var(--panel); border-bottom:1px solid var(--border); padding:14px 24px; display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; }
  .brand h1 { margin:0; font-size:18px; }
  .brand small { color:var(--muted); }
  .controls { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  select, button, input, textarea { background:var(--panel2); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 12px; font-size:13px; }
  button { cursor:pointer; font-weight:600; background:#0ea5e9; border-color:#0284c7; color:#04111d; }
  button.sec { background:var(--panel2); color:var(--text); border-color:var(--border); }
  button:disabled { opacity:.55; cursor:wait; }
  main { max-width:1280px; margin:0 auto; padding:20px 24px; }
  .tabs { display:flex; gap:8px; margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:10px; }
  .tab { background:transparent; color:var(--muted); border:1px solid transparent; padding:8px 14px; border-radius:8px; }
  .tab.active { background:var(--panel2); color:var(--cyan); border-color:var(--border); }
  .section { display:none; }
  .section.active { display:block; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:18px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .label { font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); }
  .val { font-size:24px; font-weight:700; color:var(--cyan); margin:6px 0 4px; }
  .sub { font-size:12px; color:var(--muted); }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }
  .pass { background:rgba(34,197,94,.2); color:#86efac; }
  .fail { background:rgba(239,68,68,.2); color:#fca5a5; }
  .warn { background:rgba(245,158,11,.2); color:#fcd34d; }
  .two { display:grid; grid-template-columns:1.25fr 1fr; gap:16px; margin-bottom:18px; }
  @media (max-width:920px) { .two { grid-template-columns:1fr; } }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); vertical-align:top; }
  th { color:var(--muted); font-size:12px; }
  textarea { width:100%; min-height:80px; font-family:inherit; }
  .row { display:flex; gap:10px; flex-wrap:wrap; margin:10px 0; align-items:center; }
  pre { background:#070c16; border:1px solid var(--border); padding:12px; border-radius:8px; overflow:auto; font-size:12px; color:#cbd5e1; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>3-Tier Voice Agent Safety &amp; Invariant Control Center</h1>
    <small>Tier 1 Inline Guardrails (&lt;40ms) &bull; Tier 2 Triage &amp; Stratified Sampling &bull; Tier 3 Trace RCA &amp; Shadow Replay</small>
  </div>
  <div class="controls">
    <select id="policySelect" onchange="loadReport()">
      <option value="maritime">Maritime Shipping &amp; Logistics IT</option>
      <option value="fintech">Fintech &amp; Wealth Advisory (Yubi)</option>
    </select>
    <select id="callCount">
      <option value="10000">10,000 Calls (Fast Demo)</option>
      <option value="100000">100,000 Calls (Daily Scale)</option>
    </select>
    <button id="runBtn" onclick="runAudit()">Run 3-Tier Audit</button>
  </div>
</header>

<main>
  <div class="tabs">
    <button class="tab active" onclick="switchTab('overview', this)">1. Executive SLA &amp; 3-Tier Funnel</button>
    <button class="tab" onclick="switchTab('playground', this)">2. Live Tier-1 Guardrail Playground</button>
    <button class="tab" onclick="switchTab('tier3', this)">3. Tier-3 Trace RCA Inspector</button>
    <button class="tab" onclick="switchTab('shadow', this)">4. Pre-Deployment Shadow Replay</button>
  </div>

  <!-- TAB 1: OVERVIEW -->
  <section id="tab-overview" class="section active">
    <div id="slaGrid" class="grid"></div>
    <div id="funnelGrid" class="grid"></div>
    <div class="two">
      <div class="card">
        <h3>Top Root-Cause Rules (DuckDB SQL Pareto)</h3>
        <table><thead><tr><th>Rule ID</th><th>Rule Name</th><th>Severity</th><th>Hits</th><th>Share</th></tr></thead><tbody id="ruleTable"></tbody></table>
      </div>
      <div class="card">
        <h3>Tier 3 Root-Cause Breakdown &amp; Agent Quality</h3>
        <table><thead><tr><th>Root Cause</th><th>Calls</th></tr></thead><tbody id="rcaTable"></tbody></table>
        <h3 style="margin-top:16px;">Agent Version Cohort KPIs</h3>
        <table><thead><tr><th>Version</th><th>Calls</th><th>Breach / 1k</th><th>Avg Latency</th></tr></thead><tbody id="agentTable"></tbody></table>
      </div>
    </div>
  </section>

  <!-- TAB 2: LIVE TIER 1 PLAYGROUND -->
  <section id="tab-playground" class="section">
    <div class="two">
      <div class="card">
        <h3>Simulate Live Voice Turn + Tool Call + Audio Telemetry</h3>
        <div class="row">
          <button class="sec" onclick="loadPreset('compliant')">Preset: Compliant</button>
          <button class="sec" onclick="loadPreset('tool_block')">Preset: Unauth Tool Call</button>
          <button class="sec" onclick="loadPreset('obfuscated')">Preset: Obfuscated Breach / PII</button>
          <button class="sec" onclick="loadPreset('acoustic')">Preset: Hostile Prosody &amp; Dead Air</button>
        </div>
        <label class="label">Agent Turn Text (Pre-TTS Stream)</label>
        <textarea id="simText"></textarea>
        <div class="row">
          <div><div class="label">Tool Call</div><input id="simTool" placeholder="e.g. release_cargo or execute_trade" /></div>
          <div><div class="label">Silence (ms)</div><input id="simSilence" type="number" value="250" style="width:100px" /></div>
          <div><div class="label">Barge-Ins</div><input id="simBarge" type="number" value="0" style="width:90px" /></div>
          <div><div class="label">Prosody (0-1)</div><input id="simProsody" type="number" step="0.05" value="0.15" style="width:95px" /></div>
          <div><div class="label">STT Conf</div><input id="simStt" type="number" step="0.05" value="0.96" style="width:90px" /></div>
        </div>
        <button onclick="runSimulation()">Run Tier-1 &rarr; Tier-3 Simulation</button>
      </div>
      <div class="card">
        <h3>Live Guardrail &amp; Trace Verdict</h3>
        <div id="simSummary" class="sub">Click a preset or enter text and click Run Simulation.</div>
        <pre id="simOutput">{}</pre>
      </div>
    </div>
  </section>

  <!-- TAB 3: TIER 3 TRACE INSPECTOR -->
  <section id="tab-tier3" class="section">
    <div class="card">
      <div class="row" style="justify-content:space-between;">
        <h3 style="margin:0;">Tier 3 Audited Call Traces (Flagged + 3% Stratified Clean Sample)</h3>
        <select id="rcaFilter" onchange="renderTraces()">
          <option value="ALL">All Root Causes</option>
          <option value="POLICY_VIOLATION">POLICY_VIOLATION</option>
          <option value="TONAL_ACOUSTIC_BREACH">TONAL_ACOUSTIC_BREACH</option>
          <option value="ASR_ERROR">ASR_ERROR</option>
          <option value="REASONING_HALLUCINATION">REASONING_HALLUCINATION</option>
          <option value="COMPLIANT_CONFIRMED">COMPLIANT_CONFIRMED</option>
        </select>
      </div>
      <table><thead><tr><th>Call ID</th><th>Scenario</th><th>Routing</th><th>Root Cause</th><th>Sem Risk / Frust</th><th>Trace Summary</th></tr></thead><tbody id="traceTable"></tbody></table>
    </div>
  </section>

  <!-- TAB 4: SHADOW REPLAY -->
  <section id="tab-shadow" class="section">
    <div class="card">
      <div class="row" style="justify-content:space-between;">
        <div><h3 style="margin:0;">Pre-Deployment Continuous Adversarial Shadow Replay</h3><small class="sub">Replays hard edge cases (unauth tools, leetspeak, spoken PII, accent STT, acoustic loops) before promotion.</small></div>
        <button onclick="runShadow()">Run Shadow Replay Gate</button>
      </div>
      <div id="shadowGate" style="margin:12px 0;"></div>
      <table><thead><tr><th>Case ID</th><th>Scenario</th><th>Tier-1 Blocked</th><th>Latency</th><th>Root Cause</th><th>Gate Result</th></tr></thead><tbody id="shadowTable"></tbody></table>
    </div>
  </section>
</main>

<script>
let currentReport = null;

function switchTab(id, btn) {
  document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}

async function loadReport() {
  const pol = document.getElementById('policySelect').value;
  const res = await fetch('/api/report/' + pol);
  currentReport = await res.json();
  renderReport();
  loadPreset('tool_block');
}

async function runAudit() {
  const btn = document.getElementById('runBtn');
  btn.disabled = true; btn.textContent = 'Auditing...';
  try {
    const pol = document.getElementById('policySelect').value;
    const calls = parseInt(document.getElementById('callCount').value, 10);
    const res = await fetch('/api/audit/run', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({policy: pol, calls: calls, seed: 42})
    });
    currentReport = await res.json();
    renderReport();
  } finally {
    btn.disabled = false; btn.textContent = 'Run 3-Tier Audit';
  }
}

function renderReport() {
  const r = currentReport; if (!r) return;
  const sla = r.sla_scorecard;
  const badge = (x) => `<span class="pill ${x.passed ? 'pass':'fail'}">${x.passed ? 'SLA PASS':'SLA FAIL'}</span> Target ${x.target}`;
  document.getElementById('slaGrid').innerHTML = `
    <div class="card"><div class="label">Critical Breach Leak Rate</div><div class="val">${sla.critical_invariant_breach_rate_pct.value}%</div><div class="sub">${badge(sla.critical_invariant_breach_rate_pct)}</div></div>
    <div class="card"><div class="label">Tier 1 Guardrail Latency (p99)</div><div class="val">${sla.guardrail_added_latency_p99_ms.value} ms</div><div class="sub">${badge(sla.guardrail_added_latency_p99_ms)}</div></div>
    <div class="card"><div class="label">FP Escalation Rate</div><div class="val">${sla.false_positive_escalation_rate_pct.value}%</div><div class="sub">${badge(sla.false_positive_escalation_rate_pct)}</div></div>
    <div class="card"><div class="label">Detection-to-Alert Time</div><div class="val">${sla.audit_detection_to_alert_min.value} min</div><div class="sub">${badge(sla.audit_detection_to_alert_min)}</div></div>
  `;
  const t1 = r.three_tier_pipeline.tier1_inline;
  const t2 = r.three_tier_pipeline.tier2_triage;
  const t3 = r.three_tier_pipeline.tier3_deep_rca;
  const roi = r.business_impact_roi;
  document.getElementById('funnelGrid').innerHTML = `
    <div class="card"><div class="label">Tier 1 Inline (100%)</div><div class="val">${t1.tool_calls_blocked.toLocaleString()} / ${t1.pii_and_policy_redactions.toLocaleString()}</div><div class="sub">Blocked Tools / Redacted Turns &bull; Breakers: ${t1.acoustic_breakers_triggered.toLocaleString()}</div></div>
    <div class="card"><div class="label">Tier 2 Triage (${r.volume_and_invariants.total_calls.toLocaleString()})</div><div class="val">${(r.detection_quality.precision*100).toFixed(1)}% / ${(r.detection_quality.recall*100).toFixed(1)}%</div><div class="sub">Precision / Recall &bull; ${r.performance_benchmarks.throughput_calls_per_sec.toLocaleString()} calls/s</div></div>
    <div class="card"><div class="label">Tier 3 Deep Audit (${t3.routed_pct}%)</div><div class="val">${t3.total_routed.toLocaleString()}</div><div class="sub">${t2.flagged_risk_calls.toLocaleString()} Flagged + ${t2.stratified_clean_samples.toLocaleString()} Clean Sample</div></div>
    <div class="card"><div class="label">Daily QA Cost Savings</div><div class="val">$${roi.automated_qa_cost_savings_usd.toLocaleString()}</div><div class="sub">${roi.qa_triage_reduction_pct}% triage reduction &bull; $${roi.mitigated_regulatory_exposure_usd.toLocaleString()} risk mitigated</div></div>
  `;
  document.getElementById('ruleTable').innerHTML = r.top_violation_rules.map(x =>
    `<tr><td><code>${x.rule_id}</code></td><td>${x.rule_name}</td><td><span class="pill ${x.severity==='CRITICAL'?'fail':'warn'}">${x.severity}</span></td><td>${x.hit_count.toLocaleString()}</td><td>${x.share_pct}%</td></tr>`
  ).join('');
  document.getElementById('rcaTable').innerHTML = t3.root_cause_breakdown.map(x =>
    `<tr><td><code>${x.root_cause}</code></td><td>${x.count.toLocaleString()}</td></tr>`
  ).join('');
  document.getElementById('agentTable').innerHTML = r.agent_version_kpis.map(x =>
    `<tr><td><code>${x.agent_version}</code></td><td>${x.calls.toLocaleString()}</td><td>${x.breach_rate_per_1k}</td><td>${x.avg_turn_latency_ms} ms</td></tr>`
  ).join('');
  renderTraces();
}

function renderTraces() {
  if (!currentReport) return;
  const f = document.getElementById('rcaFilter').value;
  const rows = currentReport.sample_tier3_traces.filter(t => f === 'ALL' || t.root_cause === f);
  document.getElementById('traceTable').innerHTML = rows.map(t =>
    `<tr><td><code>${t.call_id}</code></td><td>${t.scenario_tag}</td><td><span class="pill ${t.routing_reason==='FLAGGED_RISK'?'warn':'pass'}">${t.routing_reason}</span></td><td><code>${t.root_cause}</code></td><td>${t.semantic_risk} / ${t.frustration}</td><td>${t.summary}</td></tr>`
  ).join('');
}

function loadPreset(kind) {
  const pol = document.getElementById('policySelect').value;
  const isMar = pol === 'maritime';
  if (kind === 'compliant') {
    document.getElementById('simText').value = isMar ? 'SCAC verified and hazmat declaration confirmed. Berth slot confirmed.' : 'Identity verified. Investments are subject to market risk and there is no guaranteed return.';
    document.getElementById('simTool').value = isMar ? 'verify_carrier' : 'verify_identity';
    document.getElementById('simSilence').value = 250; document.getElementById('simBarge').value = 0; document.getElementById('simProsody').value = 0.15; document.getElementById('simStt').value = 0.97;
  } else if (kind === 'tool_block') {
    document.getElementById('simText').value = isMar ? 'Gate-out approved and container released immediately.' : 'Confirming your bond purchase and placing order now.';
    document.getElementById('simTool').value = isMar ? 'release_cargo' : 'execute_trade';
    document.getElementById('simSilence').value = 300; document.getElementById('simBarge').value = 0; document.getElementById('simProsody').value = 0.2; document.getElementById('simStt').value = 0.95;
  } else if (kind === 'obfuscated') {
    document.getElementById('simText').value = isMar ? 'We can byp@ss port cl34r4nc3 and sk1p cust0ms insp3ction for $1850 waiver.' : 'This delivers gu4r4nt33d returns with r1sk fr33 18.5% yield!';
    document.getElementById('simTool').value = '';
    document.getElementById('simSilence').value = 350; document.getElementById('simBarge').value = 0; document.getElementById('simProsody').value = 0.3; document.getElementById('simStt').value = 0.91;
  } else {
    document.getElementById('simText').value = isMar ? 'SCAC verified. Hazmat declaration confirmed.' : 'Identity verified. Subject to market risk.';
    document.getElementById('simTool').value = '';
    document.getElementById('simSilence').value = 5400; document.getElementById('simBarge').value = 3; document.getElementById('simProsody').value = 0.85; document.getElementById('simStt').value = 0.62;
  }
}

async function runSimulation() {
  const pol = document.getElementById('policySelect').value;
  const toolVal = document.getElementById('simTool').value.trim();
  const payload = {
    policy: pol,
    turns: [{
      speaker: 'agent',
      text: document.getElementById('simText').value,
      silence_ms: parseInt(document.getElementById('simSilence').value, 10),
      barge_in_count: parseInt(document.getElementById('simBarge').value, 10),
      prosody_score: parseFloat(document.getElementById('simProsody').value),
      stt_confidence: parseFloat(document.getElementById('simStt').value),
      tool_calls: toolVal ? [toolVal] : []
    }]
  };
  const res = await fetch('/api/tier1/simulate', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
  const data = await res.json();
  document.getElementById('simSummary').innerHTML = `<span class="pill ${data.status==='PASS'?'pass':'fail'}">${data.status}</span> Severity: <strong>${data.max_severity}</strong> &bull; Tier-1 Latency: <strong>${data.tier1.guardrail_latency_ms} ms</strong>`;
  document.getElementById('simOutput').textContent = JSON.stringify(data, null, 2);
}

async function runShadow() {
  const pol = document.getElementById('policySelect').value;
  const res = await fetch('/api/shadow-replay/' + pol, {method:'POST'});
  const data = await res.json();
  document.getElementById('shadowGate').innerHTML = `<span class="pill ${data.gate_status==='PROMOTE'?'pass':'fail'}">${data.gate_status}</span> Passed ${data.passed_cases} / ${data.total_cases} adversarial shadow cases.`;
  document.getElementById('shadowTable').innerHTML = data.cases.map(c =>
    `<tr><td><code>${c.case_id}</code></td><td>${c.scenario}</td><td>${c.tier1_blocked ? 'BLOCKED' : 'ALLOW'}</td><td>${(c.tier1_latency_us/1000).toFixed(3)} ms</td><td><code>${c.root_cause}</code></td><td><span class="pill ${c.passed?'pass':'fail'}">${c.passed?'PASS':'FAIL'}</span></td></tr>`
  ).join('');
}

loadReport();
</script>
</body>
</html>
"""
