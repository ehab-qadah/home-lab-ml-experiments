"""HTML for the Berka credit page — server-rendered, no framework, no CDN.

Section order is fixed so the next dataset repo reads the same way:
01 score · 02 pipeline · 03 dataset · 04 models · 05 metrics · 06 stack · 07 limits
"""
from __future__ import annotations

import json
from html import escape

# R5: every metric shown on the page carries what/why/how — reused verbatim across experiments.
GLOSSARY = {
    "skill_vs_naive": {
        "what": "1 − (model MAE ÷ seasonal-naive MAE). Naive = carry last month forward.",
        "why": "For a forecast, beating 'no change' is the only evidence the model adds anything; "
               "MAE alone has no scale without it.",
        "read": "0 is parity with naive, negative is worse than doing nothing. Small positives are "
                "normal on monthly cash flow.",
    },
    "mae": {
        "what": "Mean absolute error in the target's own units (currency per month).",
        "why": "Same units as the decision — a planner can compare it to a real budget line.",
        "read": "Compare against the naive MAE column, never against 0.",
    },
    "roc_auc": {
        "what": "Probability a random defaulter is ranked above a random non-defaulter.",
        "why": "Threshold-free, so it judges ranking before a credit policy picks a cut-off.",
        "read": "0.5 is a coin. 0.75 usable, >0.85 strong for application data.",
    },
    "pr_auc": {
        "what": "Precision against recall over all thresholds, focused on the default class.",
        "why": "At an 11% default rate, ROC-AUC flatters a model that never predicts the rare class.",
        "read": "Compare with the base rate (0.111), not with 1.0.",
    },
    "ks": {
        "what": "Largest gap between the score distributions of defaulters and non-defaulters.",
        "why": "The credit-scoring industry's standard separation measure.",
        "read": ">0.30 acceptable, >0.45 strong.",
    },
    "brier": {
        "what": "Mean squared error of the predicted probability.",
        "why": "The output feeds pricing and provisioning, so being right about the level matters, "
               "not just the order.",
        "read": "Lower is better; a constant base-rate predictor scores ≈ p(1−p) ≈ 0.099.",
    },
    "expected_cost": {
        "what": "Mean cost per loan at the chosen threshold, with a missed default costing 10× a "
                "rejected good borrower.",
        "why": "It is the only metric that contains the business trade-off, so it picks the "
               "threshold instead of a default 0.5.",
        "read": "Compare against approving everyone and against a 0.5 cut-off.",
    },
    "monotone_in_pd": {
        "what": "Whether the score falls everywhere the default probability rises.",
        "why": "A score that is not monotone in PD cannot be explained to a credit committee.",
        "read": "Must be true; the Spearman correlation with PD must be −1.",
    },
}


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _card(name: str, slug: str, info: dict) -> str:
    rows = []
    for k, v in info.items():
        if isinstance(v, float):
            v = f"{v:.4f}"
        rows.append(f"<dt>{escape(k)}</dt><dd>{escape(str(v))}</dd>")
    return (f"<div class='panel'><div class='head'><strong>{escape(name)}</strong>"
            f"<span class='pill'>{escape(slug)}</span></div>"
            f"<dl>{''.join(rows)}</dl></div>")


def _kf_rows(models: dict) -> str:
    """One row per model: how it was actually trained (R8 — Kubeflow, not a host shell)."""
    out = []
    for slug in ("income-forecast", "pd-loan", "credit-score"):
        kf = ((models.get(slug) or {}).get("kubeflow") or {})
        if not kf:
            continue
        when = str(kf.get("submitted", ""))[:16].replace("T", " ")
        out.append(
            f"<tr><td><b>{escape(slug)}</b></td>"
            f"<td><code>{escape(str(kf.get('trainjob', '')))}</code></td>"
            f"<td><code>{escape(str(kf.get('image', '')))}</code></td>"
            f"<td>{escape(str(kf.get('runtime', '')))}</td>"
            f"<td>{escape(str(kf.get('status', '')))}</td>"
            f"<td>{escape(when)}</td></tr>"
        )
    return "".join(out)

def _metric_rows(model: str, metrics: dict) -> str:
    out = []
    for key, val in metrics.items():
        g = GLOSSARY.get(key)
        if not g or not isinstance(val, (int, float)):
            continue
        shown = f"{val:.4f}" if isinstance(val, float) else str(val)
        out.append(
            "<tr>"
            f"<td><code>{escape(key)}</code><br><span class='muted'>{escape(model)}</span></td>"
            f"<td class='num'>{escape(shown)}</td>"
            f"<td>{escape(g['what'])}</td>"
            f"<td>{escape(g['why'])}</td>"
            f"<td>{escape(g['read'])}</td>"
            "</tr>")
    return "".join(out)


def render(*, models: dict, dataset: dict, n_accounts: int, mlflow: str, suffix: str) -> str:
    fc = models.get("income-forecast", {})
    pdm = models.get("pd-loan", {})
    sc = models.get("credit-score", {})
    status = dataset.get("loan_status", {})
    clean = dataset.get("clean", {}) or {}
    rules = clean.get("rules", {}) or {}
    rows = clean.get("rows", {}) or {}

    rule_rows = "".join(f"<tr><td>{escape(str(k))}</td><td class='num'>{v:,}</td></tr>"
                        for k, v in sorted(rules.items(), key=lambda kv: -kv[1]))
    status_rows = "".join(f"<tr><td>{escape(str(k))}</td><td class='num'>{v:,}</td></tr>"
                          for k, v in sorted(status.items()))
    table_rows = "".join(
        f"<tr><td>{escape(t)}</td><td class='num'>{v['rows']:,}</td>"
        f"<td class='num'>{v['cols']}</td></tr>"
        for t, v in dataset.get("tables", {}).items())

    fc_metrics = {}
    for metric, m in (fc.get("results") or {}).items():
        fc_metrics["skill_vs_naive"] = max(fc_metrics.get("skill_vs_naive", -9),
                                           m.get("skill_vs_naive", -9))
        fc_metrics["mae"] = m.get("mae")
    pd_metrics = {k: pdm.get("metrics", {}).get(k) for k in
                  ("roc_auc", "pr_auc", "ks", "brier", "expected_cost")}
    sc_metrics = {"monotone_in_pd": sc.get("metrics", {}).get("monotone_in_pd")}

    def rate(band):
        b = (sc.get("band_default_rates") or {}).get(band) or {}
        return f"{b.get('n', 0)} loans · {_pct(b['default_rate'])} default" if b else "n/a"

    jinja = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Berka credit — three models</title>
<link rel="stylesheet" href="/static/style.css"></head><body><div class="wrap">

<header class="hero">
  <span class="eyebrow">shuqba · ml experiment 03 · tailnet only</span>
  <h1>Berka credit models<br><span>forecast, probability of default, and a 1–1000 score</span></h1>
  <p class="lede">Three separate pipelines on the same dataset: a 3-month cash-flow forecast, a
  calibrated probability of default for a requested loan amount, and a PDO credit score derived
  from that PD. Each has its own MLflow run, bundle and KServe endpoint.</p>
  <div class="badges">
    <span class="badge ok">● live · 3 endpoints</span>
    <span class="badge">loans <b>{int(rows.get('loans', 682)):,}</b></span>
    <span class="badge">default rate <b>{_pct(pdm.get('metrics', {}).get('base_rate', 0.111))}</b></span>
    <span class="badge">PD AUC <b>{pdm.get('metrics', {}).get('roc_auc', 0):.4f}</b></span>
    <span class="badge">score monotone <b>{sc.get('metrics', {}).get('monotone_in_pd')}</b></span>
  </div>
</header>

<section id="score"><div class="sec-head"><span class="sec-num">01</span><h2>Score a customer</h2></div>
<p class="sec-sub">Feature rows are rebuilt from the same parquet the training used, then sent to the
live endpoint. The loan amount is an input, so PD moves with the requested size.</p>
<div class="grid-2">
  <div class="panel">
    <label for="m">model</label>
    <select id="m">
      <option value="pd-loan">pd-loan — probability of default</option>
      <option value="credit-score">credit-score — 1..1000</option>
      <option value="income-forecast">income-forecast — next 3 months</option>
    </select>
    <label for="acct">account_id (1..{n_accounts} shown of 4,500)</label>
    <input id="acct" type="number" value="1" min="1">
    <div id="loanfields">
      <label for="amt">loan amount</label><input id="amt" type="number" value="100000">
      <label for="dur">duration (months)</label><input id="dur" type="number" value="24">
      <label for="pay">monthly payment</label><input id="pay" type="number" value="4000">
    </div>
    <div class="actions"><button class="primary" id="go">Run model</button></div>
    <div id="err"></div>
  </div>
  <div class="panel" id="out"><div class="result-empty">Pick a model and run it.</div></div>
</div>
</section>

<section id="pipeline"><div class="sec-head"><span class="sec-num">02</span><h2>How it is built</h2></div>
<div class="panel"><p class="note">pull once → local + <code>s3://datasets/berka/raw/</code> → clean
(8 tables, counted) → three independent pipelines → MLflow run each → bundle → <code>s3://models/&lt;slug&gt;/&lt;run_id&gt;/</code>
→ KServe Standard → this page calls the live endpoint.</p>
<p class="note">Causality: every loan feature is computed strictly before that loan's date. The label
is <code>loan.status</code> ∈ {{B, D}} — a real observed outcome, so no LLM labelling was used here.</p></div>
</section>

<section id="dataset"><div class="sec-head"><span class="sec-num">03</span><h2>The data</h2></div>
<div class="grid-2">
  <div class="panel"><h3>tables</h3><table><thead><tr><th>table</th><th>rows</th><th>cols</th></tr></thead>
    <tbody>{table_rows}</tbody></table>
    <p class="note">trans: {escape(str(dataset.get('trans_range', ['',''])[0]))} → {escape(str(dataset.get('trans_range', ['',''])[1]))}</p></div>
  <div class="panel"><h3>loan.status (the label)</h3>
    <table><thead><tr><th>status</th><th>n</th></tr></thead><tbody>{status_rows}</tbody></table>
    <p class="note">B = finished unpaid, D = running in trouble → default. A/C = not default.
    Grouped CV by account_id; status is never a feature.</p></div>
</div>
<div class="panel" style="margin-top:14px"><h3>cleaning rules applied</h3>
  <table><thead><tr><th>rule</th><th>rows</th></tr></thead><tbody>{rule_rows}</tbody></table>
  <p class="note">panel={int(rows.get('monthly_panel', 0)):,} account-months ·
  loans={int(rows.get('loans_final', 0)):,} with history · accounts={int(rows.get('accounts_snapshot', 0)):,}</p></div>
</section>

<section id="models"><div class="sec-head"><span class="sec-num">04</span><h2>The three models</h2></div>
<div class="grid-3">
  {_card("1 · income forecast", "income-forecast", {
      "task": "forecast 3 months × 3 metrics", "algorithm": "LightGBM multioutput",
      "run": str(fc.get("run_id", ""))[:8], "horizon": "3 months",
      "split": "time-based, cutoff 1998-07"})}
  {_card("2 · probability of default", "pd-loan", {
      "task": "binary, calibrated", "algorithm": "LightGBM + isotonic",
      "run": str(pdm.get("run_id", ""))[:8],
      "label": "loan.status in {B,D}",
      "threshold": "from cost matrix FN=10×FP"})}
  {_card("3 · credit score", "credit-score", {
      "task": "score 1..1000", "algorithm": "PDO log-odds mapping",
      "run": str(sc.get("run_id", ""))[:8], "pdo": 40,
      "anchor": "median customer at 500", "bands": "A/B/C/D by quantile"})}
</div>

<div class="panel" style="margin-top:14px"><h3>Training runs — Kubeflow TrainJob</h3>
<table><thead><tr><th>model</th><th>TrainJob</th><th>image</th><th>runtime</th><th>status</th><th>submitted (UTC)</th></tr></thead>
<tbody>{_kf_rows(models)}</tbody></table>
<p class="note">Each model above was trained <b>inside the cluster</b> by a Kubeflow <code>TrainJob</code>
in namespace <code>ml-training</code> — never by a shell command on the host. The job pulls the cleaned
dataset from <code>s3://datasets/berka/clean/</code>, fits, and logs to MLflow; the pod is disposable,
so the model that ships is the MLflow artifact, and a retrain is a new manifest rather than a
remembered command line. <code>credit-score</code> additionally pins the PD run it scores
(<code>PD_MODEL_URI</code>), recorded as a <code>lineage</code> artifact on its run.</p></div>
</section>

<section id="metrics"><div class="sec-head"><span class="sec-num">05</span><h2>How each model is judged</h2></div>
<p class="sec-sub">Every metric on this page is here because it answers a question the others cannot,
and each carries why it was chosen. A number without a reason is not reported.</p>
<div class="panel"><table>
<thead><tr><th>metric</th><th>value</th><th>what it measures</th><th>why this model</th><th>how to read it</th></tr></thead>
<tbody>{_metric_rows("income-forecast", fc_metrics)}{_metric_rows("pd-loan", pd_metrics)}{_metric_rows("credit-score", sc_metrics)}</tbody>
</table></div>
<div class="panel" style="margin-top:14px"><h3>PD band separation</h3>
  <table><thead><tr><th>band</th><th>population</th></tr></thead><tbody>
  <tr><td>A (best 20%)</td><td>{rate('A')}</td></tr>
  <tr><td>B (20–50%)</td><td>{rate('B')}</td></tr>
  <tr><td>C (50–80%)</td><td>{rate('C')}</td></tr>
  <tr><td>D (worst 20%)</td><td>{rate('D')}</td></tr>
  </tbody></table>
  <p class="note">A score that does not separate outcomes is decoration — this table is the check.</p></div>
</section>

<section id="stack"><div class="sec-head"><span class="sec-num">06</span><h2>Server ML stack</h2></div>
<div class="panel"><table><thead><tr><th>resource</th><th>link</th><th>notes</th></tr></thead><tbody>
<tr><td>MLflow</td><td><a href="{escape(mlflow)}">{escape(mlflow)}</a></td><td>runs: income-forecast, pd-loan, credit-score</td></tr>
<tr><td>Kubeflow Trainer</td><td><code>ml-training</code> namespace, k3s in <code>ml-node</code></td><td>every model above is trained by a <code>TrainJob</code>; logs are per-JobSet</td></tr>
<tr><td>KServe</td><td><code>&lt;name&gt;-ml-serving.kserve.shuqba.co</code></td><td>serving; this page calls the three InferenceServices through the Envoy gateway</td></tr>
<tr><td>SeaweedFS S3</td><td><code>s3://datasets/berka/clean/</code>, <code>s3://models/</code></td><td>dataset inputs for the training jobs and bundles</td></tr>
<tr><td>Jupyter</td><td><a href="https://jupyter.shuqba.co">jupyter.shuqba.co</a></td><td>tokenless, Pocket ID gate</td></tr>
<tr><td>KServe endpoints</td><td><code>income-forecast{suffix}</code><br><code>pd-loan{suffix}</code><br><code>credit-score{suffix}</code></td><td>Standard mode, Envoy Gateway</td></tr>
<tr><td>Model bundles</td><td><code>s3://models/income-forecast/&lt;run_id&gt;/</code><br><code>s3://models/pd-loan/&lt;run_id&gt;/</code><br><code>s3://models/credit-score/&lt;run_id&gt;/</code></td><td>SeaweedFS, fetched at pod startup</td></tr>
<tr><td>Dataset bytes</td><td><code>s3://datasets/berka/raw/</code></td><td>8 CSVs + MANIFEST sha256</td></tr>
<tr><td>Replica</td><td>not requested</td><td>R2 replication is opt-in — ask for postgres/clickhouse/mysql/mongo</td></tr>
<tr><td>Edge / SSO</td><td><a href="https://id.shuqba.co">id.shuqba.co</a></td><td>Pocket ID; this page is tailnet-only</td></tr>
</tbody></table></div>
</section>

<section id="limits"><div class="sec-head"><span class="sec-num">07</span><h2>What this is not</h2></div>
<div class="honest"><h3>stated, not buried</h3><ul>
<li><b>682 loans, 76 defaults.</b> The PD model is a ranking aid on a small sample; a 0.86 AUC has a wide interval.</li>
<li><b>Income is cash-in, not salary.</b> Berka has no income field, so income = credits and spending = debits + withdrawals.</li>
<li><b>The score is not a bureau score.</b> It is a PDO mapping of this dataset's PD; bands are quantiles of this population, not absolute cut-offs.</li>
<li><b>Amount is a feature, not a policy.</b> PD changes with the requested amount, but the model knows nothing about collateral, pricing or approval limits.</li>
<li><b>No LLM labels.</b> A real outcome column existed, so the optional labelling step (R7) was skipped by design.</li>
</ul></div>
</section>

<footer><span>shuqba · <code>03-berka-credit</code> · three pipelines, three endpoints</span>
<span>tailnet only · Pocket ID · no public DNS record</span></footer>
</div>
<script>
const $ = id => document.getElementById(id);
$('m').addEventListener('change', () => {{
  $('loanfields').style.display = $('m').value === 'income-forecast' ? 'none' : 'block';
}});
async function run() {{
  $('err').textContent = '';
  $('go').disabled = true; $('go').textContent = 'running…';
  const body = {{model: $('m').value, account_id: Number($('acct').value),
                 amount: Number($('amt').value), duration: Number($('dur').value),
                 payments: Number($('pay').value)}};
  try {{
    const r = await fetch('/api/predict', {{method: 'POST',
      headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(body)}});
    const d = await r.json();
    if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : JSON.stringify(d.detail));
    const p = d.prediction;
    let html = '<div class="head"><strong>' + d.model + '</strong></div>';
    if (p.score !== undefined) {{
      html += '<div class="big">' + p.score + '</div><p class="note">band ' + p.band +
              ' · PD ' + (p.pd * 100).toFixed(2) + '%</p>';
    }} else if (p.pd !== undefined) {{
      html += '<div class="big">' + (p.pd * 100).toFixed(2) + '%</div>' +
              '<p class="note">' + p.decision + ' at threshold ' + p.threshold + '</p>';
      if (p.reasons) html += '<ul class="reasons">' + p.reasons.map(x =>
        '<li><code>' + x.feature + '</code> ' + x.shap + '</li>').join('') + '</ul>';
    }} else {{
      const ms = ['income', 'spending', 'surplus'];
      html += '<table><thead><tr><th>metric</th><th>m+1</th><th>m+2</th><th>m+3</th></tr></thead><tbody>' +
        ms.map(k => '<tr><td>' + k + '</td>' + (p[k] || []).map(v => '<td class="num">' +
          (v === undefined ? '—' : v.toFixed(0)) + '</td>').join('') + '</tr>').join('') +
        '</tbody></table>';
    }}
    if (p.caveat) html += '<p class="caveat">' + p.caveat + '</p>';
    $('out').innerHTML = html;
  }} catch (e) {{
    $('err').textContent = e.message;
    $('out').innerHTML = '<div class="result-empty">no prediction</div>';
  }} finally {{ $('go').disabled = false; $('go').textContent = 'Run model'; }}
}}
$('go').addEventListener('click', run);
</script></body></html>"""
    return jinja
