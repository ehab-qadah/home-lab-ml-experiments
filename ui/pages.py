"""Server-rendered page: five models, one layout, and the caveats in the copy rather than a footnote."""
from __future__ import annotations

from html import escape

CSS = """
:root{--bg:#0b0f14;--panel:#121922;--line:#22303f;--fg:#dce7f2;--dim:#8fa3b8;--acc:#39d3c0;--warn:#f0a05a;--bad:#e06c75}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:26px 22px 16px;border-bottom:1px solid var(--line)}
h1{margin:0 0 6px;font-size:23px;letter-spacing:-.2px}
h2{margin:0;font-size:17px}h3{margin:0 0 10px;font-size:13px;color:var(--acc);text-transform:uppercase;letter-spacing:.08em}
.sub{color:var(--dim);margin:0;max-width:78ch}
.badges{margin-top:12px;display:flex;gap:8px;flex-wrap:wrap}
.badge{background:var(--panel);border:1px solid var(--line);border-radius:999px;padding:4px 11px;font-size:12px;color:var(--dim)}
.badge b{color:var(--fg)}
main{max-width:1180px;margin:0 auto;padding:0 22px 60px}
section{padding:30px 0;border-bottom:1px solid var(--line)}
.sec-head{display:flex;align-items:baseline;gap:12px;margin-bottom:6px}
.sec-num{color:var(--acc);font-variant-numeric:tabular-nums;font-size:12px;letter-spacing:.12em}
.sec-sub{color:var(--dim);margin:0 0 16px;max-width:80ch}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}
table{width:100%;border-collapse:collapse;font-size:13px;table-layout:fixed}
th,td{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}
th{color:var(--dim);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.06em}
code{background:#0d141c;border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:12px;overflow-wrap:anywhere}
label{display:block;font-size:11px;color:var(--dim);text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px}
input,select{width:100%;background:#0d141c;border:1px solid var(--line);color:var(--fg);border-radius:6px;padding:7px 9px;font-size:13px}
.form-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
button{background:var(--acc);color:#06110f;border:0;border-radius:7px;padding:10px 18px;font-weight:700;cursor:pointer;margin-top:14px}
#out{margin-top:14px;font-size:13px;min-height:22px}
#out .big{font-size:26px;font-weight:700;color:var(--acc)}
#err{color:var(--warn);margin-top:8px}
.note{color:var(--dim);font-size:12px;margin:10px 0 0}
a{color:var(--acc)}
ul{margin:8px 0 0 18px;padding:0}li{margin:4px 0;color:var(--dim)}
.warnbox{border-left:3px solid var(--warn);padding-left:12px}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:999px;border:1px solid var(--line);color:var(--dim);margin-left:6px}
.tag.sim{color:var(--warn);border-color:#5a4326}
"""

JS = """
const MODELS = __MODELS__;
const sel = document.getElementById('model');
const grid = document.getElementById('fields');
const out = document.getElementById('out'), err = document.getElementById('err');

function buildFields() {
  const m = MODELS[sel.value];
  grid.innerHTML = m.inputs.map(i => {
    if (i.type === 'category') {
      return `<div><label>${i.name}</label><input name="${i.name}" value="${i.value}"></div>`;
    }
    return `<div><label>${i.name}</label><input name="${i.name}" type="number" step="any" value="${i.value}"></div>`;
  }).join('');
  document.getElementById('caveat').textContent = m.caveat || '';
  out.innerHTML = ''; err.textContent = '';
}
sel.addEventListener('change', buildFields);
buildFields();

document.getElementById('form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('go');
  out.innerHTML = '<span style="color:#8fa3b8">scoring…</span>'; err.textContent = ''; btn.disabled = true;
  const features = {};
  for (const el of grid.querySelectorAll('[name]')) features[el.name] = el.value;
  try {
    const r = await fetch('/api/predict', {method:'POST', headers:{'Content-Type':'application/json'},
                                           body: JSON.stringify({model: sel.value, features})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || ('HTTP ' + r.status));
    const p = j.prediction || {};
    let head = '', body = '';
    if ('probability' in p) {
      head = (p.probability * 100).toFixed(2) + '%';
      body = 'P(fraud)' + ('action' in p ? ' → <b>' + p.action + '</b>' : (p.is_fraud ? ' → <b>flag</b>' : ' → <b>allow</b>'))
           + '<div class="note">threshold ' + (p.threshold ?? '—') + ' · expected cost ' + JSON.stringify(p.expected_cost || {}) + '</div>';
    } else if ('action' in p) {
      head = p.action; body = 'policy action<div class="note">P(fraud) ' + p.probability + ' · costs ' + JSON.stringify(p.expected_cost) + '</div>';
    } else if ('segment' in p) {
      head = p.label; body = 'segment ' + p.segment + '<div class="note">' + JSON.stringify(p.profile) + '</div>';
    } else if ('health_index' in p) {
      head = p.health_index; body = 'band <b>' + p.band + '</b><div class="note">' + JSON.stringify(p.components) + '</div>';
    } else if ('spend' in p) {
      head = p.spend.map(v => Math.round(v)).join(' / ');
      body = 'spend h1/h2/h3<div class="note">income (synthetic) ' + p.income_synthetic + ' · surplus ' + p.surplus.map(v=>Math.round(v)).join(' / ') + '</div>';
    }
    out.innerHTML = '<div class="big">' + head + '</div><div>' + body + '</div>';
  } catch (ex) {
    out.innerHTML = ''; err.textContent = 'error: ' + ex.message;
  } finally { btn.disabled = false; }
});
"""


def _metrics_rows(slug: str, m: dict, metrics: dict) -> str:
    ORDER = {
        "fraud-deep": [("test_pr_auc", "PR-AUC"), ("test_roc_auc", "ROC-AUC"),
                       ("test_precision", "precision @ thr"), ("test_recall", "recall @ thr"),
                       ("test_threshold", "threshold"), ("precision_at_100", "precision@100"),
                       ("precision_at_500", "precision@500"), ("test_cost_per_txn", "cost / txn")],
        "decision-policy": [("supervised_reward_per_txn", "supervised reward/ txn"),
                            ("bandit_reward_per_txn", "bandit reward / txn"),
                            ("always_allow_reward_per_txn", "always-allow baseline"),
                            ("bandit_ips_estimate", "bandit IPS estimate"),
                            ("supervised_pr_auc", "PR-AUC (P(fraud))")],
        "segmentation": [("k", "k"), ("silhouette", "silhouette"), ("stability_ari", "bootstrap ARI"),
                         ("calinski_harabasz", "Calinski-Harabasz"), ("davies_bouldin", "Davies-Bouldin")],
        "health-index": [("spearman_vs_credit_score", "Spearman vs credit_score"),
                         ("index_median", "median index"), ("n_clients", "clients")],
        "expense-forecast": [("h1_skill_vs_naive", "skill h1"), ("h2_skill_vs_naive", "skill h2"),
                             ("h3_skill_vs_naive", "skill h3"), ("h1_mae", "MAE h1"),
                             ("h2_mae", "MAE h2"), ("h3_mae", "MAE h3")],
    }[slug]
    out = []
    for key, label in ORDER:
        if key not in metrics:
            continue
        v = metrics[key]
        out.append(f"<tr><td>{escape(label)}</td><td><b>{v:,.4f}</b></td></tr>")
    return "".join(out)


WHY = {
    "fraud-deep": ("PR-AUC over ROC-AUC because 0.15% positives: ROC flatters a model that ignores the "
                   "minority. precision@k is what an ops queue can actually act on."),
    "decision-policy": ("Both policies are scored by realised reward per transaction against the same "
                        "simulated cost model; IPS is the off-policy estimate from logged uniform actions."),
    "segmentation": ("Silhouette for separation, bootstrap ARI for stability. A clustering that changes "
                     "on refit cannot be used to plan anything."),
    "health-index": ("Spearman against the bureau-style credit_score is the only external check available; "
                     "the index is not optimised against it, so agreement is evidence, not construction."),
    "expense-forecast": ("Skill = 1 - MAE_model / MAE_carry-forward, per horizon. A forecast that cannot beat "
                         "carrying last month forward has learned nothing."),
}


def render(*, models: dict, dataset: dict, kubeflow: dict, mlflow: str, exp_id: str) -> str:
    rules = dataset.get("rules", {})
    model_names = list(models)
    options = "".join(f'<option value="{escape(k)}">{escape(k)} — {escape(v["task"])}</option>'
                      for k, v in models.items())

    cards = "".join(
        f"""<div class="panel"><h3>{escape(slug)}</h3>
        <p class="note" style="color:var(--fg)">{escape(m['task'])}</p>
        <p class="note">run <code>{escape(str(m.get('run_id'))[:8])}</code> · kind <code>{escape(m['kind'])}</code></p>
        <p class="note warnbox">{escape(m['caveat'])}</p></div>"""
        for slug, m in models.items())

    metric_blocks = "".join(
        f"""<div class="panel" style="margin-bottom:14px"><h3>{escape(slug)}</h3>
        <table><tbody>{_metrics_rows(slug, m, m.get('metrics', {}))}</tbody></table>
        <p class="note">{escape(WHY.get(slug, ''))}</p></div>"""
        for slug, m in models.items())

    kf_rows = "".join(
        f"<tr><td><b>{escape(slug)}</b></td><td><code>{escape(str(v.get('trainjob','—')))}</code></td>"
        f"<td><code>{escape(str(v.get('image','—')))}</code></td><td>{escape(str(v.get('runtime','—')))}</td>"
        f"<td>{escape(str(v.get('status','—')))}</td><td>{escape(str(v.get('submitted',''))[:16].replace('T',' '))}</td></tr>"
        for slug, v in (kubeflow or {}).items()) or "<tr><td colspan=6>training records pending</td></tr>"

    rule_rows = "".join(f"<tr><td><code>{escape(k)}</code></td><td><b>{v:,}</b></td></tr>"
                        for k, v in rules.items())

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>transactions-fraud · five models</title><style>{CSS}</style></head>
<body>
<header>
  <h1>Card transactions — five models, one dataset</h1>
  <p class="sub">Fraud pattern recognition, a learned allow/review/block policy, behavioural
  segmentation, a financial-health composite, and a 3-month spend forecast. Every model here is
  trained by a Kubeflow <code>TrainJob</code>, served by its own KServe endpoint, and this page calls
  the live endpoint for whichever one you pick.</p>
  <div class="badges">
    <span class="badge">2,000,000 transactions</span>
    <span class="badge">fraud <b>{rules.get('fraud_rate_final', 0)*100:.3f}%</b></span>
    <span class="badge">clients <b>{rules.get('panel_clients', 0):,}</b></span>
    <span class="badge">models <b>{len(models)}</b></span>
  </div>
</header>
<main>

<section id="score"><div class="sec-head"><span class="sec-num">01</span><h2>Score a case</h2></div>
<p class="sec-sub">Pick a model, adjust the inputs, submit. Each model answers in its own shape —
probability, action, segment, index or forecast — because they answer different questions.</p>
<div class="panel">
  <label for="model">model</label>
  <select id="model">{options}</select>
  <form id="form" onsubmit="return false">
    <div class="form-grid" id="fields" style="margin-top:12px"></div>
    <button id="go" type="submit">Run</button>
  </form>
  <div id="out"></div><div id="err"></div>
  <p class="note" id="caveat"></p>
</div>
</section>

<section id="models"><div class="sec-head"><span class="sec-num">02</span><h2>The five models</h2></div>
<div class="grid">{cards}</div>
</section>

<section id="dataset"><div class="sec-head"><span class="sec-num">03</span><h2>The dataset and its audit</h2></div>
<p class="sec-sub">Pulled once, hashed, stored in SeaweedFS. Every rule below is a decision with a
count — nothing was dropped silently.</p>
<div class="panel"><table><thead><tr><th>rule</th><th>count</th></tr></thead><tbody>{rule_rows}</tbody></table>
<p class="note">{escape(str(dataset.get('notes', {})))}</p></div>
</section>

<section id="training"><div class="sec-head"><span class="sec-num">04</span><h2>How each model was trained</h2></div>
<div class="panel"><table><thead><tr><th>model</th><th>TrainJob</th><th>image</th><th>runtime</th><th>status</th><th>submitted (UTC)</th></tr></thead>
<tbody>{kf_rows}</tbody></table>
<p class="note">All five run in the cluster (<code>ml-training</code>) on data pulled from
<code>s3://datasets/transactions-fraud/raw/</code> — never a shell command on the host.</p></div>
</section>

<section id="metrics"><div class="sec-head"><span class="sec-num">05</span><h2>How each model is judged</h2></div>
<p class="sec-sub">Different model families need different evidence. Each block says which metric was
chosen and why; a number without that reason does not appear here.</p>
{metric_blocks}
</section>

<section id="stack"><div class="sec-head"><span class="sec-num">06</span><h2>Server ML stack</h2></div>
<div class="panel"><table><tbody>
<tr><td>MLflow</td><td><a href="{escape(mlflow)}">{escape(mlflow)}</a></td><td>params, metrics, bundles</td></tr>
<tr><td>Kubeflow Trainer</td><td><code>ml-training</code> · k3s in <code>ml-node</code></td><td>the five TrainJobs</td></tr>
<tr><td>KServe</td><td><code>&lt;model&gt;-ml-serving.kserve.shuqba.co</code></td><td>one InferenceService per model</td></tr>
<tr><td>SeaweedFS S3</td><td><code>s3://datasets/transactions-fraud/raw/</code></td><td>raw bytes + manifests</td></tr>
<tr><td>Jupyter</td><td><a href="https://jupyter.shuqba.co">jupyter.shuqba.co</a></td><td>notebooks on the same tracking server</td></tr>
</tbody></table></div>
</section>

<section id="limits"><div class="sec-head"><span class="sec-num">07</span><h2>What this is not</h2></div>
<div class="panel"><ul>
<li><b>Not credit underwriting.</b> The dataset has fraud labels, not repayments. The policy model is
transaction authorisation with a <b>simulated</b> cost reward.</li>
<li><b>Not a credit score.</b> The health index is a documented weighted composite (0–100).</li>
<li><b>Income is synthetic.</b> <code>yearly_income / 12</code>, flat — a demographic band, not an
observed salary flow. The spend forecast is real; the income line is arithmetic.</li>
<li><b>The cap changes nothing about the rate.</b> 2M of 8.9M rows sampled at random, so the 0.15%
fraud rate is preserved rather than inflated.</li>
</ul></div>
</section>

</main>
<script>{JS.replace("__MODELS__", __import__("json").dumps(models))}</script>
</body></html>"""
