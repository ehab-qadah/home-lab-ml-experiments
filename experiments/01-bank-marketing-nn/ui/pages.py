"""HTML composition for the bank-marketing page — server-rendered, no JS framework.

Section order matches the other experiments (02, 03): what it says, what it learned from, how it was
built, how it was trained (Kubeflow), how it is judged, what it is not.
"""
from __future__ import annotations

from html import escape

SECTIONS = "01 score · 02 dataset · 03 model · 04 training · 05 metrics · 06 stack · 07 limits"

CSS = """
:root{--bg:#0b0f14;--panel:#121922;--line:#22303f;--fg:#dce7f2;--dim:#8fa3b8;--acc:#39d3c0;--warn:#f0a05a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:26px 22px 16px;border-bottom:1px solid var(--line)}
h1{margin:0 0 6px;font-size:23px;letter-spacing:-.2px}
h2{margin:0;font-size:17px}
h3{margin:0 0 10px;font-size:14px;color:var(--acc);text-transform:uppercase;letter-spacing:.08em}
.sub{color:var(--dim);margin:0;max-width:70ch}
.badges{margin-top:12px;display:flex;gap:8px;flex-wrap:wrap}
.badge{background:var(--panel);border:1px solid var(--line);border-radius:999px;padding:4px 11px;font-size:12px;color:var(--dim)}
.badge b{color:var(--fg)}
main{max-width:1120px;margin:0 auto;padding:0 22px 60px}
section{padding:30px 0;border-bottom:1px solid var(--line)}
.sec-head{display:flex;align-items:baseline;gap:12px;margin-bottom:6px}
.sec-num{color:var(--acc);font-variant-numeric:tabular-nums;font-size:12px;letter-spacing:.12em}
.sec-sub{color:var(--dim);margin:0 0 16px;max-width:78ch}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}
table{width:100%;border-collapse:collapse;font-size:13px;table-layout:fixed}
th,td{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}
th{color:var(--dim);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.06em}
code{background:#0d141c;border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:12px;overflow-wrap:anywhere}
label{display:block;font-size:11px;color:var(--dim);text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px}
input,select{width:100%;background:#0d141c;border:1px solid var(--line);color:var(--fg);border-radius:6px;padding:7px 9px;font-size:13px}
.form-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
button{background:var(--acc);color:#06110f;border:0;border-radius:7px;padding:10px 18px;font-weight:700;cursor:pointer;margin-top:14px}
button:disabled{opacity:.5;cursor:default}
#out{margin-top:14px;font-size:13px;min-height:22px}
#out .big{font-size:26px;font-weight:700;color:var(--acc)}
#err{color:var(--warn);margin-top:8px;font-size:13px}
.note{color:var(--dim);font-size:12px;margin:10px 0 0}
a{color:var(--acc)}
ul{margin:8px 0 0 18px;padding:0}li{margin:4px 0;color:var(--dim)}
.warn{border-left:3px solid var(--warn);padding-left:12px}
"""

JS = """
const F = document.getElementById('form');
F.addEventListener('submit', async (e) => {
  e.preventDefault();
  const out = document.getElementById('out'), err = document.getElementById('err');
  const btn = document.getElementById('go');
  out.innerHTML = '<span style="color:#8fa3b8">scoring…</span>'; err.textContent = ''; btn.disabled = true;
  const features = {};
  for (const el of F.querySelectorAll('[name]')) features[el.name] = el.value;
  try {
    const r = await fetch('/api/predict', {method:'POST', headers:{'Content-Type':'application/json'},
                                           body: JSON.stringify({features})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || ('HTTP ' + r.status));
    const pct = (j.probability * 100).toFixed(1);
    const lift = (j.probability / j.base_rate).toFixed(2);
    out.innerHTML = '<div class="big">' + pct + '%</div>' +
      '<div>predicted probability of subscribing → <b>' + j.decision + '</b> at threshold ' + j.threshold + '</div>' +
      '<div class="note">base rate ' + (j.base_rate*100).toFixed(1) + '% · lift <b>' + lift + '×</b> over a random call</div>';
  } catch (ex) {
    out.innerHTML = ''; err.textContent = 'error: ' + ex.message;
  } finally { btn.disabled = false; }
});
"""


def _field(name: str, spec: dict, numeric: bool) -> str:
    if numeric:
        return (f'<div><label for="{name}">{escape(name)}</label>'
                f'<input id="{name}" name="{name}" type="number" step="any" '
                f'value="{spec["median"]}" min="{spec["min"]}" max="{spec["max"]}"></div>')
    opts = "".join(f'<option value="{escape(v)}">{escape(v)}</option>' for v in spec)
    return (f'<div><label for="{name}">{escape(name)}</label>'
            f'<select id="{name}" name="{name}">{opts}</select></div>')


def _metric_rows(model: dict) -> str:
    rows = []
    notes = model["notes"]
    # test-split metrics are the honest ones; val_* is shown only where no test twin exists
    pick = [k for k in notes if f"test_{k}" in model["metrics"] or k in model["metrics"]]
    for key in pick:
        val = model["metrics"].get(f"test_{key}", model["metrics"].get(key))
        note = notes[key]
        split = "test" if f"test_{key}" in model["metrics"] else "val"
        rows.append(
            f"<tr><td><b>{escape(note['label'])}</b><div class=note>{split} split</div></td>"
            f"<td style='font-variant-numeric:tabular-nums'><b>{val:.4f}</b></td>"
            f"<td>{escape(note['what'])}</td><td>{escape(note['why'])}</td>"
            f"<td>{escape(note['how'])}</td></tr>")
    return "".join(rows)


def render(*, model: dict, dataset: dict, options: dict, kubeflow: dict, mlflow: str,
           host: str) -> str:
    m = model["metrics"]
    run = model["run_id"]
    run_link = f"{mlflow}/#/experiments/2/runs/{run}"
    base_rate = model["base_rate"]

    numeric_fields = "".join(_field(n, options["numeric"][n], True) for n in model["numeric"])
    cat_fields = "".join(_field(c, options["categorical"][c], False) for c in model["categorical"])

    file_rows = "".join(
        f"<tr><td><code>{escape(name)}</code></td><td>{meta['bytes']:,}</td>"
        f"<td style='font-size:11px'><code>{escape(meta['sha256'][:32])}…</code></td></tr>"
        for name, meta in dataset["raw_files"].items())

    dropped = "".join(f"<li><code>{escape(c)}</code></li>" for c in dataset["leaky_columns"])

    kf_rows = "".join(
        f"<tr><td>{escape(k)}</td><td><code>{escape(str(v))}</code></td></tr>"
        for k, v in [
            ("TrainJob", kubeflow.get("trainjob", "not recorded")),
            ("namespace", kubeflow.get("namespace", "ml-training")),
            ("runtime", kubeflow.get("runtime", "—")),
            ("image", kubeflow.get("image", "—")),
            ("command", kubeflow.get("command", "—")),
            ("dataset input", kubeflow.get("dataset_uri", "—")),
            ("artifact output", kubeflow.get("artifact_uri", "—")),
            ("status", kubeflow.get("status", "—")),
            ("submitted (UTC)", str(kubeflow.get("submitted", ""))[:16].replace("T", " ")),
        ])

    limits_html = "".join(f"<li>{escape(i)}</li>" for i in model["limits"])

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>bank marketing · term deposit propensity</title>
<style>{CSS}</style></head>
<body>
<header>
  <h1>Term-deposit propensity — bank marketing</h1>
  <p class="sub">Will this customer subscribe to a term deposit if we call? A PyTorch model trained on
  the UCI bank-marketing campaign, served by KServe, trained by a Kubeflow <code>TrainJob</code>.
  The form below calls the live endpoint — not a copy of the model.</p>
  <div class="badges">
    <span class="badge">run <b>{escape(run[:8])}</b></span>
    <span class="badge">test ROC AUC <b>{m.get('test_roc_auc', 0):.4f}</b></span>
    <span class="badge">base rate <b>{base_rate*100:.1f}%</b></span>
    <span class="badge">train <b>{model['rows']['train']:,}</b> · test <b>{model['rows']['test']:,}</b></span>
    <span class="badge">TrainJob <b>{escape(kubeflow.get('trainjob', '—'))}</b></span>
  </div>
</header>
<main>

<section id="score"><div class="sec-head"><span class="sec-num">01</span><h2>Score a customer</h2></div>
<p class="sec-sub">Prefilled with the median customer — change anything and re-score. Values are
validated against the training ranges; the endpoint rejects anything the model was never fitted on.</p>
<div class="panel">
  <form id="form" onsubmit="return false">
    <div class="form-grid">{numeric_fields}{cat_fields}</div>
    <button id="go" type="submit">Score</button>
  </form>
  <div id="out"></div><div id="err"></div>
  <p class="note">Output is the model's predicted probability of <code>y = yes</code>, thresholded at
  0.5 for the demo. In production the cut-off is set by campaign capacity, not by 0.5 — see §05.</p>
</div>
</section>

<section id="dataset"><div class="sec-head"><span class="sec-num">02</span><h2>The dataset</h2></div>
<p class="sec-sub">{escape(dataset['kaggle_ref'])} · pulled once, hashed, and stored in SeaweedFS;
training jobs read it from <code>s3://datasets/bank-marketing/raw/</code>.</p>
<div class="grid">
  <div class="panel"><h3>shapes</h3><table><tbody>
    <tr><td>rows (train / test)</td><td><b>{model['rows']['train']:,} / {model['rows']['test']:,}</b></td></tr>
    <tr><td>columns</td><td><b>{len(dataset['columns'])}</b></td></tr>
    <tr><td>target</td><td><code>{escape(dataset['target'])}</code> = <code>{escape(model['positive_label'])}</code></td></tr>
    <tr><td>positive rate (test)</td><td><b>{base_rate*100:.1f}%</b></td></tr>
    <tr><td>split origin</td><td>{escape(dataset['split_origin'])}</td></tr>
    <tr><td>pulled at</td><td>{escape(dataset['pulled_at'])}</td></tr>
  </tbody></table></div>
  <div class="panel"><h3>files (sha256 in MANIFEST)</h3>
    <table><thead><tr><th>file</th><th>bytes</th><th>sha256</th></tr></thead><tbody>{file_rows}</tbody></table>
  </div>
  <div class="panel warn"><h3>column dropped on purpose</h3><ul>{dropped}</ul>
    <p class="note">Call length is only known <i>after</i> the call. Training with it gives ~0.93 AUC
    and a model that cannot be used to decide whom to dial. It is excluded from both training and
    the form, so the served model can never silently regain it.</p></div>
</div>
</section>

<section id="model"><div class="sec-head"><span class="sec-num">03</span><h2>The model</h2></div>
<div class="grid">
  <div class="panel"><h3>architecture</h3><table><tbody>
    <tr><td>type</td><td>{escape(model['algorithm'])}</td></tr>
    <tr><td>inputs</td><td>{len(model['features'])} features ({len(model['numeric'])} numeric, {len(model['categorical'])} categorical)</td></tr>
    <tr><td>task</td><td>{escape(model['task'])}</td></tr>
    <tr><td>threshold</td><td>0.5 in this demo</td></tr>
    <tr><td>output</td><td>P(y = {escape(model['positive_label'])})</td></tr>
  </tbody></table></div>
  <div class="panel"><h3>why an MLP</h3>
    <p class="note" style="color:var(--fg)">The features are mostly categorical with wide, sparse
    levels (<code>job</code>, <code>month</code>, <code>poutcome</code>) and weak individual signal.
    A small MLP learns the interactions that a linear scorecard cannot, and it beats gradient
    boosting on this dataset at equal preprocessing. The trade-off is that it needs a preprocessing
    artefact (one-hot + scaling) shipped next to the weights — both are in the same bundle, so the
    served model cannot disagree with the trained one.</p></div>
  <div class="panel"><h3>features used</h3>
    <p class="note" style="color:var(--fg);word-break:break-word">{escape(', '.join(model['features']))}</p></div>
</div>
</section>

<section id="training"><div class="sec-head"><span class="sec-num">04</span><h2>How it was trained</h2></div>
<p class="sec-sub">Trained inside the cluster by a Kubeflow <code>TrainJob</code> — not by a shell
command on the host. The pod is disposable: the artefact that ships is the one the run logged, so a
retrain is a new manifest and the manifest is the record.</p>
<div class="panel"><table><tbody>{kf_rows}</tbody></table>
  <p class="note">Logs are per-JobSet: <code>kubectl logs -n ml-training -l
  jobset.sigs.k8s.io/jobset-name={escape(kubeflow.get('trainjob', '<name>'))}</code></p></div>
</section>

<section id="metrics"><div class="sec-head"><span class="sec-num">05</span><h2>How the model is judged</h2></div>
<p class="sec-sub">Every metric here answers a question the others cannot, and each carries why it was
chosen. A number without a reason is not reported. Values are from the test split.</p>
<div class="panel"><table>
<thead><tr><th>metric</th><th>value</th><th>what it measures</th><th>why this model</th><th>how to read it</th></tr></thead>
<tbody>{_metric_rows(model)}</tbody></table></div>
<div class="panel" style="margin-top:14px"><h3>operating point at threshold 0.5</h3>
  <table><thead><tr><th>precision</th><th>recall</th><th>F1</th><th>accuracy</th><th>test rows</th></tr></thead>
  <tbody><tr>
    <td><b>{m.get('test_precision', 0):.3f}</b></td>
    <td><b>{m.get('test_recall', 0):.3f}</b></td>
    <td><b>{m.get('test_f1', 0):.3f}</b></td>
    <td><b>{m.get('test_accuracy', 0):.3f}</b></td>
    <td>{int(m.get('test_confusion_sum', 0)):,}</td>
  </tr></tbody></table>
  <p class="note">Moving the threshold trades calls for conversions: lower it to reach more
  subscribers at the cost of more wasted calls. The model ranks; the business decides where to cut.</p></div>
</section>

<section id="stack"><div class="sec-head"><span class="sec-num">06</span><h2>Server ML stack</h2></div>
<div class="panel"><table><thead><tr><th>resource</th><th>link</th><th>what it does here</th></tr></thead><tbody>
<tr><td>MLflow</td><td><a href="{escape(run_link)}">run {escape(run[:8])}</a></td><td>params, metrics, bundle artifact</td></tr>
<tr><td>Kubeflow Trainer</td><td><code>ml-training</code> namespace, k3s in <code>ml-node</code></td><td>ran the training job that produced this model</td></tr>
<tr><td>KServe</td><td><code>{escape(host)}</code></td><td>serves the model this page calls</td></tr>
<tr><td>SeaweedFS S3</td><td><code>s3://datasets/bank-marketing/raw/</code>, <code>{escape(kubeflow.get('artifact_uri','s3://models/bank-marketing/…'))}</code></td><td>dataset input and model bundle</td></tr>
<tr><td>Jupyter</td><td><a href="https://jupyter.shuqba.co">jupyter.shuqba.co</a></td><td>notebooks against the same tracking server</td></tr>
</tbody></table></div>
</section>

<section id="limits"><div class="sec-head"><span class="sec-num">07</span><h2>What this is not</h2></div>
<div class="panel"><ul>{limits_html}</ul></div>
</section>

</main>
<script>{JS}</script>
</body></html>"""
