"""Home Credit — repayment-capability UI.

One page that does two jobs: score a real applicant against the **live KServe endpoint**, and
document how the model was built and what it does not claim. The predict path never loads the
bundle locally, so the demo cannot drift from what is deployed.

    GET  /                page: form + dataset audit + metrics + TrainJob provenance
    GET  /api/sample      a real applicant (14 application-time fields + recorded outcome)
    POST /api/predict     {row: {...}, actual: 0|1|null} -> KServe V2 /infer
    GET  /api/summary     the baked JSON every number on the page comes from
    GET  /healthz         liveness, no upstream call

Env only, no secrets:
    PREDICTOR_BASE   default http://192.168.10.121
    PREDICTOR_HOST   default home-credit-default-risk-ml-serving.kserve.shuqba.co
"""
from __future__ import annotations

import json
import logging
import os
import random
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("hc-ui")

HERE = Path(__file__).resolve().parent
SUMMARY = json.loads((HERE / "data" / "summary.json").read_text())
SAMPLES = json.loads((HERE / "data" / "samples.json").read_text())
BASE = os.environ.get("PREDICTOR_BASE", "http://192.168.10.121").rstrip("/")
HOST = os.environ.get("PREDICTOR_HOST", "home-credit-default-risk-ml-serving.kserve.shuqba.co")
MODEL = os.environ.get("SERVICE_NAME", "home-credit-default-risk")

app = FastAPI(title="home-credit-ui", version="1.0")


# --------------------------------------------------------------------------- upstream
def infer(row: dict) -> dict:
    body = json.dumps({"inputs": [{"name": "rows", "shape": [1], "datatype": "BYTES",
                                   "data": [json.dumps(row)]}]}).encode()
    req = urllib.request.Request(
        f"{BASE}/v2/models/{MODEL}/infer", data=body, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "curl/8.5.0", "Host": HOST},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode()[:300]
        log.warning("upstream %s: %s", exc.code, detail)
        raise HTTPException(status_code=502, detail=f"endpoint rejected the request: {detail}") from exc
    except Exception as exc:  # noqa: BLE001 — network/timeout
        log.warning("upstream unreachable: %s", exc)
        raise HTTPException(status_code=503, detail=f"endpoint unreachable: {exc}") from exc
    return json.loads(payload["outputs"][0]["data"][0])


# --------------------------------------------------------------------------- view helpers
CSS = """
:root{--bg:#0b0f14;--card:#121821;--line:#1f2a37;--ink:#e6edf3;--dim:#8b98a5;
      --ok:#3fb950;--bad:#f85149;--accent:#58a6ff;--warn:#d29922}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1060px;margin:0 auto;padding:28px 20px 80px}
h1{font-size:27px;margin:0 0 6px;letter-spacing:-.02em}
h2{font-size:14px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);
   margin:34px 0 12px;font-weight:600}
.sub{color:var(--dim);margin:0 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px}
.grid{display:grid;gap:14px}
.g2{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.g3{grid-template-columns:repeat(auto-fit,minmax(180px,1fr))}
.badge{display:inline-block;background:#16202b;border:1px solid var(--line);border-radius:999px;
       padding:3px 11px;font-size:12.5px;color:var(--dim);margin:0 6px 6px 0}
.badge b{color:var(--ink)}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--dim);font-weight:600;font-size:12.5px;text-transform:uppercase;letter-spacing:.05em}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
label{display:block;font-size:12.5px;color:var(--dim);margin:0 0 4px}
input,select{width:100%;background:#0d1319;border:1px solid var(--line);color:var(--ink);
             border-radius:8px;padding:9px 10px;font-size:14px}
input:focus,select:focus{outline:none;border-color:var(--accent)}
button{background:var(--accent);color:#04121f;border:0;border-radius:8px;padding:11px 22px;
       font-size:14.5px;font-weight:700;cursor:pointer}
button:disabled{opacity:.5;cursor:wait}
button.alt{background:#1f2a37;color:var(--ink)}
.field{margin-bottom:12px}
.verdict{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
.pd{font-size:38px;font-weight:700;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.tag{font-size:12px;font-weight:700;padding:4px 12px;border-radius:999px;letter-spacing:.05em}
.accept{background:rgba(63,185,80,.14);color:var(--ok);border:1px solid rgba(63,185,80,.4)}
.reject{background:rgba(248,81,73,.13);color:var(--bad);border:1px solid rgba(248,81,73,.4)}
.bar{position:relative;height:10px;background:#0d1319;border:1px solid var(--line);
     border-radius:999px;margin:14px 0 6px}
.bar i{position:absolute;inset:0 auto 0 0;border-radius:999px;
       background:linear-gradient(90deg,#3fb950,#d29922,#f85149)}
.tick{position:absolute;top:-4px;height:18px;width:2px;background:var(--ink);opacity:.8}
.muted{color:var(--dim);font-size:13px}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
ul{margin:8px 0 0;padding-left:18px}
li{margin:5px 0}
.warnbox{border-left:3px solid var(--warn);background:rgba(210,153,34,.07);padding:12px 16px;
         border-radius:0 8px 8px 0}
"""


def _bytes(n: int) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _metric_rows() -> str:
    p, b = SUMMARY["model"]["primary"], SUMMARY["model"]["baseline"]
    rows = [
        ("ROC-AUC", p["roc_auc"], "Probability that a random defaulter is ranked above a random "
         "repayer. Headline discrimination; 0.5 is a coin flip."),
        ("PR-AUC", p["pr_auc"], "Precision–recall area. The honest metric at an 8 % base rate: ROC "
         "flatters rare-event models, PR does not."),
        ("KS", p["ks"], "Largest gap between the cumulative default and repayment distributions — "
         "what a credit scorecard reports for a single cut-off."),
        ("Brier", p["brier"], "Mean squared error of the calibrated probability. Scores the "
         "probabilities themselves, not just their ordering."),
        ("Log loss", p["log_loss"], "Penalises confident wrong probabilities; comparable across models."),
        ("Precision", p["precision"], "Of applicants flagged risky, the share who genuinely default."),
        ("Recall", p["recall"], "Of applicants who genuinely default, the share the policy catches."),
        ("Specificity", p["specificity"], "Of applicants who repay, the share correctly accepted."),
    ]
    out = "".join(
        f"<tr><td><b>{n}</b></td><td class='num'>{v:.4f}</td><td class='muted'>{w}</td></tr>"
        for n, v, w in rows)
    out += (f"<tr><td><b>Baseline ROC-AUC</b></td><td class='num'>{b['roc_auc']:.4f}</td>"
            "<td class='muted'>Logistic regression on the same features — the number the boosted "
            "model must beat to justify its complexity.</td></tr>")
    out += (f"<tr><td><b>Baseline cost</b></td><td class='num'>{b['expected_cost']:.4f}</td>"
            "<td class='muted'>Expected cost per applicant under the same 10:1 matrix.</td></tr>")
    return out


def _file_rows() -> str:
    return "".join(
        f"<tr><td class='mono'>{f['name']}</td><td class='num'>{_bytes(f['bytes'])}</td>"
        f"<td class='mono muted'>{f['sha256']}…</td></tr>" for f in SUMMARY["dataset"]["files"])


def _field(label: str, name: str, value, options: list[str] | None = None) -> str:
    if options:
        opts = "".join(
            f"<option value=\"{o}\"{' selected' if str(value) == o else ''}>{o}</option>" for o in options)
        control = f"<select id='{name}'>{opts}</select>"
    else:
        control = f"<input id='{name}' type='number' step='any' value='{value}'>"
    return f"<div class='field'><label for='{name}'>{label}</label>{control}</div>"


def page() -> str:
    d, mo, tj, st = SUMMARY["dataset"], SUMMARY["model"], SUMMARY["trainjob"], SUMMARY["stack"]
    p = mo["primary"]
    s0 = SAMPLES[0]
    fields = "".join([
        _field("Total income", "AMT_INCOME_TOTAL", s0["AMT_INCOME_TOTAL"]),
        _field("Credit amount", "AMT_CREDIT", s0["AMT_CREDIT"]),
        _field("Annuity", "AMT_ANNUITY", s0["AMT_ANNUITY"]),
        _field("Goods price", "AMT_GOODS_PRICE", s0["AMT_GOODS_PRICE"]),
        _field("Age in days (negative)", "DAYS_BIRTH", s0["DAYS_BIRTH"]),
        _field("Employed, days (negative)", "DAYS_EMPLOYED", s0["DAYS_EMPLOYED"]),
        _field("Family members", "CNT_FAM_MEMBERS", s0["CNT_FAM_MEMBERS"]),
        _field("Children", "CNT_CHILDREN", s0["CNT_CHILDREN"]),
        _field("Gender", "CODE_GENDER", s0["CODE_GENDER"], ["F", "M"]),
        _field("Contract", "NAME_CONTRACT_TYPE", s0["NAME_CONTRACT_TYPE"],
               ["Cash loans", "Revolving loans"]),
        _field("Education", "NAME_EDUCATION_TYPE", s0["NAME_EDUCATION_TYPE"],
               ["Secondary / secondary special", "Higher education", "Incomplete higher",
                "Lower secondary", "Academic degree"]),
        _field("Family status", "NAME_FAMILY_STATUS", s0["NAME_FAMILY_STATUS"],
               ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"]),
        _field("Owns car", "FLAG_OWN_CAR", s0["FLAG_OWN_CAR"], ["Y", "N"]),
        _field("Owns realty", "FLAG_OWN_REALTY", s0["FLAG_OWN_REALTY"], ["Y", "N"]),
    ])

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Home Credit — repayment capability</title><style>{CSS}</style></head><body><div class="wrap">

<h1>Home Credit — will this applicant repay?</h1>
<p class="sub">A calibrated default probability learned from {d['rows']:,} real loan applications,
served by KServe in the k3s guest. Every number on this page is read back from the trained run.</p>
<div>
  <span class="badge">ROC-AUC <b>{p['roc_auc']:.4f}</b></span>
  <span class="badge">PR-AUC <b>{p['pr_auc']:.4f}</b></span>
  <span class="badge">Brier <b>{p['brier']:.4f}</b></span>
  <span class="badge">threshold <b>{p['threshold']:.4f}</b></span>
  <span class="badge">run <b class="mono">{mo['run_id'][:12]}</b></span>
</div>

<h2>Score an applicant</h2>
<div class="grid g2">
  <div class="card">
    <div class="grid g2">{fields}</div>
    <div style="display:flex;gap:10px;margin-top:6px;flex-wrap:wrap">
      <button id="go" onclick="run()">Score applicant</button>
      <button class="alt" onclick="pick()">Load a real applicant</button>
    </div>
    <p class="muted" style="margin:10px 0 0">Only the 14 fields a loan application actually carries
    are asked for. The other {d['cols'] - 15} columns are bureau and behavioural history that only
    exists after a credit pull; the model treats them as unknown, which is what the gradient
    booster's missing-value branch is built for.</p>
  </div>
  <div class="card" id="out">
    <p class="muted" style="margin:0">Score an applicant to see the probability, the decision at the
    shipped threshold, the fields that moved it, and — when you loaded a real one — the outcome the
    dataset records.</p>
  </div>
</div>

<h2>What this model does not claim</h2>
<div class="warnbox"><ul>
<li>At a <b>10:1</b> cost ratio it declines <b>{p['decline_rate']*100:.1f} %</b> of applicants to catch
<b>{p['recall']*100:.1f} %</b> of defaults at <b>{p['precision']*100:.1f} %</b> precision. Most flagged
applicants repay. That is the arithmetic of a rare event at this discrimination — the number a lender
must accept before deploying, not a defect.</li>
<li>The threshold is a <b>policy choice</b>, not a property of the model: it equals
cost(false negative) / (cost(false negative) + cost(false positive)) measured on calibrated
out-of-fold scores, and it moves whenever the cost matrix moves.</li>
<li>Metrics are measured on <b>{mo['evaluation']}</b> scores — never on the rows the model was fitted to.</li>
<li>The loader draws from the training distribution; an applicant genuinely outside it should be
treated as less certain than the number suggests.</li>
</ul></div>

<h2>Dataset audit</h2>
<div class="card">
<div class="grid g3" style="margin-bottom:14px">
  <div><div class="muted">Applications</div><div style="font-size:22px;font-weight:700">{d['rows']:,}</div></div>
  <div><div class="muted">Columns</div><div style="font-size:22px;font-weight:700">{d['cols']}</div></div>
  <div><div class="muted">Defaults</div><div style="font-size:22px;font-weight:700">{d['positives']:,}
    <span class="muted" style="font-size:13px">({d['rate']*100:.3f} %)</span></div></div>
  <div><div class="muted">Raw download</div><div style="font-size:22px;font-weight:700">{_bytes(d['raw_bytes'])}</div></div>
</div>
<table><thead><tr><th>Source table</th><th class="num">Size</th><th>sha256</th></tr></thead>
<tbody>{_file_rows()}</tbody></table>
<p class="muted">Pulled once at {d['pulled_at']}. Clean frames live at
<span class="mono">{d['clean_s3']}</span>, raw bytes at
<span class="mono">s3://datasets/home-credit/raw/</span>; git carries only the hashes in
<span class="mono">datasets/home-credit/MANIFEST.json</span>.</p>
</div>

<h2>Metrics — and why each is here</h2>
<div class="card"><table><thead><tr><th>Metric</th><th class="num">Value</th>
<th>Why it fits this model</th></tr></thead><tbody>{_metric_rows()}</tbody></table></div>

<h2>Decision policy</h2>
<div class="card"><div class="grid g3">
  <div><div class="muted">Threshold</div><div style="font-size:22px;font-weight:700">{p['threshold']:.4f}</div></div>
  <div><div class="muted">Decline rate</div><div style="font-size:22px;font-weight:700">{p['decline_rate']*100:.1f} %</div></div>
  <div><div class="muted">Cost / applicant</div><div style="font-size:22px;font-weight:700">{p['expected_cost']:.4f}</div></div>
  <div><div class="muted">Defaults caught</div><div style="font-size:22px;font-weight:700">{p['tp']:,}</div></div>
  <div><div class="muted">Defaults missed</div><div style="font-size:22px;font-weight:700">{p['fn']:,}</div></div>
  <div><div class="muted">False alarms</div><div style="font-size:22px;font-weight:700">{p['fp']:,}</div></div>
</div></div>

<h2>How it was trained</h2>
<div class="card"><table><tbody>
<tr><th>TrainJob</th><td class="mono">{tj['name']} <span class="muted">({tj['namespace']})</span></td></tr>
<tr><th>Image</th><td class="mono">{tj['image']}</td></tr>
<tr><th>Runtime</th><td class="mono">{tj['runtime']}</td></tr>
<tr><th>Execution</th><td>{tj['executed_by']}</td></tr>
<tr><th>MLflow run</th><td><a class="mono" href="{st['mlflow_run']}">{mo['run_id']}</a></td></tr>
<tr><th>Bundle</th><td class="mono">{mo['bundle_s3'] or 's3://models/home-credit-default-risk/<run_id>/'}</td></tr>
</tbody></table></div>

<h2>Stack</h2>
<div class="card"><ul>
<li><a href="{st['mlflow_run']}">MLflow run</a> — metrics, params, artefacts, model registry</li>
<li><a href="{st['jupyter']}">Jupyter</a> — notebook environment for this platform</li>
<li><a href="{st['kaggle']}">Kaggle competition</a> — dataset source</li>
<li>KServe <span class="mono">{st['kserve']}</span> — the endpoint this form calls</li>
</ul></div>

<script>
const S = {json.dumps(SAMPLES)};
const FIELDS = ['AMT_INCOME_TOTAL','AMT_CREDIT','AMT_ANNUITY','AMT_GOODS_PRICE','DAYS_BIRTH',
  'DAYS_EMPLOYED','CNT_FAM_MEMBERS','CNT_CHILDREN','CODE_GENDER','NAME_CONTRACT_TYPE',
  'NAME_EDUCATION_TYPE','NAME_FAMILY_STATUS','FLAG_OWN_CAR','FLAG_OWN_REALTY'];
function pick(){{
  const r = S[Math.floor(Math.random()*S.length)];
  FIELDS.forEach(k => {{ const el = document.getElementById(k); if (el) el.value = r[k]; }});
  window.__actual = r._actual_default;
}}
function run(){{
  const go = document.getElementById('go');
  go.disabled = true; go.textContent = 'Scoring…';
  const row = {{}};
  FIELDS.forEach(k => {{
    const el = document.getElementById(k); if (!el) return;
    row[k] = el.tagName === 'SELECT' ? el.value : (el.value === '' ? null : Number(el.value));
  }});
  const out = document.getElementById('out');
  fetch('/api/predict', {{method:'POST', headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify({{row: row, actual: window.__actual === undefined ? null : window.__actual}})}})
    .then(r => r.json().then(j => ({{ok: r.ok, j: j}})))
    .then(({{ok, j}}) => {{
      if (!ok) {{
        out.innerHTML = "<p class='tag reject'>Endpoint error</p><p class='muted'>" +
          (j.detail || JSON.stringify(j)) + "</p>";
      }} else {{
        const pct = (j.pd*100).toFixed(2), thr = (j.threshold*100).toFixed(2);
        const cls = j.decision === 'reject' ? 'reject' : 'accept';
        let reasons = '';
        if (j.reasons && j.reasons.length) {{
          reasons = "<table style='margin-top:12px'><thead><tr><th>Field</th>" +
            "<th class='num'>SHAP</th></tr></thead><tbody>" +
            j.reasons.map(x => "<tr><td class='mono'>" + x.feature + "</td><td class='num'>" +
              x.shap.toFixed(3) + "</td></tr>").join('') + "</tbody></table>";
        }}
        let actual = '';
        if (j.actual === 0 || j.actual === 1) {{
          const right = (j.actual === 1) === (j.decision === 'reject');
          actual = "<p class='muted' style='margin-top:12px'>Dataset outcome: <b>" +
            (j.actual ? 'defaulted' : 'repaid') + "</b> — the policy was <b>" +
            (right ? 'right' : 'wrong') + "</b> for this applicant.</p>";
        }}
        out.innerHTML = "<div class='verdict'><div class='pd'>" + pct + "%</div>" +
          "<span class='tag " + cls + "'>" + j.decision.toUpperCase() + "</span></div>" +
          "<div class='bar'><i style='width:" + Math.min(j.pd*100,100) + "%'></i>" +
          "<span class='tick' style='left:" + thr + "%'></span></div>" +
          "<p class='muted' style='margin:0'>Calibrated probability of default. The white tick is " +
          "the shipped threshold at " + thr + "%.</p>" + reasons + actual;
      }}
      go.disabled = false; go.textContent = 'Score applicant';
    }})
    .catch(e => {{
      out.innerHTML = "<p class='tag reject'>Request failed</p><p class='muted'>" + e + "</p>";
      go.disabled = false; go.textContent = 'Score applicant';
    }});
}}
</script>
</div></body></html>"""


# --------------------------------------------------------------------------- routes
@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    # HTMLResponse, not a bare str: a plain str return gets JSON-encoded and the browser shows markup.
    return HTMLResponse(page())


@app.get("/api/summary")
def summary() -> JSONResponse:
    return JSONResponse(SUMMARY)


@app.get("/api/sample")
def sample() -> JSONResponse:
    return JSONResponse(random.choice(SAMPLES))


@app.post("/api/predict")
async def predict(payload: dict) -> JSONResponse:
    row = payload.get("row") or {}
    if not isinstance(row, dict) or not row:
        raise HTTPException(status_code=400, detail="body must be {row: {...}}")
    result = infer(row)
    actual = payload.get("actual")
    if actual in (0, 1):
        result["actual"] = int(actual)
    return JSONResponse(result)


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/favicon.ico")
def favicon():
    path = HERE / "static" / "favicon.svg"
    return FileResponse(path, media_type="image/svg+xml") if path.exists() else JSONResponse(status_code=204, content=None)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
