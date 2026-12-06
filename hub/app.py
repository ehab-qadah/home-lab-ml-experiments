"""ml-hub — one service, one page per experiment.

Why this exists: five experiments each carried their own FastAPI app, image, container,
oauth2-proxy and Pocket ID client, all re-implementing the same page, and drifting apart (four
different JSON shapes; one container running an untagged serving image). The page is content, not
software — so the software lives here once and each experiment ships `ui/site.json`.

    GET  /                      index of published experiments
    GET  /<slug>/               that experiment's page
    GET  /<slug>/api/site       the spec as JSON
    POST /<slug>/api/predict    {model, row, actual?} -> the live KServe endpoint
    GET  /_healthz              liveness, no upstream call
    GET  /_reload               force a registry rescan (no auth: it reads local files only)

Registry: `experiments/*/ui/site.json` under SITES_ROOT (mounted read-only from the repo). Rescan
is mtime-based, so a committed spec appears without a rebuild, restart or redeploy.

Failure containment: a bad spec renders an error card naming the problem, on its own page only.
The other experiments keep serving.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ml-hub")

SITES_ROOT = Path(os.environ.get("SITES_ROOT", "/sites"))
PREDICTOR_BASE = os.environ.get("PREDICTOR_BASE", "http://192.168.10.121").rstrip("/")
RESCAN_SECONDS = int(os.environ.get("RESCAN_SECONDS", "30"))
SLUG_RE = re.compile(r"^[0-9]{2}-[a-z0-9-]+$")

app = FastAPI(title="ml-hub", version="1.0")


# --------------------------------------------------------------------------- registry
class Registry:
    """Mtime-based scan of experiments/*/ui/site.json. No S3, no rebuild, no restart."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._sites: dict[str, dict] = {}
        self._errors: dict[str, str] = {}
        self._stamp: dict[str, float] = {}
        self._lock = threading.Lock()
        self._last = 0.0

    def get(self, slug: str) -> dict | None:
        self.refresh(force=False)
        with self._lock:
            return self._sites.get(slug)

    def error(self, slug: str) -> str | None:
        with self._lock:
            return self._errors.get(slug)

    def all(self) -> list[dict]:
        self.refresh(force=False)
        with self._lock:
            return sorted(self._sites.values(), key=lambda s: s["slug"])

    def refresh(self, force: bool = True) -> None:
        if not force and time.time() - self._last < RESCAN_SECONDS:
            return
        self._last = time.time()
        found: dict[str, dict] = {}
        errors: dict[str, str] = {}
        stamps: dict[str, float] = {}
        for path in sorted(self.root.glob("*/ui/site.json")):
            slug = path.parent.parent.name  # <slug>/ui/site.json
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if not SLUG_RE.match(slug):
                errors[slug] = f"directory name {slug!r} is not NN-<slug>"
                continue
            if self._stamp.get(slug) == mtime and slug in self._sites:
                found[slug] = self._sites[slug]
                stamps[slug] = mtime
                continue
            try:
                spec = json.loads(path.read_text())
                problems = validate(spec)
                if problems:
                    errors[slug] = "; ".join(problems[:4])
                    log.warning("spec %s rejected: %s", slug, errors[slug])
                    continue
                spec["slug"] = slug
                found[slug] = spec
                stamps[slug] = mtime
                log.info("loaded %s (%d models)", slug, len(spec["models"]))
            except Exception as exc:  # noqa: BLE001 — one bad file must not stop the scan
                errors[slug] = f"{type(exc).__name__}: {exc}"
                log.warning("spec %s unreadable: %s", slug, errors[slug])
        with self._lock:
            self._sites, self._errors, self._stamp = found, errors, stamps


from sitecheck import validate  # noqa: E402 — one shared rule set for hub and CLI


REG = Registry(SITES_ROOT)


# --------------------------------------------------------------------------- upstream
def infer(site: dict, model: dict, row: dict) -> dict:
    # Some models need a full feature vector (41 columns for the Berka loans) that no form can ask
    # for. The spec carries `base_row`: a real row from the training distribution, which the visible
    # fields override. Without it the endpoint rejects every request with a 41-name missing list.
    if model.get("base_row"):
        row = {**model["base_row"], **row}
    service = model["endpoint"]["service"]
    namespace = model["endpoint"].get("namespace", "ml-serving")
    body = json.dumps({"inputs": [{"name": "rows", "shape": [1], "datatype": "BYTES",
                                   "data": [json.dumps(row)]}]}).encode()
    req = urllib.request.Request(
        f"{PREDICTOR_BASE}/v2/models/{service}/infer", data=body, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "curl/8.5.0",
                 "Host": f"{service}-{namespace}.kserve.shuqba.co"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode()[:400]
        log.warning("%s rejected the row: %s", service, detail)
        raise HTTPException(status_code=502, detail=f"{service} rejected the request: {detail}") from exc
    except Exception as exc:  # noqa: BLE001 — network/timeout
        log.warning("%s unreachable: %s", service, exc)
        raise HTTPException(status_code=503, detail=f"{service} unreachable: {exc}") from exc
    return json.loads(payload["outputs"][0]["data"][0])


# --------------------------------------------------------------------------- rendering
CSS = """
:root{--bg:#0b0f14;--card:#131a23;--line:#1f2a37;--ink:#e6edf3;--dim:#8b98a5;
      --ok:#3fb950;--bad:#f85149;--accent:#58a6ff;--warn:#d29922}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1060px;margin:0 auto;padding:28px 20px 80px}
h1{font-size:27px;margin:0 0 6px;letter-spacing:-.02em}
h2{font-size:14px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);
   margin:34px 0 12px;font-weight:600}
.sub{color:var(--dim);margin:0 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px}
a.card{display:block;color:inherit}
a.card:hover{border-color:#2d3f56;text-decoration:none}
.grid{display:grid;gap:14px}
.g2{grid-template-columns:repeat(auto-fit,minmax(320px,1fr))}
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
.big{font-size:38px;font-weight:700;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.tag{font-size:12px;font-weight:700;padding:4px 12px;border-radius:999px;letter-spacing:.05em}
.accept{background:rgba(63,185,80,.14);color:var(--ok);border:1px solid rgba(63,185,80,.4)}
.reject{background:rgba(248,81,73,.13);color:var(--bad);border:1px solid rgba(248,81,73,.4)}
.bar{position:relative;height:10px;background:#0d1319;border:1px solid var(--line);
     border-radius:999px;margin:14px 0 6px}
.bar i{position:absolute;inset:0 auto 0 0;border-radius:999px;
       background:linear-gradient(90deg,#3fb950,#d29922,#f85149)}
.tick{position:absolute;top:-4px;height:18px;width:2px;background:var(--ink);opacity:.8}
.muted{color:var(--dim);font-size:13px}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
ul{margin:8px 0 0;padding-left:18px}li{margin:5px 0}
.warnbox{border-left:3px solid var(--warn);background:rgba(210,153,34,.07);padding:12px 16px;
         border-radius:0 8px 8px 0}
.errbox{border-left:3px solid var(--bad);background:rgba(248,81,73,.08);padding:12px 16px;
        border-radius:0 8px 8px 0}
.pill{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--dim);
      border:1px solid var(--line);border-radius:999px;padding:2px 8px;margin-left:8px}
"""


def esc(value) -> str:
    return (str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def human_bytes(n) -> str:
    if not n:
        return "—"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def human_key(key: str) -> str:
    """`test_pr_auc` is a column name, not a label. Badges read as prose."""
    text = key.replace("_", " ")
    for prefix in ("test ", "val ", "primary "):
        if text.startswith(prefix):
            text = text[len(prefix):] + " (held-out)" if prefix == "test " else text[len(prefix):]
    for acronym in ("roc auc", "pr auc", "auc", "ks", "pd", "mae", "ari", "r2"):
        text = text.replace(acronym, acronym.upper())
    return text


def fmt(value, unit: str | None = None) -> str:
    if isinstance(value, (int, float)):
        text = f"{value:,.4f}" if isinstance(value, float) else f"{value:,}"
        return f"{text}{unit or ''}"
    return esc(value) + (unit or "")


def layout(title: str, body: str, nav: str = "") -> str:  # nav kept for call sites, unused
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title><style>{CSS}</style></head><body><div class="wrap">
{body}
</div></body></html>"""


NAV = ('<p class="muted" style="margin:0 0 18px"><a href="/">← all experiments</a></p>')


def index_page(sites: list[dict], errors: dict[str, str]) -> str:
    cards = []
    for s in sites:
        if s.get("published") is False:
            continue
        models = s["models"]
        first = models[0]
        metrics = {m["key"]: m["value"] for m in first.get("metrics", [])}
        headline = next((f"{human_key(k)} <b>{fmt(v)}</b>" for k, v in metrics.items()
                         if any(t in k.lower() for t in ("auc", "silhouette", "skill", "r2", "r²"))),
                        "")
        cards.append(f"""<a class="card" href="/{esc(s['slug'])}/">
  <div style="font-size:17px;font-weight:650;margin-bottom:4px">{esc(s['title'])}</div>
  <div class="muted" style="margin-bottom:10px">{esc(s.get('subtitle', ''))}</div>
  <div><span class="badge">{len(models)} model{'s' if len(models) > 1 else ''}</span>
  {f"<span class='badge'>{(s.get('dataset') or {}).get('rows'):,} rows</span>" if (s.get('dataset') or {}).get('rows') else ''}
  {'<span class="badge">' + headline + '</span>' if headline else ''}</div>
</a>""")
    err_cards = "".join(
        f"""<div class="card"><div style="font-weight:650;margin-bottom:6px">{esc(slug)}</div>
        <div class="errbox mono">{esc(msg)}</div></div>""" for slug, msg in sorted(errors.items()))
    body = f"""<h1>ML experiments</h1>
<p class="sub">Every model on the shuqba stack, one page each. Pages render from
<span class="mono">experiments/&lt;slug&gt;/ui/site.json</span>; adding an experiment adds a card,
with no container, image or proxy to create.</p>
<div class="grid g2">{''.join(cards) or '<div class="card">nothing published yet</div>'}</div>
{f'<h2>Spec errors</h2><div class="grid g2">{err_cards}</div>' if err_cards else ''}
<p class="muted" style="margin-top:28px">Served by <span class="mono">ml-hub</span> ·
<a href="https://mlflow.shuqba.co">MLflow</a> ·
<a href="https://jupyter.shuqba.co">Jupyter</a></p>"""
    return layout("ML experiments — shuqba", body)


def site_page(spec: dict) -> str:
    d = spec["dataset"]
    models = spec["models"]
    badges = []
    for entry in (models[0].get("metrics") or [])[:3]:
        badges.append(f'<span class="badge">{esc(human_key(entry["key"]))} <b>{fmt(entry["value"])}</b></span>')
    for m in models:
        if m.get("threshold") is not None:
            badges.append(f'<span class="badge">threshold <b>{m["threshold"]:.4f}</b></span>')
            break
    badges.append(f'<span class="badge">{len(models)} model{"s" if len(models) > 1 else ""}</span>')

    # ---- predict panel: one form per model, switchable when the page has several
    selector = ""
    if len(models) > 1:
        opts = "".join(f"<option value='{i}'>{esc(m['slug'])} — {esc(m['task'])}</option>"
                       for i, m in enumerate(models))
        selector = (f"<div class='field'><label for='model-pick'>Model</label>"
                    f"<select id='model-pick' onchange='switchModel(this.value)'>{opts}</select></div>")
    forms = []
    for i, m in enumerate(models):
        fields = "".join(
            f"<div class='field'><label for='f{i}-{esc(f['name'])}'>{esc(f.get('label') or f['name'])}"
            + (f"<span class='muted'> · {esc(f['help'])}</span>" if f.get("help") else "")
            + "</label>"
            + (("<select id='f%d-%s'>" % (i, esc(f["name"])))
               + "".join(f"<option value='{esc(o)}'"
                         f"{' selected' if str(f.get('default')) == str(o) else ''}>{esc(o)}</option>"
                         for o in f["options"]) + "</select>"
               if f.get("type") == "select"
               else f"<input id='f{i}-{esc(f['name'])}' type='number' step='any' "
                    f"value='{esc(f.get('default', ''))}'>")
            + "</div>"
            for f in m["fields"])
        forms.append(
            f"<div class='model-form' id='form-{i}' style='display:{'block' if i == 0 else 'none'}'>"
            f"<div class='grid g2'>{fields}</div>"
            f"<button onclick='score({i})' id='go-{i}'>Score with {esc(m['slug'])}</button></div>")
    panel = f"{selector}{''.join(forms)}"

    # ---- models
    cards = []
    for m in models:
        metric_rows = "".join(
            f"<tr><td><b>{esc(x['key'])}</b></td><td class='num'>{fmt(x['value'], x.get('unit'))}</td>"
            f"<td class='muted'>{esc(x['why'])}</td></tr>" for x in (m.get("metrics") or []))
        base = m.get("baseline") or {}
        if base.get("metrics"):
            metric_rows += "".join(
                f"<tr><td><b>{esc(x['key'])}</b> <span class='pill'>{esc(base.get('label', 'baseline'))}</span></td>"
                f"<td class='num'>{fmt(x['value'], x.get('unit'))}</td>"
                f"<td class='muted'>{esc(x.get('why', ''))}</td></tr>" for x in base["metrics"])
        policy = m.get("policy") or {}
        policy_html = ""
        if policy.get("summary") or policy.get("items"):
            chips = "".join(
                f"<span class='badge'>{esc(it.get('label', ''))} <b>{esc(it.get('value'))}</b></span>"
                for it in (policy.get("items") or []))
            policy_html = (f"<h2>Decision policy — {esc(m['slug'])}</h2><div class='card'>"
                           f"<p style='margin-top:0'>{esc(policy.get('summary', ''))}</p><div>{chips}</div></div>")
        caveats = m.get("caveats") or []
        caveat_html = ("<ul style='margin-top:10px'>" + "".join(f"<li>{esc(c)}</li>" for c in caveats) + "</ul>"
                       if caveats else "")
        cards.append(f"""<h2>{esc(m['slug'])} <span class="pill">{esc(m['task'])}</span></h2>
<div class="card">
  <div class="grid g3" style="margin-bottom:14px">
    <div><div class="muted">Algorithm</div><div style="font-weight:650">{esc(m.get('algorithm') or '—')}</div></div>
    <div><div class="muted">Endpoint</div><div class="mono">{esc(m['endpoint']['service'])}</div></div>
    <div><div class="muted">MLflow run</div><div class="mono">{esc((m.get('run_id') or '—')[:12])}</div></div>
    <div><div class="muted">Evaluated on</div><div>{esc(m.get('evaluation', 'out_of_fold'))}</div></div>
    <div><div class="muted">Threshold</div><div>{fmt(m['threshold']) if m.get('threshold') is not None else '—'}
      {('<span class="muted">· ' + esc(m.get('threshold_scale')) + '</span>') if m.get('threshold_scale') else ''}</div></div>
  </div>
  <table><thead><tr><th>Metric</th><th class="num">Value</th><th>Why it fits this model</th></tr></thead>
  <tbody>{metric_rows}</tbody></table>
  {caveat_html}
</div>{policy_html}""")

    files = d.get("files") or []
    file_rows = "".join(
        f"<tr><td class='mono'>{esc(f['name'])}</td><td class='num'>{human_bytes(f['bytes'])}</td>"
        f"<td class='mono muted'>{esc((f.get('sha256') or '')[:16])}{'…' if f.get('sha256') else ''}</td></tr>"
        for f in files[:12])
    dataset_notes = "".join(f"<li>{esc(n)}</li>" for n in (d.get("notes") or []))

    trainjobs = spec.get("trainjobs") or []
    tj_rows = "".join(
        f"<tr><td class='mono'>{esc(t['name'])}</td><td class='mono'>{esc(t['namespace'])}</td>"
        f"<td class='mono'>{esc(t.get('image') or '—')}</td><td>{esc(t.get('status') or '—')}</td></tr>"
        for t in trainjobs)

    stack = spec.get("stack") or {}
    stack_links = "".join(f"<li><a href='{esc(url)}'>{esc(label)}</a> — <span class='mono'>{esc(url)}</span></li>"
                          for label, url in stack.items())

    extra = "".join(f"<h2>{esc(s['title'])}</h2><div class='card'>{s['body']}</div>"
                    for s in (spec.get("sections") or []))

    body = f"""{NAV}
<h1>{esc(spec['title'])}</h1>
<p class="sub">{esc(spec.get('subtitle', ''))}</p>
<div>{''.join(badges)}</div>

<h2>Score a row</h2>
<div class="grid g2">
  <div class="card">{panel}</div>
  <div class="card" id="out"><p class="muted" style="margin:0">Score a row to see the model's
  output, the decision at its shipped threshold, and the reasons it gives.</p></div>
</div>

<h2>Dataset audit</h2>
<div class="card">
  <div class="grid g3" style="margin-bottom:14px">
    <div><div class="muted">Dataset</div><div style="font-weight:650">{esc(d['name'])}</div></div>
    <div><div class="muted">Rows</div><div style="font-weight:650">{d.get('rows') or '—'}</div></div>
    <div><div class="muted">Columns</div><div style="font-weight:650">{d.get('cols') or '—'}</div></div>
    <div><div class="muted">Target</div><div style="font-weight:650">{esc(d.get('target') or '—')}</div></div>
    <div><div class="muted">Positive rate</div><div style="font-weight:650">
      {(f"{d['rate']*100:.3f} %") if d.get('rate') is not None else '—'}</div></div>
    <div><div class="muted">Raw download</div><div style="font-weight:650">{human_bytes(d.get('raw_bytes'))}</div></div>
  </div>
  {f"<table><thead><tr><th>Source table</th><th class='num'>Size</th><th>sha256</th></tr></thead><tbody>{file_rows}</tbody></table>" if file_rows else ''}
  <p class="muted">Pulled {esc(d.get('pulled_at') or '—')}. Bytes live in
    <span class="mono">{esc(d.get('clean_s3') or '—')}</span> and
    <span class="mono">{esc(d.get('raw_s3') or '—')}</span>; git carries hashes only
    (<span class="mono">{esc(d.get('manifest') or 'MANIFEST.json')}</span>).</p>
  {f"<ul>{dataset_notes}</ul>" if dataset_notes else ''}
</div>

{''.join(cards)}

{f"<h2>How it was trained</h2><div class='card'><table><thead><tr><th>TrainJob</th><th>Namespace</th><th>Image</th><th>Status</th></tr></thead><tbody>{tj_rows}</tbody></table><p class='muted'>Executed by the Kubeflow Trainer in the k3s guest — never <span class='mono'>docker run</span> on the host.</p></div>" if tj_rows else ''}

{f"<h2>Stack</h2><div class='card'><ul>{stack_links}</ul></div>" if stack_links else ''}

{extra}

<script>
const MODELS = {json.dumps([{k: m.get(k) for k in ("slug", "fields", "threshold", "probability_key",
                                                  "decision_key", "score_label")} for m in models])};
const SLUG = {json.dumps(spec["slug"])};
function switchModel(i) {{
  document.querySelectorAll('.model-form').forEach((el, j) => el.style.display = (String(j) === String(i)) ? 'block' : 'none');
}}
function buildRow(i) {{
  const row = {{}};
  MODELS[i].fields.forEach(f => {{
    const el = document.getElementById('f' + i + '-' + f.name);
    if (!el) return;
    row[f.name] = (f.type === 'select') ? el.value : (el.value === '' ? null : Number(el.value));
  }});
  return row;
}}
async function score(i) {{
  const go = document.getElementById('go-' + i);
  go.disabled = true; const label = go.textContent; go.textContent = 'Scoring…';
  const out = document.getElementById('out');
  try {{
    const r = await fetch('/' + SLUG + '/api/predict', {{
      method: 'POST', headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{model: MODELS[i].slug, row: buildRow(i)}})
    }});
    const j = await r.json();
    if (!r.ok) {{
      out.innerHTML = "<p class='tag reject'>Endpoint error</p><p class='muted'>" +
        (j.detail || JSON.stringify(j)) + "</p>";
    }} else {{
      const pk = MODELS[i].probability_key, dk = MODELS[i].decision_key;
      const prob = (pk in j) ? j[pk] : (Object.values(j).find(v => typeof v === 'number') ?? 0);
      const decision = (dk in j) ? j[dk] : (prob >= (MODELS[i].threshold ?? 0.5) ? 'reject' : 'accept');
      const pct = (prob * 100).toFixed(2);
      const thr = MODELS[i].threshold != null ? (MODELS[i].threshold * 100).toFixed(2) : null;
      let reasons = '';
      if (j.reasons && j.reasons.length) {{
        reasons = "<table style='margin-top:12px'><thead><tr><th>Field</th><th class='num'>Contribution</th></tr></thead><tbody>" +
          j.reasons.map(x => "<tr><td class='mono'>" + x.feature + "</td><td class='num'>" +
            Number(x.shap ?? x.contribution ?? 0).toFixed(3) + "</td></tr>").join('') + "</tbody></table>";
      }}
      const extra = Object.entries(j).filter(([k]) => !['pd','probability','decision','threshold','reasons'].includes(k))
        .map(([k, v]) => "<tr><td class='mono'>" + k + "</td><td class='num'>" +
          (typeof v === 'number' ? v.toFixed(4) : JSON.stringify(v)) + "</td></tr>").join('');
      out.innerHTML = "<div class='verdict'><div class='big'>" + pct + "%</div>" +
        "<span class='tag " + (String(decision).toLowerCase().includes('reject') || String(decision).toLowerCase().includes('decline') ? 'reject' : 'accept') + "'>" +
        String(decision).toUpperCase() + "</span></div>" +
        "<div class='bar'><i style='width:" + Math.min(prob * 100, 100) + "%'></i>" +
        (thr ? "<span class='tick' style='left:" + thr + "%'></span>" : "") + "</div>" +
        "<p class='muted' style='margin:0'>" + MODELS[i].score_label +
        (thr ? " · white tick = shipped threshold " + thr + "%" : "") + "</p>" +
        reasons + (extra ? "<table style='margin-top:12px'>" + extra + "</table>" : "");
    }}
  }} catch (e) {{
    out.innerHTML = "<p class='tag reject'>Request failed</p><p class='muted'>" + e + "</p>";
  }}
  go.disabled = false; go.textContent = label;
}}
</script>"""
    return layout(spec["title"], body, NAV)


def error_page(slug: str, message: str) -> str:
    body = f"""{NAV}<h1>{esc(slug)}</h1>
<div class="errbox"><div style="font-weight:650;margin-bottom:6px">This page's spec was rejected</div>
<div class="mono">{esc(message)}</div></div>
<p class="muted" style="margin-top:18px">Fix <span class="mono">experiments/{esc(slug)}/ui/site.json</span>
and it will appear without a rebuild — the hub rescans on file change. Run
<span class="mono">python hub/tools/validate_site.py experiments/{esc(slug)}/ui/site.json</span> to
see the same message locally.</p>"""
    return layout(f"{slug} — spec error", body, NAV)


# --------------------------------------------------------------------------- routes
@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(index_page(REG.all(), dict(REG._errors)))


@app.get("/_healthz")
def healthz() -> dict:
    return {"ok": True, "sites": len(REG.all()), "errors": len(REG._errors)}


@app.get("/_reload")
def reload_specs() -> dict:
    REG.refresh(force=True)
    return {"sites": sorted(REG._sites), "errors": REG._errors}


@app.get("/{slug}", response_class=HTMLResponse)
def site_redirect(slug: str) -> HTMLResponse:
    return HTMLResponse(f'<meta http-equiv="refresh" content="0;url=/{esc(slug)}/">')


@app.get("/{slug}/", response_class=HTMLResponse)
def site(slug: str) -> HTMLResponse:
    spec = REG.get(slug)
    if spec is None:
        message = REG.error(slug)
        if message:
            return HTMLResponse(error_page(slug, message), status_code=500)
        raise HTTPException(status_code=404, detail=f"no experiment {slug!r}")
    if spec.get("published") is False:
        raise HTTPException(status_code=404, detail=f"{slug} is not published")
    return HTMLResponse(site_page(spec))


@app.get("/{slug}/api/site")
def site_json(slug: str) -> JSONResponse:
    spec = REG.get(slug)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"no experiment {slug!r}")
    return JSONResponse(spec)


@app.post("/{slug}/api/predict")
async def predict(slug: str, request: Request) -> JSONResponse:
    spec = REG.get(slug)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"no experiment {slug!r}")
    payload = await request.json()
    wanted = payload.get("model") or spec["models"][0]["slug"]
    model = next((m for m in spec["models"] if m["slug"] == wanted), None)
    if model is None:
        raise HTTPException(status_code=400, detail=f"{slug} has no model {wanted!r}")
    row = payload.get("row") or {}
    if not isinstance(row, dict) or not row:
        raise HTTPException(status_code=400, detail="body must be {model: str, row: {}}")
    result = infer(spec, model, row)
    return JSONResponse(result)


if __name__ == "__main__":
    log.info("ml-hub starting: sites_root=%s predictor=%s", SITES_ROOT, PREDICTOR_BASE)
    REG.refresh(force=True)
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
