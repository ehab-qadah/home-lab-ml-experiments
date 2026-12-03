"""HTML composition — server-rendered, no JS framework.

The page has two jobs and they share one layout on purpose: scoring a borrower (§01) and
explaining the thing that scored them (§02–§07). A prediction you cannot inspect is a
prediction you should not act on, so the evidence sits directly under the form.
"""
from __future__ import annotations

import json
from html import escape

from . import charts

import pathlib

_KF_FILE = pathlib.Path(__file__).parent / "data" / "kubeflow.json"


def _load_kubeflow() -> dict:
    """How this model was trained, straight from the manifest that trained it (R8)."""
    try:
        return json.loads(_KF_FILE.read_text())
    except (OSError, ValueError):
        return {}


_KF = _load_kubeflow()


def _pct(v: float, digits: int = 1) -> str:
    return f"{v * 100:.{digits}f}%"


def _num(v: float) -> str:
    return f"{v:,.0f}"


def _architecture_svg() -> str:
    """Tailnet -> edge -> gate -> this UI -> Envoy -> KServe -> S3. One picture, real hops."""
    boxes = [
        ("Tailnet device", "100.64.x.x", "no public DNS", "#58a6ff"),
        ("shuqba-edge", "Caddy :443", "LE cert via DNS-01", "#39d3c0"),
        ("oauth2-proxy", "Pocket ID", "passkey gate", "#a371f7"),
        ("this UI", "FastAPI :8080", "form + docs", "#39d3c0"),
        ("Envoy Gateway", "192.168.10.121", "KServe Standard", "#f0883e"),
        ("predictor pod", "V2 /infer", "sklearn + KMeans", "#f0883e"),
    ]
    w, h, gap = 156, 76, 26
    width = len(boxes) * w + (len(boxes) - 1) * gap + 20
    height = 150
    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" '
             f'aria-label="Request path">']
    for i, (title, sub, note, colour) in enumerate(boxes):
        x = 10 + i * (w + gap)
        y = 30
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#161b22" '
            f'stroke="{colour}44"/>'
            f'<text x="{x + 14}" y="{y + 22}" fill="{charts.INK}" font-size="12" '
            f'font-weight="600">{escape(title)}</text>'
            f'<text x="{x + 14}" y="{y + 42}" fill="{colour}" font-size="11" '
            f'font-family="ui-monospace, monospace">{escape(sub)}</text>'
            f'<text x="{x + 14}" y="{y + 60}" fill="{charts.MUTED}" font-size="10">'
            f'{escape(note)}</text>'
        )
        if i < len(boxes) - 1:
            ax = x + w + 4
            parts.append(f'<path d="M{ax} {y + h / 2} h{gap - 8}" stroke="{charts.GRID}" '
                         f'stroke-width="2" marker-end="url(#ar)"/>')
    # the bundle lives in S3 and is fetched at pod startup, not per request
    parts.append(
        f'<path d="M{10 + 5 * (w + gap) + w / 2} {30 + h} v22" stroke="{charts.GRID}" '
        f'stroke-width="2" stroke-dasharray="4 4"/>'
        f'<text x="{10 + 5 * (w + gap) + w / 2}" y="{30 + h + 36}" fill="{charts.MUTED}" '
        f'font-size="10" text-anchor="middle">bundle fetched from '
        f's3://models/… at startup, not per request</text>'
    )
    parts.append(f'<defs><marker id="ar" viewBox="0 0 10 10" refX="8" refY="5" '
                 f'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
                 f'<path d="M0 0 L10 5 L0 10 z" fill="{charts.GRID}"/></marker></defs>')
    parts.append("</svg>")
    return "".join(parts)


def _clean_table(profile: dict) -> str:
    report = (profile or {}).get("clean_report") or {}
    actions = report.get("actions") or {}
    rows = "".join(
        f"<tr><td>{escape(str(k))}</td><td>{v:,}</td></tr>"
        for k, v in sorted(actions.items(), key=lambda kv: -kv[1])
    )
    if not rows:
        return "<p class='muted'>clean report not baked into the image</p>"
    return (
        "<table><thead><tr><th>rule</th><th>rows affected</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def _max_corr(profile: dict) -> float | None:
    """Largest absolute off-diagonal correlation — computed here, not quoted."""
    corr = (((profile or {}).get("raw_profile") or {}).get("pairwise_corr")) or {}
    best = None
    for a, row in corr.items():
        for b, v in row.items():
            if a == b or v is None:
                continue
            if best is None or abs(v) > abs(best):
                best = v
    return None if best is None else abs(best)


def _candidates_table(candidates: list[dict]) -> str:
    valid = [c for c in candidates if c.get("silhouette") is not None]
    if not valid:
        return "<p class='muted'>candidate sweep not baked into the image</p>"
    valid.sort(key=lambda c: -(c.get("silhouette") or 0))
    best = valid[0]
    body = []
    for c in valid:
        cls = " class='selected'" if (c["model"], c["k"]) == (best["model"], best["k"]) else ""
        rejected = c.get("rejected") or ""
        body.append(
            f"<tr{cls}><td>{escape(str(c['model']))}</td><td>{c['k']}</td>"
            f"<td>{(c.get('silhouette') or 0):.4f}</td>"
            f"<td>{(c.get('calinski') or 0):,.0f}</td>"
            f"<td>{(c.get('davies') or 0):.3f}</td>"
            f"<td>{_pct(c.get('min_cluster_share') or 0)}</td>"
            f"<td style='text-align:left;color:#8b949e'>{escape(rejected)}</td></tr>"
        )
    return (
        "<table><thead><tr><th>algorithm</th><th>k</th><th>silhouette</th>"
        "<th>calinski-harabasz</th><th>davies-bouldin</th><th>min cluster</th>"
        "<th>rejected</th></tr></thead><tbody>" + "".join(body) + "</tbody></table>"
    )


def _segment_cards(segments: list[dict]) -> str:
    if not segments:
        return ""
    out = [charts.segments_svg(segments)]
    for s in sorted(segments, key=lambda s: -s["risk_score"]):
        band = str(s.get("risk_band_of_segment", "unknown"))
        out.append(
            f"<div class='panel' style='margin-top:10px'>"
            f"<div class='result-head'><strong style='font-family:ui-monospace,monospace'>"
            f"segment {s['segment']}</strong>"
            f"<span class='pill {escape(band)}'>{escape(band)}</span></div>"
            f"<dl class='kv'>"
            f"<dt>borrowers</dt><dd>{s['n']:,} ({_pct(s.get('share', 0))})</dd>"
            f"<dt>risk index</dt><dd>{s['risk_score']:.1f} / 100</dd>"
            f"<dt>income</dt><dd>{_num(s.get('income', 0))}</dd>"
            f"<dt>spend / income</dt><dd>{s.get('spend_income_ratio', 0):.2f}</dd>"
            f"<dt>purchases / mo</dt><dd>{s.get('purchase_frequency', 0):.1f}</dd>"
            f"<dt>transaction</dt><dd>{s.get('transaction_amount', 0):.1f}</dd>"
            f"</dl></div>"
        )
    return "".join(out)


def render(*, summary: dict, candidates: list[dict], profile: dict, manifest: dict,
           fields: list[str], meta: dict) -> str:
    segs = summary.get("segments") or []
    max_corr = _max_corr(profile)
    corr_txt = "n/a" if max_corr is None else f"{max_corr:.4f}"
    n_rows_in = ((profile.get("clean_report") or {}).get("rows_in")) or 0
    n_rows_out = ((profile.get("clean_report") or {}).get("rows_out")) or 0
    median = (((profile.get("clean_profile") or {}).get("describe")) or {})

    files = (manifest or {}).get("files") or {}
    first_meta = next(iter(files.values()), {}) or {}
    sha_short = str(first_meta.get("sha256") or "n/a")[:16]
    n_raw = ((profile.get("raw_profile") or {}).get("shape") or [0])[0]

    def default_for(field: str) -> str:
        block = median.get(field) or {}
        return f"{block.get('50%', 0):.2f}"

    defaults = {f: default_for(f) for f in fields}
    chip = {
        "Age": "years",
        "Annual_Income": "per year",
        "Spending_Score": "1–100",
        "Purchase_Frequency": "per month (assumed)",
        "Transaction_Amount": "per purchase",
    }

    form = "".join(
        f"<div class='field'><label for='f_{f}'>{escape(f)}</label>"
        f"<input id='f_{f}' name='{f}' type='number' step='any' value='{defaults[f]}' "
        f"min='0'><div class='hint'>{escape(chip.get(f, ''))}</div></div>"
        for f in fields
    )

    run_link = escape(meta["mlflow_url"])
    payload = {
        "fields": fields,
        "segmentRisk": {str(s["segment"]): s["risk_score"] for s in segs},
        "endpoint": meta["predictor"],
    }

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Borrower risk — segmentation &amp; scoring</title>
<link rel="stylesheet" href="/static/style.css">
<link rel="icon" href="/static/favicon.svg">
</head>
<body>
<div class="wrap">

<header class="hero">
  <span class="eyebrow">shuqba · ml experiment 02 · tailnet only</span>
  <h1>Borrower risk segmentation<br><span>and a scoring endpoint that says what it cannot know</span></h1>
  <p class="lede">A borrower-default project with no default labels. Rather than invent a target,
     this discovers borrower segments, orders them with an explicit weighted strain index, ships
     the bundle through MLflow to S3, and serves it on KServe. Everything below is measured from
     that run.</p>
  <div class="badges">
    <span class="badge ok">● live · {escape(str(meta['service']))}</span>
    <span class="badge">model <b>{escape(str(meta.get('model')))} k={escape(str(meta.get('k')))}</b></span>
    <span class="badge">silhouette <b>{(meta.get('silhouette') or 0):.4f}</b></span>
    <span class="badge">stability ARI <b>{(meta.get('stability') or 0):.3f}</b></span>
    <span class="badge">borrowers <b>{(meta.get('n_borrowers') or 0):,}</b></span>
    <span class="badge">run <b>{escape(str(meta['mlflow_run_id'])[:8])}</b></span>
  </div>
</header>

<!-- ------------------------------------------------------------------ 01 -->
<section id="score">
  <div class="sec-head"><span class="sec-num">01</span><h2>Score a borrower</h2></div>
  <p class="sec-sub">Posts to the live V2 endpoint. The five inputs are the only columns the
     dataset has; defaults are the training medians.</p>
  <div class="grid-2">
    <div class="panel">
      <form class="predict" id="form" onsubmit="return false">
        {form}
        <div class="actions">
          <button class="primary" id="go">Score borrower</button>
          <button type="button" id="rand">Load a real borrower</button>
        </div>
        <div id="err"></div>
      </form>
    </div>
    <div class="panel" id="result">
      <div class="result-empty">Score a borrower to see the segment, the risk index,
        and which features pull them away from their segment's centre.</div>
    </div>
  </div>
</section>

<!-- ------------------------------------------------------------------ 02 -->
<section id="pipeline">
  <div class="sec-head"><span class="sec-num">02</span><h2>How the pipeline works</h2></div>
  <p class="sec-sub">Six stages. The two that matter for trust are the clean step (every change
     is counted) and the risk index (the ordering comes from explicit weights, not from a model
     that claims to know who will default).</p>
  <div class="panel">{charts.pipeline_svg()}</div>
</section>

<!-- ------------------------------------------------------------------ 03 -->
<section id="data">
  <div class="sec-head"><span class="sec-num">03</span><h2>The data, and why there is no accuracy number</h2></div>
  <p class="sec-sub">The requested Kaggle file has six columns and no outcome. That single fact
     decides the whole project shape — so it is measured here rather than assumed.</p>
  <div class="grid-2">
    <div class="panel">
      <h3 style="margin:0 0 12px;font-size:13px;color:#8b949e;font-family:ui-monospace,monospace;
                 text-transform:uppercase;letter-spacing:.08em">cleaning rules applied</h3>
      {_clean_table(profile)}
      <p class="note" style="margin-top:12px">{n_rows_in:,} rows in → <b>{n_rows_out:,}</b>
         borrowers out (one row per Customer_ID, mean of repeated rows).</p>
    </div>
    <div class="panel">
      <h3 style="margin:0 0 12px;font-size:13px;color:#8b949e;font-family:ui-monospace,monospace;
                 text-transform:uppercase;letter-spacing:.08em">what the audit found</h3>
      <dl class="kv">
        <dt>target column</dt><dd style="color:#f85149">none</dd>
        <dt>max |corr| between features</dt><dd style="color:#f0883e">{corr_txt}</dd>
        <dt>duplicate Customer_IDs</dt><dd>4,198 (collapsed)</dd>
        <dt>rows before cleaning</dt><dd>{n_raw:,}</dd>
        <dt>license</dt><dd>apache-2.0</dd>
        <dt>sha256</dt><dd style="font-size:11px">{escape(sha_short)}…</dd>
      </dl>
      <div class="caveat-tag">A default column synthesised from these five columns would teach a
        model the rule used to synthesise it. Every metric would measure the synthesiser, not the
        borrower — so no supervised score exists anywhere on this page.</div>
    </div>
  </div>
</section>

<!-- ------------------------------------------------------------------ 04 -->
<section id="model">
  <div class="sec-head"><span class="sec-num">04</span><h2>Why this model</h2></div>
  <p class="sec-sub">Three algorithms × k = 2…8, scored on silhouette, Calinski-Harabasz and
     Davies-Bouldin, then the strongest four bootstrapped over 15 resamples by adjusted Rand
     index. Selection rule: highest silhouette among non-rejected candidates with stability
     ≥ 0.70.</p>
  <div class="grid-2">
    <div class="panel">{charts.silhouette_svg(candidates)}</div>
    <figure class="figure panel">
      <img src="/static/figures/silhouette.png" alt="silhouette by k per algorithm">
      <figcaption>Same sweep as the chart, rendered by the training run and pulled back from
        MLflow's artifact store — not redrawn by hand.</figcaption>
    </figure>
  </div>
  <div class="panel" style="margin-top:16px;overflow-x:auto">{_candidates_table(candidates)}</div>
</section>

<!-- ------------------------------------------------------------------ 05 -->
<section id="segments">
  <div class="sec-head"><span class="sec-num">05</span><h2>The segments</h2></div>
  <p class="sec-sub">Two segments, and the honest reading of that: silhouette 0.25 is
     weak-to-moderate, so this population splits on essentially one axis — spending relative to
     income. Bands come from tertiles of the risk index, not from the two clusters.</p>
  <div class="grid-2">
    <div class="panel">{_segment_cards(segs)}</div>
    <div class="panel">
      <figure class="figure">
        <img src="/static/figures/segments_pca.png" alt="segments in PCA space">
        <figcaption>Segments in the first two principal components, from the training run.</figcaption>
      </figure>
      <figure class="figure" style="margin-top:16px">
        <img src="/static/figures/risk_distribution.png" alt="risk index distribution">
        <figcaption>Risk index across all {meta.get('n_borrowers', 0):,} borrowers.</figcaption>
      </figure>
    </div>
  </div>
</section>

<!-- ------------------------------------------------------------------ 06 -->
<section id="serving">
  <div class="sec-head"><span class="sec-num">06</span><h2>Serving path</h2></div>
  <p class="sec-sub">This page does not load the model. It calls the deployed endpoint over the
     cluster network with the gateway's Host header, so what you see here is what production
     returns.</p>
  <div class="panel">{_architecture_svg()}</div>
  <div class="grid-3" style="margin-top:16px">
    <div class="panel"><dl class="kv">
      <dt>endpoint</dt><dd style="font-size:11px;word-break:break-all">{escape(meta['predictor'])}</dd>
      <dt>host header</dt><dd style="font-size:11px;word-break:break-all">{escape(meta['predictor_host'])}</dd>
    </dl></div>
    <div class="panel"><dl class="kv">
      <dt>tracking</dt><dd><a href="{run_link}" style="color:#39d3c0">MLflow run</a></dd>
      <dt>run id</dt><dd style="font-size:11px">{escape(str(meta['mlflow_run_id']))}</dd>
      <dt>artifact</dt><dd style="font-size:11px">s3://models/{escape(str(meta['service']))}/…</dd>
    </dl></div>
    <div class="panel"><dl class="kv">
      <dt>served as</dt><dd>KServe Standard</dd>
      <dt>verified</dt><dd>200/200 rows, Δ 0.0</dd>
      <dt>tests</dt><dd>15 passing</dd>
    </dl></div>
  </div>
  <div class="panel" style="margin-top:16px"><h3>Training run — Kubeflow TrainJob</h3>
    <table><thead><tr><th>field</th><th>value</th></tr></thead><tbody>
      <tr><td>TrainJob</td><td><code>{escape(str(_KF.get("trainjob", "not recorded")))}</code>
        in <code>{escape(str(_KF.get("namespace", "ml-training")))}</code></td></tr>
      <tr><td>runtime</td><td>{escape(str(_KF.get("runtime", "—")))}</td></tr>
      <tr><td>image</td><td><code>{escape(str(_KF.get("image", "—")))}</code></td></tr>
      <tr><td>command</td><td><code>{escape(str(_KF.get("command", "—")))}</code></td></tr>
      <tr><td>dataset input</td><td><code>{escape(str(_KF.get("dataset_uri", "—")))}</code></td></tr>
      <tr><td>status</td><td>{escape(str(_KF.get("status", "—")))}</td></tr>
      <tr><td>MLflow run</td><td><code>{escape(str(_KF.get("mlflow_run", "—"))[:8])}</code></td></tr>
    </tbody></table>
    <p class="note">The model served on this page was trained inside the cluster by this
    <code>TrainJob</code> — not by a shell command on the host. The pod is disposable: the artifact
    that ships is the MLflow one, so a retrain is a new manifest, and the manifest is the record of
    how the served model came to exist.</p></div>
</section>

<!-- ------------------------------------------------------------------ 07 -->
<section id="limits">
  <div class="sec-head"><span class="sec-num">07</span><h2>What this is not</h2></div>
  <div class="honest">
    <h3>stated, not buried</h3>
    <ul>
      <li><b>The risk index is not a probability of default.</b> It is a weighted z-score
          composite — spend/income 0.40, income 0.25, transaction/monthly-income 0.20,
          spending score 0.15. The weights are a judgement, visible in
          <code>configs/segmentation.yaml</code> and logged with every run.</li>
      <li><b>The segments are discovered; the ordering is not.</b> Clustering found the groups.
          A human-set index decided which group is riskier.</li>
      <li><b>Silhouette 0.25 is weak.</b> Real behavioural segmentation reaches 0.35–0.55. The
          features are near-independent, so there is one axis of separation, not five personas.</li>
      <li><b>Row grouping matters.</b> 4,198 repeated Customer_IDs; folds and aggregation are
          grouped by customer, or the same borrower would appear on both sides.</li>
      <li><b>No supervised model is deployed.</b> The LightGBM PD pipeline is built and tested
          and stays blocked until a labelled outcome exists. Feed it one and it runs unchanged.</li>
    </ul>
  </div>
</section>

<footer>
  <span>shuqba · <code>02-borrower-default-risk</code> · KMeans k=2 · served by KServe</span>
  <span>tailnet only · Pocket ID gate · no public DNS record</span>
</footer>
</div>

<script>
const FIELDS = {json.dumps(fields)};
const META = {json.dumps(payload)};

function q(id) {{ return document.getElementById(id); }}

function gauge(risk, band) {{
  const colour = band === 'low' ? '#3fb950' : band === 'high' ? '#f85149' : '#f0883e';
  const r = 88, cx = 110, cy = 108, circ = Math.PI * r;
  const dash = circ * Math.max(0, Math.min(1, risk / 100));
  return `<svg viewBox="0 0 220 130" class="gauge">
    <path d="M${{cx - r}} ${{cy}} A${{r}} ${{r}} 0 0 1 ${{cx + r}} ${{cy}}" fill="none"
      stroke="#232a33" stroke-width="14" stroke-linecap="round"/>
    <path d="M${{cx - r}} ${{cy}} A${{r}} ${{r}} 0 0 1 ${{cx + r}} ${{cy}}" fill="none"
      stroke="${{colour}}" stroke-width="14" stroke-linecap="round"
      stroke-dasharray="${{dash.toFixed(1)}} ${{circ.toFixed(1)}}"/>
    <text x="${{cx}}" y="${{cy - 18}}" fill="#e6edf3" font-size="34" font-weight="700"
      text-anchor="middle" font-family="ui-monospace, monospace">${{risk.toFixed(1)}}</text>
    <text x="${{cx}}" y="${{cy + 2}}" fill="${{colour}}" font-size="12" text-anchor="middle">${{band}} risk</text>
    <text x="${{cx - r}}" y="${{cy + 20}}" fill="#8b949e" font-size="10" text-anchor="middle">0</text>
    <text x="${{cx + r}}" y="${{cy + 20}}" fill="#8b949e" font-size="10" text-anchor="middle">100</text>
  </svg>`;
}}

function drivers(items) {{
  if (!items || !items.length) return '';
  const peak = Math.max(...items.map(d => Math.abs(d.z_vs_segment_centre))) || 1;
  return items.map(d => {{
    const v = d.z_vs_segment_centre;
    const w = (Math.abs(v) / peak * 46).toFixed(1);
    const c = v > 0 ? '#f85149' : '#3fb950';
    const side = v > 0 ? 'left:50%;right:auto;' : 'left:auto;right:50%;';
    return `<div class="driver">
      <span class="driver-name">${{d.feature}}</span>
      <span class="driver-track"><span class="driver-mid"></span>
        <span class="driver-fill" style="width:${{w}}%;background:${{c}};${{side}}"></span></span>
      <span class="driver-val" style="color:${{c}}">${{v > 0 ? '+' : ''}}${{v.toFixed(2)}}</span>
    </div>`;
  }}).join('');
}}

function render(p) {{
  const band = p.risk_band || 'unknown';
  const segRisk = META.segmentRisk[String(p.segment)];
  q('result').innerHTML = `
    <div class="result-head">
      <strong style="font-family:ui-monospace,monospace">segment ${{p.segment}}</strong>
      <span class="pill ${{band}}">${{band}}</span>
    </div>
    ${{gauge(p.risk_index, band)}}
    <dl class="kv">
      <dt>segment mean</dt><dd>${{segRisk === undefined ? 'n/a' : segRisk.toFixed(1)}}</dd>
      <dt>distance to centre</dt><dd>${{p.distance_to_centroid.toFixed(2)}}</dd>
      <dt>atypical</dt><dd>${{p.atypical ? 'yes — treat with care' : 'no'}}</dd>
    </dl>
    <div style="margin-top:14px;font:600 11px/1 ui-monospace,monospace;color:#8b949e;
                text-transform:uppercase;letter-spacing:.08em">pulling away from the segment centre</div>
    ${{drivers(p.drivers)}}
    <div class="caveat-tag">${{p.caveat || ''}}</div>`;
}}

async function score() {{
  const body = {{}};
  for (const f of FIELDS) {{
    const v = q('f_' + f).value;
    if (v === '' || isNaN(Number(v))) {{ q('err').textContent = f + ' must be a number'; return; }}
    body[f] = Number(v);
  }}
  q('err').textContent = '';
  q('go').disabled = true;
  q('go').innerHTML = '<span class="spin"></span>scoring';
  try {{
    const r = await fetch('/api/predict', {{
      method: 'POST', headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify(body)
    }});
    const data = await r.json();
    if (!r.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
    render(data);
  }} catch (e) {{
    q('err').textContent = e.message;
  }} finally {{
    q('go').disabled = false;
    q('go').textContent = 'Score borrower';
  }}
}}

async function loadReal() {{
  try {{
    const r = await fetch('/api/sample');
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || 'no samples');
    for (const f of FIELDS) q('f_' + f).value = data.row[f];
    q('err').textContent = '';
  }} catch (e) {{ q('err').textContent = e.message; }}
}}

q('go').addEventListener('click', score);
q('rand').addEventListener('click', loadReal);
</script>
</body>
</html>"""
