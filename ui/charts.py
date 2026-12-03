"""SVG chart builders — no JS, no CDN, no build step.

Every chart here renders from numbers that came out of the actual training run
(`ui/data/*.json`, exported from MLflow). Nothing is illustrative.
"""
from __future__ import annotations

from html import escape

INK = "#e6edf3"
MUTED = "#8b949e"
GRID = "#232a33"
ACCENT = "#39d3c0"
WARN = "#f0883e"
BAD = "#f85149"
GOOD = "#3fb950"
SERIES = ["#39d3c0", "#f0883e", "#a371f7", "#58a6ff"]


def _fmt(v: float, digits: int = 2) -> str:
    return f"{v:.{digits}f}"


# ------------------------------------------------------------------ pipeline diagram
def pipeline_svg() -> str:
    stages = [
        ("Kaggle CSV", "10,200 × 6", "no target column"),
        ("Clean", "6,002 borrowers", "5 named rules"),
        ("Features", "9 columns", "4 strain ratios"),
        ("Standardise", "z-score", "fitted scaler"),
        ("KMeans", "k = 2", "silhouette 0.25"),
        ("Risk index", "0–100", "weighted, documented"),
    ]
    w, box_h, gap = 150, 74, 34
    width = len(stages) * w + (len(stages) - 1) * gap + 20
    height = box_h + 74
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" '
             f'aria-label="Training pipeline" class="chart">']
    for i, (title, value, note) in enumerate(stages):
        x = 10 + i * (w + gap)
        y = 14
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{box_h}" rx="10" '
            f'fill="#161b22" stroke="{GRID}"/>'
            f'<text x="{x + 14}" y="{y + 24}" fill="{INK}" font-size="13" '
            f'font-weight="600">{escape(title)}</text>'
            f'<text x="{x + 14}" y="{y + 45}" fill="{ACCENT}" font-size="14" '
            f'font-family="ui-monospace, monospace">{escape(value)}</text>'
            f'<text x="{x + 14}" y="{y + 62}" fill="{MUTED}" font-size="11">'
            f'{escape(note)}</text>'
        )
        if i < len(stages) - 1:
            ax = x + w + 6
            parts.append(
                f'<path d="M{ax} {y + box_h / 2} h{gap - 12}" stroke="{GRID}" '
                f'stroke-width="2" marker-end="url(#arrow)"/>'
            )
    parts.append(
        f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" '
        f'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M0 0 L10 5 L0 10 z" fill="{GRID}"/></marker></defs>'
    )
    parts.append(f'<text x="10" y="{height - 12}" fill="{MUTED}" font-size="11">'
                 f'→ published to S3 → served by KServe → this page calls the live endpoint'
                 f'</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ silhouette by k
def silhouette_svg(candidates: list[dict]) -> str:
    valid = [c for c in candidates
             if c.get("rejected") is None and c.get("silhouette") is not None]
    if not valid:
        return "<p class='muted'>no candidates recorded</p>"
    ks = sorted({c["k"] for c in valid})
    vals = [c["silhouette"] for c in valid]
    lo, hi = 0.0, max(vals) * 1.15
    W, H, pad_l, pad_b, pad_t, pad_r = 560, 260, 46, 34, 16, 90
    plot_w, plot_h = W - pad_l - pad_r, H - pad_t - pad_b

    def px(k: int) -> float:
        return pad_l + (k - min(ks)) / max(max(ks) - min(ks), 1) * plot_w

    def py(v: float) -> float:
        return pad_t + plot_h - (v / hi) * plot_h

    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Silhouette by k" '
             f'class="chart">']
    for frac in (0.25, 0.5, 0.75, 1.0):
        y = py(hi * frac)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
                     f'stroke="{GRID}" stroke-dasharray="3 4"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" fill="{MUTED}" font-size="10" '
                     f'text-anchor="end">{_fmt(hi * frac)}</text>')
    for k in ks:
        parts.append(f'<text x="{px(k):.1f}" y="{H - 12}" fill="{MUTED}" font-size="11" '
                     f'text-anchor="middle">k={k}</text>')

    models = []
    for c in valid:
        if c["model"] not in models:
            models.append(c["model"])

    for i, model in enumerate(models):
        pts = sorted([c for c in valid if c["model"] == model], key=lambda c: c["k"])
        colour = SERIES[i % len(SERIES)]
        path = " ".join(f"{px(c['k']):.1f},{py(c['silhouette']):.1f}" for c in pts)
        parts.append(f'<polyline points="{path}" fill="none" stroke="{colour}" '
                     f'stroke-width="2"/>')
        for c in pts:
            parts.append(f'<circle cx="{px(c["k"]):.1f}" cy="{py(c["silhouette"]):.1f}" '
                         f'r="3.5" fill="{colour}"/>')
        ty = pad_t + 14 + i * 18
        parts.append(f'<line x1="{W - pad_r + 8}" y1="{ty}" x2="{W - pad_r + 26}" y2="{ty}" '
                     f'stroke="{colour}" stroke-width="2"/>')
        parts.append(f'<text x="{W - pad_r + 30}" y="{ty + 4}" fill="{MUTED}" '
                     f'font-size="11">{escape(model)}</text>')

    best = max(valid, key=lambda c: c["silhouette"])
    parts.append(f'<circle cx="{px(best["k"]):.1f}" cy="{py(best["silhouette"]):.1f}" '
                 f'r="8" fill="none" stroke="{ACCENT}" stroke-width="2"/>')
    parts.append(f'<text x="{px(best["k"]):.1f}" y="{py(best["silhouette"]) - 16:.1f}" '
                 f'fill="{ACCENT}" font-size="11" text-anchor="middle">selected</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ risk gauge
def gauge_svg(risk: float, band: str) -> str:
    colour = {"low": GOOD, "medium": WARN, "high": BAD}.get(band, MUTED)
    frac = max(0.0, min(1.0, risk / 100.0))
    r, cx, cy = 88, 110, 108
    circ = 3.14159 * r
    dash = circ * frac
    return (
        f'<svg viewBox="0 0 220 130" role="img" aria-label="Risk index gauge" class="gauge">'
        f'<path d="M{cx - r} {cy} A{r} {r} 0 0 1 {cx + r} {cy}" fill="none" '
        f'stroke="#232a33" stroke-width="14" stroke-linecap="round"/>'
        f'<path d="M{cx - r} {cy} A{r} {r} 0 0 1 {cx + r} {cy}" fill="none" stroke="{colour}" '
        f'stroke-width="14" stroke-linecap="round" '
        f'stroke-dasharray="{dash:.1f} {circ:.1f}"/>'
        f'<text x="{cx}" y="{cy - 18}" fill="{INK}" font-size="34" font-weight="700" '
        f'text-anchor="middle" font-family="ui-monospace, monospace">{_fmt(risk, 1)}</text>'
        f'<text x="{cx}" y="{cy + 2}" fill="{colour}" font-size="12" text-anchor="middle" '
        f'text-transform="uppercase">{escape(band)} risk</text>'
        f'<text x="{cx - r}" y="{cy + 20}" fill="{MUTED}" font-size="10" '
        f'text-anchor="middle">0</text>'
        f'<text x="{cx + r}" y="{cy + 20}" fill="{MUTED}" font-size="10" '
        f'text-anchor="middle">100</text>'
        f'</svg>'
    )


# ------------------------------------------------------------------ driver bars
def drivers_svg(drivers: list[dict]) -> str:
    if not drivers:
        return ""
    peak = max(abs(d["z_vs_segment_centre"]) for d in drivers) or 1.0
    rows = []
    for d in drivers:
        v = d["z_vs_segment_centre"]
        width = abs(v) / peak * 46
        colour = BAD if v > 0 else GOOD
        x = 50 if v < 0 else 50
        rows.append(
            f'<div class="driver">'
            f'<span class="driver-name">{escape(d["feature"])}</span>'
            f'<span class="driver-track">'
            f'<span class="driver-mid"></span>'
            f'<span class="driver-fill" style="--w:{width:.1f}%;--c:{colour};'
            f'--dir:{1 if v > 0 else -1}"></span>'
            f'</span>'
            f'<span class="driver-val" style="color:{colour}">{v:+.2f}</span>'
            f'</div>'
        )
    return "".join(rows)


# ------------------------------------------------------------------ segment bars
def segments_svg(segments: list[dict]) -> str:
    total = sum(s["n"] for s in segments) or 1
    parts = ['<div class="segstack">']
    for s in sorted(segments, key=lambda s: -s["risk_score"]):
        share = s["n"] / total * 100
        colour = {"low": GOOD, "medium": WARN, "high": BAD}.get(
            s["risk_band_of_segment"], MUTED)
        parts.append(
            f'<div class="segseg" style="flex:{share:.2f};background:{colour}22;'
            f'border-color:{colour}55">'
            f'<strong style="color:{colour}">segment {s["segment"]}</strong>'
            f'<span>{share:.1f}%</span></div>'
        )
    parts.append("</div>")
    return "".join(parts)
