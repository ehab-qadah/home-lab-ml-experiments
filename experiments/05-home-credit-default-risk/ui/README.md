# ui — scoring page + visual project documentation

One FastAPI app, no build step, no CDN. It does two things on one page:

1. **Scores a borrower** by calling the live KServe endpoint (`/v2/models/…/infer`) — it does
   *not* load a copy of the model, so what the page shows cannot drift from what is deployed.
2. **Documents the project visually** — pipeline, dataset audit, model sweep, segment profiles,
   request path, and an explicit "what this is not" section.

```
ui/
├── app.py                  routes: /, /api/predict, /api/sample, /api/meta, /healthz
├── pages.py                HTML composition + the request-path diagram
├── charts.py               server-rendered SVG (silhouette sweep)
├── data/                   baked JSON exported from the MLflow run (no dataset bytes)
│   ├── summary.json        selected model, metrics, segment table, risk weights
│   ├── candidates.json     every (algorithm, k) candidate + bootstrap ARI
│   ├── profile.json        clean report, describe(), pairwise correlations
│   ├── manifest.json       dataset digest (sha256 of the raw file)
│   └── samples.json        24 real borrowers for the "load a real borrower" button
├── static/style.css        all styling
└── static/figures/*.png    the training run's own plots, pulled back from MLflow's store
```

## Why the numbers are baked, not fetched

The page must not depend on MLflow being reachable at view time (MLflow is behind Pocket ID and
is deliberately notebook-only). The JSON and PNGs are exported from run
`3763ea47064b4dc1ba3a956ae0a4f003` once, committed, and baked into the image. To refresh them
after a retrain, re-export from the new run and rebuild.

## Run it

```bash
docker build -f ui/Dockerfile -t shuqba/home-credit-default-risk-ui:latest .
docker run -d --name home-credit-default-risk-ui --network ehabnet --restart unless-stopped \
  -e PREDICTOR_BASE=http://192.168.10.121 \
  -e PREDICTOR_HOST=home-credit-default-risk-ml-serving.kserve.shuqba.co \
  shuqba/home-credit-default-risk-ui:latest
```

No host ports. Caddy reaches it as `home-credit-default-risk-ui:8080`; the outside world only sees
`https://home-credit-default-risk.shuqba.co` behind Pocket ID.

Env vars: `PREDICTOR_BASE`, `PREDICTOR_HOST`, `SERVICE_NAME`, `MLFLOW_RUN_ID`, `MLFLOW_URI`,
`MLFLOW_EXPERIMENT`, `PORT`.

## Two traps worth remembering

- **Returning a `str` from a FastAPI route JSON-encodes the page.** The route must declare
  `response_class=HTMLResponse` (or return `HTMLResponse(...)`); otherwise the browser gets a
  quoted HTML string in `application/json` and renders raw markup.
- **The UI image stays thin on purpose** (`fastapi`/`uvicorn`/`pydantic` only). If computation ever
  needs pandas or the bundle, that belongs in the predictor, not here.
