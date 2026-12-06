# ml-hub

One service that renders every experiment's page. Five experiments used to mean five FastAPI apps,
five images (~810 MB), five containers, five oauth2-proxies and five Pocket ID clients — all
re-implementing the same page and drifting apart. The page is content, not software, so the software
lives here once and each experiment ships `experiments/<slug>/ui/site.json`.

```
tailnet → shuqba-edge (Caddy, forward_auth) → ml-oauth2 → ml-hub:8080
                                                            ├─ /                    index
                                                            ├─ /<slug>/             one experiment
                                                            └─ /<slug>/api/predict  → KServe
```

* **URL**: https://ml.shuqba.co (tailnet-only, Pocket ID; client `ML Hub`)
* **Legacy hostnames** (`home-credit.shuqba.co` etc.) are `301` redirects to the matching page.
* **Registry**: `experiments/*/ui/site.json`, mounted read-only at `/sites`. Rescan is mtime-based
  every 30 s — publishing is a commit, never a rebuild, restart or new container.

## Adding an experiment

1. `python hub/tools/build_sites.py <slug>` (or write `experiments/<slug>/ui/site.json` by hand).
2. `python hub/sitecheck.py experiments/<slug>/ui/site.json`.
3. Commit. The page appears; no image, container, proxy, client or Caddy edit.

That is the whole cost. Previously it was six deployment objects and a login test.

## The spec

`site.schema.json` is the contract. Shape:

```jsonc
{
  "slug": "05-home-credit-default-risk",
  "title": "...", "subtitle": "...", "published": true,
  "dataset": {"name": "...", "rows": 307511, "cols": 178, "target": "TARGET", "rate": 0.08073,
              "clean_s3": "s3://datasets/...", "files": [{"name": "...", "bytes": 0, "sha256": "..."}]},
  "models": [{
    "slug": "lightgbm-pd", "task": "classification", "algorithm": "...", "run_id": "...",
    "endpoint": {"service": "home-credit-default-risk", "namespace": "ml-serving"},
    "threshold": 0.0888, "threshold_scale": "calibrated_oof",
    "probability_key": "pd", "decision_key": "decision",
    "fields": [{"name": "AMT_CREDIT", "label": "Credit amount", "type": "number", "default": 0}],
    "base_row": {"...": "optional full feature row, merged under the form fields"},
    "metrics": [{"key": "roc_auc", "value": 0.7849, "why": "required — R5 forbids a bare dump"}],
    "policy": {"summary": "...", "items": [{"label": "decline rate", "value": "30.2 %"}]},
    "caveats": ["..."]
  }],
  "trainjobs": [{"name": "hc-repayment-v5", "namespace": "ml-training", "image": "...", "status": "Complete"}],
  "stack": {"MLflow run": "https://...", "Jupyter": "https://..."},
  "sections": [{"title": "...", "body": "<p>extra HTML</p>"}]
}
```

`base_row` exists because some models need a 41-column vector no form can ask for (Berka loans): the
spec carries one real row from the training distribution and the visible fields override it. Without
it the endpoint answers `400 missing required feature(s): [...]`.

## Failure containment

A spec that fails validation renders an **error card on that page only**, naming the problem; the
other experiments keep serving. `/_healthz` reports `{sites, errors}` and `/_reload` forces a rescan.

## Files

```
hub/app.py              registry, renderer, generic KServe proxy
hub/sitecheck.py        validation rules shared by the hub and the CLI
hub/site.schema.json    the contract
hub/tools/build_sites.py  generates site.json from each experiment's artefacts
hub/tools/smoke_all.py    scores every model on every page, from the spec's own defaults
```

## Run it

```bash
docker build -f hub/Dockerfile -t shuqba/ml-hub:latest .
docker run -d --name ml-hub --network ehabnet --restart unless-stopped \
  -e SITES_ROOT=/sites -e PREDICTOR_BASE=http://192.168.10.121 \
  -v /mnt/cache/appdata/hermes/Herms_work_repo/home-lab-ml-experiments/experiments:/sites:ro \
  shuqba/ml-hub:latest
```

Verify: `docker run --rm --network ehabnet curlimages/curl:latest -s http://ml-hub:8080/_healthz`
then `python hub/tools/smoke_all.py http://ml-hub:8080` from a container on the same network.
