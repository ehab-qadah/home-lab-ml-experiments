"""Render and apply one InferenceService per Berka model.

    python scripts/deploy.py --image shuqba/berka-models:latest [--dry-run]

Runs from the Hermes container: `docker` is needed only for `docker save` (done separately), and
`ssh` reaches the k3s guest. No secrets are involved — the bundles are baked into the image.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "k8s" / "inferenceservice.yaml"
MODELS = ["income-forecast", "pd-loan", "credit-score"]
NAMESPACE = "ml-serving"


def kubectl(args: list[str], ssh_target: str, ssh_key: str, stdin: str | None = None,
            timeout: int = 300) -> str:
    remote = "sudo KUBECONFIG=/etc/rancher/k3s/k3s.yaml kubectl " + " ".join(args)
    proc = subprocess.run(
        ["ssh", "-i", ssh_key, "-o", "StrictHostKeyChecking=no",
         "-o", "UserKnownHostsFile=/dev/null", ssh_target, remote],
        input=stdin, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)} failed:\n{proc.stderr.strip()[:800]}")
    return proc.stdout


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="shuqba/berka-models:latest")
    ap.add_argument("--ssh-target", default="ehab@192.168.10.121")
    ap.add_argument("--ssh-key", default="/opt/data/.ssh/ml_node_key")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    template = TEMPLATE.read_text()
    manifests = {m: template.replace("__NAME__", m).replace("__IMAGE__", args.image)
                 for m in MODELS}

    if args.dry_run:
        print(manifests[MODELS[0]])
        return 0

    ns = kubectl(["create", "namespace", NAMESPACE, "--dry-run=client", "-o", "yaml"],
                 args.ssh_target, args.ssh_key, timeout=120)
    kubectl(["apply", "-f", "-"], args.ssh_target, args.ssh_key, stdin=ns)

    for model in MODELS:
        out = kubectl(["apply", "-f", "-"], args.ssh_target, args.ssh_key, stdin=manifests[model])
        print(f"[deploy] {out.strip()}")

    for model in MODELS:
        kubectl(["wait", "--for=condition=Ready", f"inferenceservice/{model}",
                 "-n", NAMESPACE, "--timeout=420s"], args.ssh_target, args.ssh_key, timeout=460)
        url = kubectl(["get", "inferenceservice", model, "-n", NAMESPACE,
                       "-o", "jsonpath={.status.url}"], args.ssh_target, args.ssh_key, timeout=120)
        print(f"[deploy] {model} Ready -> {url.strip() or '(no url)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
