#!/usr/bin/env bash
# Shared settings. Docker paths are resolved on the *host*, so HOST_DIR is the pool path
# behind /opt/data (a bind of /mnt/cache/appdata/hermes), not the container path.
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST_DIR="${HOST_DIR:-/mnt/cache/appdata/hermes/Herms_work_repo/home-lab-ml-experiments/experiments/02-borrower-default-risk}"
IMAGE="${IMAGE:-shuqba/borrower-default:latest}"
DATASET="${DATASET:-customer-transactions}"
SERVICE="${SERVICE:-borrower-default-risk}"
CONFIG="${CONFIG:-configs/credit-default.yaml}"

VM="${VM:-ehab@192.168.10.121}"
VM_KEY="${VM_KEY:-/opt/data/cache/scratch/ml_node_key}"
KUBECTL="ssh -i ${VM_KEY} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null ${VM} sudo KUBECONFIG=/etc/rancher/k3s/k3s.yaml kubectl"

KAGGLE_DIR="${KAGGLE_DIR:-/mnt/cache/appdata/ml-platform/kaggle}"
# --env-file is read by the docker CLI inside the Hermes container -> needs the /host view.
# -v paths are resolved on the host and must NOT have it.
PLATFORM_ENV="${PLATFORM_ENV:-/host/mnt/cache/appdata/hindsight-proxy/ml-platform.env}"

# Builds on this box cannot run concurrently without starving the docker daemon, so every
# script that touches docker takes this lock.
LOCK_FILE="${LOCK_FILE:-/opt/data/cache/scratch/.ml-docker.lock}"
take_lock() {
  command -v flock >/dev/null && exec 9>"${LOCK_FILE}" && flock -w 1800 9 || true
}

# Scripts that call `python3 -m src.*` (deploy) run here.
cd "${EXPERIMENT_DIR}"
