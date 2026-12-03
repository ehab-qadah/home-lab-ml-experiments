#!/usr/bin/env bash
# Build the experiment image (pull + train + serve all use it).
# Sequential on purpose: two concurrent pip builds starve this Unraid's docker daemon.
source "$(dirname "$0")/_common.sh"
take_lock
# Build context is read by the *docker CLI*, which runs inside this container — so it must be
# EXPERIMENT_DIR (/opt/data/...), not HOST_DIR (/mnt/cache/..., which only exists on the host
# and is what `-v` flags use).
docker build -t "${IMAGE}" "${EXPERIMENT_DIR}"
echo "[build] ${IMAGE}"
docker image inspect "${IMAGE}" --format '  size={{.Size}} created={{.Created}}'
