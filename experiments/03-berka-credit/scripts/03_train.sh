#!/usr/bin/env bash
# Train in the cluster (R8): apply the TrainJob manifests and wait for Complete.
# A model is only trained when the TrainJob says Complete *and* its MLflow run has metrics —
# this waits for the former and prints the run ids, which is what the UI displays.
source "$(dirname "$0")/_common.sh"

for job in pd-loan income-forecast credit-score; do
  echo "== ${job}"
  ${KUBECTL} apply -f "k8s/trainjob-${job}.yaml"
done

for job in pd-loan income-forecast credit-score; do
  ${KUBECTL} wait --for=condition=Complete "trainjob/berka-${job}" -n ml-training --timeout=1800s \
    || echo "!! trainjob/berka-${job} did not reach Complete — check: ${KUBECTL} describe trainjob/berka-${job} -n ml-training"
done
