#!/usr/bin/env bash
set -euo pipefail

candidate=$1
destination=$2
mkdir -p "$destination"

runs=$(gh api --method GET "repos/$GITHUB_REPOSITORY/actions/workflows/ci.yml/runs" \
    -f head_sha="$candidate" -f event=push -f status=success \
    --jq '.workflow_runs[].id')
for id in $runs; do
    jobs=$(gh api --paginate "repos/$GITHUB_REPOSITORY/actions/runs/$id/jobs" \
        --jq '.jobs[] | select(.conclusion=="success") | .name')
    if [[ "$jobs" != *static* || "$jobs" != *"Paired tier2"* ]]; then
        continue
    fi
    gh run download "$id" --name tier2-summary --dir "$destination"
    jq -e --arg sha "$candidate" '
        .tier == "tier2" and .cand_sha == $sha and .passed == true
        and .calibration == false and .base_sha != .cand_sha
    ' "$destination/summary.json" > /dev/null
    echo "Verified static and Tier 2 checks from CI run $id on $candidate"
    exit 0
done
echo "No successful static and Tier 2 integration run for $candidate" >&2
exit 1
