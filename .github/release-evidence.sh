#!/usr/bin/env bash
# Promote evidence that CI cannot repeat in the release run: the candidate's push CI run passed
# its static checks (formatting, lint, tests, local gate, quick benchmarks). The speed and
# quality evidence is gate v2's pre-release run, which release-gate.yml performs itself
# (PLAN_0_3_0.md §6.9); the Tier 2 check that used to live here was removed at the cutover.
set -euo pipefail

candidate=$1

runs=$(gh api --method GET "repos/$GITHUB_REPOSITORY/actions/workflows/ci.yml/runs" \
    -f head_sha="$candidate" -f event=push -f status=success \
    --jq '.workflow_runs[].id')
for id in $runs; do
    jobs=$(gh api --paginate "repos/$GITHUB_REPOSITORY/actions/runs/$id/jobs" \
        --jq '.jobs[] | select(.conclusion=="success") | .name')
    if grep -qx static <<< "$jobs"; then
        echo "Verified static checks from CI run $id on $candidate"
        exit 0
    fi
done
echo "No successful static CI run for $candidate" >&2
exit 1
