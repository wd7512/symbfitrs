#!/usr/bin/env bash
# gate-ledger.sh checkout DIR | append DIR SUMMARY PR HEAD_SHA
# The ledger is ledger.jsonl on the orphan branch gate-ledger (PLAN_0_3_0.md §6.3).
set -euo pipefail
action=$1
dir=$2

checkout() {
    rm -rf "$dir"
    git worktree prune
    if git fetch --quiet origin gate-ledger 2>/dev/null; then
        git worktree add --quiet --detach "$dir" FETCH_HEAD
    else
        git worktree add --quiet --orphan -b gate-ledger-local "$dir"
    fi
}

case $action in
checkout)
    checkout
    ;;
append)
    summary=$3 pr=$4 head=$5
    for attempt in 1 2 3 4 5; do
        checkout
        uv run --no-sync python -m bench.gate.ledger append --ledger "$dir/ledger.jsonl" \
            --summary "$summary" --pr "$pr" --head-sha "$head"
        git -C "$dir" add ledger.jsonl
        git -C "$dir" -c user.name="gate-v2" -c user.email="gate-v2@users.noreply.github.com" \
            commit --quiet -m "Gate v2 decision for ${pr:-dispatch} at ${head:0:12}"
        if git -C "$dir" push --quiet origin HEAD:refs/heads/gate-ledger; then
            exit 0
        fi
        sleep $((attempt * 3))
    done
    echo "could not append to the gate ledger" >&2
    exit 1
    ;;
*)
    echo "usage: gate-ledger.sh checkout DIR | append DIR SUMMARY PR HEAD_SHA" >&2
    exit 2
    ;;
esac
