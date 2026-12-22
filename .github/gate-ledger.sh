#!/usr/bin/env bash
# gate-ledger.sh checkout DIR | append DIR SUMMARY PR HEAD_SHA | record DIR HEAD_SHA [SUMMARY]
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

# Append one line with the given command and push, retrying if another run got there first.
push_entry() {
    local message=$1
    shift
    for attempt in 1 2 3 4 5; do
        checkout
        "$@" --ledger "$dir/ledger.jsonl"
        git -C "$dir" add ledger.jsonl
        git -C "$dir" -c user.name="gate-v2" -c user.email="gate-v2@users.noreply.github.com" \
            commit --quiet -m "$message"
        if git -C "$dir" push --quiet origin HEAD:refs/heads/gate-ledger; then
            return 0
        fi
        sleep $((attempt * 3))
    done
    echo "could not append to the gate ledger" >&2
    return 1
}

case $action in
checkout)
    checkout
    ;;
append)
    summary=$3 pr=$4 head=$5
    push_entry "Gate v2 decision for ${pr:-dispatch} at ${head:0:12}" \
        uv run --no-sync python -m bench.gate.ledger append --summary "$summary" --pr "$pr" \
        --head-sha "$head"
    ;;
record)
    head=$3
    push_entry "Speed record at ${head:0:12}" \
        python3 -m bench.gate.record append --head "$head" ${4:+--summary "$4"}
    ;;
*)
    echo "usage: gate-ledger.sh checkout | append | record DIR ..." >&2
    exit 2
    ;;
esac
