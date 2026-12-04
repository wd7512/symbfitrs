#!/usr/bin/env bash
set -euo pipefail

version=$1
response=$(mktemp)
trap 'rm -f "$response"' EXIT
status=$(curl -sSL --retry 3 --max-time 20 -o "$response" -w '%{http_code}' \
  -A 'symbfitrs release check (https://github.com/wd7512/symbfitrs)' \
  https://crates.io/api/v1/crates/symbfitrs)
case "$status" in
  200) jq -er --arg version "$version" '
    if (.versions | type) != "array" then error("missing crates.io version list")
    elif any(.versions[]; .num == $version) then "published"
    else "existing" end
  ' "$response" ;;
  404) echo initial ;;
  *) echo "unexpected crates.io response $status" >&2; exit 1 ;;
esac
