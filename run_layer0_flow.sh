#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--dry-run" ) ]]; then
    printf 'Usage: %s [--dry-run]\n' "${0##*/}" >&2
    exit 2
fi

for stage in verify layer0-smoke layer0; do
    printf '\n=== %s ===\n' "$stage"
    if bash run_followup.sh "$stage" "$@"; then
        if [[ $# -eq 0 ]]; then
            printf 'Completed %s\n' "$stage"
        fi
    else
        status=$?
        printf '%s failed (exit %s). Stopping.\n' "$stage" "$status" >&2
        exit "$status"
    fi
done
