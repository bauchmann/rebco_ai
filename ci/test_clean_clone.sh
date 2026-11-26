#!/bin/bash
# Run lint and the unit tests on a clean clone of HEAD, with the interpreter of this checkout's .venv.
# Why: a test can pass in the working tree for reasons a fresh checkout does not have: a file that exists here but
# is ignored by git (the benchmark's *.npz, 2026-11-26), or a string found in the run report only because the
# report embeds the working tree's diff (same day). GitLab sees only what is committed; so does this.
#   ci/test_clean_clone.sh            (commit first: it tests HEAD, not the working tree)
set -euo pipefail
root=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git clone -q "$root" "$tmp/clone"
cd "$tmp/clone"
"$root/.venv/bin/ruff" check src tests
PYTHONPATH="$tmp/clone/src" "$root/.venv/bin/python" -m pytest -q -p no:cacheprovider "$@"
