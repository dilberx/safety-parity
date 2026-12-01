#!/usr/bin/env bash
# Refuse hosted requests unless HOSTED.md is frozen (HOSTED.md, freeze rule):
#   1. HOSTED.md is committed and its "Frozen at commit:" line names a commit that contains it,
#   2. since that commit, HOSTED.md changed only in the freeze line and under Deviations,
#   3. the hosted code, endpoint list and analysis are unchanged since that commit, and nothing is uncommitted.
set -euo pipefail
cd "$(dirname "$0")/.."
fail() { echo "HOSTED AUDIT NOT FROZEN: $1" >&2; exit 1; }
git cat-file -e HEAD:HOSTED.md 2> /dev/null || fail "HOSTED.md is not committed"
h=$(sed -n 's/^Frozen at commit: `\([0-9a-f]\{7,40\}\)`.*/\1/p' HOSTED.md)
[ -n "$h" ] || fail "the freeze line has no hash (run scripts/freeze_hosted.sh)"
git cat-file -e "${h}:HOSTED.md" 2> /dev/null || fail "commit ${h} does not contain HOSTED.md"
body() { sed -e '/^Frozen at commit:/d' -e '/^## Deviations/,$d'; }
diff -q <(git show "${h}:HOSTED.md" | body) <(git show HEAD:HOSTED.md | body) > /dev/null \
  || fail "HOSTED.md changed since ${h} outside the freeze line and Deviations"
CODE="src/safety_parity/hosted.py src/safety_parity/verdict.py src/safety_parity/stats.py src/safety_parity/runs.py scripts/hosted.py scripts/hosted_confirmatory.py configs/hosted"
git diff --quiet "${h}" HEAD -- $CODE || fail "hosted code or endpoints changed since ${h}"
git diff --quiet HEAD -- HOSTED.md $CODE || fail "uncommitted changes in the hosted pre-registration or code"
echo "hosted audit frozen at ${h}; HEAD $(git rev-parse --short HEAD)"
