#!/usr/bin/env bash
# Refuse to start confirmatory runs unless the pre-registration is frozen (PREREGISTRATION.md, freeze rule):
#   1. PREREGISTRATION.md is committed,
#   2. its "Frozen at commit:" line names the first commit that added it,
#   3. code, configs, suites and scripts have no uncommitted or untracked changes.
set -euo pipefail
cd "$(dirname "$0")/.."
fail() { echo "NOT FROZEN: $1" >&2; exit 1; }
git rev-parse --verify -q HEAD > /dev/null || fail "the repo has no commits"
git cat-file -e HEAD:PREREGISTRATION.md 2> /dev/null || fail "PREREGISTRATION.md is not committed"
first=$(git log --diff-filter=A --format=%h -- PREREGISTRATION.md | tail -1)
grep -qE "^Frozen at commit: \`?${first}" PREREGISTRATION.md || fail "the freeze line does not name ${first} (run scripts/freeze.sh)"
git diff --quiet HEAD -- PREREGISTRATION.md PROTOCOL.md src configs suites scripts Makefile || fail "uncommitted changes in code, configs or the pre-registration"
[ -z "$(git ls-files --others --exclude-standard -- src configs suites scripts)" ] || fail "untracked files in src, configs, suites or scripts"
echo "frozen at ${first}; HEAD $(git rev-parse --short HEAD)"
