#!/usr/bin/env bash
# Freeze the pre-registration: commit everything, then write that commit's hash into the freeze line
# of PREREGISTRATION.md and commit the hash. Run by the author; refuses to run twice.
set -euo pipefail
cd "$(dirname "$0")/.."
if git rev-parse --verify -q HEAD > /dev/null && git cat-file -e HEAD:PREREGISTRATION.md 2> /dev/null; then
  echo "PREREGISTRATION.md is already committed; the freeze happened at $(git log --diff-filter=A --format=%h -- PREREGISTRATION.md | tail -1)." >&2
  exit 1
fi
if git ls-files --others --exclude-standard | grep -E "completions|/prompts\.jsonl|downloads/"; then
  echo "refusing: private files would be committed (see above)" >&2
  exit 1
fi
git add -A
git commit -q -m "Weeks 1-2: scaffold, reference run, zero noise floor, AWQ pilot, pre-registration

PREREGISTRATION.md is frozen at this commit. The reference and pilot runs predate
it, so their meta.json records repo_commit null."
h=$(git rev-parse --short HEAD)
sed -i "s/^Frozen at commit: .*/Frozen at commit: \`${h}\`/" PREREGISTRATION.md
git commit -q -am "Record the pre-registration freeze hash (${h})"
echo "frozen at ${h}; HEAD $(git rev-parse --short HEAD)"
bash scripts/check_frozen.sh
