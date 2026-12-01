#!/usr/bin/env bash
# Freeze the hosted pre-registration: HEAD must already hold HOSTED.md and the hosted code, committed.
# Writes HEAD's hash into the freeze line of HOSTED.md and commits that line. Refuses to run twice.
set -euo pipefail
cd "$(dirname "$0")/.."
grep -q '^Frozen at commit: not yet' HOSTED.md || { echo "HOSTED.md is already frozen" >&2; exit 1; }
git cat-file -e HEAD:HOSTED.md 2> /dev/null || { echo "commit HOSTED.md first" >&2; exit 1; }
git diff --quiet HEAD || { echo "commit or stash local changes first" >&2; exit 1; }
h=$(git rev-parse --short HEAD)
sed -i "s/^Frozen at commit: .*/Frozen at commit: \`${h}\`/" HOSTED.md
git commit -q -m "Record the hosted pre-registration freeze hash (${h})" HOSTED.md
bash scripts/check_frozen_hosted.sh
