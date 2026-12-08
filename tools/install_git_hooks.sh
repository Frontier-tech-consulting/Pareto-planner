#!/usr/bin/env bash
# Point this clone at the repository-tracked hooks (.githooks/), so `git push` refuses protected branches
# and commits without a ticket. Idempotent; safe to re-run.
set -euo pipefail
repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"
chmod +x .githooks/pre-push
git config core.hooksPath .githooks
echo "core.hooksPath = $(git config --get core.hooksPath)"
echo "installed: .githooks/pre-push (refuses pushes to main; requires an open ticket per commit)"
