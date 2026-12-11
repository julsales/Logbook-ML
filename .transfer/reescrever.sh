#!/usr/bin/env bash
# Usage: reescrever.sh <repo dir> <branch> <base ref>
# Rewrites the messages of base..branch in English, without signatures.
set -euo pipefail
cd "$1"
git -c commit.gpgsign=false filter-branch -f --msg-filter "python3 $(dirname "$0")/msgs.py" -- "$3..$2"
git log --format='%h %G? %s' "$3..$2"
