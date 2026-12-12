#!/bin/bash
# Bring Akash's FastEvo branch into this repo as a separate checkout (git worktree), pinned to one commit.
# His code and ours rewrite the same files (evo_drop_search.py, src/prefix_cache.py, src/metrics.py), so it
# is not merged into our working copy: it lives at ~/fastevo-akash as branch akash-fastevo of this repo.
#
#   cd ~/EvoPress && bash scripts/setup_akash.sh            (optional: AK_COMMIT=<sha>, AK_DIR=<path>)
set -eo pipefail
cd "$(dirname "$0")/.."
AK_DIR=${AK_DIR:-$HOME/fastevo-akash}
AK_COMMIT=${AK_COMMIT:-3efe3f18c72d8b10f968902f9873f85160f70c46}   # fastevo branch, 2026-12-11
git remote get-url akash >/dev/null 2>&1 || git remote add akash https://github.com/akashpardeshi/fastevo.git
git fetch akash fastevo
if [ -d "$AK_DIR" ]; then
    echo "$AK_DIR already exists: $(git -C "$AK_DIR" log -1 --format='%h %s')"
else
    git worktree add -B akash-fastevo "$AK_DIR" "$AK_COMMIT"
fi
echo "Akash's code: $AK_DIR at $(git -C "$AK_DIR" log -1 --format='%h %ad %s' --date=short)"
echo "His changes vs upstream EvoPress:  git -C $AK_DIR diff --stat upstream/main -- '*.py'"
