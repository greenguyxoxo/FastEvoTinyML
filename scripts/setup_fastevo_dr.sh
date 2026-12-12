#!/bin/bash
# Second checkout of Akash's FastEvo with our DR port applied (branch fastevo-dr at ~/fastevo-dr).
# His own checkout (~/fastevo-akash) stays untouched for reference. Needs scripts/setup_akash.sh first.
#
#   cd ~/EvoPress && bash scripts/setup_fastevo_dr.sh
set -eo pipefail
cd "$(dirname "$0")/.."
DR_DIR=${DR_DIR:-$HOME/fastevo-dr}
AK_COMMIT=${AK_COMMIT:-3efe3f18c72d8b10f968902f9873f85160f70c46}
git remote get-url akash >/dev/null 2>&1 || git remote add akash https://github.com/akashpardeshi/fastevo.git
git fetch -q akash fastevo
if [ ! -d "$DR_DIR" ]; then
    git worktree add -B fastevo-dr "$DR_DIR" "$AK_COMMIT"
    git -C "$DR_DIR" am "$PWD/patches/fastevo-dr.patch"
fi
echo "$DR_DIR: $(git -C "$DR_DIR" log -1 --format='%h %s')"
git -C "$DR_DIR" diff --stat "$AK_COMMIT" | tail -3
