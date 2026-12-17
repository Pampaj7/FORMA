#!/usr/bin/env bash
# Ava-256, confirmatory test (v7): git worktree at the frozen commit, from which the jobs of the chain are submitted.
#
#   experiments/ava256/conf_worktree.sh <frozen commit> <new folder>
#   cd <folder> && CONF_FROZEN_COMMIT=<commit> CONF_SPEC=experiments/ava256/spec/ava256.json CONF_STEPS="..." \
#       sbatch --chdir="$PWD" experiments/ava256/conf.sbatch
#
# The code comes ONLY from the commit (clean, detached checkout). The untracked or ignored data of the main repo
# (datasets/, experiments/runs/ with checkpoints, matrices and outputs, venv, diffusion-net, external clones) enter as symbolic
# links: experiments/runs/ and datasets/ are outside the sparse checkout (their tracked files are not code) and are links
# to the main repo (blmm.rel takes the resolved paths relative to the repo containing datasets/: keys equal to the main
# repo); every other untracked or ignored entry of the main repo is a link to its path, never a copied
# file. The imported
# Python modules stay checked one by one against the commit (conf_run.py); conf_common.verify checks HEAD
# and that no tracked file is modified.
set -euo pipefail
COMMIT="${1:?frozen commit}"
DEST="${2:?worktree folder}"
MAIN="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ -e "$DEST" ]] && { echo "ERROR: $DEST already exists" >&2; exit 1; }
git -C "$MAIN" worktree add --detach --no-checkout "$DEST" "$COMMIT"
cd "$DEST"
mkdir -p "$(git rev-parse --git-dir)/info"                    # git 2.25: the info folder of the worktree is missing
git sparse-checkout set --no-cone '/*' '!/experiments/runs/' '!/datasets/'
git checkout --detach "$COMMIT"
ln -s "$MAIN/experiments/runs" experiments/runs
ln -s "$MAIN/datasets" datasets
# untracked or ignored entries of the main repo (whole folders or files), outside experiments/runs and datasets
git -C "$MAIN" status --porcelain --ignored --untracked-files=normal | sed -n 's/^\(??\|!!\) //p' \
  | grep -v '^experiments/runs/\|^datasets/\|__pycache__\|\.pyc$' | while read -r p; do
    p="${p%/}"
    [[ -e "$p" || -L "$p" ]] && continue
    mkdir -p "$(dirname "$p")"
    ln -s "$MAIN/$p" "$p"
  done
echo "[conf-worktree] $DEST at commit $(git rev-parse HEAD); tracked modifications: $(git status --porcelain --untracked-files=no | wc -l)"
