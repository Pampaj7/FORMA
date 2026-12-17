#!/usr/bin/env bash
# Submits one of the sbatch files of experiments/ from any directory.
#
#   experiments/submit.sh train_remesh.sbatch
#   ~/ANON-FaceEmbedding/experiments/submit.sh eval_sigma.sbatch --time=24:00:00
#
# Needed because the #SBATCH directives are static: --output/--error/--chdir in the files
# hold for the checkout in $FORMA_ROOT, and if someone moves the repo or submits from
# another root Slurm discards the job within a second without writing any log.
# Here the three paths are recomputed and passed on the command line, which takes precedence.
# Extra options go after the script name and override these as well.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

if [[ $# -lt 1 ]]; then
    echo "usage: experiments/submit.sh <script.sbatch> [sbatch options...]" >&2
    exit 2
fi

script="$1"
shift

# Accepts either a real path or just the name of the file inside experiments/.
if [[ ! -f "$script" ]]; then
    for candidate in "$FORMA_ROOT/$script" "$EXPERIMENTS_DIR/$script" "$EXPERIMENTS_DIR/$(basename "$script")"; do
        if [[ -f "$candidate" ]]; then
            script="$candidate"
            break
        fi
    done
fi
if [[ ! -f "$script" ]]; then
    echo "ERROR: sbatch script not found: $script" >&2
    exit 2
fi

# The log and output dirs must exist BEFORE submission: Slurm does not create them.
mkdir -p "$EXPERIMENTS_LOGS" "$EXPERIMENTS_RUNS"

exec sbatch \
    --chdir="$FORMA_ROOT" \
    --output="$EXPERIMENTS_LOGS/%x-%j.out" \
    --error="$EXPERIMENTS_LOGS/%x-%j.err" \
    "$@" \
    "$script"
