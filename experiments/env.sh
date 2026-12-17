#!/usr/bin/env bash
# Single configuration source for running on the <institution> cluster.
# Sourced both on the login node (without singularity) and inside a Slurm job.
#
#   source experiments/env.sh
#
# Every variable can be overridden from outside (export it before sourcing).

_experiments_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export FORMA_ROOT="${FORMA_ROOT:-$(cd "${_experiments_dir}/.." && pwd)}"
export EXPERIMENTS_DIR="${_experiments_dir}"
export EXPERIMENTS_LOGS="${EXPERIMENTS_LOGS:-$EXPERIMENTS_DIR/logs}"
export EXPERIMENTS_RUNS="${EXPERIMENTS_RUNS:-$EXPERIMENTS_DIR/runs}"

# NGC container image (.sif of nvcr.io/nvidia/pytorch:24.10-py3); the default path below is a placeholder:
# export CONTAINER=/path/to/pytorch_24.10.sif before sourcing. pytorch_24.10.sif = python 3.10.12 / torch 2.5.0a0+e000cf0ad9.nv24.10,
# which satisfies python=3.10 and pytorch=2.5.* of environment.twotower_robust.yml.
export CONTAINER="${CONTAINER:-<local-path>}"

# Venv created INSIDE the container with --system-site-packages: it inherits torch/numpy/scipy
# from the container and adds only what is missing (igl, potpourri3d, robust-laplacian).
export VENV="${VENV:-$FORMA_ROOT/.venv_experiments}"

# External package diffusion_net (cloned on the login node, see README.md).
export FORMA_DIFFUSION_NET_SRC="${FORMA_DIFFUSION_NET_SRC:-$FORMA_ROOT/diffusion-net/src}"

# The repository code finds diffusion_net by itself through path_setup.py, but a plain
# `python3 -c "import diffusion_net"` does not: we also put it on PYTHONPATH.
case ":${PYTHONPATH:-}:" in
    *":$FORMA_DIFFUSION_NET_SRC:"*) ;;
    *) export PYTHONPATH="$FORMA_DIFFUSION_NET_SRC${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

# Data: defaults to the paths expected by the repository (robustness/paths.py).
export FORMA_DATA_DIR="${FORMA_DATA_DIR:-$FORMA_ROOT/datasets/REMESH/npz_data_topo_500_withops}"
export FORMA_DIST_NPZ="${FORMA_DIST_NPZ:-$FORMA_ROOT/face_embedding/gt_encdec/autoencoder/latent_analysis/gt_distance_matrix/normalized_matrix_distances.npz}"

# Checkpoint of the top model included in the repository.
export FORMA_CKPT="${FORMA_CKPT:-$FORMA_ROOT/face_embedding/gt_encdec/remeshing/intrinsic/newdata/dn_mixed_topology_v1/mixed_xtopo_rank0p5_id0p25_bs5_best/checkpoints/best_by_xtopo_mesh_clean.pth}"

# GPU flag for singularity: set it to empty on a node without GPUs (cpu partition).
export EXPERIMENTS_NV="${EXPERIMENTS_NV---nv}"

export PYTHONUNBUFFERED=1

unset _experiments_dir

# --- preflight -------------------------------------------------------------
# They fail early with a readable message instead of at the bottom of a stack trace.

experiments_require_diffusion_net() {
    if [[ ! -d "$FORMA_DIFFUSION_NET_SRC/diffusion_net" ]]; then
        echo "ERROR: diffusion-net not found in $FORMA_DIFFUSION_NET_SRC" >&2
        echo "  Clone it on the login node (the compute node does not need network access):" >&2
        echo "    git clone --depth 1 <url-removed> \"$FORMA_ROOT/diffusion-net\"" >&2
        return 1
    fi
}

experiments_require_venv() {
    if [[ ! -x "$VENV/bin/python3" ]]; then
        echo "ERROR: no venv in $VENV" >&2
        echo "  Create it from the host with: CONTAINER=... VENV=... bash tools/setup_env.sh" >&2
        return 1
    fi
}

experiments_require_dataset() {
    local missing=0
    if [[ ! -d "$FORMA_DATA_DIR" ]]; then
        echo "ERROR: dataset not found in FORMA_DATA_DIR=$FORMA_DATA_DIR" >&2
        missing=1
    fi
    if [[ ! -f "$FORMA_DIST_NPZ" ]]; then
        echo "ERROR: GT matrix not found in FORMA_DIST_NPZ=$FORMA_DIST_NPZ" >&2
        missing=1
    fi
    if (( missing )); then
        echo "  Neither is included in the repository: copy them by hand." >&2
        echo "  Expected: datasets/REMESH/npz_data_topo_500_withops/ (npz with operators)" >&2
        echo "          face_embedding/gt_encdec/autoencoder/latent_analysis/gt_distance_matrix/normalized_matrix_distances.npz" >&2
        echo "  Or export FORMA_DATA_DIR / FORMA_DIST_NPZ to other paths." >&2
        return 1
    fi
}

experiments_require_checkpoint() {
    if [[ ! -f "$FORMA_CKPT" ]]; then
        echo "ERROR: checkpoint not found in FORMA_CKPT=$FORMA_CKPT" >&2
        return 1
    fi
}
