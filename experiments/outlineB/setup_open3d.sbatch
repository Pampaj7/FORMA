#!/usr/bin/env bash
#SBATCH --job-name=forma-oB-setup
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#
# Venv for the faceBench pipeline (rigid ICP / NICP of Table 2): .venv_open3d.
#   experiments/submit.sh outlineB/setup_open3d.sbatch
#
# facebench.icp_align uses open3d, which is neither in the container nor in the other two venvs
# (chamfer_matrix.py says so: this is why the Chamfer of Table 2 had been redone without
# ICP). Version 0.18.0, the one of faceBench/requirements.txt. Two obstacles, found
# by trying (job <job>-<job>):
#  - the wheel links libX11.so.6 and libGL.so.1, absent from the NGC container (Ubuntu 22.04):
#    the jammy .deb packages are downloaded with `apt-get download` (no root: lists and cache in
#    a directory of the venv) and extracted into $VENV/apt/root; run_o3d.sh puts them in
#    LD_LIBRARY_PATH. None of them opens a display: they only resolve the symbols.
#  - facebench/__init__ also imports the elastic aligner, which needs cvxpy.
# numpy stays the one of the container (<2), as in .venv_baselines.
set -euo pipefail

export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
export VENV="$FORMA_ROOT/.venv_open3d"
cd "$FORMA_ROOT"

echo "[oB-setup] host=$(hostname) job=${SLURM_JOB_ID:-none} VENV=$VENV"
if [[ "${FORMA_FORCE_VENV:-0}" == "1" && -d "$VENV" ]]; then
    rm -rf "$VENV"
fi

singularity exec "$CONTAINER" bash -c '
set -euo pipefail
if [[ ! -x "$VENV/bin/python3" ]]; then
    python3 -m venv --system-site-packages --without-pip "$VENV"
fi
source "$VENV/bin/activate"
printf "numpy<2\n" > "$VENV/pip-constraints.txt"
export PIP_CONSTRAINT="$VENV/pip-constraints.txt"
python3 -m pip install --no-input open3d==0.18.0 cvxpy
# the three packages of .venv_experiments, at its versions: common.ict_heldout_subjects imports
# rebuild_subject_split, and robustness/data_utils imports dataset_gtready, which needs igl
# (job <job>: ModuleNotFoundError).
python3 -m pip install --no-input libigl==2.6.3 potpourri3d==1.4.0 robust-laplacian==1.1.0
# M3DFB (v2_work/m3dfb/m3dfb_adapter.py, cloned into external/M3DFB) also imports trimesh.
python3 -m pip install --no-input trimesh

A="$VENV/apt"
mkdir -p "$A/lists/partial" "$A/cache/archives/partial" "$A/debs" "$A/root"
OPTS=(-o "Dir::State::Lists=$A/lists" -o "Dir::Cache=$A/cache" -o Debug::NoLocking=1
      -o "APT::Sandbox::User=$(id -un)")
apt-get "${OPTS[@]}" update
cd "$A/debs"
apt-get "${OPTS[@]}" download libx11-6 libx11-data libxcb1 libxau6 libxdmcp6 libbsd0 libmd0 \
    libgl1 libglvnd0 libglx0
for deb in *.deb; do dpkg-deb -x "$deb" "$A/root"; done
'

echo "[oB-setup] --- import test ---"
"$EXPERIMENTS_DIR/outlineB/run_o3d.sh" -c "
import sys; sys.path.insert(0, 'faceBench'); sys.path.insert(0, 'faceBench/latentVSpipeline')
import open3d, facebench, run_facebench_remesh
print('open3d', open3d.__version__, 'facebench ok')"
echo "[oB-setup] OK"
