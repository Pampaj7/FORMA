#!/usr/bin/env bash
#SBATCH --job-name=forma-ugt-setup
#SBATCH --chdir=<local-path>
#SBATCH --output=<local-path>
#SBATCH --error=<local-path>
#SBATCH --partition=<partition>
#SBATCH --gres=NONE
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#
# Venv of the unified GT (v3_work/unified_gt): .venv_ugt.
#   sbatch v3_work/unified_gt/setup_env.sbatch
#
# Inherits .venv_open3d (open3d 0.18 for ray casting, cvxpy for facebench, igl, trimesh) through
# a .pth instead of reinstalling it, and adds only:
#  - mediapipe 0.10.14 (FaceMesh "legacy", 468 landmarks): the dense 2D detector;
#  - h5py: AI-NEXT-Shape-NoAug.mat of HIFI3D is a .mat v7.3.
# numpy<2 as in the other venvs (numpy 2 in the venv breaks the NGC torch). mediapipe pulls in
# opencv-contrib-python, which needs libGL: it is replaced with the headless build.
set -euo pipefail

export EXPERIMENTS_NV=""
source "${FORMA_ROOT:-$PWD}/experiments/env.sh"
export VENV="$FORMA_ROOT/.venv_ugt"
export O3D_VENV="$FORMA_ROOT/.venv_open3d"
cd "$FORMA_ROOT"

echo "[ugt-setup] host=$(hostname) job=${SLURM_JOB_ID:-none} VENV=$VENV"
singularity exec "$CONTAINER" bash -c '
set -euo pipefail
if [[ ! -x "$VENV/bin/python3" ]]; then
    python3 -m venv --system-site-packages --without-pip "$VENV"
fi
SP=$(ls -d "$VENV"/lib/python3*/site-packages)
O3D_SP=$(ls -d "$O3D_VENV"/lib/python3*/site-packages)
echo "$O3D_SP" > "$SP/zz_venv_open3d.pth"
source "$VENV/bin/activate"
printf "numpy<2\n" > "$VENV/pip-constraints.txt"
export PIP_CONSTRAINT="$VENV/pip-constraints.txt"
python3 -m pip install --no-input "mediapipe==0.10.14" h5py
python3 -m pip uninstall -y opencv-contrib-python opencv-python || true
python3 -m pip install --no-input --no-deps "opencv-contrib-python-headless<4.11"
python3 -m pip list --path "$SP"
'

echo "[ugt-setup] --- import test ---"
"$FORMA_ROOT/v3_work/unified_gt/run.sh" -c "
import numpy, open3d, cv2, h5py, mediapipe as mp, trimesh, igl
fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True)
print('numpy', numpy.__version__, 'open3d', open3d.__version__, 'cv2', cv2.__version__, 'mediapipe', mp.__version__)
"
echo "[ugt-setup] OK"
