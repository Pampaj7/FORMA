"""Uniform library of the 3DMMs for the massive training (D1, design notes (not included)-4).

    import sys; sys.path.insert(0, "<repo>")
    from v3_work.mm import load_model, training_models

    m = load_model("flame2020")
    rng = np.random.default_rng(1234)
    z = m.sample_identity(rng)                 # 80% N(0,1) + 20% N(0,2^2) per coefficient, |z| <= 3.5
    e = m.sample_expression(rng)               # the model's expression prior
    V = m.mesh(z, e)                           # face patch, native units and frame
    V = m.local_rbf_deform(V, rng)             # bump 1-3 mm, radius 10-30 mm
    Vc, Fc = m.canonical_transform(V, m.faces) # FLAME frame in mm, outward normals

Interface in ``model.py``, one loader per model in ``loaders.py`` (table of the models, of the
regions and of the frames in its docstring), tests in ``selftest.py``.

Roles (design notes (not included)): ``train`` BFM 2019 (the training BFM; face12 and
fullHead variants for the support), ICT, GNM, FLAME 2020/2023, and BFM 3DDFA (40 modes, comparison only);
``dev`` FaceScape (300 and 50 modes), never in training; ``test`` HIFI3D and FaceVerse. The samplers called
with ``purpose="train"`` (the default) raise ``RoleError`` on the dev and test models.

LICENSES: no model file is in the repo, nor ends up there. The paths are those of
``loaders.DEFAULT_PATHS`` (FLAME in v2_work/genflame/official/ and BFM 2019 in external_data/bfm2019/,
ignored by git; FaceScape, HIFI3D, FaceVerse and GNM in ~/data). BFM 2019 is read from the npz of
``bfm2019_convert.py`` (next to the .h5): the venv has no h5py. The U_exp cache of FaceScape 50 is in
~/.cache/forma_mm.
"""

from __future__ import annotations

from functools import lru_cache

from .loaders import ALIASES, LOADERS, ROLES
from .model import (BilinearModel, ExpressionSpace, Frame, MorphableModel, RoleError, assert_trainable,
                    rbf_bump, sample_coefficients, sample_expression_coefficients)

MODELS = tuple(LOADERS)


def _canonical_name(name: str) -> str:
    if name in LOADERS:
        return name
    for k, al in ALIASES.items():
        if name in al:
            return k
    raise KeyError(f"unknown model: {name!r} (known: {', '.join(MODELS)})")


@lru_cache(maxsize=None)
def load_model(name: str) -> MorphableModel:
    """The model ``name`` (or one of its aliases), loaded once per process."""
    key = _canonical_name(name)
    return LOADERS[key](key)


def models_with_role(role: str) -> list[str]:
    return [n for n in MODELS if ROLES[n] == role]


def training_models() -> list[str]:
    return models_with_role("train")


def load_for_training(name: str) -> MorphableModel:
    """``load_model`` plus ``assert_trainable``: the entry point to use in the training generators."""
    m = load_model(name)
    assert_trainable(m)
    return m


__all__ = ["MODELS", "ROLES", "BilinearModel", "ExpressionSpace", "Frame", "MorphableModel", "RoleError",
           "assert_trainable", "load_for_training", "load_model", "models_with_role", "rbf_bump",
           "sample_coefficients", "sample_expression_coefficients", "training_models"]
