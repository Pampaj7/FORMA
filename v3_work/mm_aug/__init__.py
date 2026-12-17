"""Data multipliers for the massive run (design notes (not included)-21): NEW identities and expressions, outside the
subspaces of the single 3DMMs, generated on the fly.

    import sys; sys.path.insert(0, "<repo>")
    from v3_work.mm_aug import AugConfig, sample_view_spec, rebuild_view_spec
    spec = sample_view_spec(np.random.default_rng(0), AugConfig())

``aug.py`` (API, provenance, licenses), ``transfer.py`` (transport with biharmonic blending, validity checks),
``selftest.py`` (tests), ``stats.py`` (thresholds, statistics in FR space, render). Notes and numbers in
``experiments/runs/evidence/mm_aug/README.md``.
"""

from .aug import (AUG_VERSION, EXPR_SOURCES, KINDS, LICENSES, TEMPLATES, AugConfig, AugLibrary, assemble,
                  build_expression, build_identity, config_from_dict, draw_view, get_library, gt_targets,
                  rebuild_view_spec, sample_view_spec, view_spec_from_seed)

__all__ = ["AUG_VERSION", "AugConfig", "AugLibrary", "EXPR_SOURCES", "KINDS", "LICENSES", "TEMPLATES", "assemble",
           "build_expression", "build_identity", "config_from_dict", "draw_view", "get_library", "gt_targets",
           "rebuild_view_spec", "sample_view_spec", "view_spec_from_seed"]
