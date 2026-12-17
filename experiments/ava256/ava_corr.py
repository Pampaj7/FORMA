#!/usr/bin/env python3
"""Face region on Ava-256: the FLAME region and the unified region carried onto the 7306-vertex topology
with the procedure of ``v3_work/unified_gt/correspond.py`` and the check with Multiface (the patch of the views is in
``ava_patch.py``).

    v3_work/unified_gt/run.sh experiments/ava256/ava_corr.py          (after ava_neutral.py template)

CONFIRMATORY: do not evaluate before the confirmatory protocol (README). Data and GT only.

README, choice 3. ``correspond.correspond`` is imported and not rewritten: the Ava-256 template
(``ava_neutral.py template``, compacted on the 5741 used vertices like the Multiface topology in
``domains.multiface``) reaches it by registering the ``ava256`` domain in ``domains.template``; the landmark figure
(render of the mean face) goes to ``datasets/AVA256/evidence`` instead of ``experiments/runs/evidence/e8``
(``ugt.EVID_DIR``). ``unified_space.npz`` and ``datasets/UNIFIED_GT/corr/`` are not touched.

Independent check (choice 3): the Ava-256 topology extends the Multiface one (same indices for the 5471
Multiface vertices), so the Multiface map of ``unified_space.npz`` also holds here by index identity;
the distance between the points of the two maps on the template is measured (mm in the FLAME frame).

Outputs (``datasets/AVA256/corr/``, ORIGINAL vertex indices out of 7306):
  - ``ava256.npz``: the outputs of ``correspond`` (``vidx``, ``bary``, ``covered``, ``Y_mm``, ...), the 1478 points of the
    unified region (``vidx_unified``, ``bary_unified``, ``covered_unified``), the Multiface map
    (``vidx_multiface``, ``bary_multiface``);
  - ``ava256.json``: the checks of ``correspond`` (landmarks, Chamfer, coverage, canonical transformation);
  - ``experiments/ava256/corr_summary.json``: aggregate numbers, no geometry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
for _p in (THIS_DIR, THIS_DIR.parents[1] / "v3_work" / "unified_gt", THIS_DIR.parent / "multiface"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ava_common as ac  # noqa: E402
import correspond as CO  # noqa: E402
import domains  # noqa: E402
import render as rd  # noqa: E402
import ugt as C  # noqa: E402
from prepare_multiface import read_obj_faces  # noqa: E402
from shapes import Space  # noqa: E402

TEMPLATE = ac.DATA_ROOT / "template.npz"
CORR_DIR = ac.DATA_ROOT / "corr"
SUMMARY = ac.SUMMARY_DIR / "corr_summary.json"
MULTIFACE_FULL = domains.DATASETS / "Multiface" / "full"
NAME = "ava256"


def template() -> tuple[dict, np.ndarray, np.ndarray]:
    """Template compacted on the used vertices (format of ``domains``), original vertex indices and topology."""
    with np.load(TEMPLATE) as z:
        V, F = z["V"], z["F"]
    Vc, Fc, used = C.compact(V, F)
    tpl = domains._pack(NAME, Vc, Fc, Fc, None, units="units of the file (verified in ava_gt.py)",
                        frame="head frame of Meta's tracking (+y up, +z forward), first capture",
                        note="GPA mean of the EXP_neutral_peak means (ava_neutral.py template), 5741 used vertices")
    if len(tpl["F_target"]) != len(Fc):
        raise SystemExit("the Ava-256 topology is not a single connected component")
    return tpl, used, F


def multiface_map(sp: Space, used_ava: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Unified Multiface map in original indices (7306): the compaction of prepare_multiface
    (``prepare_open_surface``) keeps the used vertices in order, checked on a tracked prepared npz."""
    obj = sorted(MULTIFACE_FULL.glob("*/tracked_mesh/*/*.obj"))[0]
    Fm = read_obj_faces(obj).astype(np.int64)
    used_mf = np.unique(Fm)
    remap = -np.ones(ac.N_VERTS, dtype=np.int64)
    remap[used_mf] = np.arange(len(used_mf))
    paths = domains.multiface_neutral_paths()
    prep = paths[sorted(paths)[0]][0]
    with np.load(prep) as z:
        same = np.array_equal(np.asarray(z["F"], np.int64), remap[Fm])
    if not same or len(used_mf) != 5471:
        raise SystemExit("the compaction of the Multiface topology is not the expected one")
    vidx = used_mf[sp.z["vidx_multiface"]]
    check = {"multiface_obj": str(obj.relative_to(domains.DATASETS)), "multiface_used_vertices": int(len(used_mf)),
             "multiface_used_in_ava": bool(np.isin(used_mf, used_ava).all()),
             "faces_equal_to_prep_npz": bool(same)}
    return vidx, sp.z["bary_multiface"], check


def main() -> None:
    ac.refuse_if_frozen("the correspondence")
    sp = Space()
    tpl, used, _ = template()
    _orig = domains.template
    domains.template = lambda name: tpl if name == NAME else _orig(name)   # extra domain, only here
    C.EVID_DIR = ac.EVID_DIR                                               # render of the mean face: outside git
    fl = CO.flame_frame()
    oval = rd.face_oval_indices()
    r = CO.correspond(NAME, fl, oval)
    info, arrays = r["info"], r["arrays"]

    # compacted -> original indices; restriction to the points of the unified region
    vidx = used[arrays["vidx"]]
    ridx = sp.z["ridx"]
    out = {k: v for k, v in arrays.items() if k != "vidx"}
    out.update(vidx=vidx, vidx_unified=vidx[ridx], bary_unified=arrays["bary"][ridx],
               covered_unified=arrays["covered"][ridx], used=used)
    vidx_mf, bary_mf, mf_check = multiface_map(sp, used)
    out.update(vidx_multiface=vidx_mf, bary_multiface=bary_mf)

    # the two maps on the template, in the FLAME frame of the landmark similarity (mm)
    with np.load(TEMPLATE) as z:
        V_full = z["V"]
    T = (float(arrays["T_landmark_s"]), arrays["T_landmark_R"], arrays["T_landmark_t"])
    V_t = C.apply_sim(V_full, *T)
    d_maps = np.linalg.norm(C.bary_interp(V_t, vidx[ridx], arrays["bary"][ridx]) -
                            C.bary_interp(V_t, vidx_mf, bary_mf), axis=1)

    C.save_npz(CORR_DIR / f"{NAME}.npz", **out)
    C.save_json(CORR_DIR / f"{NAME}.json", info)

    st = lambda x: {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)),  # noqa: E731
                    "max": float(np.max(x))}
    L = info["landmarks"]
    summ = {
        "procedure": "v3_work/unified_gt/correspond.py (correspond, imported) on the ava_neutral.py template",
        "landmarks": {"n_used": L["n_used"], "n_outliers_similarity": L["n_outliers_similarity"],
                      "residual_after_similarity_mm": L["residual_after_similarity_mm"]["median"],
                      "residual_after_nicp_mm": L["residual_after_nicp_mm"]["median"],
                      "held_out_before_mm": L["held_out_before_mm"]["median"],
                      "held_out_after_nicp_mm": L["held_out_after_nicp_mm"]["median"]},
        "chamfer_symmetric_mean_mm": info["chamfer_mm"]["symmetric_mean"],
        "distortion": info["distortion"], "coverage_flame_region": info["coverage"],
        "coverage_unified": {"n": int(len(ridx)), "n_covered": int(arrays["covered"][ridx].sum()),
                             "dist_mm_max": float(arrays["dist_mm"][ridx].max())},
        "canonical_similarity_to_flame_mean": {"s": info["canonical"]["s"], "rms_mm": info["canonical"]["rms_mm"],
                                               "flip_faces": info["canonical"]["flip_faces"]},
        "multiface_index_map": {**mf_check, "distance_to_new_map_mm_on_template": st(d_maps)},
        "reference_multiface_corr": "datasets/UNIFIED_GT/corr/multiface.json: landmark 337, NICP 0.56 mm, "
                                    "held out 0.69 mm, Chamfer 0.264 mm, covered 1669/1671",
        "seconds": info["seconds"]}
    C.save_json(SUMMARY, summ)
    print(f"[ava-corr] landmarks {L['n_used']}: residual {L['residual_after_similarity_mm']['median']:.2f} -> "
          f"{L['residual_after_nicp_mm']['median']:.2f} mm (held out {L['held_out_after_nicp_mm']['median']:.2f}); "
          f"Chamfer {info['chamfer_mm']['symmetric_mean']:.3f} mm; unified region covered "
          f"{summ['coverage_unified']['n_covered']}/{len(ridx)}; canonical s {info['canonical']['s']:.4f}; "
          f"Multiface map: median distance {np.median(d_maps):.2f} mm, max {d_maps.max():.2f}", flush=True)


if __name__ == "__main__":
    main()
