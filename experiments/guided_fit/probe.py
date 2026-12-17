import sys, json
from pathlib import Path
import numpy as np
REPO = Path("<local-path>")
for p in ("experiments/baselines_param", "experiments/mm_agreement", "v3_work/canonical_gt", "v3_work/unified_gt", "v2_work/genflame", "."):
    sys.path.insert(0, str(REPO / p))
import bp, blmm, cgt
ev = blmm.subjects("hifi3d"); tp = blmm.template_subjects("hifi3d")
pool = sorted({p.name.split("_GTready_")[0] for p in blmm.VIEWS["hifi3d"]["template_dir"].glob("id*_GTready_original.npz")})
print("pool", len(pool), "eval", len(ev), "templ", len(tp), "overlap", len(set(ev) & set(tp)))
vn = cgt.view_names("hifi3d"); print("view_names", len(vn), vn[:3], set(pool) == set(vn))
with np.load(REPO / "datasets/HIFI3D/eval_view/gt_matrix.npz") as z:
    print("gt_matrix keys", z.files, len(z["names"]), str(z["names"][0]))
with np.load(bp.out_dir("hifi3d", "gnm") / "fit_e1.npz") as z:
    print("fit_e1", z.files); print(z["vb_beta"].shape, z["loop"], "failed_vb", z["failed_vb"][:3])
    print("topos", sorted(set(map(str, z["topologies"]))))
with np.load(bp.out_dir("hifi3d", "gnm") / "fit.npz") as z:
    print("fit", z.files, z["region_vertices"].shape)
emb = REPO / "experiments/runs/evidence/trainer_v3/ablations/c3f_eval/form_hifi/data_328f2bfc1a/scale_v3factorizedmassopenfulle230_embed/zs_zeroshot/embeddings.npz"
with np.load(emb, allow_pickle=True) as z:
    print("emb", z.files, z["Z"].shape, sorted(set(map(str, z["topologies"]))), str(z["checkpoint"])[-60:])
cn = cgt.Canon()
print("space", cgt.C.DATA_ROOT, cn.mu.shape, [k for k in cn.sp.z if k.startswith("vidx_")])
print("frames", list(cn.frames))
# topologia FLAME 2023 Open vs FLAME 2020
from flame_model import load_flame
import domains
from v3_work.mm import loaders
f23 = load_flame(str(loaders.model_path("flame2023")))
f20 = domains.flame()
print("flame2023 keys", list(f23)[:12])
F23 = np.asarray(f23["f"]) if "f" in f23 else None
print("F23", None if F23 is None else F23.shape, "F20 keys", list(f20))
for k in ("F", "F_render", "F_full"):
    if k in f20:
        print(k, np.asarray(f20[k]).shape, F23 is not None and np.asarray(f20[k]).shape == F23.shape and np.array_equal(np.asarray(f20[k]), F23))
print("flame20 V", f20["V"].shape, "flame23 V", np.asarray(f23["v_template"]).shape)
print("loaders flame2023 path", loaders.model_path("flame2023"), "gnm", loaders.model_path("gnm"))
