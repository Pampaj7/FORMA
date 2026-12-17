#!/usr/bin/env python3
"""Perceptual features on renders (DINOv2, CLIP, LPIPS, DreamSim): FR with the render in mm, SR at centroid size.

    gp_run.sh experiments/competitors/gw_percettivi/gp_percettivi.py warm                            (weights in $GP_WEIGHTS)
    gp_run.sh experiments/competitors/gw_percettivi/gp_percettivi.py posecheck --view hifi3d --workers 32
    GP_THREADS=32 gp_run.sh experiments/competitors/gw_percettivi/gp_percettivi.py run --view pilot_hifi3d --workers 32
    GP_THREADS=32 gp_run.sh experiments/competitors/gw_percettivi/gp_percettivi.py run --view hifi3d --workers 32
    (gp.sbatch; a new domain: ``--view <name> --spec <json>``, see gp_common.py)

Render (``render``): copy of the renderer of the repo (``v2_work/phase0/render_mesh.py``: numpy + PIL, orthographic, fixed
light, two-sided, no texture, black background; the same as the perceptual baselines of
``experiments/baselines/perceptual_matrix.py``) in three variants (``VARIANTS``): ``flat`` (per-face Lambert, like the repo),
``smooth`` (Lambert on the per-vertex normals: the per-face render amplifies the noise of the noisy topology) and
``depth`` (depth towards the camera, in metric scale); the degenerate triangles of the up60k meshes take the per-vertex
normal (``render_mesh`` left them black). 512 x 512, views at yaw 0 and +-30 degrees (``common.VIEW_YAWS``) around the
barycentre. The mesh enters in mm in the canonical frame (``gp_common.mm_mesh``: ONE transformation per domain, centred
on the area-weighted barycentre, no per-mesh rigid alignment and no GT), brought into the convention of the renderer with
(x, -y, -z). SINGLE camera per domain: half-side of the frame H = ``CAM_K`` x L_d mm (``blmm.params``), i.e. a fixed
pixels-per-mm scale. Mode ``fr``: the mesh in mm as it is (the size stays visible in the render); mode ``sr``: the mesh
x CS_ref / CS_i (robust centroid size) with the same camera. Without the metric camera these features would be blind
to size by construction (``perceptual_matrix.py`` maxabs-normalizes every mesh): here they are so only in ``sr``.
The meshes that leave the frame are counted (``clipped``).

Models (extractors imported from ``v2_work/phase0/perceptual_embed.py``, the same as the perceptual baselines):
DINOv2 ViT-S/14 (CLS token, 224), CLIP ViT-B/32 laion2b (open_clip), DreamSim ``ensemble`` 0.2.1 (DINO ViT-B/16 + CLIP
ViT-B/16 + OpenCLIP ViT-B/32 with LoRA), LPIPS 0.1 AlexNet at 256. Distances: DINOv2 / CLIP / DreamSim = 1 - cosine between
the embeddings averaged over the 3 views and L2-renormalized (the rule of ``perceptual_matrix.py``); LPIPS = mean over the 3
views of the LPIPS between the renders of the same view. LPIPS on all pairs in closed form: with a = sqrt(w) f / sqrt(HW)
(f normalized features, w linear weights) LPIPS(x, y) = sum_l ||a_l(x) - a_l(y)||^2, hence from the Grams; check
against ``lpips.LPIPS.forward`` on ``N_LPIPS_CHECK`` pairs. Views, resolution, models and rules are those of the
perceptual baselines already in the repo; ``CAM_K`` is fixed before the numbers and checked only on the cropping of the frame. The
declared variant of each method is chosen on the pilot of the NOT evaluated subjects (``run --view pilot_<view>``, then
``gp_eval.py pilot-perc``); the others stay in the outputs as undeclared variants.

``posecheck`` (is the pose already canonical?): for every mesh of the view, rigid ICP (point-to-point, 30 rounds, 1024 FPS
samples) onto the original of the first NOT evaluated subject (``blmm.template_subjects``; FaMoS: the first gallery
scan) and the angle of the rotation found; plus the nose tip (vertex with maximum z) relative to the centre of the
frame. No GT. Output ``percettivi/posecheck_<view>.json`` and a check png (outside git).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

import gp_common as gc

PERC = gc.OUT / "percettivi"
YAWS = (0.0, -30.0, 30.0)                 # experiments/baselines/common.VIEW_YAWS
SIZE = 512
LPIPS_SIZE = 256                          # perceptual_matrix.py --lpips-size
CAM_K = 1.3                               # half-side of the frame = CAM_K x L_d (mm)
FLIP = np.array([1.0, -1.0, -1.0])        # canonical frame (+y up, face towards +z) -> AXES of render_mesh
EMBED = ("dinov2", "clip", "dreamsim")
VARIANTS = ("flat", "smooth", "depth")    # colourings of the render (``render``); the declared one is chosen on the pilot
DEGEN_REL = 1e-3                          # degenerate triangle: area < DEGEN_REL x the median of the mesh (the slivers of the up60k meshes)
N_LPIPS_CHECK = 20
BATCH = 32
_C: dict = {}


# ------------------------------------------------------------------------------------------- render

def render(Vc: np.ndarray, F: np.ndarray, yaw: float, H: float, variant: str = "flat") -> tuple[np.ndarray, int]:
    """(SIZE, SIZE) uint8 of the centred mesh ``Vc`` (mm, canonical frame) at ``yaw``, frame of half-side H mm, and the
    number of degenerate triangles. Copy of ``render_mesh.render_mesh`` (painter on the barycentre, SSAA, Lanczos; same
    axes, light, ambient and framing, helpers imported read-only) with three colourings (``VARIANTS``):
    ``flat`` = per-face Lambert; ``smooth`` = Lambert on the per-vertex normals (sum of the area-weighted face normals),
    mean of the three vertices per face; ``depth`` = depth of the face barycentre towards the camera,
    grey 30 + 225 (z + 0.6 H) / (1.2 H) in [1, 255] (background 0). Degenerate triangles (|normal| < ``DEGEN_REL`` x the
    median: the up60k meshes have triangles of almost zero area, which in ``render_mesh`` give a null or random normal and
    dark dots): normal = the per-vertex one of its three vertices."""
    from PIL import Image, ImageDraw
    from render_mesh import AMBIENT, LIGHT_DIR, SSAA, _to_screen, _yaw_rotate
    V = Vc * FLIP
    if yaw:
        V = _yaw_rotate(V, yaw, np.zeros(3))
    S = _to_screen(V)
    tri = S[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fl = np.linalg.norm(fn, axis=1)
    deg = fl < DEGEN_REL * np.median(fl)
    vn = np.zeros_like(S)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)

    def unit(n):
        L = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.where(L > 0, n / np.maximum(L, 1e-300), np.array([0.0, 0.0, 1.0]))
        return np.where(n[:, 2:3] < 0, -n, n)                     # two-sided: towards the camera

    if variant == "depth":
        z = tri[:, :, 2].mean(1)
        gray = np.clip(np.round(30.0 + 225.0 * (z + 0.6 * H) / (1.2 * H)), 1, 255).astype(np.uint8)
    elif variant == "smooth":
        sh = AMBIENT + (1.0 - AMBIENT) * np.clip(unit(vn) @ LIGHT_DIR, 0.0, 1.0)
        gray = np.round(255.0 * sh[F].mean(1)).astype(np.uint8)
    elif variant == "flat":
        n = unit(np.where(deg[:, None], vn[F].sum(1), fn))
        gray = np.round(255.0 * (AMBIENT + (1.0 - AMBIENT) * np.clip(n @ LIGHT_DIR, 0.0, 1.0))).astype(np.uint8)
    else:
        raise ValueError(variant)
    res = SIZE * SSAA
    ppu = res / (2.0 * H)
    px = tri[:, :, 0] * ppu + res / 2.0
    py = res / 2.0 - tri[:, :, 1] * ppu
    order = np.argsort(tri[:, :, 2].mean(1), kind="stable")
    img = Image.new("L", (res, res), 0)
    draw = ImageDraw.Draw(img)
    for poly, g in zip(np.stack([px, py], axis=2)[order].reshape(-1, 6).tolist(), gray[order].tolist()):
        draw.polygon(poly, fill=g)
    return np.asarray(img.resize((SIZE, SIZE), Image.LANCZOS)), int(deg.sum())


def _render(task):
    """Renders of the variants x (fr, sr) x 3 views of a mesh: (images (n_var, 2, 3, S, S), size, source, clipping,
    degenerate triangles, seconds)."""
    from render_mesh import _yaw_rotate
    k, path = task
    v, H = _C["view"], _C["H"]
    out = {"k": k, "fail": "", "img": None, "cs": np.nan, "src": "", "clip": np.zeros((2, len(YAWS)), bool),
           "t": np.nan, "deg": np.nan, "n_tri": 0}
    try:
        t0 = time.perf_counter()
        V, F, _ = gc.mm_mesh(v, path)
        cs, src = gc.size_of(v, path, V, F)
        img = np.zeros((len(VARIANTS), 2, len(YAWS), SIZE, SIZE), np.uint8)
        for m, X in enumerate((V, V * (v["cs_ref"] / cs))):
            for y, yaw in enumerate(YAWS):
                for q, var in enumerate(VARIANTS):
                    img[q, m, y], nd = render(X, F, yaw, H, var)
                R = _yaw_rotate(X * FLIP, yaw, np.zeros(3)) if yaw else X * FLIP
                out["clip"][m, y] = bool(np.abs(R[:, :2]).max() > H)
        out.update(img=img, cs=cs, src=src, t=time.perf_counter() - t0, deg=nd, n_tri=len(F))
    except Exception as exc:  # noqa: BLE001  (the mesh stays NaN, counted)
        out["fail"] = f"{type(exc).__name__}: {exc}"
    return out


# ------------------------------------------------------------------------------------------ models

def extractor(name: str, device: str):
    """Function list of images (S, S) uint8 -> embeddings (n, d) L2-normalized."""
    import torch
    from PIL import Image
    if name in ("dinov2", "clip"):
        import perceptual_embed as pe
        ex = (pe.Dinov2Extractor if name == "dinov2" else pe.ClipExtractor)(device=device)
        return lambda imgs: np.stack([ex(np.repeat(g[:, :, None], 3, axis=2)) for g in imgs])
    from dreamsim import dreamsim
    model, preprocess = dreamsim(pretrained=True, device=device, cache_dir=os.environ["GP_DREAMSIM_CACHE"])
    model.eval()

    def run(imgs):
        out = []
        for s in range(0, len(imgs), BATCH):
            x = torch.cat([preprocess(Image.fromarray(g).convert("RGB")) for g in imgs[s:s + BATCH]]).to(device)
            with torch.no_grad():
                e = model.embed(x).float().cpu().numpy()
            out.append(e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9))
        return np.concatenate(out)
    return run


def lpips_model(device: str):
    import lpips
    return lpips.LPIPS(net="alex", version="0.1", verbose=False).to(device).eval()


def lpips_tensor(imgs: np.ndarray, device: str):
    """(n, S, S) uint8 -> (n, 3, LPIPS_SIZE, LPIPS_SIZE) in [-1, 1] (PIL LANCZOS resizing)."""
    import torch
    from PIL import Image
    x = np.stack([np.asarray(Image.fromarray(g).resize((LPIPS_SIZE, LPIPS_SIZE), Image.LANCZOS)) for g in imgs])
    t = torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0)[:, None].repeat(1, 3, 1, 1)
    return t.to(device)


def lpips_matrix(model, imgs: np.ndarray, device: str) -> np.ndarray:
    """LPIPS (n, n) between all the images ``imgs`` (n, S, S) from the Grams of the weighted features (closed form)."""
    import lpips
    import torch
    n = len(imgs)
    G = None
    with torch.no_grad():
        feats = []
        for s in range(0, n, BATCH):
            f = model.net.forward(model.scaling_layer(lpips_tensor(imgs[s:s + BATCH], device)))
            feats.append([lpips.normalize_tensor(x) for x in f])
        D = torch.zeros((n, n), dtype=torch.float64, device=device)
        for k in range(len(feats[0])):
            A = torch.cat([b[k] for b in feats])                         # (n, C, h, w)
            w = model.lins[k].model[-1].weight.view(1, -1, 1, 1)
            hw = A.shape[2] * A.shape[3]
            Gk = ((A * w).flatten(1).double() @ A.flatten(1).double().T) / hw
            d = torch.diag(Gk)
            D += d[:, None] + d[None, :] - 2.0 * Gk
        G = D.clamp_min(0.0).cpu().numpy()
    G = 0.5 * (G + G.T)
    np.fill_diagonal(G, 0.0)
    return G


def lpips_check(model, imgs: np.ndarray, D: np.ndarray, device: str) -> float:
    """Maximum |Gram - forward| on ``N_LPIPS_CHECK`` random pairs (seed 0)."""
    import torch
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(imgs), N_LPIPS_CHECK), rng.integers(0, len(imgs), N_LPIPS_CHECK)
    with torch.no_grad():
        ref = model(lpips_tensor(imgs[i], device), lpips_tensor(imgs[j], device)).flatten().double().cpu().numpy()
    return float(np.abs(ref - D[i, j]).max())


# ------------------------------------------------------------------------------------------ steps

def warm(device: str) -> None:
    """Downloads and loads the weights of all the models (cache in $GP_WEIGHTS) on a black image."""
    img = np.zeros((2, SIZE, SIZE), np.uint8)
    for name in EMBED:
        e = extractor(name, device)(img)
        print(f"[gp-perc] {name}: embedding {e.shape}", flush=True)
    m = lpips_model(device)
    print(f"[gp-perc] lpips: {lpips_matrix(m, img, device)[0, 1]:.3e} on two equal images", flush=True)


def camera(v: dict) -> float:
    return CAM_K * v["L"]


def run_view(vname: str, spec: Path | None, workers: int, device: str) -> None:
    """Render, embeddings and LPIPS of a view in every variant. ``pilot_<view>``: the NOT evaluated subjects of the pilot
    (``gp_common.pilot_view``), outputs in ``WORK/pilota`` (``gp_common.col_dir``)."""
    import torch
    todo = [(m, q) for q in VARIANTS for m in EMBED + ("lpips",) if not gc.out_npz(m, q, vname).exists()]
    if not todo:
        print(f"[gp-perc] {vname}: outputs already present, skipping", flush=True)
        return
    v = gc.pilot_view(vname.removeprefix("pilot_")) if gc.is_pilot(vname) else gc.view(vname, spec)
    _C.update(view=v, H=camera(v))
    n = len(v["items"])
    topo = np.asarray([t for _, t, _ in v["items"]])
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_render, list(enumerate(p for _, _, p in v["items"])), chunksize=1)
    t_render = time.time() - t0
    ok = np.asarray([not r["fail"] for r in res])
    fails = [f"{v['items'][r['k']][0]}|{v['items'][r['k']][1]}|{r['fail']}" for r in res if r["fail"]]
    img = np.zeros((n, len(VARIANTS), 2, len(YAWS), SIZE, SIZE), np.uint8)
    for r in res:
        if not r["fail"]:
            img[r["k"]] = r["img"]
    clipped = np.stack([r["clip"] for r in res])
    cs = np.asarray([r["cs"] for r in res])
    sec_render = np.asarray([r["t"] for r in res])
    deg = np.asarray([r["deg"] / max(r["n_tri"], 1) for r in res])
    del res
    control_png(vname, img[0])
    torch.set_num_threads(int(os.environ.get("GP_THREADS", "1")))
    base = {"view": vname, "n_meshes": n, "failed": fails, "yaws": list(YAWS), "size": SIZE, "camera_half_mm": _C["H"],
            "cam_k": CAM_K, "L_mm": v["L"], "cs_ref_mm": v["cs_ref"], "device": device,
            "threads": torch.get_num_threads(), "workers_render": workers,
            "clipped_meshes": {m: int(clipped[:, k].any(1).sum()) for k, m in enumerate(gc.MODES)},
            "degenerate_triangle_fraction_by_topology": {
                t: {"median": float(np.nanmedian(deg[topo == t])), "max": float(np.nanmax(deg[topo == t]))}
                for t in sorted(set(topo))},
            "render_s_per_mesh_median": float(np.nanmedian(sec_render)), "render_wall_s": t_render,
            "render_note": f"s per mesh = {6 * len(VARIANTS)} renders ({', '.join(VARIANTS)} x fr, sr x 3 views) + "
                           "reading + size, one process", **gc.stamp()}
    for name in EMBED:
        if all(gc.out_npz(name, q, vname).exists() for q in VARIANTS):
            continue
        t1 = time.time()
        f = extractor(name, device)
        t_load = time.time() - t1
        for q, var in enumerate(VARIANTS):
            if gc.out_npz(name, var, vname).exists():
                continue
            E = {}
            t1 = time.time()
            for k, mode in enumerate(gc.MODES):
                E[mode] = f(img[:, q, k].reshape(-1, SIZE, SIZE)).reshape(n, len(YAWS), -1)
            t_emb = time.time() - t1
            D = {}
            for mode in gc.MODES:
                Z = E[mode].astype(np.float64).mean(1)
                Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
                M = np.clip(1.0 - Z @ Z.T, 0.0, None)
                M[~ok] = M[:, ~ok] = np.nan
                np.fill_diagonal(M, 0.0)
                D[mode] = 0.5 * (M + M.T)
            info = {**base, "method": name, "variant": var, "load_s": t_load, "embed_wall_s": t_emb,
                    "s_per_image": t_emb / (2 * n * len(YAWS)),
                    "s_per_mesh_total": t_emb / n + float(np.nanmedian(sec_render)) / len(VARIANTS),
                    "distance": "1 - cosine between embeddings averaged over the views and renormalized"}
            gc.write_view(name, var, v, D, {f"E_{m}": E[m].astype(np.float32) for m in gc.MODES} | {"cs": cs}, info)
            print(f"[gp-perc] {vname} {name} {var}: {n} meshes, {t_emb:.0f}s of embedding ({info['s_per_image'] * 1e3:.0f}"
                  f" ms per image), clipping fr/sr {base['clipped_meshes']}", flush=True)
    model = None
    for q, var in enumerate(VARIANTS):
        if gc.out_npz("lpips", var, vname).exists():
            continue
        model = model or lpips_model(device)
        t1 = time.time()
        D, check = {}, {}
        for k, mode in enumerate(gc.MODES):
            per = []
            for y in range(len(YAWS)):
                M = lpips_matrix(model, img[:, q, k, y], device)
                check[f"{mode}|{YAWS[y]:+.0f}"] = lpips_check(model, img[:, q, k, y], M, device)
                per.append(M)
            M = np.mean(per, axis=0)
            M[~ok] = M[:, ~ok] = np.nan
            np.fill_diagonal(M, 0.0)
            D[mode] = M
        t_l = time.time() - t1
        info = {**base, "method": "lpips", "variant": var, "wall_s": t_l, "s_per_pair": t_l / (n * (n - 1) / 2),
                "check_gram_vs_forward_max_abs": check,
                "distance": "mean over the 3 views of LPIPS 0.1 alex between the renders of the same view (Gram)"}
        gc.write_view("lpips", var, v, D, {"cs": cs}, info)
        print(f"[gp-perc] {vname} lpips {var}: {t_l:.0f}s for all pairs, Gram-forward check max "
              f"{max(check.values()):.2e}", flush=True)


def control_png(vname: str, img: np.ndarray) -> None:
    """The images of the first mesh (rows: variant x mode, columns: views) in ``WORK/control_<view>.png`` (outside
    git)."""
    from PIL import Image
    rows = [np.concatenate(list(img[q, m]), axis=1) for q in range(img.shape[0]) for m in range(2)]
    gc.WORK.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).resize((3 * SIZE // 2, len(rows) * SIZE // 2)).save(
        gc.WORK / f"control_{vname}.png")


# ----------------------------------------------------------------------------------------- pose

def _pose(task):
    from gp_gw import fps
    k, path = task
    try:
        V, F, w = gc.mm_mesh(_C["view"], path)
        X = V[fps(V, 1024, int((V ** 2).sum(1).argmin()))]
        T, tree = _C["ref"], _C["tree"]
        R, t = np.eye(3), np.zeros(3)
        for _ in range(30):
            Y = X @ R.T + t
            _, nn = tree.query(Y)
            A, B = X - X.mean(0), T[nn] - T[nn].mean(0)
            U, _, Vt = np.linalg.svd(B.T @ A)
            R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
            t = T[nn].mean(0) - X.mean(0) @ R.T
        ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))
        nose = V[int(V[:, 2].argmax())]
        h = np.ptp(V[:, 1])
        return k, ang, float(nose[0]), float((nose[1] - V[:, 1].min()) / h), ""
    except Exception as exc:  # noqa: BLE001
        return k, np.nan, np.nan, np.nan, f"{type(exc).__name__}: {exc}"


def posecheck(vname: str, spec: Path | None, workers: int) -> None:
    from scipy.spatial import cKDTree
    from gp_gw import fps
    v = gc.view(vname, spec)
    if vname == "famos" or spec is not None:
        ref_path = v["items"][0][2]
        ref_name = f"{v['items'][0][0]} (first mesh of the view)"
    else:
        s0 = gc.blmm.template_subjects(vname)[0]
        ref_path, ref_name = gc.blmm.mesh_path(vname, s0, "original"), f"{s0} original (NOT evaluated)"
    V, _, _ = gc.mm_mesh(v, ref_path)
    T = V[fps(V, 4096, int((V ** 2).sum(1).argmin()))]
    _C.update(view=v, ref=T, tree=cKDTree(T))
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_pose, list(enumerate(p for _, _, p in v["items"])), chunksize=1)
    ang = np.asarray([r[1] for r in res])
    nx = np.asarray([r[2] for r in res])
    ny = np.asarray([r[3] for r in res])
    topo = np.asarray([t for _, t, _ in v["items"]])

    def q(x):
        return {"median": float(np.nanmedian(x)), "p95": float(np.nanpercentile(x, 95)), "max": float(np.nanmax(x))}

    out = {"view": vname, "reference": ref_name, "n_meshes": len(res), "failed": [r[4] for r in res if r[4]],
           "icp_angle_deg": q(ang), "icp_angle_deg_by_topology": {t: q(ang[topo == t]) for t in sorted(set(topo))},
           "nose_x_mm_abs": q(np.abs(nx)), "nose_height_fraction": q(ny),
           "definition": "angle of the rotation of the rigid ICP (30 rounds, 1024 FPS samples -> 4096 of the reference) "
                         "from the pose of the canonical frame; nose = vertex with maximum z (x in mm from the barycentre, "
                         "height as a fraction of the extent in y from the bottom)", **gc.stamp()}
    gc.atomic_json(PERC / f"posecheck_{vname}.json", out)
    print(f"[gp-perc] pose {vname}: ICP angle median {out['icp_angle_deg']['median']:.2f} p95 "
          f"{out['icp_angle_deg']['p95']:.2f} max {out['icp_angle_deg']['max']:.2f} degrees; nose |x| median "
          f"{out['nose_x_mm_abs']['median']:.1f} mm, height {out['nose_height_fraction']['median']:.2f}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("warm", "posecheck", "run"))
    p.add_argument("--view")
    p.add_argument("--spec", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.step == "warm":
        warm(a.device)
    elif a.step == "posecheck":
        posecheck(a.view, a.spec, a.workers)
    else:
        run_view(a.view, a.spec, a.workers, a.device)


if __name__ == "__main__":
    main()
