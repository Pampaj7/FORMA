"""Orthographic frontal render (open3d ray casting, CPU) and dense 2D detector (mediapipe FaceMesh).

The same procedure for each template, FLAME included:
  1. ``search_orientation``: the 24 axial rotations of the data frame, low-resolution
     render, FaceMesh; the view with an upright face (from the mouth to the eyes towards
     the top of the image within 45 degrees) and with the
     nose protruding more towards the camera than the outer eye corners is kept (it excludes profiles
     and the concave back of an open mask, the hollow-face illusion);
  2. ``detect``: render at 1024 px, FaceMesh (468 points, the 10 of the iris excluded), each 2D point
     back-projected with ONE ray exactly at its sub-pixel position: hit triangle and
     barycentric coordinates, hence an exact point of the mesh.

Camera: looks along -z, top of the image = +y, in the given frame. Two-sided Lambertian shading
(the normal is flipped towards the camera), so the orientation of the triangles does not matter (BFM has
inward normals).
"""

from __future__ import annotations

import itertools

import numpy as np

from ugt import Surface, face_normals

# FaceMesh: fixed indices of the 468-point model (mediapipe/python/solutions/face_mesh_connections)
NOSE_TIP = 1
EYE_OUTER = (33, 263)
MOUTH_CORNERS = (61, 291)
N_MESH_LANDMARKS = 468
SKIN_RGB = np.array([0.86, 0.72, 0.62])
LIGHT = np.array([0.25, 0.35, 1.0]) / np.linalg.norm([0.25, 0.35, 1.0])
BACKGROUND = 0.08


def face_oval_indices() -> np.ndarray:
    """The 36 points of the contour (FACEMESH_FACE_OVAL): they lie on the silhouette, not on an anatomical point."""
    from mediapipe.python.solutions.face_mesh_connections import FACEMESH_FACE_OVAL
    return np.unique(np.array(sorted(FACEMESH_FACE_OVAL)).ravel())


class View:
    """Orthographic projection: view frame = ``(V - center) @ R.T``; square pixels."""

    def __init__(self, R: np.ndarray, center: np.ndarray, half: float, res: int):
        self.R, self.center, self.half, self.res = np.asarray(R, float), np.asarray(center, float), float(half), int(res)
        self.px = 2.0 * self.half / self.res

    def to_view(self, X: np.ndarray) -> np.ndarray:
        return (X - self.center) @ self.R.T

    def from_view(self, Y: np.ndarray) -> np.ndarray:
        return Y @ self.R + self.center

    def rays(self, u: np.ndarray, v: np.ndarray, z0: float) -> tuple[np.ndarray, np.ndarray]:
        """Rays (in the view frame) for continuous image coordinates u (columns), v (rows)."""
        x = -self.half + u * self.px
        y = self.half - v * self.px
        o = np.stack([x, y, np.full_like(x, z0)], axis=1)
        d = np.tile([0.0, 0.0, -1.0], (len(x), 1))
        return o, d

    def project(self, X: np.ndarray) -> np.ndarray:
        """Continuous (u, v) of the points X (data frame)."""
        Y = self.to_view(X)
        return np.stack([(Y[:, 0] + self.half) / self.px, (self.half - Y[:, 1]) / self.px], axis=1)


def framing(V: np.ndarray, R: np.ndarray, res: int, margin: float = 0.06) -> View:
    """View that frames the whole mesh rotated by R, centred on its bbox."""
    Y = V @ R.T
    lo, hi = Y.min(0), Y.max(0)
    c_view = 0.5 * (lo + hi)
    half = 0.5 * max(hi[0] - lo[0], hi[1] - lo[1]) * (1.0 + 2 * margin)
    return View(R, c_view @ R, half, res)  # c_view @ R: the centre in the data frame


def render(surf: Surface, view: View) -> dict:
    """RGB image uint8 (res, res, 3) + per pixel the hit triangle (-1 = background)."""
    res = view.res
    jj, ii = np.meshgrid(np.arange(res) + 0.5, np.arange(res) + 0.5)
    Vv = view.to_view(surf.V)
    z0 = Vv[:, 2].max() + 10.0 * view.px
    o, d = view.rays(jj.ravel(), ii.ravel(), z0)
    # the scene is in the data frame: rays brought back there
    hit = surf.cast(view.from_view(o), d @ view.R)
    n = face_normals(surf.V, surf.F)[np.maximum(hit["tri"], 0)] @ view.R.T
    n[n[:, 2] < 0] *= -1.0
    shade = 0.22 + 0.78 * np.clip(n @ LIGHT, 0.0, 1.0)
    img = np.where(hit["hit"][:, None], SKIN_RGB[None] * shade[:, None], BACKGROUND)
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8).reshape(res, res, 3)
    return {"img": img, "tri": hit["tri"].reshape(res, res)}


_FACEMESH = None


def facemesh(img: np.ndarray) -> np.ndarray | None:
    """468 points (u, v) in continuous pixels, or None if no face."""
    global _FACEMESH
    import mediapipe as mp

    if _FACEMESH is None:
        _FACEMESH = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                                    refine_landmarks=True, min_detection_confidence=0.3)
    r = _FACEMESH.process(img)
    if not r.multi_face_landmarks:
        return None
    lm = r.multi_face_landmarks[0].landmark
    h, w = img.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in lm[:N_MESH_LANDMARKS]], dtype=np.float64)


def backproject(surf: Surface, view: View, uv: np.ndarray) -> dict:
    """One ray per 2D point: ``hit``, ``tri``, ``bary``, ``point`` (data frame), ``cos`` (normal-view)."""
    Vv = view.to_view(surf.V)
    z0 = Vv[:, 2].max() + 10.0 * view.px
    o, d = view.rays(uv[:, 0], uv[:, 1], z0)
    h = surf.cast(view.from_view(o), d @ view.R)
    tri = np.maximum(h["tri"], 0)
    point = np.einsum("nkd,nk->nd", surf.V[surf.F[tri]], h["bary"])
    n = face_normals(surf.V, surf.F)[tri] @ view.R.T
    return {"hit": h["hit"], "tri": h["tri"], "bary": h["bary"], "point": point,
            "cos": np.abs(n[:, 2])}


def proper_rotations() -> list[np.ndarray]:
    """The 24 rotations that send axes into axes (signed permutations, determinant +1)."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            M[np.arange(3), perm] = signs
            if np.isclose(np.linalg.det(M), 1.0):
                out.append(M)
    return out


def search_orientation(surf: Surface, res: int = 384) -> tuple[np.ndarray, list[dict]]:
    """Axial rotation R0 that puts the face in front of the camera and upright (see docstring)."""
    log = []
    best, best_score = None, -np.inf
    for R in proper_rotations():
        view = framing(surf.V, R, res)
        img = render(surf, view)["img"]
        uv = facemesh(img)
        rec = {"R": R.tolist(), "detected": uv is not None}
        if uv is not None:
            # from the mouth to the eyes: towards the top of the image within 45 degrees
            up = uv[list(EYE_OUTER)].mean(0) - uv[list(MOUTH_CORNERS)].mean(0)
            bp = backproject(surf, view, uv[[NOSE_TIP, *EYE_OUTER]])
            if bp["hit"].all():
                Y = view.to_view(bp["point"])
                iod = np.linalg.norm(Y[1] - Y[2])
                protr = (Y[0, 2] - Y[1:, 2].mean()) / max(iod, 1e-12)
            else:
                protr = -np.inf
            upright = bool(-up[1] > abs(up[0]))
            rec.update({"upright": bool(upright), "protrusion_over_iod": float(protr)})
            if upright and protr > 0.15 and protr > best_score:
                best, best_score = R, protr
        log.append(rec)
    if best is None:
        raise RuntimeError("no axial rotation with a frontal and upright face")
    return best, log


def detect(surf: Surface, view: View) -> dict:
    """Render, FaceMesh, back-projection of the 468 points."""
    r = render(surf, view)
    uv = facemesh(r["img"])
    if uv is None:
        raise RuntimeError("FaceMesh: no face in the frontal render")
    bp = backproject(surf, view, uv)
    return {"img": r["img"], "uv": uv, **bp}
