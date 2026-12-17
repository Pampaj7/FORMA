import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from scipy.interpolate import griddata
from typing import Optional, Tuple
from scipy.spatial import ConvexHull
from matplotlib.path import Path


def plot_face_heatmap(
        vertices: np.ndarray,
        errors: np.ndarray,
        landmarks: Optional[np.ndarray] = None,
        landmark_indices: Optional[Tuple[int, int]] = None,
        coef: int = 300,
        vmax: Optional[float] = None,
        cmap: str = "jet",
        title: Optional[str] = None,
        save_path: Optional[str] = None
):
    """
    Projects the vertices onto a 2D XY plane and displays a heatmap of the error.

    Parameters
    ----------
    vertices : (N, 3)
        3D vertices of the mesh.
    errors : (N,)
        Error value for each vertex.
    landmarks : (L, 3), optional
        Landmarks of the mesh for normalization.
    landmark_indices : (int, int), optional
        Indices of the eye landmarks (left, right) for IOD normalization.
    coef : int
        Resolution of the grid.
    vmax : float, optional
        Maximum value for the colorbar.
    cmap : str
        Colormap to use.
    title : str, optional
        Title of the figure.
    save_path : str, optional
        If given, saves the image to this path.
    """
    V = vertices.copy()
    err = errors.copy()

    if landmarks is not None and landmark_indices is not None:
        le_idx, re_idx = landmark_indices
        iod = np.linalg.norm(landmarks[le_idx] - landmarks[re_idx])
        V /= iod

    # Normalize to [0, 1] and scale
    x = (V[:, 0] - V[:, 0].min()) / (V[:, 0].ptp() + 1e-8)
    y = (V[:, 1] - V[:, 1].min()) / (V[:, 1].ptp() + 1e-8)

    x = (x * coef).round().astype(int)
    y = (y * coef).round().astype(int)

    h, w = y.max() + 1, x.max() + 1
    H = np.full((h, w), np.nan)

    for xi, yi, ei in zip(x, y, err):
        H[yi, xi] = ei
    mask = np.isnan(H)
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    # Interpolation with fallback
    try:
        H_interp = griddata(
            (xx[~mask], yy[~mask]), H[~mask], (xx[mask], yy[mask]),
            method="linear", fill_value=np.nan
        )
    except Exception:
        H_interp = griddata(
            (xx[~mask], yy[~mask]), H[~mask], (xx[mask], yy[mask]),
            method="nearest", fill_value=np.nan
        )
    H[mask] = H_interp

    points_2d = np.stack([x, y], axis=1)
    hull = ConvexHull(points_2d)
    hull_path = Path(points_2d[hull.vertices])
    grid_points = np.stack([xx.ravel(), yy.ravel()], axis=1)
    inside = hull_path.contains_points(grid_points).reshape(H.shape)
    H[~inside] = np.nan  # Mask the outside

    # === Visualization ===
    if vmax is None:
        vmax = np.nanpercentile(H, 95)  # Use only real values

    norm = colors.Normalize(vmin=0, vmax=vmax)
    plt.figure(figsize=(6, 6))
    im = plt.imshow(H, cmap=cmap, norm=norm)
    plt.axis("off")
    if title:
        plt.title(title)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=0)
    else:
        plt.show()
