import matplotlib.pyplot as plt
from matplotlib import cm
import plotly.graph_objects as go
import numpy as np
from typing import Optional


def plot_face_3d_error(
        vertices: np.ndarray,
        errors: np.ndarray,
        title: Optional[str] = None,
        cmap: str = "jet",
        elev: int = 30,
        azim: int = -75,
        figsize: tuple = (10, 10),
        vmax: Optional[float] = None,
        save_path: Optional[str] = None
):
    """
    Displays a 3D mesh with per-vertex errors colored as a heatmap.

    Parameters
    ----------
    vertices : (N, 3)
        Vertices of the mesh.
    errors : (N,)
        Errors associated with the vertices (in mm).
    title : str, optional
        Title of the figure.
    cmap : str
        Colormap for the error.
    elev : int
        Camera elevation.
    azim : int
        Camera azimuth.
    figsize : tuple
        Size of the figure.
    vmax : float, optional
        Maximum value for the color normalization.
    save_path : str, optional
        If given, saves the image to this path.
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    if vmax is None:
        vmax = np.percentile(errors, 95)
    norm = plt.Normalize(vmin=0, vmax=vmax)
    colors_map = cm.get_cmap(cmap)(norm(errors))

    ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2],
               c=colors_map, s=1, linewidth=0)

    ax.view_init(elev=elev, azim=azim)
    ax.axis('off')
    if title:
        ax.set_title(title)

    mappable = cm.ScalarMappable(cmap=cmap, norm=norm)
    mappable.set_array([])
    fig.colorbar(mappable, shrink=0.5)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
    else:
        plt.show()


def plot_face_3d_error_interactive(
        vertices: np.ndarray,
        errors: np.ndarray,
        title: Optional[str] = "3D Face Error Heatmap",
        colormap: str = "Jet",
        point_size: float = 2.0,
        vmax: Optional[float] = None,
        save_html: Optional[str] = None
):
    """
    Displays a 3D mesh with per-vertex errors interactively.

    Parameters
    ----------
    vertices : (N, 3)
        Vertices of the mesh.
    errors : (N,)
        Errors associated with the vertices (in mm).
    title : str
        Title of the visualization.
    colormap : str
        Colormap (Plotly supports "Jet", "Viridis", etc.).
    point_size : float
        Size of the points in the 3D scatter.
    vmax : float, optional
        Maximum value for the color normalization.
    save_html : str, optional
        Path to save as HTML. If None, shows interactively.
    """
    if vmax is None:
        vmax = np.percentile(errors, 95)

    fig = go.Figure(data=[go.Scatter3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        mode='markers',
        marker=dict(
            size=point_size,
            color=np.clip(errors, 0, vmax),
            colorscale=colormap,
            colorbar=dict(title="Error (mm)"),
            cmin=0,
            cmax=vmax,
            opacity=0.9
        )
    )])

    fig.update_layout(
        title=title,
        margin=dict(l=0, r=0, b=0, t=40),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
        ),
        showlegend=True
    )

    if save_html:
        fig.write_html(save_html)
        print(f"✅ Saved to {save_html}")
    else:
        fig.show()


def plot_point_clouds_with_error_interactive(
        R: np.ndarray,
        G: np.ndarray,
        errors: np.ndarray,
        title: str = "3D Heatmap",
        colormap: str = "Jet",
        size: int = 1,
        vmax: Optional[float] = None,
        save_path: Optional[str] = None
):
    """
    Displays the reconstructed mesh (R) and ground-truth (G) in 3D with errors projected as a colormap.

    Parameters
    ----------
    R : (N, 3) np.ndarray
        Vertices of the reconstructed mesh (already aligned).
    G : (N, 3) np.ndarray
        Vertices of the ground-truth mesh.
    errors : (N,) np.ndarray
        Errors per point (in mm).
    title : str
        Title of the figure.
    colormap : str
        Colormap to use (e.g. "Jet", "Viridis", "Plasma").
    size : int
        Size of the points.
    vmax : float, optional
        Maximum value for the color normalization.
    save_path : str, optional
        If specified, saves the plot as an interactive HTML file.
    """
    if vmax is None:
        vmax = np.percentile(errors, 95)

    fig = go.Figure()

    # Reconstructed mesh with colors per error
    fig.add_trace(go.Scatter3d(
        x=R[:, 0], y=R[:, 1], z=R[:, 2],
        mode='markers',
        marker=dict(
            size=size,
            color=np.clip(errors, 0, vmax),
            colorscale=colormap.lower(),
            colorbar=dict(title="Error (mm)"),
            cmin=0,
            cmax=vmax,
            opacity=0.7
        ),
        name="Reconstructed"
    ))

    # Mesh Ground-truth
    fig.add_trace(go.Scatter3d(
        x=G[:, 0], y=G[:, 1], z=G[:, 2],
        mode='markers',
        marker=dict(
            size=size,
            color='black',
            opacity=0.5,
            symbol='square'
        ),
        name="Ground-truth"
    ))

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode='data'
        ),
        showlegend=True
    )

    if save_path:
        fig.write_html(save_path)
        print(f"🌐 Saved interactive plot to {save_path}")
    else:
        fig.show()
