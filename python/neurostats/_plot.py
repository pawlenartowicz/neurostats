"""Glass-brain figure of a BCA result (``BcaResult.plot``). plotly and nibabel
are imported inside ``figure``, so ``import neurostats`` needs numpy only."""

from __future__ import annotations

import numpy as np

LIMIT = 5.0
# Diverging: blue for negative z, white at 0, red for positive z.
COLOURS = [[0.0, "#2166ac"], [0.5, "#ffffff"], [1.0, "#b2182b"]]
BRAIN_LINE, LOCAL_LINE = "#9e9e9e", "#000000"
# (panel, projected RAS axis): 0 = x (right), 1 = y (anterior), 2 = z (superior).
VIEWS = (("sagittal", 0), ("coronal", 1), ("axial", 2))


def project(vol: np.ndarray, axis: int) -> np.ndarray:
    """The signed value of largest ``|vol|`` along ``axis``."""
    idx = np.expand_dims(np.abs(vol).argmax(axis=axis), axis)
    return np.take_along_axis(vol, idx, axis=axis).squeeze(axis)


def _shown(vol: np.ndarray, axis: int) -> np.ndarray:
    """The projection of ``vol`` along ``axis`` as a heatmap array: rows the
    higher remaining RAS axis, columns the lower, so row 0 is at the bottom
    (plotly) and the left hemisphere is on the left. NaN voxels are not
    drawn; a ray of NaN only is NaN."""
    drawn = ~np.isnan(vol)
    out = project(np.where(drawn, vol, 0.0), axis)
    out[~drawn.any(axis=axis)] = np.nan
    return out.T


def _ras(vol: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """``vol`` with its axes reordered and flipped so index order is R, A, S."""
    from nibabel.orientations import apply_orientation, io_orientation

    return apply_orientation(vol, io_orientation(affine))


def _contour(proj: np.ndarray, colour: str):
    import plotly.graph_objects as go

    return go.Contour(z=proj.astype(float), contours={"start": 0.5, "end": 0.5, "size": 1, "coloring": "lines"},
                      colorscale=[[0, colour], [1, colour]], line={"color": colour, "width": 1},
                      showscale=False, hoverinfo="skip")


def figure(rows: list[dict], mask: np.ndarray, affine: np.ndarray, outline: np.ndarray | None):
    """One row of three projections (sagittal, coronal, axial) per entry of
    ``rows``, each ``{"title": str, "vol": (grid) array or None}``: the
    volume's NaN voxels are not drawn; ``None`` draws the brain outline only.
    ``mask`` (bool, grid) gives the grey brain outline; ``outline`` (bool,
    grid, or ``None`` for none) a black contour on every panel."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    mask = _ras(mask, affine)
    outline = None if outline is None or not outline.any() else _ras(outline, affine)
    titles = [t for row in rows for t in (f"{row['title']} · {VIEWS[0][0]}", VIEWS[1][0], VIEWS[2][0])]
    fig = make_subplots(rows=len(rows), cols=3, subplot_titles=titles, horizontal_spacing=0.02,
                        vertical_spacing=0.08)
    first = True
    for r, row in enumerate(rows, start=1):
        vol = None if row["vol"] is None else _ras(row["vol"], affine)
        for c, (_, axis) in enumerate(VIEWS, start=1):
            if vol is not None:
                fig.add_trace(go.Heatmap(z=_shown(vol, axis), zmin=-LIMIT, zmax=LIMIT, colorscale=COLOURS,
                                         showscale=first, colorbar={"title": {"text": "z"}}), row=r, col=c)
                first = False
            fig.add_trace(_contour(mask.any(axis=axis).T, BRAIN_LINE), row=r, col=c)
            if outline is not None:
                fig.add_trace(_contour(outline.any(axis=axis).T, LOCAL_LINE), row=r, col=c)
    # shortcut: panels are in voxel units, so an anisotropic grid looks stretched; scale by the voxel sizes if
    # such grids come up.
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    for i in range(2, 3 * len(rows) + 1):
        fig.update_yaxes(scaleanchor=f"x{i}", row=(i - 1) // 3 + 1, col=(i - 1) % 3 + 1)
    fig.update_layout(height=320 * len(rows), width=960, plot_bgcolor="white", showlegend=False)
    return fig
