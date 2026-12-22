#!/usr/bin/env python3
"""alibi: interactive napari viewer for OpenDrift and LADiM particle-tracking output.

Opens an OpenDrift output file or LADiM output, and shows particle positions
over time with play/rewind/zoom, a land backdrop, and a click-a-particle side
panel plotting that particle's variables vs time.

Time control is custom (a QSlider + Play/Stop), not napari's built-in dims
player: an earlier version used a napari Tracks layer (which natively
supports a dims slider since time is baked into every point), but Tracks
re-searches its WHOLE point set on every current_step change for its
tail/fade rendering -- cost scales with total points (23M on a real 90-day
run), not per-frame active count. Confirmed on real hardware: static
pan/zoom was fine, Play was unusably slow. This version instead loads each
full (trajectory, time) array into memory once (viewer_io.PerFrameParticles)
and swaps a plain Points layer's .data to just the current frame's active
subset on every step -- O(per-frame-active), not O(total).

  python alibi.py /path/to/opendrift_output.nc
"""
from __future__ import annotations

import argparse
import base64
import codecs
import collections
import contextlib
import datetime
import time
import faulthandler
import hashlib
import json
import os
import queue
import re
import shutil
import sys
import threading
from pathlib import Path

_STARTED = time.time()  # for the start-up time in the "ready" line
# Mesa's EGL warnings (e.g. "DRI3 error: Could not get DRI3 device"): harmless here, the map is drawn
# through GLX (the "OpenGL: ..." line at start says which GPU); set EGL_LOG_LEVEL=warning to see them
os.environ.setdefault("EGL_LOG_LEVEL", "fatal")

import numpy as np
import pyproj
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alibi_config  # noqa: E402
import viewer_io  # noqa: E402

import napari  # noqa: E402
from napari.utils import Colormap as NapariColormap  # noqa: E402
from qtpy.QtCore import QEvent, QObject, QPoint, QSize, Qt, QTimer  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QPushButton, QDoubleSpinBox, QComboBox,
    QCheckBox, QListWidget, QSizePolicy, QApplication, QLineEdit, QSpinBox,
    QMessageBox, QProgressBar, QFileDialog, QGridLayout, QButtonGroup, QMenu,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib import colormaps as mpl_colormaps  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize, LogNorm, PowerNorm, SymLogNorm, ListedColormap, to_rgba  # noqa: E402
from matplotlib import dates as mdates  # noqa: E402

# napari's built-in Points-layer "point size" GUI slider has a hard floor of
# 1.0 in whatever units the layer's data uses. Feeding raw lat/lon degrees
# directly means "1.0" = one whole degree (tens of km) -- already enormous,
# with nothing smaller reachable via the slider (confirmed by a user unable
# to go below 1 in the GUI). Rescaling all displayed coordinates (land +
# particles) by a Projection's scale factor turns "1.0" on the slider into
# a small fraction of the source unit instead, giving the slider a
# sensible, fine-grained range. This is purely a display-layer unit choice
# in this file; viewer_io.py's functions stay in plain degrees throughout
# (unaffected, still independently verified in that unit) -- the display
# projection/scale is never passed into viewer_io.py.
COORD_SCALE_LATLON = 1000.0   # degrees -> milli-degrees (~70-100m at these latitudes)
COORD_SCALE_METERS = 0.01     # projected/metric CRS (meters) -> 1 display unit == 100m


class Projection:
    """Display-canvas coordinate convention: wraps an optional pyproj
    Transformer (EPSG:4326 -> target CRS) plus a scale factor chosen so
    one display unit is consistently ~100m regardless of which CRS is
    active -- this is what lets point_size/edge_width/border_width
    defaults (already expressed in "current display-unit" terms, never
    multiplied by a Projection's scale directly for sizing) keep working
    unchanged across projections, with no per-projection retuning.

    transformer is None for the default "plain degrees" case -- a
    deliberate special case, not a real identity CRS: running millions of
    points/frame through pyproj for a no-op reprojection would be wasted
    work and risks subtly different numerics than the plain
    -lat*scale/lon*scale arithmetic used everywhere today.

    scale is derived from target_crs.is_geographic (pyproj), not a
    hardcoded per-named-projection table -- any CRS string the user
    passes (EPSG code, proj4, WKT) gets a sensible scale automatically,
    with nothing to maintain when a new projection is wanted.
    """

    def __init__(self, crs_string: str | None):
        if crs_string is None or crs_string == "latlon":
            self.transformer = None
            self.scale = COORD_SCALE_LATLON
            self.name = "latlon"
        else:
            target_crs = pyproj.CRS.from_user_input(crs_string)
            self.transformer = pyproj.Transformer.from_crs(
                "EPSG:4326", target_crs, always_xy=True
            )
            self.scale = COORD_SCALE_LATLON if target_crs.is_geographic else COORD_SCALE_METERS
            self.name = crs_string


def to_display_xy(lon, lat, projection: Projection):
    """Forward: geographic (lon, lat) degrees -> napari display (row, col).

    Vectorized -- lon/lat may be Python floats, 0-D/1-D/2-D numpy arrays
    (works unchanged for the full (n_particles, n_time) frames.lon/lat
    arrays, a single frame's 1-D slice, or one scalar click position).
    NaNs propagate through cleanly (pyproj.Transformer.transform passes
    NaN through without warning or error), matching the existing
    finite-masking-after-the-fact pattern used throughout this file.

    projection.transformer is None (default 'latlon'): row = -lat*scale,
    col = lon*scale -- bit-for-bit what every call site computed inline
    before this existed (-lat*COORD_SCALE / lon*COORD_SCALE). Zero
    behavior change for the default case.

    projection.transformer set (e.g. EPSG:3575): (x, y) =
    transformer.transform(lon, lat) [always_xy=True, so x=easting/
    y=northing order regardless of the target CRS's own axis
    convention], then row = -y*scale, col = x*scale -- the same
    negation trick applied to projected y instead of geographic lat.
    """
    if projection.transformer is None:
        row = -np.asarray(lat) * projection.scale
        col = np.asarray(lon) * projection.scale
    else:
        x, y = projection.transformer.transform(lon, lat)
        row = -np.asarray(y) * projection.scale
        col = np.asarray(x) * projection.scale
    return row, col


class _DisplayCoord:
    """frames.row_disp or col_disp of a large run, converted from lon/lat when indexed instead of
    kept (8 bytes per particle and output time); row then col with the same index convert once"""

    def __init__(self, frames, projection, axis, pending):
        self.frames, self.projection, self.axis, self.pending = frames, projection, axis, pending
        self.shape = frames.lon.shape

    @classmethod
    def pair(cls, frames, projection):
        pending = {}
        return cls(frames, projection, 0, pending), cls(frames, projection, 1, pending)

    @staticmethod
    def _same(a, b):
        if isinstance(a, tuple) and isinstance(b, tuple):
            return len(a) == len(b) and all(_DisplayCoord._same(x, y) for x, y in zip(a, b))
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return a is b
        return type(a) is type(b) and a == b

    def __getitem__(self, key):
        got = self.pending.pop(self.axis, None)
        if got is not None and self._same(got[0], key):
            return got[1]
        both = to_display_xy(self.frames.lon[key], self.frames.lat[key], self.projection)
        self.pending[1 - self.axis] = (key, both[1 - self.axis])
        return both[self.axis]


def to_display_xy_into(lon, lat, projection: Projection, row_out, col_out):
    """to_display_xy into row_out, col_out (lon's shape), in blocks of rows on viewer_io.CORES threads
    (pyproj releases the GIL); about 20 M values in work at a time, as in one block before"""
    from concurrent.futures import ThreadPoolExecutor
    per_row = int(np.prod(lon.shape[1:]))
    step = max(1, 20_000_000 // viewer_io.CORES // max(per_row, 1))

    def one(i):
        row_out[i:i + step], col_out[i:i + step] = to_display_xy(lon[i:i + step], lat[i:i + step], projection)

    with ThreadPoolExecutor(viewer_io.CORES) as pool:
        list(pool.map(one, range(0, lon.shape[0], step)))


def _display_extent(row, col, block=None):
    """(row min, row max, col min, col max) of the finite positions; None if none"""
    return viewer_io.finite_extent(np.asarray(row), np.asarray(col))


def from_display_xy(row, col, projection: Projection):
    """Reverse: napari display (row, col) -> geographic (lon, lat)
    degrees. Inverse of to_display_xy -- used by the one reverse-
    transform call site (shift-click cell-ranking handler)."""
    if projection.transformer is None:
        lat = -np.asarray(row) / projection.scale
        lon = np.asarray(col) / projection.scale
    else:
        x = np.asarray(col) / projection.scale
        y = -np.asarray(row) / projection.scale
        lon, lat = projection.transformer.transform(x, y, direction="INVERSE")
    return lon, lat


# How far a velocity arrow reaches, expressed as "where would this
# particle be after this many seconds at this velocity" -- not a raw
# display-unit length, so arrows stay geographically meaningful (longer
# for faster currents) and the SAME physical speed produces the SAME
# arrow length regardless of projection. 6h matches this viewer's/skip's
# own default physics step (one step's worth of displacement, roughly
# the most directly interpretable duration here) -- not tied to the
# ACTUAL run's own time step, which the viewer has no reliable way to
# recover after the fact (and needn't match exactly for this to be a
# useful visual, just a fixed, documented convention).
ARROW_DURATION_SECONDS = 6 * 3600.0
_METERS_PER_DEG_LAT = 111320.0


def velocity_to_display_vector(lon, lat, u_east, v_north, projection: Projection,
                                duration_s=ARROW_DURATION_SECONDS):
    """(u_east, v_north) m/s at (lon, lat) -> a (d_row, d_col) displacement
    in the current Projection's display units, suitable for napari's
    Vectors layer (data[:,1,:]) -- i.e. "where this particle would be
    after duration_s at this velocity," transformed the same way real
    particle positions are (to_display_xy), not a naive display-unit
    scaling of speed. This matters because a flat "1 unit ~= 100m" shortcut
    is only approximately true for the default latlon projection (exact
    for latitude, compressed by cos(lat) for longitude -- the same
    distortion --projection was added to fix for high-latitude domains in
    the first place) and not generally true for an arbitrary projected
    CRS; running the real offset point through the same to_display_xy
    pipeline as everything else sidesteps having to reason about that
    per-projection.

    Flat-earth approximation for the geographic offset itself (meters ->
    degrees via a constant 111.32 km/deg and cos(lat) longitude
    compression) -- fine at the scale of one arrow (a few km at most for
    realistic current speeds), not meant for large displacements.
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    dlat = (np.asarray(v_north, dtype=float) * duration_s) / _METERS_PER_DEG_LAT
    dlon = (np.asarray(u_east, dtype=float) * duration_s) / (
        _METERS_PER_DEG_LAT * np.cos(np.radians(lat)))
    row0, col0 = to_display_xy(lon, lat, projection)
    row1, col1 = to_display_xy(lon + dlon, lat + dlat, projection)
    return row1 - row0, col1 - col0


def _neighbor_cell_flat_indices(flat_idx, interior_shape, radius=1):
    """Up to (2*radius+1)^2 flat indices (fewer at a grid edge) of the
    (2*radius+1)x(2*radius+1) neighbourhood around flat_idx in a (rows,
    cols) grid -- same row-major flattening as
    build_concentration_mesh_geometry's grid='norkyst' arrays (center_lat/
    center_lon/.ravel()), so these indices index directly into those.
    radius=1 (default, see --neighbor-radius) -> 3x3, up to 9 cells."""
    rows, cols = interior_shape
    r, c = divmod(int(flat_idx), cols)
    out = []
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            rr, cc = r + dr, c + dc
            if 0 <= rr < rows and 0 <= cc < cols:
                out.append(rr * cols + cc)
    return out


# land_bounds (below, in main()) is the particles' own observed lifetime
# extent, not a fixed viewport -- real nearby coastline just outside that
# box (e.g. a run whose particles stayed near Iceland/south Svalbard,
# never reaching further west/north) otherwise silently has no land/OSM
# backdrop at all. Padding every land-layer call by this many degrees
# shows some of that surrounding coastline without unbounding the mesh/
# contour build to the whole map.
LAND_BOUNDS_MARGIN_DEG = 1.0

# Concentration is typically dominated by a handful of hotspot cells, with
# most of the domain at much lower values -- a linear colormap (gamma=1)
# makes that low-to-mid range look nearly uniform. gamma<1 is standard
# gamma correction applied to the NORMALIZED value before color lookup
# (napari's own Image/Surface gamma kwarg, used here instead of hand-
# rolling the same thing): it boosts low/mid values, revealing more
# structure there, at the cost of compressing the top end a bit (both
# still live-adjustable per layer via napari's own contrast/gamma
# controls in the layer panel if these defaults aren't right for a given
# run). "red" is napari's own built-in single-hue (black -> hue) colormap,
# distinct from matplotlib's "Reds" (which ramps from a pale, not black,
# low end). WATER_COLORMAP is matplotlib's "gist_earth" (requested
# explicitly) -- not a native napari colormap name, so it's built
# explicitly from matplotlib's own RGBA data via napari.utils.Colormap
# rather than relying on napari's string-lookup resolving an mpl-only
# name (not guaranteed across napari versions the way a truly native
# name like "red" is).
WATER_COLORMAP = NapariColormap(
    mpl_colormaps["gist_earth"](np.linspace(0.0, 1.0, 256)), name="gist_earth"
)
SEDIMENT_COLORMAP = "red"
CONC_COLORMAP = "plasma"  # the Concentration panel's colormap at start, for every concentration layer
# Total-mass layers (--show-total-mass/-sea/-land) use their own colormap/
# gamma, distinct from water/sediment concentration -- requested explicitly,
# "turbo" (napari's own built-in name, same mpl colormap) for better
# high-dynamic-range legibility than the water colormap, gamma 0.5 (vs.
# CONCENTRATION_GAMMA's 0.3) since total mass -- summed across every specie
# and depth -- already spans a narrower relative range than a single
# concentration field, so the same aggressive boost isn't needed.
TOTAL_MASS_COLORMAP = "turbo"
TOTAL_MASS_GAMMA = 0.5
# CONCENTRATION_GAMMA < 1.0: boosts low/mid values further than gamma=1.0
# did (see _conc_display above, which on the log scale already
# does most of this work) -- turned down further at the user's explicit
# request ("we can turn down the knobs at startup even more", after an
# initial 0.5 wasn't enough). Still live-adjustable per layer via
# napari's own gamma slider if this default isn't right for a given run.
CONCENTRATION_GAMMA = 0.3
# Fully opaque (was 0.9) -- requested so the primary grid's concentration/
# total-mass layers fully hide whatever's drawn underneath (e.g. an
# --extra-grids topaz5 layer of the same kind), rather than letting it
# bleed through at the edges.
CONCENTRATION_OPACITY = 1.0


LINE_WIDTH_UNIT = 4.0  # display units (~100 m each): the selected path and the outlines scale with this
CONC_SCALE = {"log": True}  # colour scale of the concentration layers (--conc-scale, panel checkbox)
LOG_DECADES = 4  # the log scale's colours span this many factors of 10 below the max


def _conc_display(data):
    """Concentration as handed to napari (Surface .vertex_values / Image .data): log10 on the log
    scale, where empty cells become NaN and so are drawn transparent; the values themselves on the
    linear scale. (log1p, used before, is linear for values << 1, e.g. LADIM's individuals/m³.)"""
    arr = np.clip(np.asarray(data, dtype=np.float64), 0.0, None)
    if not CONC_SCALE["log"]:
        return arr
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(arr > 0, np.log10(arr), np.nan)


def _conc_value(display):
    """Inverse of _conc_display"""
    return 10.0 ** display if CONC_SCALE["log"] else display


def _conc_gamma(gamma):
    """The layer gamma for the scale: the low-value boost is for the linear scale only"""
    return 1.0 if CONC_SCALE["log"] else gamma


class _QuadMeshLocator:
    """Which quad of a Surface mesh built by viewer_io._quad_mesh_geometry
    (4 unshared vertices per quad, triangles (v00,v01,v10) and (v01,v11,v10))
    contains a display-space point, for the hover readout. Nearest quad
    centres first, then an exact point-in-triangle test, so a point outside
    the mesh (or in a gap) gives -1 rather than the nearest edge cell."""

    def __init__(self, vertices):
        self.quads = np.asarray(vertices, dtype=np.float64).reshape(-1, 4, 2)
        self.tree = cKDTree(self.quads.mean(axis=1))

    @staticmethod
    def _in_triangle(p, a, b, c):
        d1 = (p[0] - b[:, 0]) * (a[:, 1] - b[:, 1]) - (a[:, 0] - b[:, 0]) * (p[1] - b[:, 1])
        d2 = (p[0] - c[:, 0]) * (b[:, 1] - c[:, 1]) - (b[:, 0] - c[:, 0]) * (p[1] - c[:, 1])
        d3 = (p[0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (p[1] - a[:, 1])
        has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
        has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
        return ~(has_neg & has_pos)

    def find(self, point):
        _, cand = self.tree.query(point, k=min(8, len(self.quads)))
        cand = np.atleast_1d(cand)
        cand = cand[cand < len(self.quads)]
        q = self.quads[cand]
        inside = (self._in_triangle(point, q[:, 0], q[:, 1], q[:, 2])
                  | self._in_triangle(point, q[:, 1], q[:, 3], q[:, 2]))
        hits = cand[inside]
        return int(hits[0]) if len(hits) else -1


# Startup-only knob-down of the contrast-limits MAX slider's STARTING
# position (requested explicitly), not a data-clipping/percentile change
# and not the slider's draggable RANGE (see contrast_limits_range=,
# _concentration_full_range below, passed alongside this everywhere it's
# used) -- turned down further (0.4 -> 0.2) per a user's explicit
# follow-up request, still adjustable per layer via napari's own
# contrast slider if this default isn't right for a given run.
CONTRAST_MAX_STARTUP_FRACTION = 0.2


def _concentration_full_range(data):
    """(0, true max) of the (already log-transformed) data, with NO
    CONTRAST_MAX_STARTUP_FRACTION applied -- for contrast_limits_range=
    (the slider's own draggable bounds), not contrast_limits= (the
    slider's starting position). Confirmed by a user: without passing
    contrast_limits_range= explicitly, napari computes the slider's
    draggable bounds from whatever single-frame array the layer happened
    to be CONSTRUCTED with, not the full stack -- the max was stuck at
    whatever that one frame's own max was (reported as "the contrast max
    limit still 100," a leftover napari default, not this file's own
    0.4 startup fraction). Passing the real full-stack max here directly
    fixes that; CONTRAST_MAX_STARTUP_FRACTION only controls where the
    slider STARTS within this range, never what it can reach."""
    finite = np.asarray(data)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return (0.0, 1.0)
    upper = float(np.nanmax(finite))
    if CONC_SCALE["log"]:
        return (upper - 2 * LOG_DECADES, upper)
    if upper <= 0:
        upper = 1.0
    return (0.0, upper)


def _concentration_contrast_limits(data):
    """(0, true max * CONTRAST_MAX_STARTUP_FRACTION) of the (already
    transformed, via _conc_display) data -- the transform's own
    compression makes further percentile-clipping unnecessary; starting
    below the true max (rather than the data's own absolute peak) makes
    more of the mid-range visibly saturated/bright by default, per a
    user's explicit request that the max slider start turned down. Pass
    contrast_limits_range=_concentration_full_range(...) alongside this
    (see that function's own docstring) so the slider can still be
    dragged all the way up to the true max."""
    finite = np.asarray(data)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return (0.0, 1.0)
    if CONC_SCALE["log"]:
        upper = float(np.nanmax(finite))
        return (upper - LOG_DECADES, upper)
    upper = float(np.nanmax(finite)) * CONTRAST_MAX_STARTUP_FRACTION
    if upper <= 0:
        upper = 1.0
    return (0.0, upper)


# grid names shown; "auto" stays the name inside (caches, settings)
GRID_LABEL = {"auto": "equal-area", "latlon": "lat-lon"}


def conc_layer_name(quantity, grid, period, res_km=None, label=None):
    """Concentration layer names: "<quantity> (<grid>, <period>)", e.g. "water concentration
    (norkyst, monthly)", "total mass (sea, equal-area 10km, daily)", "... (norkyst, daily, filtered)"."""
    m = re.fullmatch(r"(.*) \((.*)\)", quantity)
    quantity, qualifier = (m.group(1), m.group(2)) if m else (quantity, None)
    size = {"auto": lambda: f" {res_km:g}km",
            "latlon": lambda: f" {res_km * 1000 / viewer_io.DEG_M:.3g}°"}.get(grid) if res_km else None
    grid = GRID_LABEL.get(grid, grid) + (size() if size else "")
    return f"{quantity} ({', '.join(p for p in (qualifier, grid, period, label) if p)})"


def _camera(viewer):
    """viewer.scene.camera (napari >= 0.9; viewer.camera is deprecated there), else viewer.camera"""
    scene = getattr(viewer, "scene", None)
    return scene.camera if scene is not None and hasattr(scene, "camera") else viewer.camera


def _fix_empty_vectors_in_3d():
    """napari 0.10 gives an empty 2D Vectors layer shown in 3D a placeholder mesh of (3, 4) vertices: vispy then
    fails at every redraw ("Last dimension should be 3 not 4"), e.g. after the velocity arrow is cleared; a
    (3, 3) placeholder instead"""
    from napari._vispy.layers.vectors import VispyVectorsLayer
    original = VispyVectorsLayer._on_data_change

    def _on_data_change(self):
        if len(self.layer._view_data) or self.layer._slice_input.ndisplay != 3 or self.layer.ndim != 2:
            return original(self)
        self.node.set_data(vertices=np.zeros((3, 3)), faces=np.array([[0, 1, 2]]),
                           face_colors=np.array([[0, 0, 0, 0]]))
        self.node.update()
        self._on_matrix_change()
    VispyVectorsLayer._on_data_change = _on_data_change


def _no_hover_value(layer):
    """no value under the mouse for napari's status line, which reads it in a thread of its own: it read a
    particles layer while a frame swapped its data and sizes (ValueError: shapes could not be broadcast);
    clicks pick particles with their own lookup"""
    layer._get_value = layer._get_value_3d = lambda *args, **kwargs: None
    return layer


def keep_screen_width(viewer, layer, px):
    """Hold a Shapes/Vectors layer's line width at px screen pixels as the camera zooms (napari's
    edge_width is in data units, so it would grow when zooming in). The layer controls' edge-width
    slider sets a new px."""
    shapes = isinstance(layer, napari.layers.Shapes)
    state = {"px": float(px), "ours": False}

    def _apply():
        zoom = _camera(viewer).zoom
        if not zoom > 0:
            return
        width = state["px"] / zoom
        state["ours"] = True
        try:
            if shapes:
                layer.current_edge_width = width
                if len(layer.data):
                    layer.edge_width = width
            else:
                layer.edge_width = width
        finally:
            state["ours"] = False

    def _from_slider():
        width = layer.current_edge_width if shapes else layer.edge_width
        state["px"] = float(np.max(width)) * _camera(viewer).zoom
        _apply()

    later = _debounce(_from_slider)
    layer.events.edge_width.connect(lambda *_: None if state["ours"] else later())
    _camera(viewer).events.zoom.connect(_debounce(_apply))
    _apply()

    def _scale(factor, lo=0.5, hi=20.0):
        state["px"] = float(np.clip(state["px"] * factor, lo, hi))
        _apply()
    _SCREEN_WIDTH_SCALE[id(layer)] = _scale
    return layer


_SCREEN_WIDTH_SCALE = {}  # id(layer) -> scale(factor): its width in screen pixels times factor
keep_screen_width.scale = lambda layer, factor: _SCREEN_WIDTH_SCALE[id(layer)](factor)


class _KeepViewOnResize(QObject):
    """When the canvas is resized or moved inside the window (a dock opening or closing beside it,
    the window resized), shift the camera by as much as the canvas centre moved, so the map stays
    where it is on screen and is only cropped or uncovered at the edges (napari keeps the camera
    centre in the middle of the canvas, which pans the map)"""

    def __init__(self, viewer, canvas):
        super().__init__(canvas)
        self._viewer, self._canvas = viewer, canvas
        self._centre = self._canvas_centre()
        canvas.installEventFilter(self)

    def _canvas_centre(self):
        c = self._canvas
        return c.mapTo(c.window(), QPoint(c.width() // 2, c.height() // 2))

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Resize, QEvent.Move):
            centre = self._canvas_centre()
            dx, dy = centre.x() - self._centre.x(), centre.y() - self._centre.y()
            self._centre = centre
            camera = _camera(self._viewer)
            if (dx or dy) and camera.zoom > 0:
                c = list(camera.center)
                c[-2] += dy / camera.zoom
                c[-1] += dx / camera.zoom
                camera.center = tuple(c)
        return False


def keep_view_on_resize(viewer):
    """Install _KeepViewOnResize on the napari canvas (best effort: a private napari attribute)"""
    try:
        canvas = viewer.window._qt_viewer.canvas.native
    except AttributeError:
        return None
    return _KeepViewOnResize(viewer, canvas)


def _pole_rows(projection):
    """(top, bottom, equator) display rows of a map whose poles are its top and bottom lines (latlon,
    Equal Earth, Mercator, ...), else None (a pole in the middle: polar or local projections)"""
    lons = np.array([-170.0, -90.0, 0.0, 90.0, 170.0])
    rows = []
    for lat in (85.0, -85.0):
        r = to_display_xy(lons, np.full(5, lat), projection)[0]
        if not np.all(np.isfinite(r)) or np.ptp(r) > 1e-6 * max(1.0, np.abs(r).max()):
            return None
        rows.append(float(r[0]))
    for i, lat in enumerate((90.0, -90.0)):  # the poles themselves when finite, else 85 (Mercator)
        r = float(to_display_xy(0.0, lat, projection)[0])
        if np.isfinite(r) and abs(r) < 1.5 * abs(rows[i]):  # Mercator's pole: huge, not inf
            rows[i] = r
    return rows[0], rows[1], float(to_display_xy(0.0, 0.0, projection)[0])


START_ZOOM_S = 0.3  # the glide to the start view


def smooth_zoom(viewer, projection, step=1.23, ease=0.35, ms=15, slow_ms=80, globe_ease=0.06):
    """2D: the mouse wheel zooms in a few frames instead of one jump (step per wheel notch, as napari),
    about the cursor; on a world map (_pole_rows) the view is kept between the poles, centred on
    the equator once it all fits, in the same frame as the zoom (napari's own wheel zoom is drawn
    before its camera events, so a fix there came a frame late)"""
    poles = _pole_rows(projection)
    camera = _camera(viewer)
    state = {"target": None, "anchor": None, "last": None, "ease": ease}
    timer = QTimer(viewer.window._qt_window)
    timer.setInterval(ms)

    def _row(row, zoom):
        if poles is None:
            return row
        top, bottom, equator = poles
        half = viewer.canvas.size[0] / zoom / 2
        return equator if 2 * half >= bottom - top else min(max(row, top + half), bottom - half)

    def _tick():
        z, target = camera.zoom, state["target"]
        if target is None or not z > 0:
            timer.stop()
            return
        now = time.perf_counter()
        dt_ms = 1000 * (now - state["last"]) if state["last"] is not None else ms
        state["last"] = now
        # by time, not frames: the same glide when a frame draws slower than ms (a big concentration
        # map), straight there when a frame takes longer than slow_ms
        if abs(np.log(target / z)) < 2e-3 or (dt_ms > slow_ms and state["ease"] == ease):
            new, state["target"] = target, None
        else:
            new = z * (target / z) ** (1 - (1 - state["ease"]) ** (min(dt_ms, slow_ms) / ms))
        c = list(camera.center)
        a = state["anchor"]
        c[-2] = a[0] + (c[-2] - a[0]) * z / new
        c[-1] = a[1] + (c[-1] - a[1]) * z / new
        c[-2] = _row(c[-2], new)
        camera.update({"center": tuple(c), "zoom": new})
        if state["target"] is None:
            timer.stop()
            state["last"] = None

    def _on_wheel(_viewer, event):
        if viewer.dims.ndisplay != 2 or not event.delta[1]:
            return
        state["target"] = (state["target"] or camera.zoom) * step ** float(event.delta[1])
        state["ease"] = ease
        state["anchor"] = tuple(event.position[-2:])
        event.handled = True
        if not timer.isActive():
            timer.start()
            _tick()

    def _fly(center, zoom):
        """animate to center (row, col) at zoom: a zoom about the point that ends there"""
        z, c = camera.zoom, np.array(camera.center[-2:])
        k = z / zoom
        if abs(1 - k) < 1e-3:
            camera.center = (*camera.center[:-2], *center)
            return
        state["target"], state["ease"] = zoom, globe_ease
        state["anchor"] = tuple((np.asarray(center) - c * k) / (1 - k))
        if not timer.isActive():
            timer.start()
            _tick()

    def _globe(_viewer=None):
        """g: the whole globe (a world map), else napari's reset view"""
        if viewer.dims.ndisplay != 2 or poles is None:
            viewer.reset_view()
            return
        top, bottom, equator = poles
        left, right = (float(to_display_xy(lon, 0.0, projection)[1]) for lon in (-180.0, 180.0))
        h, w = viewer.canvas.size
        _fly((equator, (left + right) / 2), 0.95 * min(h / (bottom - top), w / (right - left)))

    def _on_pan(*_):  # panning (and anything else moving the camera) past a pole
        if viewer.dims.ndisplay == 2 and camera.zoom > 0 and state["target"] is None:
            c = list(camera.center)
            row = _row(c[-2], camera.zoom)
            if abs(row - c[-2]) > 1e-9 * max(1.0, abs(row)):
                c[-2] = row
                camera.center = tuple(c)

    def _on_ndisplay(*_):
        camera.mouse_zoom = viewer.dims.ndisplay != 2  # 3D: napari's own
        state["target"] = None

    timer.timeout.connect(_tick)
    viewer.mouse_wheel_callbacks.append(_on_wheel)
    viewer.bind_key("g", _globe, overwrite=True)
    # napari's Alt+drag zoom box only while Alt is really down: after Alt+Tab the window can still think
    # it is (its release went to the other window), and every drag drew a box instead of panning
    for i, cb in enumerate(viewer.mouse_drag_callbacks):
        if getattr(cb, "__name__", "") == "drag_to_zoom":
            def _drag_to_zoom(v, event, _cb=cb):
                if QApplication.queryKeyboardModifiers() & Qt.AltModifier:
                    yield from _cb(v, event) or ()
            viewer.mouse_drag_callbacks[i] = _drag_to_zoom
    viewer.dims.events.ndisplay.connect(_on_ndisplay)
    camera.events.center.connect(_on_pan)
    camera.events.zoom.connect(_on_pan)
    _on_ndisplay()
    return _tick


_SPRITE = codecs.decode("XSQ", "rot13")


def sprite_markers(viewer, points_layer):
    """Particles drawn as a small picture (sprite), in a screen-sized image layer on top of the particles,
    redrawn when they or the camera change (napari has no image markers); size in its own panel"""
    import urllib.request
    from qtpy.QtGui import QImage, QPainter
    path = Path(viewer_io.GRID_CACHE_DIR).expanduser() / "sprite.img"
    try:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(urllib.request.urlopen(base64.b64decode("aHR0cHM6Ly9naXRodWIuY29tL2tudXRmcm9kZS5wbmc/c2l6ZT02NA==").decode(), timeout=20).read())
        qimage = QImage()
        if not qimage.loadFromData(path.read_bytes()):
            raise ValueError(f"{path} is not an image")
        qimage = qimage.convertToFormat(QImage.Format_RGB888)
        stride = qimage.bytesPerLine()
        raw = np.frombuffer(qimage.constBits().asstring(stride * qimage.height())
                            if hasattr(qimage.constBits(), "asstring") else bytes(qimage.constBits()), np.uint8)
        picture = raw.reshape(qimage.height(), stride)[:, :3 * qimage.width()].reshape(
            qimage.height(), qimage.width(), 3).copy()
    except Exception as err:
        log(f"sprites: no picture ({type(err).__name__}: {err})")
        return None
    canvas = viewer.window._qt_viewer.canvas.native
    layer = viewer.add_image(np.zeros((1, 1, 4), np.uint8), name=_SPRITE, rgb=True)
    viewer.layers.selection.active = points_layer  # clicks still pick particles
    sizes = {}
    ref_zoom = [None]  # the zoom the size is for: the pictures grow and shrink with the map

    def _sized(px):
        if px not in sizes:  # resized and cut round, alpha 0 outside
            if len(sizes) > 32:
                sizes.clear()
            idx = (np.arange(px) * picture.shape[0] / px).astype(int)
            small = picture[idx][:, idx]
            yy, xx = np.mgrid[:px, :px] - (px - 1) / 2
            round_ = (yy ** 2 + xx ** 2) <= (px / 2) ** 2
            sizes[px] = np.dstack([small, np.where(round_, 255, 0)]).astype(np.uint8)
        return sizes[px]

    def _draw():
        camera = _camera(viewer)
        h, w = canvas.height(), canvas.width()
        if camera.zoom <= 0 or h < 2 or w < 2:
            return
        top_left = np.array(camera.center[-2:]) - np.array([h, w]) / 2 / camera.zoom
        pts = np.asarray(points_layer.data)[:, -2:] if points_layer.visible else np.empty((0, 2))
        ref_zoom[0] = ref_zoom[0] or camera.zoom
        px = int(np.clip(round(size.value() * camera.zoom / ref_zoom[0]), 2, 1024))
        screen = np.rint((pts - top_left) * camera.zoom).astype(int) - px // 2
        screen = screen[(screen[:, 0] > -px) & (screen[:, 0] < h) & (screen[:, 1] > -px) & (screen[:, 1] < w)]
        icon = np.ascontiguousarray(_sized(px)[..., [2, 1, 0, 3]])  # BGRA: QImage's ARGB32 in memory
        qicon = QImage(icon.data, px, px, 4 * px, QImage.Format_ARGB32)
        canvas_image = QImage(w, h, QImage.Format_ARGB32)
        canvas_image.fill(0)
        painter = QPainter(canvas_image)  # Qt copies the pictures, far faster than numpy per particle
        for r, c in screen[:5000].tolist():
            painter.drawImage(c, r, qicon)
        painter.end()
        layer.data = np.frombuffer(canvas_image.constBits(), np.uint8).reshape(h, w, 4)[..., [2, 1, 0, 3]]
        layer.scale = (1 / camera.zoom, 1 / camera.zoom)
        layer.translate = tuple(top_left)

    def _draw_logged():
        try:
            _draw()
        except Exception:
            import traceback
            log(f"sprites: drawing failed:\n{traceback.format_exc()}")

    redraw = _debounce(_draw_logged, delay_ms=60)
    redraw_settled = _debounce(_draw_logged, delay_ms=400)  # the size box: once the clicking stops
    panel = QWidget()
    row = QHBoxLayout(panel)
    row.addWidget(QLabel("size (px)"))
    size = QSpinBox()
    size.setKeyboardTracking(False)  # a typed value on Enter or leaving the box
    size.setRange(4, 128)
    size.setValue(20)
    size.valueChanged.connect(lambda _v: redraw_settled())
    row.addWidget(size)
    viewer.window.add_dock_widget(panel, name=_SPRITE, area="left")
    # a new frame's positions replace the points' data with its events blocked (update_frame): watched
    shown = [None]

    def _check_frame():
        if points_layer.data is not shown[0]:
            shown[0] = points_layer.data
            _draw_logged()

    watch = QTimer(canvas)
    watch.timeout.connect(_check_frame)
    watch.start(100)
    _camera(viewer).events.center.connect(lambda *_: redraw())
    _camera(viewer).events.zoom.connect(lambda *_: redraw())
    points_layer.events.visible.connect(lambda *_: redraw())
    # the dots under the pictures: transparent while the pictures are shown, still there for clicks
    opacity = points_layer.opacity
    layer.events.visible.connect(lambda *_: setattr(points_layer, "opacity", 0.0 if layer.visible else opacity))
    points_layer.opacity = 0.0
    QTimer.singleShot(1600, redraw)
    log("sprites on")
    return layer


def list_when_used(viewer, layer, below=None, on_listed=None):
    """Keep a helper layer (made with napari.layers.X, not viewer.add_X) out of the layer list
    until it first has data; then add it, under the layer named `below` (or the first listed of
    several names) if given, else on top, and call on_listed(layer). Returns the layer;
    list_when_used.now(layer) adds it at once (e.g. a Shapes layer about to be drawn on)."""
    def _list(*_):
        if layer in viewer.layers:
            return
        under = next((name for name in ([below] if isinstance(below, str) else below or [])
                      if name in viewer.layers), None)
        if under is not None:
            viewer.layers.insert(viewer.layers.index(under), layer)
        else:
            viewer.layers.append(layer)
        if on_listed is not None:
            on_listed(layer)

    layer.events.data.connect(lambda event=None: _list() if len(layer.data) else None)
    _LIST_NOW[id(layer)] = _list
    return layer


_LIST_NOW = {}  # id(layer) -> add it to the layer list now
list_when_used.now = lambda layer: _LIST_NOW[id(layer)]()


def _gl_renderer(viewer):
    """which OpenGL draws the map: the graphics card, or the processor (software, slow)"""
    try:
        from vispy.gloo import gl
        viewer.window._qt_viewer.canvas.native.makeCurrent()
        renderer = gl.glGetParameter(gl.GL_RENDERER)
        version = gl.glGetParameter(gl.GL_VERSION)
    except Exception as err:
        return f"OpenGL: could not tell ({err!r})"
    if any(k in renderer.lower() for k in ("llvmpipe", "softpipe", "swrast", "software")):
        return f"OpenGL: {renderer} -- software, on the processor, NOT the GPU (slow 3D)"
    return f"OpenGL: {renderer} ({version}) -- the GPU draws the map"


def set_shapes_data(layer, shapes, shape_type):
    """layer.data = (shapes, shape_type), also in 3D: napari's Shapes (0.10 too) makes new shapes with the
    viewer's displayed dimensions, 3, which a 2D layer's vertices do not fit (its redraw takes the smaller
    of those and the layer's ndim), so meanwhile it is given the layer's ndim"""
    import dataclasses
    holder = getattr(layer, "_slicing_state", layer)  # napari >= 0.6 keeps the slice input there
    shown = holder._slice_input
    if shown.ndisplay > layer.ndim:
        holder._slice_input = dataclasses.replace(shown, ndisplay=layer.ndim)
    try:
        layer.data = (shapes, [shape_type] * len(shapes))
    finally:
        holder._slice_input = shown


_CANVAS_STATUS = {}  # id(viewer) -> {line key: text}
_CANVAS_STATUS_HIDDEN = set()  # id(viewer) while Zen hides the box


def set_canvas_status(viewer, key, text):
    """One line (by key: "particles", "trajectories", "hover", top down) of the text box in the canvas'
    bottom-left corner; empty text removes the line"""
    lines = _CANVAS_STATUS.setdefault(id(viewer), {})
    if lines.get(key, "") == text:
        return
    lines[key] = text
    overlay = viewer.canvas.overlays.text
    overlay.position = "bottom_left"
    overlay.font_size = 11
    overlay.color = "white"
    overlay.box = True
    shown = [lines[k] for k in ("particles", "trajectories", "seafloor", "hover") if lines.get(k)]
    overlay.text = "\n".join(shown)
    overlay.visible = bool(shown) and id(viewer) not in _CANVAS_STATUS_HIDDEN


def hide_canvas_status(viewer, hidden):
    """hide (Zen) or show again the bottom-left text box"""
    (_CANVAS_STATUS_HIDDEN.add if hidden else _CANVAS_STATUS_HIDDEN.discard)(id(viewer))
    viewer.canvas.overlays.text.visible = not hidden and any(_CANVAS_STATUS.get(id(viewer), {}).values())


def _setup_hover_readout(viewer, hover_layers):
    """Show the value of the cell under the mouse cursor, without clicking,
    in a text box on the canvas: the topmost VISIBLE concentration/total-mass
    layer that has a value there. A NaN cell is drawn transparent, so the
    search goes on to the layer below, which is what's actually seen.

    Only mesh (Surface) layers -- --grid havtrykk's Image layers aren't
    supported. The real value is _conc_value of the displayed vertex value (the
    layers show _conc_display), so it follows every frame/
    period update with no extra bookkeeping. Cell lookup structures are
    built in a background thread at startup (a few seconds for a full
    Norkyst mesh); until then the readout stays empty for that mesh.
    Returns add(layer, units) for layers made later (e.g. by the concentration panel).
    """
    hover_units = {id(layer): units for layer, units in hover_layers
                   if layer is not None and hasattr(layer, "vertex_values")}
    hover_layers = [layer for layer, _units in hover_layers if id(layer) in hover_units]
    locators = {}  # mesh key -> _QuadMeshLocator; layers on the same mesh share one

    def _mesh_key(layer):
        v = layer.vertices
        return (len(v), tuple(v[0]), tuple(v[-1]))

    def _build_locators():
        for layer in hover_layers:
            key = _mesh_key(layer)
            if key not in locators:
                t0 = time.perf_counter()
                locators[key] = _QuadMeshLocator(layer.vertices)
                log(f"hover readout: cell lookup ready for {layer.name} "
                    f"({len(layer.vertices) // 4} cells, {time.perf_counter() - t0:.1f}s)")

    threading.Thread(target=_build_locators, daemon=True).start()
    building = set()

    def _build_later(layer, key):
        building.add(key)
        vertices = layer.vertices
        threading.Thread(target=lambda: locators.__setitem__(key, _QuadMeshLocator(vertices)),
                         daemon=True).start()


    def _on_mouse_move(_viewer, event):
        point = np.asarray(event.position[-2:], dtype=np.float64)
        text = ""
        for layer in reversed(list(viewer.layers)):
            units = hover_units.get(id(layer))
            if units is None or not layer.visible or layer.opacity <= 0:
                continue
            key = _mesh_key(layer)
            locator = locators.get(key)
            if locator is None:
                if key not in building:
                    _build_later(layer, key)  # mesh changed since startup
                continue
            quad = locator.find(point)
            if quad < 0:
                continue
            value = float(layer.vertex_values[4 * quad])
            if not np.isfinite(value):
                continue
            text = f"{layer.name}: {_conc_value(value):.3g} {units}"
            break
        if not text and add.fallback is not None and viewer.dims.ndisplay == 2:
            text = add.fallback(point)
        set_canvas_status(viewer, "hover", text)

    viewer.mouse_move_callbacks.append(_on_mouse_move)

    def add(layer, units):
        if layer is not None and hasattr(layer, "vertex_values") and id(layer) not in hover_units:
            hover_units[id(layer)] = units
            hover_layers.append(layer)
    add.fallback = None  # fallback(point) -> the text where no concentration is shown (the seafloor's depth)

    return add


def _sync_layer_from_primary(primary_layer, follower_layer):
    """One-directional live sync of contrast_limits/gamma/colormap: whenever
    the user adjusts one of these on primary_layer (e.g. via napari's own
    layer-controls GUI), push the same value onto follower_layer too.
    Deliberately NOT bidirectional -- requested explicitly: manually
    adjusting the follower (e.g. an --extra-grids topaz5 layer) should NOT
    sync back onto the primary (norkyst) layer. Used to keep a grid's
    concentration/total-mass layer visually comparable to its primary-grid
    equivalent without the user having to match sliders by hand.
    """
    if primary_layer is None or follower_layer is None:
        return

    def _push_contrast(event=None):
        follower_layer.contrast_limits = primary_layer.contrast_limits

    def _push_gamma(event=None):
        follower_layer.gamma = primary_layer.gamma

    def _push_colormap(event=None):
        follower_layer.colormap = primary_layer.colormap

    primary_layer.events.contrast_limits.connect(_push_contrast)
    primary_layer.events.gamma.connect(_push_gamma)
    primary_layer.events.colormap.connect(_push_colormap)
    # Also sync immediately, not just on the next change -- otherwise the
    # two layers start out independently auto-scaled (see
    # make_concentration_layers' own per-layer-auto-contrast comment) and
    # only converge once the user happens to touch the primary's sliders.
    _push_contrast()
    _push_gamma()
    _push_colormap()


def _expand_contrast_range(layer, data_log):
    """Widen layer.contrast_limits_range's upper bound to cover data_log's
    own max, if it's currently larger than whatever the range already
    covers -- for the 'instantaneous' (--conc-period none) concentration
    layers, where the true max isn't knowable up front the way it is for
    the precomputed daily/weekly/monthly stacks (see
    _concentration_full_range): only the FIRST frame's data exists at
    construction time, and later frames (as particles spread/concentrate)
    can exceed it. Without this, the slider's draggable range stays stuck
    at whatever frame 0 happened to show, same underlying bug a user
    already reported for the stack-based layers before
    contrast_limits_range= was added there."""
    finite = np.asarray(data_log)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return
    new_max = float(np.nanmax(finite))
    lo, hi = layer.contrast_limits_range
    if new_max > hi:
        layer.contrast_limits_range = (lo, new_max)


# Real physical units of the concentration layers -- fixed by
# conc_map_havtrykk.grid_concentration's own mass_unit="ug" default, never
# overridden anywhere in this viewer: water sums to ug/m3 == ng/L (shown
# as just "ng/L", the more commonly used form of the same unit -- "ug/m3"
# alongside it was redundant), sediment sums to ug/kg d.w. (a settled
# particle's mass is reported per kg DRY sediment, not a volume -- see
# grid_concentration's docstring).
PERIOD_MODES = ("hourly", "2-hourly", "3-hourly", "6-hourly", "12-hourly", "daily", "weekly", "monthly")

LAND_LAYER_NAMES = {"norkyst": "land (Norkyst)", "model": "land (model)", "gshhg": "land (GSHHG)",
                    "topaz5": "land (TOPAZ5)"}
COARSE_LAND_NAME = "land (GSHHG, coarse)"  # around the detailed land, for the view zoomed out


def clip_land(mesh, bounds, margin_deg):
    """a land mesh (vertices as lat, lon) with only the faces that have a vertex in bounds + margin_deg, the
    hole of the coarse land: a curvilinear grid's land (TOPAZ5, Norkyst) taken by index ranges reaches far
    beyond the box"""
    vertices, faces, values = mesh
    return vertices, clip_faces(vertices[:, 0], vertices[:, 1], faces, bounds, margin_deg), values


def clip_faces(lat, lon, faces, bounds, margin_deg):
    """the faces with a vertex in bounds + margin_deg (see clip_land)"""
    if not len(faces):
        return faces
    lat_min, lat_max, lon_min, lon_max = bounds
    inside = ((lat >= lat_min - margin_deg) & (lat <= lat_max + margin_deg)
              & (lon >= lon_min - margin_deg) & (lon <= lon_max + margin_deg))
    return faces[inside[faces].any(axis=1)]


def all_land_names():
    """Names of every land layer the viewer makes (both coastlines, whichever is current)"""
    coastlines = [f"land ({name})" for name in viewer_io.COASTLINE_NAMES.values()]
    return tuple(dict.fromkeys([COARSE_LAND_NAME, "land (TOPAZ5 beyond Norkyst)", *LAND_LAYER_NAMES.values(),
                                *coastlines]))


LAND_CONTRAST_LIMITS = (0.0, 1.6)  # land meshes are all 1.0: mid grey with the gray colormap
def land_detail_m(vertices, faces):
    """Detail of a land mesh, for picking the finer of two: the median cell side of a cell mesh
    (4 vertices, 2 triangles per cell), else (coastline polygons) the coastline's nominal detail"""
    if len(faces) == 0 or len(vertices) != 2 * len(faces):
        return viewer_io.COASTLINE_DETAIL_M[viewer_io.COASTLINE]
    quads = vertices.reshape(-1, 4, 2)
    dlat = quads[:, 1, 0] - quads[:, 0, 0]
    dlon = (quads[:, 1, 1] - quads[:, 0, 1]) * np.cos(np.radians(quads[:, 0, 0]))
    return float(np.median(np.hypot(dlat, dlon)) * 111_000)


BACKDROP_LAYERS = ("seafloor (map, around)", "seafloor (map, ETOPO1)", "seafloor (map)", "depth lines",
                   "bathymetry")  # bottom up


def backdrop_to_bottom(viewer):
    """the seafloor drawn on the map (and --show-bathymetry's) under everything else: land, concentration"""
    for k, name in enumerate(n for n in BACKDROP_LAYERS if n in viewer.layers):
        viewer.layers.move(viewer.layers.index(name), k)


def sort_land_layers(viewer):
    """The land layers together, coarsest at the bottom, so a coarse mask (TOPAZ) never hides a finer one"""
    layers = [viewer.layers[n] for n in all_land_names() if n in viewer.layers]
    if not layers:
        return
    base = min(viewer.layers.index(layer) for layer in layers)
    for k, layer in enumerate(sorted(layers, key=lambda layer: -layer.metadata.get("land_detail_m", 0.0))):
        viewer.layers.move(viewer.layers.index(layer), base + k)


# the land that goes with each concentration grid (--land auto)
GRID_LAND = {"norkyst": "norkyst", "topaz5": "topaz5", "model": "model"}
MODEL_LAND_BOXES = {"norkyst": (54.2, 75.7, -4.6, 37.5), "topaz5": (41.5, 90.0, -180.0, 180.0)}  # their grids' lat/lon

TOTAL_LABEL = "total mass"  # "total <weight_name>": total activity, total individuals, ...
WATER_CONCENTRATION_UNITS = "ng/L"
SEDIMENT_CONCENTRATION_UNITS = "μg/kg d.w."


class ConcentrationColorbarWidget(QWidget):
    compound = ""  # the run's chemical, in each bar's title
    """Mirrors what's ACTUALLY on screen for each visible concentration
    layer, including live edits -- a colorbar built once from a fixed
    norm/colormap (the first version of this widget) goes stale the
    moment someone drags napari's own contrast-limits/gamma slider OR
    picks a different colormap from the layer panel's dropdown, all of
    which are confirmed to have real, working effect on the rendered
    layer (unlike the unrelated histogram-preview "log" toggle documented
    on _conc_display). This widget listens to layer.events.
    contrast_limits/.events.gamma/.events.colormap on each entry's layer
    and redraws on every change, so it always matches the layer.

    groups: {role ("Water"/"Sediment"): [(grid_label, layer, units), ...]}
    -- one bar is drawn per role, for whichever layer in that role's group
    is both .visible AND topmost in viewer.layers (napari: later index =
    drawn on top), not a layer fixed at construction time. With
    --extra-grids, toggling which grid's layer is visible (or moving one
    above another) changes which grid's colorbar is shown, instead of
    always showing the --grid passed on the CLI regardless of what's
    actually on screen (confirmed confusing to a user). If no layer in a
    role's group is visible, that role's bar is left blank.

    Internally each layer's data is transformed by _conc_display
    and napari itself colors it via ((v-lo)/(hi-lo))**gamma before the
    colormap lookup -- matplotlib's PowerNorm implements that exact
    formula (plain Normalize does not support gamma at all), so using it
    here keeps the bar's color GRADIENT pixel-equivalent to the layer,
    not just its end points. Tick LABELS are converted back with
    _conc_value (the bar's value axis stays in display units, matching
    contrast_limits' own units) so what's printed is a real, readable
    concentration number.

    set_marker(water_value, sediment_value) draws a horizontal line (plus
    its real-unit value as text) on the relevant bar(s) at whatever cell
    was just shift-clicked (see on_point_click/get_cell_value) -- "where
    does this cell's concentration actually fall on the scale," which a
    plain colorbar with no such marker can't show. (None, None) clears it
    (e.g. on deselect).
    """

    def __init__(self, viewer, groups):
        """viewer: the napari.Viewer, read live (via .layers) to find each
        role's topmost-visible layer -- never snapshotted, so a later
        reorder/visibility toggle is picked up automatically.

        groups: {role: [(grid_label, layer, units), ...]} -- every
        concentration layer that exists for that role (primary --grid
        plus every --extra-grids entry), not just the primary's."""
        super().__init__()
        self._viewer = viewer
        self._groups = {}
        self._connected = set()  # id() of layers whose events are connected
        self._marker = {}  # role -> real concentration value, or absent/None
        self._fig = Figure(figsize=(6, 2.0 * max(len(groups), 1)))
        self._canvas = FigureCanvasQTAgg(self._fig)
        layout = QVBoxLayout(self)
        layout.addWidget(self._canvas)
        # Reordering (e.g. an extra grid's layer dragged above the
        # primary's, or main()'s own viewer.layers.move() calls) changes
        # which layer is "on top" -- reordered is the evented-list event
        # napari's LayerList fires after any such change (confirmed in
        # this version's napari.utils.events.containers; if a future
        # napari version renames it, this connect would need updating --
        # not verifiable from this environment without a live napari).
        self._viewer.layers.events.reordered.connect(self._on_layer_changed)
        self._viewer.layers.events.removed.connect(self._on_layer_changed)
        self.set_groups(groups)

    def set_groups(self, groups):
        """Replace the groups, e.g. once the Concentration panel has made its layers"""
        self._groups = groups
        # Without an explicit floor, the left dock panel's own layout
        # compresses this canvas down to a sliver (confirmed: "very thin"
        # by default) -- a concrete pixel minimum, not just the figsize,
        # is what actually guarantees it real vertical room there.
        self._canvas.setMinimumHeight(160 * max(len(groups), 1))
        for _entries in groups.values():
            for _, layer, _ in _entries:
                if id(layer) in self._connected:
                    continue
                self._connected.add(id(layer))
                layer.events.contrast_limits.connect(self._on_layer_changed)
                layer.events.gamma.connect(self._on_layer_changed)
                layer.events.colormap.connect(self._on_layer_changed)
                layer.events.visible.connect(self._on_layer_changed)
        self.refresh()

    def _on_layer_changed(self, event=None):
        self.refresh()

    def _active_entry(self, role):
        """(grid_label, layer, units) for whichever layer in this role's
        group is visible and topmost (highest index in viewer.layers), or
        None if nothing in the group is currently visible."""
        entries = self._groups.get(role, [])
        layer_order = list(self._viewer.layers)
        visible = [e for e in entries if e[1].visible and e[1] in layer_order]
        if not visible:
            return None
        return max(visible, key=lambda e: layer_order.index(e[1]))

    def set_marker(self, water_value=None, sediment_value=None):
        self._marker = {"Water": water_value, "Sediment": sediment_value}
        self.refresh()

    def refresh(self):
        self._fig.clear()
        roles = list(self._groups.keys())
        # Horizontal bars stacked in rows (not side-by-side columns) --
        # requested so the widget can go back in a docked panel instead
        # of a floating window; a wide-but-short dock (e.g. "bottom")
        # fits stacked horizontal bars far better than the vertical
        # bars' narrow-but-tall shape did.
        axes = self._fig.subplots(max(len(roles), 1), 1, squeeze=False)[:, 0]
        for ax, role in zip(axes, roles):
            active = self._active_entry(role)
            if active is None:
                ax.set_title(f"{role}\n(none visible)", fontsize=8, pad=14)
                ax.axis("off")
                continue
            grid_label, layer, units = active
            label = f"{role} ({grid_label})"
            lo, hi = (float(layer.contrast_limits[0]), float(layer.contrast_limits[1]))
            if hi <= lo:
                hi = lo + 1.0
            gamma = max(float(layer.gamma), 1e-3)
            # layer.colormap is napari's own Colormap object -- its
            # .colors array is only the sparse CONTROL-POINT colors (e.g.
            # napari's built-in "green" is just 2 entries: black and
            # green), not a dense LUT. Wrapping that directly in
            # ListedColormap was a bug: ListedColormap treats each entry
            # as one flat, solid bin, so 2 colors rendered as one hard
            # black/green split down the middle instead of a gradient.
            # .map(...) is napari's own evaluator, honoring its controls/
            # interpolation the same way the actual layer rendering does
            # -- sampling it densely and handing the smooth result to
            # ListedColormap keeps both the live colormap-tracking AND a
            # real gradient.
            cmap = ListedColormap(layer.colormap.map(np.linspace(0.0, 1.0, 256)))
            norm = PowerNorm(gamma=gamma, vmin=lo, vmax=hi)
            sm = ScalarMappable(norm=norm, cmap=cmap)
            cb = self._fig.colorbar(sm, cax=ax, orientation="horizontal")
            # 5 ticks, not 6 -- fewer labels means more horizontal room
            # between each one, which matters more than it sounds: with 6
            # crammed into a narrow panel, adjacent tick labels visibly
            # overlapped into unreadable overlaid text (confirmed by a
            # user screenshot, back when this was a vertical bar -- same
            # crowding risk applies along the x-axis now).
            tick_pos = np.linspace(lo, hi, 5)
            cb.set_ticks(tick_pos)
            cb.set_ticklabels([f"{_conc_value(t):.3g}" for t in tick_pos])
            cb.ax.tick_params(labelsize=7)
            ax.set_title(f"{self.compound + ', ' if self.compound else ''}{label} [{units}]", fontsize=8, pad=6)
            marker_value = self._marker.get(role)
            if marker_value is not None:
                log_val = float(_conc_display(marker_value))
                log_val = lo if not np.isfinite(log_val) else min(max(log_val, lo), hi)
                ax.axvline(log_val, color="black", linewidth=2.0)
                ax.text(log_val, 1.6, f"{marker_value:.3g}", ha="center", fontsize=7,
                        color="black", clip_on=False)
        self._fig.tight_layout()
        self._canvas.draw_idle()


# Written by _setup_crash_logging() at startup; stays None (log() then only
# prints to stdout) if that's never called, e.g. if viewer_io/this module is
# imported from a test script rather than run as the app.
_LOG_FH = [None]
_DEBUG = [False]  # --debug: every log line in the terminal too
_VERBOSE_LOG = [False]  # --verbose-log: the detailed lines (each frame, each click) in the log file too
_RECENT = collections.deque(maxlen=30)  # the last detailed lines left out, written before an error


def _rss_gb() -> float:
    """This process's resident memory in GB (Linux), nan if unknown"""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return float("nan")


def log(msg: str, show: bool = False, verbose: bool = False) -> None:
    """Timestamped breadcrumb to (once _setup_crash_logging has run) a per-run
    log file, flushed immediately after every call; to stdout too with
    --debug, or show=True.

    This exists because of a real, still-unexplained failure mode: the app
    sometimes dies with "Aborted (core dumped)" and no catchable Python
    traceback -- a native-level crash (segfault/abort inside a C extension,
    e.g. Qt/vispy/OpenGL), which by definition can't be caught by a Python
    try/except. The only way to localize those after the fact is an
    external trail of "what was happening" written to disk BEFORE the
    crash, which is exactly what this gives: each call flushes immediately
    rather than buffering, so the log file's last lines survive even a hard
    process kill.

    verbose: a detailed line (each frame, each click), in the file only with --verbose-log or --debug;
    otherwise the last of them are written just before an error's line.
    """
    line = f"[{datetime.datetime.now().isoformat(timespec='milliseconds')}] {msg}"
    if show or _DEBUG[0] or _LOG_FH[0] is None:
        print(line, flush=True)
    fh = _LOG_FH[0]
    if verbose and not (_VERBOSE_LOG[0] or _DEBUG[0]):
        _RECENT.append(line)
        fh = None
    if fh is not None:
        if _RECENT and ("Traceback" in msg or "failed" in msg or "Error" in msg):
            fh.write(f"(the last {len(_RECENT)} detailed lines before it; all of them with --verbose-log)\n"
                     + "".join(r + "\n" for r in _RECENT))
            _RECENT.clear()
        fh.write(line + "\n")
        fh.flush()
    if _LOG_HOOKS and threading.current_thread() is threading.main_thread():
        for hook in list(_LOG_HOOKS):
            hook()


SPINNER = "\u25d0\u25d3\u25d1\u25d2"  # a busy button's frames: a circle half filled, turning
_LOG_HOOKS = []  # called at each log line on the GUI thread: a busy button's next frame while it is blocked


def _setup_crash_logging(log_path: Path, argv: list) -> None:
    """Open log_path and point faulthandler at it.

    faulthandler.enable() installs handlers for SIGSEGV/SIGFPE/SIGABRT/
    SIGBUS/SIGILL that dump a Python-level stack of every thread to the
    given file before the process dies -- this is a DIFFERENT mechanism
    from the "Fatal Python error: none_dealloc ..." banner already seen
    once without any of this setup (that one is CPython's own internal
    fatal-error path, triggered independently for that specific class of
    interpreter-level corruption, and goes to stderr regardless). This
    additionally covers plain native segfaults, which otherwise leave
    nothing at all to look at.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "a", buffering=1)
    _LOG_FH[0] = fh
    faulthandler.enable(file=fh, all_threads=True)
    print(f"Log: {log_path}" + ("" if _DEBUG[0] else " (--debug: in the terminal too)"), flush=True)
    log("=== alibi starting ===")
    log(f"argv: {argv}")
    try:
        from napari.utils.info import sys_info
        log("System info:\n" + sys_info(as_html=False))
    except Exception as e:
        log(f"sys_info() failed: {e!r}")


def _choose_in_terminal(title, options, default=0):
    """The index of one of options, picked in the terminal with Up/Down and Enter, or its number; Esc or q:
    the last (exit). None without a terminal."""
    import termios
    import tty
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    fd, current = sys.stdin.fileno(), default
    print(title + "  (Up/Down and Enter, or the number)", flush=True)

    def draw(first=False):
        if not first:
            sys.stdout.write(f"\x1b[{len(options)}A")
        for k, option in enumerate(options):
            mark = "\x1b[7m>" if k == current else " "
            sys.stdout.write(f"\x1b[2K {mark} {k + 1}. {option}\x1b[0m\n")
        sys.stdout.flush()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        draw(first=True)
        while True:
            key = os.read(fd, 8).decode(errors="ignore")
            if key in ("\x1b[A", "\x1bOA"):
                current = (current - 1) % len(options)
            elif key in ("\x1b[B", "\x1bOB"):
                current = (current + 1) % len(options)
            elif key in ("\r", "\n"):
                return current
            elif key in ("\x1b", "q", "Q"):
                return len(options) - 1
            elif key.isdigit() and 1 <= int(key) <= len(options):
                current = int(key) - 1
                draw()
                return current
            draw()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def _load_steps(ds, every):
    """step_hours/output_hours/every for viewer_io.load_memory_advice"""
    times = ds["time"].values
    step = float(np.median(np.diff(times)) / np.timedelta64(1, "h")) if len(times) > 1 else 1.0
    return dict(step_hours=step, output_hours=step / ds.attrs.get("odv_time_stride", 1), every=every)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, nargs="?", help="OpenDrift output file, "
                                            "a folder or quoted glob of them, or the same of LADIM output, or Parcels output "
                                            "(.parquet, .zarr)")
    p.add_argument("--demo", action="store_true",
                   help="Open a small synthetic run instead (make_demo.py, written once to the cache folder)")
    p.add_argument("--conc-period",
                   choices=("none", "instantaneous", *PERIOD_MODES), default="none",
                   help="Concentration map: 'none' (default) shows only the particles; "
                        "'hourly'/'2-hourly'/'3-hourly'/'6-hourly'/'12-hourly'/'daily'/'weekly'/'monthly' precompute period-averaged water+"
                        "sediment concentrations once at startup (layers start hidden unless "
                        "--show-water-concentration/--show-sediment-concentration are given); "
                        "'instantaneous' recomputes from the particle positions every frame.")
    p.add_argument("--conc-scale", choices=("log", "linear"), default="log",
                   help=f"Colour scale of the concentration layers: 'log' (default; {LOG_DECADES} factors of "
                        "10 below the max, empty cells transparent) or 'linear'. Also the Concentration "
                        "panel's colours choice.")
    p.add_argument("--mode", dest="conc_period", default=argparse.SUPPRESS, help=argparse.SUPPRESS,
                   choices=("particles", "instantaneous", *PERIOD_MODES))
    p.add_argument("--grid", choices=("equal-area", "auto", "latlon", "model", "havtrykk", "norkyst", "topaz5"),
                   default=None,
                   help="'model': the cells, land mask and depth of the ocean model "
                        "the run used, from the reader file/URL recorded in the output "
                        "(or --grid-file). 'equal-area' (also 'auto'): a regular equal-area grid over the particles' "
                        "extent (--conc-res-km), land from roaring_landmask; any output. 'latlon': the same with "
                        "cells of equal size in degrees (--conc-cell-deg), so smaller in area towards the poles. "
                        "Default: model when that file/URL can be opened, else equal-area. "
                        "norkyst/topaz5 come from THREDDS unless the config gives local files; havtrykk/topaz5 need skip (data.skip_dir). "
                        "norkyst/topaz5/havtrykk are cut to the particles' extent, unless maps on the whole grid "
                        "are cached already (conc_stack.py); Export's 'full grid' writes the whole grid. "
                        "PRIMARY grid conc_map_havtrykk.py bins concentration onto, only "
                        "used when --conc-period is not 'particles'. Drives the cell-ranking / "
                        "colorbar features.")
    p.add_argument("--extra-grids", nargs="*", default=[],
                   choices=("havtrykk", "norkyst", "topaz5"),
                   help="Additional grids to ALSO compute concentration on, each as its "
                        "own display-only layer stacked below the primary (norkyst over "
                        "havtrykk over topaz5). Each grid keeps its own independent "
                        "auto-scaled contrast by default -- pass --sync-colorscale to "
                        "compare them on one shared scale instead.")
    p.add_argument("--sync-colorscale", action="store_true",
                   help="Share one contrast scale (per water/sediment) across the "
                        "primary --grid and all --extra-grids, instead of each "
                        "auto-scaling independently. Independent (default) is right "
                        "when comparing isolated/sparse particles, where per-cell "
                        "concentration legitimately scales with cell size (topaz5's "
                        "6.25km cells read far lower than norkyst's 0.8km cells for "
                        "the same mass); shared is right for dense/uniform regions "
                        "(e.g. Kattegat), where concentration should converge across "
                        "grids regardless of cell size, and independent scaling makes "
                        "that convergence invisible.")
    p.add_argument("--zlevels", type=float, nargs="+", default=[-50.0],
                   help="Depth band boundaries for concentration modes (default: "
                        "-50), same as conc_map_havtrykk.py's own --zlevels. Pass "
                        "explicitly (e.g. --zlevels, no values) is not supported by "
                        "argparse for turning this off -- use --conc-period none "
                        "instead if no concentration overlay is wanted at all.")
    p.add_argument("--surface-only", action=argparse.BooleanOptionalAction, default=True,
                   help="Concentration modes: keep only the shallowest z-band "
                        "(requires --zlevels), same as conc_map_havtrykk.py's "
                        "--surface-only. Default: on. Pass --no-surface-only for "
                        "all depth bands instead of just the surface one.")
    p.add_argument("--weights", type=Path, default=None,
                   help="Per-particle factor on the concentration weight: .npy or text "
                        "file with one value per trajectory (e.g. runoff per element).")
    p.add_argument("--" + codecs.decode("xsq", "rot13"), dest="sprite", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--coastline", choices=("gshhg", "osm"), default="gshhg",
                   help="roaring_landmask's coastline data, for the 'gshhg' land backdrop (then named "
                        "'land (OSM)' with osm) and the equal-area grid's land mask: gshhg (GSHHG full resolution, "
                        "~100 m) or osm (OpenStreetMap, finer; ~1 GB more memory while loaded).")
    p.add_argument("--land", choices=("auto", "gshhg", "osm", "model", "norkyst", "topaz5"), nargs="+",
                   default=["auto"],
                   help="Land backdrop; more than one (e.g. norkyst osm topaz5): the first is shown, the others "
                        "are built as hidden layers to switch on in the layer list. gshhg (roaring_landmask's coastline, see --coastline), osm (the same as "
                        "gshhg with --coastline osm), model (the --grid model "
                        "cells), norkyst (Norkyst v3, with TOPAZ beyond it), topaz5. Default auto: "
                        "gshhg when the run used OpenDrift's auto landmask (global_landmask in its "
                        "readers), else the same as the concentration grid when that is model, norkyst "
                        "or topaz5, else gshhg. The View panel's Land button changes it.")
    p.add_argument("--coarse-land", type=float, default=None, metavar="DEG",
                   help="Coarse GSHHG land beyond the detailed land, for the view zoomed out: in a lon/lat box DEG "
                        "degrees beyond the particles east and west, half that north and south, from 45 a circle DEG degrees around them (90: a "
                        "hemisphere, at most 170); 0: none. Default: [land] coarse_around_deg in the config (10).")
    p.add_argument("--rank-window", choices=("all", "period"), default="all",
                   help="Shift+click on a concentration cell ranks the particles that pass "
                        "through it: all (default) over the whole run, period only during "
                        "the period/time shown. Ctrl+Shift+click gives the other one.")
    p.add_argument("--rank-top", type=int, default=CELL_RANK_TOP_N,
                   help=f"How many particles shift+click ranks and selects (default "
                        f"{CELL_RANK_TOP_N}, 0 = all).")
    p.add_argument("--grid-file", default=None,
                   help="Model file or URL for --grid model, instead of the one recorded "
                        "in the output (needed when only a reader name was recorded, e.g. "
                        "'roms native', or the file has moved). LADIM input: the run's ROMS "
                        "grid file, also used for the particle positions (default: the Norkyst v3 grid, grids.norkyst in the config or THREDDS).")
    p.add_argument("--start", default=None,
                   help="First time to load, e.g. 2012-04-01 or 2012-04-01T06 (default: first).")
    p.add_argument("--end", default=None,
                   help="Last time to load, included (default: last).")
    p.add_argument("--output-step", type=float, default=None,
                   help="Load one output time every this many hours (default: all output times).")
    p.add_argument("--time-step", dest="output_step", type=float, default=argparse.SUPPRESS,
                   help=argparse.SUPPRESS)
    p.add_argument("--every", type=int, default=1,
                   help="Load 1 particle in N, each weighing N times more (default 1: all).")
    p.add_argument("--ladim-grid", dest="grid_file", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    p.add_argument("--conc-res-km", type=float, default=None,
                   help="Cell size of --grid equal-area in km (default: ~250 cells across the "
                        "particles' extent).")
    p.add_argument("--conc-cell-deg", type=float, default=None,
                   help="Cell size of --grid latlon in degrees (default: ~250 cells across the "
                        "particles' extent).")
    p.add_argument("--conc-res-deg", type=float, default=0.01,
                   help="Concentration overlay's resampled lat/lon raster resolution "
                        "in degrees (default 0.01).")
    p.add_argument("--edge-crop-cells", type=int, default=0,
                   help="Treat this many cells along Norkyst's native grid boundary "
                        "(all 4 sides) as land before binning concentration (default: "
                        "0, off). Same flag/rationale as conc_map_havtrykk.py's own "
                        "--edge-crop-cells -- mitigates a confirmed mass-pileup "
                        "artifact right at Norkyst's domain edge. Only affects "
                        "--grid norkyst (concentration overlay + shift+click cell "
                        "ranking); no effect on --conc-period none or --grid havtrykk.")
    p.add_argument("--cell-assign", choices=("kdtree", "native-index"), default="kdtree",
                   help="How a particle's (lon,lat) is mapped onto a native grid cell "
                        "for --grid norkyst mesh concentration/total-mass binning. "
                        "'kdtree' (default): reproject into Norkyst's own metric CRS, "
                        "nearest-cell by Euclidean distance -- today's long-standing "
                        "behaviour, kept as the default for continuity/A-B comparison. "
                        "'native-index': fit a LinearNDInterpolator from cell-center "
                        "lon/lat straight to native grid index, the same technique "
                        "OpenDrift's own readers use internally (no external map "
                        "projection at all) -- more accurate on a curvilinear/rotated "
                        "grid, especially right at the coast. Only affects --grid "
                        "norkyst; no effect on --grid havtrykk/topaz5.")
    p.add_argument("--clear-cache", action="store_true",
                   help="Delete every cached concentration precompute file "
                        "(.conc_cache_*.npz, both raster and mesh kinds, all "
                        "--conc-period/--zlevels/... hash variants) next to the input "
                        "NetCDF and in its local cache folder before running, forcing a fresh recompute. Useful "
                        "after a code change to the concentration-binning logic "
                        "itself, which a stale cache would otherwise silently keep "
                        "serving (the cache is keyed on CLI params, not on this "
                        "script's own source).")
    p.add_argument("--passing-bounds", type=float, nargs=4, default=None,
                   metavar=("LATMIN", "LATMAX", "LONMIN", "LONMAX"),
                   help="Restrict to particles that pass through this lat/lon box at "
                        "any point in their trajectory (not just staying within it). "
                        "Same LATMIN LATMAX LONMIN LONMAX order as conc_map_havtrykk.py.")
    p.add_argument("--bounds", dest="passing_bounds", type=float, nargs=4, default=argparse.SUPPRESS,
                   help=argparse.SUPPRESS)
    p.add_argument("--seed-workers", dest="start_workers", type=int, nargs="+", default=argparse.SUPPRESS,
                   help=argparse.SUPPRESS)
    p.add_argument("--seed-bounds", dest="start_bounds", type=float, nargs=4, default=argparse.SUPPRESS,
                   help=argparse.SUPPRESS)
    p.add_argument("--start-workers", type=int, nargs="+", default=None, metavar="W",
                   help="Show only particles started by these skip workers (pid_worker), e.g. 19 26; skip's "
                        "tiled runs only. "
                        "Particles only: concentration layers still use all particles.")
    p.add_argument("--start-bounds", type=float, nargs=4, default=None,
                   metavar=("LATMIN", "LATMAX", "LONMIN", "LONMAX"),
                   help="Show only particles whose start (first) position is inside this box. "
                        "Combines (AND) with --start-workers and --passing-bounds. Particles only.")
    p.add_argument("--config", default=None,
                   help="Settings file (data paths, THREDDS URLs, cache folder). "
                        f"Default: ${alibi_config.ENV_VAR}, else {alibi_config.USER_FILE} if there, else built-in "
                        "defaults (grids from THREDDS). config/example.toml lists every setting.")
    p.add_argument("--steam-file", default=None,
                   help="SCRUB_W_OPEN NetCDF for the 'STEAM' layer (see --show-steam) "
                        "(default: data.steam_file in the config). Also accepts a regridded/"
                        "land-corrected output from skip/steam_regrid.py -- same variable "
                        "convention, finer grid over a smaller region.")
    p.add_argument("--point-size", type=float, default=8.0,
                   help="Particle dot diameter in screen pixels (the same at any zoom). Default 8. "
                        "Also the View panel's · and ● buttons beside Particles.")
    p.add_argument("--border-width", type=float, default=0.05,
                   help="Particle border thickness as a FRACTION of point size "
                        "(0-1, relative mode -- scales automatically with point "
                        "size instead of needing separate tuning). Default 0.05 "
                        "= border is 5%% of dot diameter. Also live-adjustable "
                        "via the 'particles' layer's border width slider in the GUI.")
    p.add_argument("--show-water-concentration", action="store_true",
                   help="Add the water concentration layer to the layer list "
                        "(default: off -- not added at all, not just hidden; "
                        "the underlying precompute still runs whenever --conc-period "
                        "requests it, since the shift-click cell-ranking "
                        "feature needs it regardless of whether this layer "
                        "itself is shown). Only meaningful with --conc-period other "
                        "than 'particles'.")
    p.add_argument("--show-sediment-concentration", action="store_true",
                   help="Add the sediment concentration layer to the layer "
                        "list (default: off -- not added at all). Only "
                        "meaningful with --conc-period other than 'particles'.")
    p.add_argument("--show-total-mass", action="store_true",
                   help="Add a total MASS per grid cell layer (not "
                        "concentration -- raw mass, summed over every specie "
                        "AND every depth band combined, no volume/pixel-sed-"
                        "mass division). Default: off -- not added at all. "
                        "Only implemented for --grid norkyst (or any grid "
                        "with --conc-period daily/weekly/monthly, which already "
                        "routes through the native-grid mesh path); not "
                        "available with --conc-period instantaneous.")
    p.add_argument("--show-total-mass-sea", action="store_true",
                   help="Same as --show-total-mass, but zeroed out everywhere "
                        "EXCEPT Norkyst sea cells -- the legitimate-position "
                        "share of the total. Default: off.")
    p.add_argument("--show-total-mass-land", action="store_true",
                   help="Same as --show-total-mass, but zeroed out everywhere "
                        "EXCEPT Norkyst LAND cells (mask_rho==0) -- \"leaked\" "
                        "mass: particle-timesteps whose advected position "
                        "landed on a masked cell (e.g. a chunk-boundary step "
                        "where skip's intermediate_simulation=True skips "
                        "OpenDrift's end-of-chunk coastline cleanup, or a "
                        "narrow coastal feature finer than Norkyst's 800m "
                        "grid). Confirmed in this session's investigation to "
                        "be a real, if usually small, minority of total mass "
                        "-- this layer is the direct diagnostic for it. "
                        "Default: off.")
    p.add_argument("--show-osm", action="store_true",
                   help="Fetch and add the OSM coastline contour layer "
                        "(default: off -- not fetched/built at all).")
    p.add_argument("--show-reader-coverage", action="store_true",
                   help="Fetch and add the reader coverage outline layers "
                        "(default: off -- not fetched/built at all; also "
                        "skips the wind/SPM/TOPAZ network/file reads this "
                        "would otherwise trigger).")
    p.add_argument("--show-tile-partition", action="store_true",
                   help="Add the worker tile partition outline layer "
                        "(default: off -- not built at all). Only meaningful "
                        "for rebalanced runs.")
    p.add_argument("--show-hysteresis", action="store_true",
                   help="skip runs with -norkyst_hysteresis: the TOPAZ-Norkyst switching bands from the run's "
                        "run_meta.txt, as lines at their distance from the Norkyst grid edge (default: off)")
    p.add_argument("--show-domain-outline", action="store_true",
                   help="Add the run's configured -bounds rectangle outline "
                        "layer (default: off -- not built at all).")
    p.add_argument("--show-havtrykk-contour", action="store_true",
                   help="Add Havtrykk's real domain-shape contour layer "
                        "(default: off -- not built at all).")
    p.add_argument("--show-havtrykk-mask", action="store_true",
                   help="Add Havtrykk's real domain-shape filled mask layer "
                        "(default: off -- not built at all).")
    p.add_argument("--show-steam", action="store_true",
                   help="Add the STEAM emission source reference layer "
                        "(default: off -- not added at all; the raster itself "
                        "is still only lazy-loaded on first toggle-visible "
                        "once this flag adds the layer).")
    p.add_argument("--3d", dest="three_d", type=float, nargs="?", const=0.0, default=None, metavar="EXAG",
                   help="Start in the 3D view (the View panel's 2D button goes back to the map): particles at "
                        "their depth over the seafloor (Norkyst's, else ETOPO1's), depth exaggerated EXAG times "
                        "(default 30, 10 with --demo; adjustable in the 3D panel). Drawing (filter areas, transect) goes back to "
                        "the map.")
    p.add_argument("--no-3d-prebuild", action="store_true",
                   help="Don't build the 3D view's seafloor and land relief in the background at start "
                        "(built at the first switch to 3D instead)")
    p.add_argument("--see-through", action="store_true",
                   help="3D: a faint copy of the particles over the seafloor, showing the particles the drawn "
                        "seafloor hides (e.g. in narrow fjords, where it is shallower than the model's); "
                        "heavier while playing")
    p.add_argument("--show-bathymetry", action="store_true",
                   help="Add a seafloor-depth backdrop layer (Norkyst's own "
                        "native grid bathymetry, --grid norkyst only; "
                        "default: off -- not built at all).")
    p.add_argument("--max-particles-playing", type=int, default=50000,
                   help="Cap the number of particles rendered per frame WHILE "
                        "Play is actively running (continuous STEAM emission "
                        "means active particle count keeps growing through a "
                        "run, so later frames have proportionally more per-"
                        "frame work -- playback can visibly slow down as a "
                        "result). A fixed subsample per trajectory (not "
                        "random each frame, so it doesn't flicker), taken after "
                        "--play-visible-only if that's set, is shown instead of the full active set. "
                        "Has NO effect when stepping/scrubbing/stopped -- "
                        "every active particle is always shown at any frame "
                        "you stop on, this only thins the view during Play "
                        "itself. Default 50000; 0 = no cap.")
    p.add_argument("--play-visible-only", action="store_true",
                   help="WHILE Play is running, draw only the particles inside "
                        "the camera view (plus a small margin), so a zoomed-in "
                        "region isn't thinned by --max-particles-playing because "
                        "of particles elsewhere. The view updates once the camera "
                        "has been still for about 1 s, so after zooming out or "
                        "panning far, new areas fill in after that delay. No "
                        "effect when stepping/scrubbing/stopped.")
    p.add_argument("--neighbor-radius", type=int, default=1,
                   help="Neighbour-cell velocity arrows: search radius around "
                        "the selected particle's cell, in cells (default: 1, "
                        "a 3x3 kernel -- was temporarily 5x5/radius=2 while "
                        "debugging a narrow bay; back to the original default, "
                        "still adjustable here). Also controls the Arakawa "
                        "grid-points overlay's window size when --show-arakawa-"
                        "grid is on, so both always cover the same cells. Also the kernel "
                        "choice in the Neighbour velocity panel.")
    p.add_argument("--show-arakawa-grid", action="store_true",
                   help="Add the diagnostic rho/u/v native-grid-point overlay "
                        "(white dots with (eta,xi) index labels for rho, "
                        "orange diamonds for u, magenta triangles for v) "
                        "shown alongside the neighbour-cell velocity arrows "
                        "-- default: off, layers not even created. Lets you "
                        "see exactly which grid points the interpolator/"
                        "neighbour-fetch can reach around a selected particle "
                        "(see --neighbor-radius). --grid norkyst only.")
    p.add_argument("--projection", default="auto",
                   help="Display canvas coordinate system. Default 'auto': equal-area "
                        "(Lambert azimuthal) centred on the particles, north up there; Equal Earth "
                        "when they span more than 180 degrees of longitude. "
                        "'latlon' for plain degree rescaling (plate-carree-like); "
                        "'EPSG:3575' was the default before (polar, centred on 10E). Any other "
                        "value is passed straight to pyproj.CRS.from_user_input -- "
                        "an EPSG code, a proj4 string, or WKT. Display scale (how "
                        "many display units per source unit) is derived automatically from "
                        "whether the target CRS is geographic or projected -- no "
                        "fixed list of supported projections to maintain. NOTE: "
                        "--grid havtrykk's concentration raster and the STEAM "
                        "emissions reference layer are napari Image layers (a "
                        "uniform scale+translate only) and cannot represent a true "
                        "projection warp -- they always render in plain lat/lon "
                        "regardless of this flag; use --grid norkyst for a fully "
                        "consistent projected view.")
    p.add_argument("--local-copy", action="store_true",
                   help="Copy the input to a local temporary folder first (deleted on exit): slower start, "
                        "faster reads of variables not in memory (e.g. clicking particles) when the input "
                        "is on a slow network disk. Default: read it in place.")
    p.add_argument("--no-local-copy", action="store_true", help=argparse.SUPPRESS)  # the default now
    p.add_argument("--tmp-dir", type=Path, default=None, help="Folder for --local-copy (default: the system's)")
    p.add_argument("--debug", action="store_true",
                   help="Everything: the detailed log (as --verbose-log), every line in the terminal too, "
                        "and errors with napari's full tracebacks. Without it the terminal gets progress "
                        "notes and one line per error, the tracebacks being in the log file.")
    p.add_argument("--verbose-log", action="store_true",
                   help="The detailed log: also a line for each frame and each click (large while playing). "
                        "Default: a light log, with the last of those lines written before an error.")
    p.add_argument("--log-file", type=Path, default=None,
                   help="Where to write the debug/crash log (breadcrumbs of what the "
                        "app was doing, plus faulthandler native-crash dumps). "
                        "Default: ./alibi_logs/alibi_<timestamp>.log")
    args = p.parse_args()
    if (args.input is None) == (not args.demo):
        p.error("give an input file, or --demo")
    if args.grid == "equal-area":  # "auto" inside
        args.grid = "auto"
    if args.grid == "latlon":  # inside, its cell size as for the equal-area grid: in its x/y, km
        args.conc_res_km = args.conc_cell_deg * viewer_io.DEG_M / 1000 if args.conc_cell_deg else None
    if args.conc_period == "none":  # "particles" inside the viewer (and old --conc-period)
        args.conc_period = "particles"
    return args


class ParticleInspectorWidget(QWidget):
    """Side dock panel: lon/lat, z, mass, specie/status vs time for the clicked particle."""

    def __init__(self, available_vars, default_vars, parent=None, velocity_panel_enabled=False):
        super().__init__(parent)
        self.available_vars = list(available_vars)
        self.active_vars = [v for v in default_vars if v in self.available_vars]
        self.fetch_missing = None  # var -> that variable of the shown particle (it was read without it)
        # Set by main() right after add_dock_widget(), since napari only
        # returns the wrapping dock widget (what actually needs
        # show/hide -- hiding just this inner QWidget would leave an empty
        # dock frame docked in the layout) once this widget already
        # exists. None until then; _sync_dock_visibility no-ops until set.
        self._dock_widget = None
        self._last_ts = None
        self._last_pid = None
        self._last_hit_times = None  # single mode: that particle's in-cell timestamps
        self._last_entries = None  # group mode: list of (ts, pid_triple, label, hit_times)
        self._group_xlim = None    # (t_start, t_end), group mode's fixed x-range
        self._vlines = []
        self._current_time = None  # set via set_current_time, synced to map playback
        self._vline_background = None  # plots without the vlines, see _on_canvas_draw
        self._hover_artists = []  # marker and value on the curve nearest the pointer

        # "Current speed/direction" extra panel (requested explicitly,
        # alongside the velocity-arrow feature) -- single-particle mode
        # only (see _replot's own branch), not shown at all if no
        # velocity source was wired up for this run (velocity_panel_enabled,
        # set once in main() the same way get_velocity_for_rows is --
        # see that function's own construction). _current_u/_current_v:
        # None until data actually arrives (either synchronously, if
        # x_sea_water_velocity/y_sea_water_velocity are already in the
        # clicked particle's own ts dict, or asynchronously via
        # set_current_velocity() once a background fetch completes for
        # the Norkyst-direct-from-source fallback -- see main()'s own
        # wiring). _current_token: bumped on every update_particle/
        # update_particle_group/clear call so a slow background fetch
        # that completes AFTER the user has already moved on to another
        # particle is detected as stale and ignored (set_current_velocity
        # checks this itself).
        self.velocity_panel_enabled = velocity_panel_enabled
        self._current_u = None
        self._current_v = None
        self._current_token = 0

        # One-click "jump playback to this time" (requested explicitly:
        # same effect as dragging the TimeControl slider). Set via
        # set_time_jump_callback() once main() has built TimeControl --
        # this widget is constructed first, so it can't reach TimeControl
        # directly; it just reports back the clicked datetime64 and lets
        # the caller decide what "current frame" means. None until wired
        # up, so this is a no-op if the caller never calls that setter.
        self._time_jump_callback = None

        # layout="constrained", not the tight_layout() calls _replot() used
        # to make at the end of every redraw -- confirmed as the direct
        # cause of a real segfault: with enough active_vars toggled on
        # (plus the new current speed/direction panel, which needs extra
        # decoration space on BOTH sides for its twinned y-axis),
        # tight_layout()'s solver can fail to find a layout where every
        # subplot's height stays positive ("tight_layout cannot make Axes
        # height small enough to accommodate all Axes decorations" --
        # exactly the warning logged immediately before the crash), and
        # the subsequent Agg-backend render of that degenerate (zero/
        # negative-height) layout segfaults natively, not something a
        # Python try/except can catch or prevent. constrained_layout's
        # solver degrades more gracefully (shrinks everything proportionally
        # rather than failing outright) and recomputes automatically on
        # every draw, so the explicit tight_layout() calls below are both
        # redundant and removed.
        self.figure = Figure(figsize=(4, 7), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        _draw = self.canvas.draw

        def _timed_draw():
            t0 = time.perf_counter()
            _draw()
            if time.perf_counter() - t0 > 0.3:
                log(f"inspector: plots drawn in {time.perf_counter() - t0:.1f} s")

        self.canvas.draw = _timed_draw  # slow draws hold the GUI: logged
        # FigureCanvasQTAgg's default size policy lets the dock panel grow
        # wider but not taller (confirmed by a user: dragging the panel
        # wider resized the plot, dragging it taller did not) -- explicit
        # Expanding on both axes so the figure actually uses extra vertical
        # space instead of just leaving it blank below a fixed-height canvas.
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.axes = []

        layout = QVBoxLayout(self)
        self.label = QLabel("Click a particle to inspect")
        layout.addWidget(self.label)

        self.var_picker = QComboBox()
        self.var_picker.addItem("+/- variable...")
        self.var_picker.addItems(self.available_vars)
        # activated (not currentIndexChanged) fires even when re-picking the
        # same item -- needed since picking toggles membership, so picking
        # the same variable twice in a row (add, then remove) must both
        # register, not just the first one.
        self.var_picker.activated.connect(self._on_pick_variable)
        layout.addWidget(self.var_picker)

        # Standard matplotlib toolbar (pan, rectangle-zoom, home/reset) --
        # gives mouse-based "zoom to a period of interest" for free,
        # requested explicitly. Since the stacked subplots share x
        # (sharex=True, set in _replot), a rectangle-zoom drag on any one
        # subplot propagates its x-range to all of them; y stays per-
        # subplot, which is desirable since variables have unrelated
        # scales. Built once here, not recreated in _replot -- it's
        # attached to self.canvas, which also survives every _replot
        # (only the Figure's own contents are cleared/rebuilt there).
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout.addWidget(self.toolbar)

        layout.addWidget(self.canvas)
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self.canvas.mpl_connect("draw_event", self._on_canvas_draw)
        self.canvas.mpl_connect("motion_notify_event", self._on_canvas_hover)
        self.canvas.mpl_connect("figure_leave_event", self._on_canvas_hover)
        self._replot()

    def set_time_jump_callback(self, callback):
        """callback(t: np.datetime64) -- called on a plain click (not a
        pan/zoom drag) anywhere inside one of the plot axes."""
        self._time_jump_callback = callback

    def _on_canvas_click(self, event):
        if self._time_jump_callback is None or event.inaxes is None or event.xdata is None:
            return
        # NavigationToolbar2's mode is a non-empty string ("pan/zoom" or
        # "zoom rect") while one of those tools is active, "" otherwise --
        # skip the time-jump then so a zoom-rectangle drag's initial
        # press/release doesn't also yank playback to that x position.
        if self.toolbar.mode:
            return
        t = np.datetime64(mdates.num2date(event.xdata).replace(tzinfo=None))
        self._time_jump_callback(t)

    def read_vars(self):
        """Variables a click reads: the shown ones, plus z and the file's own currents (the
        current panel uses those)"""
        extra = ("z", "x_sea_water_velocity", "y_sea_water_velocity")
        return list(dict.fromkeys(self.active_vars + [v for v in extra if v in self.available_vars]))

    def _on_pick_variable(self, index):
        if index == 0:  # placeholder item, not a real variable
            return
        var = self.available_vars[index - 1]
        if var in self.active_vars:
            self.active_vars.remove(var)
        else:
            self.active_vars.append(var)
            if (self._last_ts is not None and var not in self._last_ts and self._last_entries is None
                    and self.fetch_missing is not None):
                values = self.fetch_missing(var)
                if values is not None:
                    self._last_ts[var] = values
        self.var_picker.setCurrentIndex(0)  # back to placeholder, this is a toggle not a sticky choice
        self._replot()

    def _mark_hits(self, ax, t, y, hit_times, color):
        """Shade the timesteps (if any) where this particle was inside the
        shift-clicked concentration cell -- a particle can be active for
        the whole window without being IN the cell at every one of those
        steps (it may enter/leave partway through, possibly more than
        once), and which steps those are differs per particle (requested
        explicitly: not a single shared set of timesteps across the
        group). Drawn as one axvspan per CONTIGUOUS run of hit timesteps
        (not one span across the whole min/max) so re-entries show up as
        separate bands rather than one band that falsely implies the
        particle stayed in the cell the whole time in between. Colored to
        match the particle's own line (not a fixed color) so it's
        visually associated with the right curve when several are
        overlaid; low alpha keeps the underlying curve readable through
        the shading. `y` is unused now (kept in the signature -- every
        call site already has it on hand from plotting the curve, and
        dropping it would be a pointless churn edit)."""
        if hit_times is None or len(hit_times) == 0:
            return
        t = np.asarray(t)
        hit_times = np.asarray(hit_times)
        mask = np.isin(t, hit_times)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        # Typical spacing between consecutive output timesteps, used both
        # to detect gaps (a run ends where the next hit index isn't
        # adjacent) and to pad each span's edges so even a single-
        # timestep hit renders as a visible band rather than a zero-width
        # line.
        if len(t) > 1:
            t_ns = t.astype("datetime64[ns]").astype(np.int64)
            step_ns = np.median(np.diff(t_ns))
        else:
            step_ns = np.timedelta64(1, "s").astype("timedelta64[ns]").astype(np.int64)
        pad = np.timedelta64(int(step_ns // 2), "ns")
        run_start = idx[0]
        prev = idx[0]
        for i in idx[1:]:
            if i == prev + 1:
                prev = i
                continue
            ax.axvspan(t[run_start] - pad, t[prev] + pad, color=color, alpha=0.2, zorder=0)
            run_start = i
            prev = i
        ax.axvspan(t[run_start] - pad, t[prev] + pad, color=color, alpha=0.2, zorder=0)

    def _replot(self):
        self.figure.clear()
        self._vline_background = None
        self._vlines = []
        self._hover_artists = []
        group = self._last_entries
        # Current speed/direction panel: single-particle mode only (see
        # __init__'s own docstring), one extra subplot appended after
        # active_vars' own. The SLOT is reserved as soon as a particle is
        # selected (not only once data has actually arrived) -- shows a
        # "Loading current..." placeholder until set_current_velocity
        # delivers real data (or forever, if it never does, e.g. no
        # locally-mirrored Norkyst file covers this particle's time
        # range) -- switched to this from the original "only add the
        # panel once data exists" design specifically because that left
        # NO visible indication the feature existed at all if the fetch
        # silently failed or simply hadn't finished yet, confirmed
        # confusing in practice (a user went looking for it in the
        # variable picker instead, where it was never going to be).
        show_velocity_slot = (
            self.velocity_panel_enabled and group is None and self._last_ts is not None
        )
        show_current = (
            show_velocity_slot and self._current_u is not None
            and len(self._current_u) == len(self._last_ts["time"])
        )
        n = len(self.active_vars) + (1 if show_velocity_slot else 0)
        if (group is None and self._last_ts is None) or n == 0:
            self.axes = []
            ax = self.figure.add_subplot(1, 1, 1)
            ax.axis("off")
            msg = ("Click a particle to inspect" if (group is None and self._last_ts is None)
                   else "No variables selected")
            ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes)
            self.canvas.draw_idle()
            return

        self.axes = self.figure.subplots(n, 1, sharex=True)
        if n == 1:
            self.axes = [self.axes]

        if group is not None:
            # Group mode (cell-ranking highlight): every particle's curve
            # for each active variable overlaid in the SAME subplot (one
            # line per particle, no legend: the ranking list names them), x-axis fixed to the
            # ranking's own time window -- not each particle's full
            # lifetime -- since the point here is "what were these
            # particles doing during the relevant period," not their
            # whole history (that's what clicking one entry in the
            # ranking list, which switches back to single-particle mode
            # via update_particle(), is for).
            for ax, var in zip(self.axes, self.active_vars):
                # Deliberately NOT calling self._mark_hits here (unlike
                # the single-particle branch below) -- requested
                # explicitly: the in-cell-timestep markers should only
                # show up once exactly ONE particle is selected (clicking
                # one entry in the ranking list, which calls
                # update_particle(), not update_particle_group()), not
                # while every responsible particle is overlaid here. With
                # several curves overlaid, markers on all of them at once
                # added visual noise without being tied to one particle's
                # story the way a single marked curve is.
                y_in_window = []
                for ts, _pid_triple, label, _hit_times in group:
                    if var not in ts:
                        continue
                    t = ts["time"]
                    y = ts[var]
                    if var in viewer_io.STEP_VARS:
                        ax.step(t, y, where="post", label=label, lw=1)
                    else:
                        ax.plot(t, y, label=label, lw=1)
                    # Matplotlib's own autoscale considers the curve's
                    # FULL data range (each particle's WHOLE lifetime --
                    # ts isn't pre-clipped to the window), not just the
                    # portion that ends up visible once set_xlim below
                    # restricts the x-axis to the ranking's own window.
                    # Confirmed: a particle with e.g. a much larger mass/
                    # depth excursion OUTSIDE the window stretched the
                    # y-axis so far that the actually-visible curve inside
                    # the window looked flat/compressed -- set_xlim alone
                    # does not retroactively recompute ylim to match only
                    # the now-visible x-range. Collect each curve's
                    # IN-WINDOW values here and set ylim from those
                    # explicitly, below, instead of trusting autoscale.
                    if self._group_xlim is not None:
                        t0, t1 = self._group_xlim
                        # int64-nanoseconds comparison, not a direct
                        # datetime64 >=/<= -- t (from ts["time"]) and
                        # t0/t1 (from get_time_window, a different code
                        # path: t_edges off the concentration mesh) aren't
                        # guaranteed to share the same datetime64
                        # precision/dtype. A direct comparison across
                        # mismatched precisions silently produced an
                        # all-False mask (confirmed: ylim fell back to
                        # matplotlib's empty-axes default (0, 1) for
                        # variables like z, even though real in-window
                        # data existed) rather than raising, so nothing
                        # pointed at this directly -- same normalize-to-
                        # int64-ns pattern already used elsewhere in this
                        # file (e.g. build_concentration_mesh_stack's own
                        # period_idx lookup) for exactly this reason.
                        t_ns = np.asarray(t).astype("datetime64[ns]").astype(np.int64)
                        t0_ns = np.datetime64(t0).astype("datetime64[ns]").astype(np.int64)
                        t1_ns = np.datetime64(t1).astype("datetime64[ns]").astype(np.int64)
                        mask = (t_ns >= t0_ns) & (t_ns <= t1_ns)
                    else:
                        mask = np.ones(len(t), dtype=bool)
                    y_in_window.append(np.asarray(y)[mask])
                ax.set_ylabel(var)
                ax.grid(alpha=0.3)
                if y_in_window:
                    all_y = np.concatenate(y_in_window)
                    all_y = all_y[np.isfinite(all_y)]
                    if len(all_y) > 0:
                        y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
                        pad = (y_max - y_min) * 0.05 or (abs(y_min) * 0.05 or 1.0)
                        ax.set_ylim(y_min - pad, y_max + pad)
            self.axes[-1].set_xlabel("time")
            if self._group_xlim is not None:
                self.axes[0].set_xlim(*self._group_xlim)
            if self._current_time is not None:
                self._vlines = [
                    ax.axvline(self._current_time, color="black", lw=1, ls="--", animated=True)
                    for ax in self.axes
                ]
            self.figure.autofmt_xdate()
            self.canvas.draw_idle()
            window = (f"{str(self._group_xlim[0])[:16]} .. {str(self._group_xlim[1])[:16]}"
                      if self._group_xlim is not None else "")
            self.label.setText(f"{len(group)} particle(s) in group, window {window}")
            return

        ts = self._last_ts
        t = ts["time"]
        var_axes = self.axes[:len(self.active_vars)]
        for ax, var in zip(var_axes, self.active_vars):
            if var not in ts:
                continue
            if var in viewer_io.STEP_VARS:
                (line,) = ax.step(t, ts[var], where="post")
            else:
                (line,) = ax.plot(t, ts[var])
            self._mark_hits(ax, t, ts[var], self._last_hit_times, line.get_color())
            ax.set_ylabel(var)
            ax.grid(alpha=0.3)

        if show_velocity_slot:
            ax_speed = self.axes[-1]
            if show_current:
                # One panel, two lines (requested explicitly: "in one
                # axis") -- speed on the left y-axis, direction (compass
                # bearing, 0=N/90=E/180=S/270=W, matching
                # velocity_to_display_vector's own convention in main())
                # on a twinned right y-axis, since the two are on
                # completely different scales (m/s vs degrees) and
                # plotting them on a shared y-axis would make one or the
                # other unreadable.
                speed = np.sqrt(self._current_u**2 + self._current_v**2)
                direction = np.degrees(np.arctan2(self._current_u, self._current_v)) % 360
                (line_speed,) = ax_speed.plot(t, speed, color="tab:blue", lw=1)
                ax_speed.set_ylabel("current speed (m/s)", color="tab:blue", fontsize=8)
                ax_speed.tick_params(axis="y", labelcolor="tab:blue")
                ax_speed.grid(alpha=0.3)
                self._mark_hits(ax_speed, t, speed, self._last_hit_times, line_speed.get_color())
                ax_dir = ax_speed.twinx()
                # Markers only, no connecting line -- a line visually
                # implies a continuous path, but direction wraps at
                # 0/360, so a line segment between e.g. 350 deg and 10
                # deg draws a long vertical streak straight across the
                # axis that looks like a discontinuity/jump rather than
                # the small actual turn it represents (requested
                # explicitly: drop the line, keep just the dots).
                ax_dir.plot(t, direction, color="tab:orange", marker="o",
                            linestyle="none", markersize=2.5)
                ax_dir.set_ylabel("current dir", color="tab:orange", fontsize=8)
                ax_dir.set_ylim(0, 360)
                # 8-point compass labels instead of raw degrees (requested
                # explicitly) -- same N/NE/E/SE/S/SW/W/NW octant convention
                # already used for the directional-bias analysis earlier
                # this session, 0=N and 360=N repeated at both ends of the
                # same tick so the wrap-around is visually obvious rather
                # than looking like a gap.
                ax_dir.set_yticks([0, 45, 90, 135, 180, 225, 270, 315, 360])
                ax_dir.set_yticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW", "N"], fontsize=7)
                ax_dir.tick_params(axis="y", labelcolor="tab:orange")
            else:
                # Slot reserved but data not in yet (or never arrived --
                # see this method's own comment above) -- explicit
                # placeholder so the feature is visibly PRESENT rather
                # than silently absent while a background fetch is still
                # running (see main()'s own fetch_velocity_timeseries_async).
                ax_speed.text(0.5, 0.5, "Loading current speed/direction...",
                               ha="center", va="center", transform=ax_speed.transAxes,
                               fontsize=8, color="gray")
                ax_speed.set_xticks([])
                ax_speed.set_yticks([])

        self.axes[-1].set_xlabel("time")
        if self._current_time is not None:
            self._vlines = [
                ax.axvline(self._current_time, color="black", lw=1, ls="--", animated=True)
                for ax in self.axes
            ]
        self.figure.autofmt_xdate()
        self.canvas.draw_idle()

        if self._last_pid is not None:
            self.label.setText(
                f"pid_worker={self._last_pid[0]}  pid_chunk={self._last_pid[1]}  "
                f"pid_seq={self._last_pid[2]}  ({len(t)} active steps)"
            )
        else:
            self.label.setText(f"(no persistent id)  ({len(t)} active steps)")

    def _sync_dock_visibility(self, visible: bool):
        if self._dock_widget is not None:
            self._dock_widget.setVisible(visible)
            if visible:
                self._dock_widget.raise_()

    def clear(self):
        self._last_ts = None
        self._last_pid = None
        self._last_hit_times = None
        self._last_entries = None
        self._group_xlim = None
        self._current_u = None
        self._current_v = None
        self._current_token += 1  # invalidate any in-flight background fetch
        self._replot()
        self.label.setText("Click a particle to inspect")
        self._sync_dock_visibility(False)

    def update_particle(self, ts: dict, pid_triple, hit_times=None):
        """hit_times: optional, this particle's own in-cell timestamps
        (from a cell-ranking entry) to mark on the curves -- None for a
        normal particle click (nothing to mark).

        Returns this call's token (see set_current_velocity) -- the
        caller (on_point_click/_on_cell_rank_pick in main()) passes it
        along to a background velocity-timeseries fetch when ts doesn't
        already have x_sea_water_velocity/y_sea_water_velocity, so that
        fetch's eventual result can be matched back to (or discarded as
        stale relative to) whichever particle is CURRENTLY selected by
        the time it completes.
        """
        self._last_ts = ts
        self._last_pid = pid_triple
        self._last_hit_times = hit_times
        self._last_entries = None  # exit group mode, if it was active
        self._group_xlim = None
        self._current_token += 1
        if "x_sea_water_velocity" in ts and "y_sea_water_velocity" in ts:
            self._current_u = np.asarray(ts["x_sea_water_velocity"])
            self._current_v = np.asarray(ts["y_sea_water_velocity"])
        else:
            self._current_u = None
            self._current_v = None
        self._replot()
        self._sync_dock_visibility(True)
        return self._current_token

    def set_current_velocity(self, u, v, token):
        """Completion callback for the background Norkyst-direct-from-
        source velocity-timeseries fetch (see update_particle's own
        docstring on the token). u/v must already be time-aligned with
        whichever ts was active when `token` was issued -- the caller is
        responsible for that, this just checks it's still relevant."""
        if token != self._current_token:
            return  # stale -- user has since selected something else
        self._current_u = np.asarray(u)
        self._current_v = np.asarray(v)
        self._replot()

    def update_particle_group(self, entries: list, t_start, t_end):
        """entries: list of (ts, pid_triple, label, hit_times) for a GROUP
        of particles (the cell-ranking highlight) -- see _replot's group
        branch for the display. t_start/t_end fix the x-axis to the
        ranking's own time window."""
        self._last_entries = entries
        self._last_ts = None  # exit single-particle mode
        self._last_pid = None
        self._last_hit_times = None
        self._group_xlim = (t_start, t_end)
        self._current_u = None
        self._current_v = None
        self._current_token += 1  # invalidate any in-flight background fetch
        self._replot()
        self._sync_dock_visibility(True)

    def _on_canvas_draw(self, event):
        """After every full draw (replot, resize, toolbar pan/zoom), keep a copy
        of the plots without the vlines -- they're animated=True, so a full draw
        skips them -- then draw them on top."""
        self._vline_background = self.canvas.copy_from_bbox(self.figure.bbox)
        self._vline_background_size = tuple(self.figure.bbox.size)
        for artist in self._vlines + self._hover_artists:
            self.figure.draw_artist(artist)

    def _blit(self):
        """Saved plots, then the vlines and the hover marker on top; False when a full draw is due"""
        if (self._vline_background is None
                or self._vline_background_size != tuple(self.figure.bbox.size)):
            return False
        self.canvas.restore_region(self._vline_background)
        for artist in self._vlines + self._hover_artists:
            self.figure.draw_artist(artist)
        self.canvas.update()
        return True

    def _on_canvas_hover(self, event):
        """Marker and value (with its time) on the curve nearest the pointer, in screen distance,
        among the curves of the plot under it"""
        best = None
        if event.name == "motion_notify_event" and event.inaxes is not None:
            for ax in self.figure.axes:
                if not ax.bbox.contains(event.x, event.y):
                    continue
                for line in ax.lines:
                    if line in self._vlines or line in self._hover_artists or not line.get_visible():
                        continue
                    xy = np.asarray(line.get_xydata(), dtype=float)
                    if not len(xy):
                        continue
                    d = np.hypot(*(ax.transData.transform(xy) - (event.x, event.y)).T)
                    if not np.isfinite(d).any():
                        continue
                    i = int(np.nanargmin(d))
                    if best is None or d[i] < best[0]:
                        best = (d[i], ax, line, xy[i])
        for artist in self._hover_artists:
            artist.remove()
        self._hover_artists = []
        if best is not None:
            _, ax, line, (x, y) = best
            label = line.get_label()
            name = label if not label.startswith("_") else ax.get_ylabel()
            when = mdates.num2date(x).strftime("%Y-%m-%d %H:%M")
            right = ax.transData.transform((x, y))[0] > ax.bbox.x0 + 0.6 * ax.bbox.width
            (marker,) = ax.plot([x], [y], "o", ms=6, mfc="none", mec=line.get_color(), mew=1.5, animated=True)
            value = f"{y:.0f}" if float(y).is_integer() else f"{y:.4g}"
            text = ax.annotate(f"{name}: {value}\n{when}", (x, y), xytext=(-8 if right else 8, 8),
                               textcoords="offset points", ha="right" if right else "left", fontsize=7,
                               bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=line.get_color(), alpha=0.9),
                               animated=True, annotation_clip=False)
            self._hover_artists = [marker, text]
        self._blit()

    def set_current_time(self, t):
        """Move the vertical 'current time' marker, synced to map playback.

        Restores the saved background and redraws only the vlines, without a
        full matplotlib draw, so it's cheap enough for every Play tick. A full
        draw_idle() here was a real Play slowdown (repaint cost scaling with
        plot complexity) and the likely trigger for a native none_dealloc crash
        during group-mode Play. update(), not canvas.blit(), which repaints
        synchronously: this only schedules a Qt repaint of the updated buffer.

        With no plot yet, or a full draw still pending, it only remembers t;
        the next _replot()/draw picks it up.
        """
        self._current_time = t
        for line in self._vlines:
            line.set_xdata([t, t])
        if self._vlines:
            self._blit()


# --play-visible-only: how long the camera must be still before the view Play
# filters to is updated, and how far past each side of the view (as a fraction
# of its size) particles are still kept, so a small pan doesn't show an empty
# edge straight away.
PLAY_VIEW_SETTLE_MS = 1000
PLAY_VIEW_MARGIN = 0.2


def _camera_view_bounds(center, zoom, canvas_size, margin=PLAY_VIEW_MARGIN):
    """(row_min, row_max, col_min, col_max) in display units for what the
    camera shows. From the camera itself, NOT layer.corner_pixels, which is
    clipped to the layer's own extent and so depends on the points being
    filtered. center: napari's (z, row, col); zoom: pixels per display unit;
    canvas_size: (height, width) in pixels."""
    half_row = canvas_size[0] / (2.0 * zoom) * (1.0 + 2.0 * margin)
    half_col = canvas_size[1] / (2.0 * zoom) * (1.0 + 2.0 * margin)
    return (center[-2] - half_row, center[-2] + half_row,
            center[-1] - half_col, center[-1] + half_col)


def _thin_for_play(rows, row_disp, col_disp, rank, view_bounds=None, max_particles=None, always_keep=()):
    """Boolean mask of the active particles to draw during Play: those inside
    view_bounds (if given), then at most max_particles of them, lowest rank[row]
    first. rank is a fixed per-trajectory shuffle, so a particle stays drawn
    unless more low-ranked ones arrive, instead of the whole subset changing
    when the count crosses a stride boundary. always_keep rows are never dropped.
    """
    keep = np.ones(len(rows), dtype=bool)
    if view_bounds is not None:
        row_min, row_max, col_min, col_max = view_bounds
        keep = (row_disp >= row_min) & (row_disp <= row_max) & (col_disp >= col_min) & (col_disp <= col_max)
    if max_particles is not None and np.count_nonzero(keep) > max_particles:
        kept_rank = rank[rows[keep]]
        keep[keep] = kept_rank <= np.partition(kept_rank, max_particles - 1)[max_particles - 1]
    if len(always_keep) > 0:
        keep |= np.isin(rows, always_keep)
    return keep


def _debounce(fn, delay_ms=30):
    """Wraps zero-arg callable `fn` so that calling the RETURNED wrapper
    rapidly many times in a row only actually calls `fn` once, ~delay_ms
    after the LAST call -- same technique as TimeControl's own
    _scrub_timer (see its docstring), generalized here for reuse on
    napari's own layer/camera events (current_size, current_border_width,
    current_face_color, current_border_color, camera.zoom -- all of
    which fire on every single pixel of a slider drag or zoom gesture,
    not just once per gesture).

    Needed specifically because `refresh()` (what every one of those
    events ends up calling) re-runs the full per-frame update pipeline,
    confirmed expensive enough (tens of ms, scaling with active particle
    count) that calling it on every event tick during a drag/zoom made
    those GUI controls visibly laggy (reported directly: point-size
    slider scrubbing was slow) -- the controls this wraps don't need
    live-during-drag feedback the way the time slider arguably does, so
    debouncing has no real downside here, only upside.
    """
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(fn)

    def _wrapped(event=None):
        timer.start(delay_ms)

    return _wrapped


class TimeControl(QWidget):
    """Custom frame-index slider + Play/Stop/fps, decoupled from napari's dims.

    One callback path for every way the frame can change (drag, play tick,
    programmatic set) -- on_frame_changed(t_index) is called in all three
    cases, so the caller only needs to handle frame updates in one place.
    """

    def __init__(self, n_frames: int, time_labels, on_frame_changed, on_stop=None, parent=None):
        super().__init__(parent)
        self.n_frames = n_frames
        self.time_labels = time_labels
        self.on_frame_changed = on_frame_changed
        self.on_stop = on_stop

        layout = QVBoxLayout(self)
        self.time_label = QLabel()
        layout.addWidget(self.time_label)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, n_frames - 1)
        self.slider.valueChanged.connect(self._slider_moved)
        layout.addWidget(self.slider)

        controls = QHBoxLayout()
        self.fps_box = QDoubleSpinBox()
        self.fps_box.setKeyboardTracking(False)  # a typed value on Enter or leaving the box
        self.fps_box.setRange(-60, 60)
        self.fps_box.setValue(10)
        self.fps_box.setSuffix(" fps")
        controls.addWidget(self.fps_box)
        prev_btn = QPushButton("< Step")
        prev_btn.clicked.connect(lambda: self.step(-1))
        controls.addWidget(prev_btn)
        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(lambda: self.stop() if self.is_playing() else self.play())
        controls.addWidget(self.play_btn)
        next_btn = QPushButton("Step >")
        next_btn.clicked.connect(lambda: self.step(1))
        controls.addWidget(next_btn)
        layout.addLayout(controls)

        self._timer = QTimer()
        self._timer.timeout.connect(self._tick)

        # Debounces slider-drag updates: QSlider's valueChanged fires on
        # every single pixel of mouse movement during a drag, not just on
        # release -- a fast scrub can fire on_frame_changed (which updates
        # napari's particle/concentration layers, not cheap) many times
        # faster than any reasonable frame rate, flooding the Qt event
        # loop. Confirmed as a likely contributor to a real napari/PySide6
        # native crash (Fatal Python error: none_dealloc, a C-extension
        # refcount bug deep in Qt's own layout/paint code) that a user hit
        # specifically while scrubbing/playing quickly -- not something
        # fixable at the Python level directly (it's in Qt/vispy/shiboken6
        # internals), but reducing how often this app floods the event
        # loop during a drag lowers how often that race gets hit. Only
        # the slider-DRAG path is debounced (below) -- Play already paces
        # itself via _timer's own interval, and Step/programmatic calls
        # are already single, deliberate events, so neither needs this.
        self._scrub_timer = QTimer()
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.timeout.connect(self._apply_pending_scrub)
        self._pending_scrub_value = None

        self._set_frame(0)

    def _slider_moved(self, value):
        self._pending_scrub_value = value
        self._scrub_timer.start(30)  # ms; restarts on every call, so only the LAST value in a fast drag burst actually applies

    def _apply_pending_scrub(self):
        if self._pending_scrub_value is not None:
            self._set_frame(self._pending_scrub_value, move_slider=False)
            self._pending_scrub_value = None

    def _tick(self):
        direction = 1 if self.fps_box.value() >= 0 else -1
        self._set_frame((self.slider.value() + direction) % self.n_frames)

    def step(self, direction: int):
        """One frame forward (+1) or backward (-1), clamped at either end
        (no wraparound -- unlike _tick's own looping, a single deliberate
        step past the last/first frame doing nothing felt more intuitive
        than silently jumping to the other end). Stops Play first, if
        running, so a manual step doesn't immediately get overridden by
        the next timer tick."""
        self.stop()
        new_t = max(0, min(self.n_frames - 1, self.slider.value() + direction))
        self._set_frame(new_t)

    def _set_frame(self, t_index: int, move_slider: bool = True):
        if move_slider:
            self.slider.blockSignals(True)
            self.slider.setValue(t_index)
            self.slider.blockSignals(False)
        self.time_label.setText(f"t={t_index}  {self.time_labels[t_index]}")
        self.on_frame_changed(t_index)

    def is_playing(self) -> bool:
        return self._timer.isActive()

    def play(self):
        interval_ms = max(1, int(1000 / max(abs(self.fps_box.value()), 0.1)))
        self._timer.start(interval_ms)
        self.play_btn.setText("Pause")

    def stop(self):
        was_playing = self._timer.isActive()
        self._timer.stop()
        self.play_btn.setText("Play")
        if was_playing and self.on_stop is not None:
            self.on_stop()


# Curated subset of matplotlib's colormaps, not the full list (100+,
# mostly redundant variants) -- same small set napari's own Image/Surface
# colormap dropdown leads with, covering the common perceptually-uniform
# (viridis/magma/plasma/inferno/cividis), high-contrast (turbo), and
# diverging (coolwarm) choices.
COLORMAP_GROUPS = (  # separated in the Color by list
    ("viridis", "magma", "plasma", "inferno", "cividis"),  # perceptually uniform
    ("turbo", "jet", "nipy_spectral"),  # rainbow
    ("Blues", "Greens", "Reds", "Purples", "Oranges", "gray", "YlGnBu", "YlOrRd", "ocean", "terrain",
     "gist_earth", "cubehelix"),  # sequential
    ("coolwarm", "RdBu", "Spectral", "RdYlBu", "BrBG", "seismic"),  # diverging, around a middle value
    ("twilight", "hsv"),  # cyclic: directions
    ("tab10", "tab20", "Set1", "Paired"),  # qualitative: ids, groups
)
COLORMAP_CHOICES = tuple(name for group in COLORMAP_GROUPS for name in group)


def _colormap_icon(name, width=48, height=10):
    """A small swatch of the colormap, for the Color by list"""
    from qtpy.QtGui import QIcon, QImage, QPixmap
    rgb = (mpl_colormaps[name](np.linspace(0, 1, width))[:, :3] * 255).astype(np.uint8)
    rgb = np.ascontiguousarray(np.repeat(rgb[None], height, axis=0))
    return QIcon(QPixmap.fromImage(QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy()))


def _colormap_combo(first=None):
    """A dropdown of COLORMAP_GROUPS with a swatch each; first: an extra item on top (e.g. the default)"""
    combo = QComboBox()
    combo.setIconSize(QSize(48, 10))
    if first:
        combo.addItem(first)
    for k, group in enumerate(COLORMAP_GROUPS):
        if k or first:
            combo.insertSeparator(combo.count())
        for name in group:
            combo.addItem(_colormap_icon(name), name)
    combo.setToolTip("Colormap")
    return combo


class ColorByControl(QWidget):
    """Dropdown to color particles by a chosen variable's value (colormap
    chosen from COLORMAP_CHOICES) instead of the fixed orange/dim/highlight
    scheme, plus a log-scale option for heavily skewed variables (e.g. mass
    spans ~9 orders of magnitude in a real run -- linear would compress
    almost everything into one color band). "none" restores the fixed
    scheme (colormap/log-scale choices are then unused, not cleared)."""

    def __init__(self, available_vars, on_change, parent=None):
        super().__init__(parent)
        self.on_change = on_change
        # one row: variable, colormap, log scale (the dock's title says what it is)
        layout = QHBoxLayout(self)
        self.combo = QComboBox()
        self.combo.addItem("none (fixed colors)")
        self.combo.addItems(available_vars)
        self.combo.setToolTip("Color particles by this variable")
        self.combo.currentIndexChanged.connect(self._emit)
        layout.addWidget(self.combo, 2)

        self.cmap_combo = _colormap_combo()
        self.cmap_combo.currentIndexChanged.connect(self._emit)
        layout.addWidget(self.cmap_combo, 1)

        self.log_checkbox = QCheckBox("log")
        self.log_checkbox.setToolTip("Log color scale; from 0 (e.g. age): three decades below the largest value; "
                                     "never positive (e.g. z): on the magnitude; both signs (velocities): log on each side of 0")
        self.log_checkbox.stateChanged.connect(self._emit)
        layout.addWidget(self.log_checkbox)

    def _emit(self, *_args):
        index = self.combo.currentIndex()
        var = None if index == 0 else self.combo.itemText(index)
        self.on_change(var, self.log_checkbox.isChecked(), self.cmap_combo.currentText())


# a filter in use: the field blue, as napari's pressed buttons
FILTER_IN_USE_STYLE = "QLineEdit { background-color: #005a9e; color: white; }"


class FilterByControl(QWidget):
    """Show only particles whose variables match filters at the shown time, one line per variable,
    e.g. z "-20--10" and age "<3600": a particle must match every line, and any item of a line
    ("1, 2, 10-50, >=-20, 12*", see viewer_io.parse_value_filter). Constant per-particle variables
    such as LADIM's farmid work the same way. on_change([(var, text), ...]) applies (raises
    ValueError, naming the variable, on text it does not understand); value_range(var) gives
    (min, max)."""

    TIP = ("Comma-separated, any may match: a value (2), a range with its ends (10-50, -20--5), a "
           "comparison (>=-20, <5), or a wildcard on whole numbers (12*: 12, 120-129, 1200...; 1?: 10-19). "
           "Enter applies, empty: no filter.")

    def __init__(self, available_vars, on_change, value_range, parent=None):
        super().__init__(parent)
        self.on_change, self.value_range, self.available_vars = on_change, value_range, available_vars
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout = QVBoxLayout()
        self.rows_layout.setSpacing(2)
        layout.addLayout(self.rows_layout)
        add_btn = QPushButton("+ variable")
        add_btn.setToolTip("Another variable to filter on: particles must match every line")
        add_btn.clicked.connect(lambda: self._add_row())
        add_row = QHBoxLayout()
        add_row.addWidget(add_btn)
        add_row.addStretch()
        layout.addLayout(add_row)
        self.status = QLabel("")
        self.status.setStyleSheet("font-size: 9px;")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.status.hide()
        self.rows = []  # (widget, combo, edit)
        self._applied = None  # the lines last applied (leaving a field unchanged does nothing)
        self._add_row()

    def _add_row(self):
        widget = QWidget()
        row = QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        combo = QComboBox()
        combo.addItem("variable")
        combo.addItems(self.available_vars)
        combo.setToolTip("Show only particles whose value of this variable matches the filter")
        edit = QLineEdit()
        edit.setPlaceholderText("e.g. 1, 2, 10-50, >=-20, 12*")
        edit.setToolTip(self.TIP)
        remove = QPushButton("×")
        remove.setFixedWidth(24)
        remove.setToolTip("Remove this line")
        row.addWidget(combo)
        row.addWidget(edit, 1)
        row.addWidget(remove)
        entry = (widget, combo, edit)
        combo.currentIndexChanged.connect(lambda _i: self._on_var(combo))
        edit.editingFinished.connect(lambda: self._lines() != self._applied and self.apply())
        edit.textEdited.connect(lambda _t: edit.setStyleSheet(""))  # blue again once applied
        remove.clicked.connect(lambda: self._remove_row(entry))
        self.rows.append(entry)
        self.rows_layout.addWidget(widget)

    def _remove_row(self, entry):
        if len(self.rows) == 1:  # the last line is only emptied
            entry[1].setCurrentIndex(0)
            entry[2].clear()
        else:
            self.rows.remove(entry)
            entry[0].deleteLater()
        self.apply()

    def _lines(self):
        return [(combo.currentText(), edit.text().strip()) for _w, combo, edit in self.rows
                if combo.currentIndex() > 0 and edit.text().strip()]

    def _say(self, text):
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def _on_var(self, combo):
        if combo.currentIndex() > 0:
            vmin, vmax = self.value_range(combo.currentText())
            self._say(f"{combo.currentText()}: {vmin:.6g} to {vmax:.6g} over all particles and times")
        if self._lines() != self._applied:
            self.apply()

    def apply(self):
        lines = self._lines()
        self._applied = lines
        try:
            self.on_change(lines)
        except ValueError as err:
            lines = []
            self._say(str(err))
        else:
            self._say("; ".join(f"{var}: {text}" for var, text in lines))
        for _w, combo, edit in self.rows:
            used = combo.currentIndex() > 0 and (combo.currentText(), edit.text().strip()) in lines
            edit.setStyleSheet(FILTER_IN_USE_STYLE if used else "")


def _zen_icon(size=64):
    """icons/zen.svg (Streamline, CC BY 4.0) with its black outline light, for napari's dark theme"""
    from qtpy.QtCore import QByteArray
    from qtpy.QtGui import QIcon, QPainter, QPixmap
    from qtpy.QtSvg import QSvgRenderer
    svg = (Path(__file__).parent / "icons" / "zen.svg").read_text().replace("#191919", "#e1e4e8")
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    return QIcon(pixmap)


class ViewControl(QWidget):
    """Toggles for the panels (Playback, Color by, Filter, Concentration) and the ways to look at the run:
    the 3D view, the trajectories of the filtered particles (at most N), and the Transect and Particle
    inspector panels. bind() connects each one; an unbound one stays greyed out."""

    ROWS = (("Playback", "Color by", "Filter"), ("Concentration", "Transect", "Inspector"),
            ("Mass", "Land", "Seafloor"), ("3D", "Particles", "Trajectories"))
    TIPS = {"Playback": "The Playback panel: time slider, play, speed",
            "Color by": "The Color by panel: colour the particles by a variable",
            "Filter": "The Filter panel: filters on variables (depth: z), start and passing areas",
            "Concentration": "The Concentration panel: concentration maps, their grid and period",
            "Particles": "Show or hide the particles on the map",
            "3D": "Switch between the map and the 3D view: particles at their depth over the seafloor "
                  "(as napari's 2D/3D button). In 3D, drag pans; Shift+, Ctrl+ or right-drag turns and tilts; "
                  "Up/Down tilt. A run all round the globe shows a globe instead: drag rotates, the wheel zooms",
            "Globe": "The particles on a globe at their depth, turned to face them: drag rotates, the wheel zooms. "
                     "Click again to go back to the map",
            "Trajectories": "The paths of the filtered particles (Filter panel), at most the number below",
            "Land": "The land drawn on the map: a coastline (GSHHG ~100 m, OSM finer) or a model's land mask, "
                    "built the first time it is picked. The coastline (GSHHG or OSM) is also the equal-area "
                    "concentration grid's land. Map only: the 3D view has the land of its relief",
            "Seafloor": "The seafloor's depth under the map (Norkyst's, ETOPO1's beyond): light blue shallow to "
                        "dark blue deep. Click again for depth lines (10, 20, 50, 100, 200 m...), a third time "
                        "to hide both; the source is shown at the map's bottom left. Map only: the 3D view "
                        "has its own seafloor",
            "Transect": "The Transect panel: particles and concentration along a line drawn on the map",
            "Inspector": "The Particle inspector: a clicked particle's variables over time",
            "Console": "napari's Python console (its >_ button): viewer, ds (the loaded data), args, "
                       "selected_rows() and current_rows()",
            "Mass": "The Mass panel: the mass in each specie (dissolved, SPM, sediment...) over time, and "
                    "the degraded and volatilized mass. Runs with species only (ChemicalDrift)"}

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.setHorizontalSpacing(4)
        self.buttons = {}
        self.size_changed = None  # called with the factor for the particles' size
        self.width_changed = None  # called with the factor for the trajectories' width
        sized = {"Particles": ("·", "●", "particles", lambda f: self.size_changed and self.size_changed(f)),
                 "Trajectories": ("─", "━", "trajectories", lambda f: self.width_changed and self.width_changed(f))}
        for row, names in enumerate(self.ROWS):
            for col, name in enumerate(names):
                btn = QPushButton(name)
                if name == "Land":  # a menu of land sources (bound in main)
                    btn.setMenu(QMenu(btn))
                btn.setCheckable(True)
                btn.setEnabled(False)  # until bound
                btn.setToolTip(self.TIPS[name])
                btn.setMinimumWidth(0)
                self.buttons[name] = btn
                if name not in sized:
                    grid.addWidget(btn, row, col)
                    continue
                # [·] Particles [●]: smaller and larger particles (thinner and thicker trajectories), without
                # napari's layer controls
                small, large, what, changed = sized[name]
                cell = QHBoxLayout()
                cell.setSpacing(2)
                for text, factor, tip in ((small, 1 / 1.25, f"Smaller {what}"), (None, None, None),
                                          (large, 1.25, f"Larger {what}")):
                    if text is None:
                        cell.addWidget(btn, 1)
                        continue
                    step = QPushButton(text)
                    step.setFixedWidth(20)
                    step.setToolTip(tip)
                    step.clicked.connect(lambda _=False, f=factor, changed=changed: changed(f))
                    cell.addWidget(step)
                grid.addLayout(cell, row, col)
        self.max_changed = None  # called when the maximum below has changed
        # max [-] 5000 [+] under the Trajectories button
        self.max_paths = _StepBox(5000, step="log", fast=None, lo=1, hi=1_000_000,
                                  tooltip="At most this many trajectories (a random sample of the filtered "
                                          "particles when there are more)",
                                  on_change=lambda _v: self.max_changed and self.max_changed(),
                                  width_text="0000", button_width=20, label="max", compact=True)
        grid.addWidget(self.max_paths, len(self.ROWS), self.ROWS[-1].index("Trajectories"))
        # and under Particles: at most this many drawn while playing (--max-particles-playing)
        self.max_particles_changed = None  # called with the new maximum
        self.max_particles = _StepBox(50000, step="log", fast=None, lo=100, hi=10_000_000,
                                      tooltip="At most this many particles drawn while playing (a random "
                                              "sample; all of them when paused)",
                                      on_change=lambda v: self.max_particles_changed and self.max_particles_changed(v),
                                      width_text="0000", button_width=20, label="▶ max", compact=True)
        grid.addWidget(self.max_particles, len(self.ROWS), self.ROWS[-1].index("Particles"))
        # columns of equal width
        width = max([self.max_paths.minimumSizeHint().width(), self.max_particles.minimumSizeHint().width()]
                    + [b.sizeHint().width() + (44 if n in sized else 0) for n, b in self.buttons.items()])
        for c in range(len(self.ROWS[0])):
            grid.setColumnStretch(c, 1)
            grid.setColumnMinimumWidth(c, width)
        self.zen = QPushButton()
        self.zen.setIcon(_zen_icon())
        self.zen.setIconSize(QSize(22, 22))
        self.zen.setFixedSize(32, 28)
        self.zen.setToolTip("Zen: only the map, full screen, every panel, the menus and the status bar hidden. "
                            "F11 too; Esc or F11 back. Space plays and pauses, the arrows step")
        corner = QHBoxLayout()
        corner.setSpacing(4)
        corner.addWidget(self.zen)
        for name, text in (("Globe", "🌍"), ("Console", ">_")):  # >_ as napari's console button
            btn = self.buttons[name] = QPushButton(text)
            btn.setCheckable(True)
            btn.setEnabled(False)
            btn.setToolTip(self.TIPS[name])
            btn.setFixedSize(32, 28)
            corner.addWidget(btn)
        corner.addStretch(1)
        grid.addLayout(corner, len(self.ROWS), 0)  # under 3D
        layout.addLayout(grid)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._follows = []
        self._busy = {}  # name: (label shown after the spinner, label before)
        self._frame = 0
        self._spin = QTimer(self)
        self._spin.setInterval(150)
        self._spin.timeout.connect(self._spin_step)

    def busy(self, name, on, label=None):
        """button name shows a turning spinner before label (its own by default) while on: work for it runs"""
        btn = self.buttons[name]
        if on:
            before = self._busy[name][1] if name in self._busy else btn.text()
            if not self._busy:
                self._spin.start()
                _LOG_HOOKS.append(self._spin_step)  # turns at each log line too, while the GUI is blocked
            self._busy[name] = (label or before, before)
            self._spin_step()
        elif name in self._busy:
            btn.setText(self._busy.pop(name)[1])
            if not self._busy:
                self._spin.stop()
                _LOG_HOOKS.remove(self._spin_step)

    def is_busy(self, name):
        return name in self._busy

    def _spin_step(self):
        """each busy button's next frame, painted at once"""
        self._frame += 1
        for name, (label, _) in self._busy.items():
            btn = self.buttons[name]
            btn.setText(f"{SPINNER[self._frame % len(SPINNER)]} {label}")
            btn.repaint()

    def sync(self):
        """every bound button to its view's state (after the start-up layout, which shows panels late)"""
        for follow in self._follows:
            follow()

    def bind(self, name, set_on, is_on, changed=None, on_text=None):
        """button `name` calls set_on(on) when pressed; changed: a signal/event connect function after which
        the button follows is_on() (the view switched some other way); on_text: its label while on, and then
        it is never shown pressed, the label says it all"""
        btn = self.buttons[name]
        if on_text is not None:
            btn.setCheckable(False)
            btn.setFocusPolicy(Qt.NoFocus)  # nor highlighted as the focused button after a click
            btn.setEnabled(True)

            def _label(*_):
                btn.setText(on_text if is_on() else name)
            _label()
            btn.clicked.connect(lambda: set_on(not is_on()))
            self._follows.append(_label)
            if changed is not None:
                changed(_label)
            return

        btn.setEnabled(True)
        btn.setChecked(bool(is_on()))
        btn.toggled.connect(set_on)

        def _follow(*_):
            if btn.isChecked() != bool(is_on()):
                btn.blockSignals(True)
                btn.setChecked(bool(is_on()))
                btn.blockSignals(False)
        self._follows.append(_follow)
        if changed is not None:
            changed(_follow)


class SeedFilterControl(QWidget):
    """Show only particles seeded by some workers and/or inside "seed" areas drawn with the mouse,
    and/or passing through "target" areas, set while the viewer runs. on_apply(workers) re-applies
    the filter (with the drawn areas) and returns the number of particles kept (None: all shown);
    on_draw(kind, mode) starts drawing a "rectangle" or "polygon" of kind "seed" or "target";
    on_clear_areas(kind) removes that kind's areas."""

    def __init__(self, on_apply, on_draw, on_clear_areas, workers=None, has_workers=True, parent=None):
        super().__init__(parent)
        self.on_apply = on_apply
        self.on_clear_areas = on_clear_areas
        self.after_apply = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.workers_edit = QLineEdit(", ".join(map(str, workers or [])))
        self._applied = None  # the workers text last applied (leaving the field unchanged does nothing)
        self.workers_edit.editingFinished.connect(
            lambda: self.workers_edit.text() != self._applied and self.apply())
        if has_workers:  # skip's tiled runs only (pid_worker)
            row = QHBoxLayout()
            row.addWidget(QLabel("Started by workers:"))
            self.workers_edit.textEdited.connect(lambda _t: self.workers_edit.setStyleSheet(""))
            self.workers_edit.setPlaceholderText("e.g. 1, 2, 10-50")
            self.workers_edit.setToolTip("Workers and ranges of them, comma-separated; Enter applies, "
                                         "empty: all")
            row.addWidget(self.workers_edit)
            layout.addLayout(row)
        grid = QGridLayout()
        grid.setHorizontalSpacing(2)
        self.draw_buttons = {}
        areas = (("seed", "Start", "Particles that started inside these areas (yellow)"),
                 ("target", "Target", "Particles that were inside these areas at some output time (magenta)"))
        for i, (kind, label, tip) in enumerate(areas):
            title = QLabel(label)
            title.setToolTip(tip)
            grid.addWidget(title, 0, 3 * i, 1, 3)
            for j, (text, mode) in enumerate((("Box", "rectangle"), ("Poly", "polygon"))):
                b = QPushButton(text)
                b.setCheckable(True)  # pressed (blue) while drawing and while areas of this shape filter
                b.setToolTip("Box: drag. Poly: click corners, double-click to finish.")
                b.clicked.connect(lambda _checked=False, k=kind, m=mode: on_draw(k, m))
                grid.addWidget(b, 1, 3 * i + j)
                self.draw_buttons[(kind, mode)] = b
            b = QPushButton("Clear")
            b.clicked.connect(lambda _checked=False, k=kind: on_clear_areas(k))
            grid.addWidget(b, 1, 3 * i + 2)
        for b in self.findChildren(QPushButton):
            b.setMinimumWidth(0)
        layout.addLayout(grid)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def show_used(self, kind, modes):
        """Box/Poly of `kind` pressed for the shapes in `modes` ("rectangle", "polygon")"""
        for mode in ("rectangle", "polygon"):
            self.draw_buttons[(kind, mode)].setChecked(mode in modes)

    def apply(self):
        text = self.workers_edit.text()
        self._applied = text
        workers = []
        for part in re.sub(r"\s*-\s*", "-", text).replace(" ", ",").split(","):
            m = re.fullmatch(r"(\d+)(?:-(\d+))?", part.strip())
            if part.strip() and not m:
                self.status.setText("workers: e.g. 1, 2, 10-50")
                return
            if m:
                lo, hi = sorted((int(m.group(1)), int(m.group(2) or m.group(1))))
                workers.extend(range(lo, hi + 1))
        self.status.setText("filtering...")
        QApplication.processEvents()
        try:
            n = self.on_apply(workers or None)
        except ValueError as err:
            self.status.setText(str(err))
            return
        self.status.setText("all particles" if n is None else f"{n} particles shown")
        self.workers_edit.setStyleSheet(FILTER_IN_USE_STYLE if workers else "")
        if self.after_apply is not None:
            self.after_apply()


CELL_RANK_TOP_N = 20


HINT_SESSIONS = 5  # a hint is shown in a user's first this many sessions that reach it
_hints_shown = set()


def first_sessions_hint(key):
    """True the first time this session reaches hint key, in the user's first HINT_SESSIONS sessions"""
    if key in _hints_shown:
        return False
    _hints_shown.add(key)
    path = os.path.join(viewer_io.GRID_CACHE_DIR, "hints.json")
    try:
        with open(path) as fh:
            counts = json.load(fh)
    except (OSError, ValueError):
        counts = {}
    if counts.get(key, 0) >= HINT_SESSIONS:
        return False
    counts[key] = counts.get(key, 0) + 1
    try:
        os.makedirs(viewer_io.GRID_CACHE_DIR, exist_ok=True)
        with open(path, "w") as fh:
            json.dump(counts, fh)
    except OSError:
        pass
    return True


SHIFT_CLICK_HINT = ("Tip: Shift+click a concentration cell to rank the particles that passed through it; "
                    "Ctrl+Shift+click ranks over the other time window (whole run / period shown).")


class ParticlesChoice(QWidget):
    """Two buttons side by side, "all" and "only filtered", the chosen one pressed (blue). "only filtered"
    can be clicked only while a filter is set (set_active); without one "all" is shown, and the choice
    comes back when a filter is set again. isChecked/toggled: "only filtered" chosen."""

    def __init__(self, only=False, tip=None):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        self.all, self.only = QPushButton("all"), QPushButton("only filtered")
        group = QButtonGroup(self)
        for b in (self.all, self.only):
            b.setCheckable(True)
            b.setMinimumWidth(0)
            if tip:
                b.setToolTip(tip)
            group.addButton(b)
            row.addWidget(b, 1)
        self._wanted = only
        self.all.setChecked(True)
        self.only.setEnabled(False)
        self.only.clicked.connect(lambda: setattr(self, "_wanted", True))
        self.all.clicked.connect(lambda: setattr(self, "_wanted", False))
        self.toggled = self.only.toggled
        self.isChecked = self.only.isChecked

    def set_active(self, active, quiet=False):
        """a filter set or not; quiet: without the toggled signal"""
        if active == self.only.isEnabled():
            return
        self.only.setEnabled(active)
        was = self.only.blockSignals(quiet)
        (self.only if active and self._wanted else self.all).setChecked(True)
        self.only.blockSignals(was)


class CellKmBox(QDoubleSpinBox):
    """Cell size in km: the arrows step by 1 km above 1 km and by 0.1 km below; 0 is auto"""

    def stepBy(self, steps):
        value = self.value()
        for _ in range(abs(steps)):
            if steps > 0:
                value = 1.0 if value == 0 else value + (1.0 if value >= 1 else 0.1)
            else:
                value -= 1.0 if value > 1 else 0.1
            value = max(round(value, 2), 0.0)
        self.setValue(value)


class ConcentrationSettingsWidget(QWidget):
    """Grid, averaging, depth range and species of the concentration layers,
    recomputed in a background thread on Compute, with progress and Abort.
    Asks first when the job looks too big for the memory left."""

    def __init__(self, compute, apply, get_t_index, species, mode, depth_range,
                 grids, grid, res_km, model_source, on_log_scale=None, export=None, export_dir="",
                 on_colormap=None):
        super().__init__()
        self._compute, self._apply, self._get_t_index = compute, apply, get_t_index
        self._model_source = model_source
        self._queue = queue.Queue()
        self._abort = threading.Event()
        lay = QVBoxLayout(self)
        # a form: the settings' names on the left, their controls lined up on the right
        form = QGridLayout()
        form.setColumnStretch(1, 1)
        form.setVerticalSpacing(4)
        lay.addLayout(form)
        rows = {}

        def add_row(name, widget, tip=None):
            label = QLabel(name)
            if tip:
                label.setToolTip(tip)
                if isinstance(widget, QWidget):
                    widget.setToolTip(tip)
            row = form.rowCount()
            form.addWidget(label, row, 0)
            if isinstance(widget, QWidget):
                form.addWidget(widget, row, 1)
            else:
                form.addLayout(widget, row, 1)
            rows[name] = (label, widget)

        self.grid = QComboBox()
        for g in grids:
            self.grid.addItem(GRID_LABEL.get(g, g), g)
        self.grid.setCurrentIndex(self.grid.findData(grid))
        add_row("grid", self.grid, "The cells the particles' mass is binned on")
        self.res_km = CellKmBox()
        self.res_km.setKeyboardTracking(False)  # a typed value on Enter or leaving the box
        self.res_km.setRange(0, 1000)
        self.res_km.setDecimals(2)
        self.res_km.setSuffix(" km")
        self.res_km.setSpecialValueText("auto")  # shown for 0
        self.res_km.setValue(res_km or 0 if grid != "latlon" else 0)
        self.res_deg = QDoubleSpinBox()
        self.res_deg.setKeyboardTracking(False)
        self.res_deg.setRange(0, 10)
        self.res_deg.setDecimals(3)
        self.res_deg.setSingleStep(0.01)
        self.res_deg.setSuffix("°")
        self.res_deg.setSpecialValueText("auto")  # shown for 0
        self.res_deg.setValue(res_km * 1000 / viewer_io.DEG_M if res_km and grid == "latlon" else 0)
        cell_size = QWidget()
        cell_row = QHBoxLayout(cell_size)
        cell_row.setContentsMargins(0, 0, 0, 0)
        cell_row.addWidget(self.res_km)
        cell_row.addWidget(self.res_deg)
        add_row("cell size", cell_size, "Cell size of the equal-area grid (km) or the lat-lon grid (degrees); "
                                        "auto: ~250 cells across the particles")

        def grid_changed(g):
            for widget in rows["cell size"]:  # only the equal-area and lat-lon grids have a cell size to choose
                widget.setVisible(g in ("auto", "latlon"))
            self.res_km.setVisible(g == "auto")
            self.res_deg.setVisible(g == "latlon")
        self.grid.currentIndexChanged.connect(lambda _: grid_changed(self.grid.currentData()))
        grid_changed(grid)

        self.mode = QComboBox()
        self.mode.addItems(["instantaneous", *PERIOD_MODES])
        self.mode.setCurrentText(mode)
        add_row("average", self.mode, "Each frame on its own (instantaneous), or means over periods")

        self.top = QDoubleSpinBox()
        self.bottom = QDoubleSpinBox()
        depth_row = QHBoxLayout()
        depth_row.setContentsMargins(0, 0, 0, 0)
        for k, box in enumerate((self.top, self.bottom)):
            box.setKeyboardTracking(False)  # a typed value on Enter or leaving the box
            box.setRange(0, 11000)
            box.setDecimals(0)
            box.setSuffix(" m")
            if k:
                depth_row.addWidget(QLabel("to"))
            depth_row.addWidget(box, 1)
        self.top.setValue(depth_range[0])
        self.bottom.setValue(depth_range[1] if depth_range[1] is not None else 50)
        self.to_floor = QCheckBox("seafloor")
        self.to_floor.setChecked(depth_range[1] is None)
        self.to_floor.toggled.connect(lambda on: self.bottom.setEnabled(not on))
        self.bottom.setEnabled(depth_range[1] is not None)
        depth_row.addWidget(self.to_floor)
        depth_tip = "Water species in this depth range; sediment species count at any depth"
        for box in (self.top, self.bottom, self.to_floor):
            box.setToolTip(depth_tip)
        add_row("depth", depth_row, depth_tip)

        self._is_sediment = [n.lower().startswith("sed") for n in species]
        self.species = [QCheckBox(name) for name in species]
        for box in self.species:
            box.setChecked(True)
        # the maps made: water, sediment, total (pressed: blue); each uses its own species
        maps_row = QHBoxLayout()
        maps_row.setContentsMargins(0, 0, 0, 0)
        maps_row.setSpacing(2)
        self.maps = {}
        for kind, tip in (("water", "Water concentration: the water species, in the depth range"),
                          ("sediment", "Sediment concentration: the sediment species"),
                          ("total", f"{TOTAL_LABEL.capitalize()} per area: the chosen species, water ones in "
                                    "the depth range")):
            button = QPushButton(kind)
            button.setCheckable(True)
            button.setMinimumWidth(0)
            button.setToolTip(tip + ". Several can be made at once")
            button.setChecked(kind == "water" or (kind == "sediment" and all(self._is_sediment)))
            button.toggled.connect(self._maps_changed)
            maps_row.addWidget(button, 1)
            self.maps[kind] = button
        self.maps["sediment"].setEnabled(any(self._is_sediment))
        self.maps["water"].setEnabled(not all(self._is_sediment))
        add_row("maps", maps_row, "The maps made at Compute")
        self._cmaps = {kind: CONC_COLORMAP for kind in self.maps}  # the layers start with it
        if len(species) > 1:
            species_box = QVBoxLayout()
            species_box.setContentsMargins(0, 0, 0, 0)
            checks = QGridLayout()
            checks.setSpacing(2)
            for i, box in enumerate(self.species):
                checks.addWidget(box, i // 2, i % 2)
            species_box.addLayout(checks)
            add_row("species", species_box)
            rows["species"][0].setAlignment(Qt.AlignLeft | Qt.AlignTop)

        self.only_filtered = ParticlesChoice(only=False)
        add_row("particles", self.only_filtered, "All particles, or only those the Filter panel's filters "
                                                 "show now (not the Play thinning)")

        if on_log_scale is not None:
            self.log_scale = QComboBox()
            self.log_scale.addItems(["log", "linear"])
            self.log_scale.setCurrentIndex(0 if CONC_SCALE["log"] else 1)
            self.log_scale.currentIndexChanged.connect(lambda i: on_log_scale(i == 0))
            colours = QHBoxLayout()
            colours.setContentsMargins(0, 0, 0, 0)
            colours.addWidget(self.log_scale, 1)
            self._on_colormap = on_colormap
            if on_colormap is not None:
                self.colormap = _colormap_combo(first="default")
                self.colormap.setCurrentText(CONC_COLORMAP)  # before connecting
                self.colormap.setToolTip("Colormap of the maps selected above (all their layers, every grid); "
                                         "default: each its own. Applies at once")
                self.colormap.currentIndexChanged.connect(self._colormap_picked)
                colours.addWidget(self.colormap, 1)
            add_row("colours", colours, f"log: over {LOG_DECADES} factors of 10 below the max, empty "
                                        "cells transparent. Applies at once, no Compute needed")
            self.log_scale.setToolTip(rows["colours"][0].toolTip())

        self._maps_changed()
        row = QHBoxLayout()
        self.apply_button = QPushButton("Compute")
        self.apply_button.setToolTip("Compute the maps with these settings (the colours apply at once)")
        self.apply_button.clicked.connect(lambda: self._abort_now() if self._running else self._start())
        self._running = False
        self.on_busy = None  # called with True when a computation starts, False when it is over
        self._status_base, self._eta, self._size_text = "", None, ""
        row.addWidget(self.apply_button)
        self._export, self._export_dir = export, export_dir
        if export is not None:
            self.export_button = QPushButton("Export...")
            self.export_button.setToolTip("Save the maps: NetCDF with all computed periods, or CSV with "
                                          "the shown period (cells with mass)")
            self.export_button.clicked.connect(self._start_export)
            row.addWidget(self.export_button)
            self.full_grid = QCheckBox("full grid")
            self.full_grid.setToolTip("Export NetCDF on the whole grid, not cut to the cells the particles reach")
            row.addWidget(self.full_grid)
        lay.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.hide()
        lay.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        lay.addStretch(1)
        # parented, so it lives as long as the widget
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)

    def _start_export(self):
        path, chosen = QFileDialog.getSaveFileName(
            self, "Export concentration maps", self._export_dir,
            "NetCDF, all periods (*.nc);;CSV, shown period (*.csv)")
        if not path:
            return
        if not path.lower().endswith((".nc", ".csv")):
            path += ".csv" if "CSV" in chosen else ".nc"
        self._export_dir = os.path.dirname(path)
        self.export_button.setEnabled(False)
        self.progress.setValue(0)
        self.progress.show()
        self._started, self._size_text = time.time(), ""

        def work():
            try:
                text = self._export(path, progress=lambda frac, t: self._queue.put(("progress", frac, t)),
                                    full=self.full_grid.isChecked())
            except (Exception, SystemExit):  # SystemExit: e.g. THREDDS unreachable
                import traceback
                log("concentration export failed:\n" + traceback.format_exc())
                text = "Export failed: " + traceback.format_exc().strip().splitlines()[-1]
            self._queue.put(("exported", text))

        threading.Thread(target=work, daemon=True).start()
        self._timer.start(100)

    def _selected_maps(self):
        return [kind for kind, button in self.maps.items() if button.isChecked()]

    def _maps_changed(self, _=None):
        """the species only of the maps chosen can be picked; the colormap shown: the first map's"""
        chosen = self._selected_maps()
        for box, sed in zip(self.species, self._is_sediment):
            box.setEnabled("total" in chosen or ("sediment" if sed else "water") in chosen)
        if getattr(self, "colormap", None) is not None and chosen:
            self.show_colormap(chosen[0], self._cmaps[chosen[0]])

    def _colormap_picked(self, i):
        name = None if i == 0 else self.colormap.currentText()
        kinds = self._selected_maps()
        for kind in kinds:
            self._cmaps[kind] = name
        self._on_colormap(kinds, name)

    def show_colormap(self, kind, name):
        """kind's colormap is name (None: its own), e.g. set from the layer controls"""
        self._cmaps[kind] = name
        chosen = self._selected_maps()
        if getattr(self, "colormap", None) is not None and chosen and chosen[0] == kind:
            was = self.colormap.blockSignals(True)
            if name is None:
                self.colormap.setCurrentIndex(0)
            elif self.colormap.findText(name) >= 0:
                self.colormap.setCurrentText(name)
            self.colormap.blockSignals(was)

    def settings(self):
        mask = np.array([box.isChecked() and box.isEnabled() for box in self.species])
        grid = self.grid.currentData()
        return {"mode": self.mode.currentText(), "grid": grid,
                "res_km": ((self.res_km.value() or None) if grid == "auto" else
                           (self.res_deg.value() * viewer_io.DEG_M / 1000 or None) if grid == "latlon" else None),
                "grid_file": self._model_source if grid == "model" else None,
                "depth_range": (self.top.value(), None if self.to_floor.isChecked() else self.bottom.value()),
                "species_mask": mask, "maps": self._selected_maps(), "only_filtered": self.only_filtered.isChecked(),
                "coastline": viewer_io.COASTLINE}  # the equal-area grid's land: the coastline last shown

    def _start(self, settings=None):
        settings = settings or self.settings()
        depth = settings["depth_range"]
        if depth is not None and depth[1] is not None and depth[1] <= depth[0]:
            self.status.setText("The bottom must be deeper than the top.")
            return
        if settings.get("maps") == []:
            self.status.setText("Pick at least one map: water, sediment or total.")
            return
        if not settings["species_mask"].any():
            self.status.setText("Pick at least one species of the maps chosen.")
            return
        self._running = True
        if self.on_busy is not None:
            self.on_busy(True)
        self.apply_button.setText("Abort")
        self._abort.clear()
        self.progress.setRange(0, 0)  # moving to and fro until the first progress report
        self.progress.show()
        self._status_base = "Starting"
        self._started = time.time()
        self._size_text, self._eta = "", None
        log(f"concentration panel: recomputing with {settings}")

        def progress(frac, text):
            if self._abort.is_set():
                raise viewer_io.Aborted()
            self._queue.put(("progress", frac, text))

        def check(n_bytes, disk_bytes, n_cells, n_periods, folder):
            if self._abort.is_set():
                raise viewer_io.Aborted()
            available = viewer_io.memory_available_bytes()
            if n_periods == 0:  # an auto grid, before building it
                log(f"concentration panel: equal-area grid of {n_cells:,} cells, estimated {n_bytes / 1e9:.2f} GB "
                    f"memory (available {available / 1e9 if available else float('nan'):.1f} GB)")
                problems = []
                if n_cells > viewer_io.AUTO_GRID_ASK_CELLS:
                    problems.append(f"a grid of {n_cells / 1e6:.0f} million cells, slow to build "
                                    "(Abort waits until it is built)")
                if available and n_bytes > 0.7 * available:
                    problems.append(f"about {n_bytes / 1e9:.1f} GB of memory for it, "
                                    f"and {available / 1e9:.1f} GB is free")
                if problems:
                    answer, done = {}, threading.Event()
                    self._queue.put(("confirm", problems, n_cells, n_periods, answer, done))
                    done.wait()
                    if not answer.get("go"):
                        raise viewer_io.Aborted()
                return
            disk_free = shutil.disk_usage(folder).free
            self._queue.put(("size", f"{n_cells:,} cells x {n_periods:,} periods: "
                                     f"~{n_bytes / 1e9:.1f} GB memory"
                                     + (f" of {available / 1e9:.0f} GB free" if available else "")
                                     + f", {disk_bytes / 1e9:.1f} GB disk of {disk_free / 1e9:.0f} GB free"))
            log(f"concentration panel: {n_cells} cells x {n_periods} periods, estimated {n_bytes / 1e9:.2f} GB "
                f"memory (available {available / 1e9 if available else float('nan'):.1f} GB), "
                f"{disk_bytes / 1e9:.2f} GB disk in {folder} ({disk_free / 1e9:.1f} GB free)")
            problems = []
            if available and n_bytes > 0.7 * available:
                problems.append(f"about {n_bytes / 1e9:.1f} GB of memory, and {available / 1e9:.1f} GB is free")
            if disk_bytes > 0.9 * disk_free:
                problems.append(f"about {disk_bytes / 1e9:.1f} GB of disk in {folder}, "
                                f"and {disk_free / 1e9:.1f} GB is free")
            if problems:
                answer, done = {}, threading.Event()
                self._queue.put(("confirm", problems, n_cells, n_periods, answer, done))
                done.wait()
                if not answer.get("go"):
                    raise viewer_io.Aborted()

        t_index = self._get_t_index()
        self._partial_shown = False

        def partial(result):
            self._queue.put(("partial", settings, result))

        def work():
            try:
                self._queue.put(("done", settings, self._compute(settings, progress, check, partial=partial,
                                                                  t_index=t_index), None))
            except viewer_io.Aborted:
                self._queue.put(("done", settings, None, "aborted"))
            except (Exception, SystemExit):  # SystemExit: e.g. THREDDS unreachable
                import traceback
                self._queue.put(("done", settings, None, traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()
        self._timer.start(100)

    def _abort_now(self):
        """stops at the work's next checkpoint (a few seconds at most on a large grid); says so at once"""
        self._abort.set()
        self.apply_button.setEnabled(False)
        self.apply_button.setText("Aborting...")
        self._status_base, self._eta = "Aborting, after the current step", ""
        log("concentration panel: abort pressed")

    def _show_running(self):
        """the status while computing, its dots and seconds moving, so it shows it is working"""
        elapsed = time.time() - self._started
        dots = "." * (1 + int(elapsed * 2) % 3)
        eta = self._eta if self._eta is not None else ""
        self.status.setText(f"{self._status_base}{dots:<3} {elapsed:.0f} s{eta}"
                            + (f"\n{self._size_text}" if self._size_text else ""))

    def _poll(self):
        if self._running:
            self._show_running()
        while True:
            try:
                msg = self._queue.get_nowait()
            except queue.Empty:
                return
            elapsed = time.time() - self._started
            if msg[0] == "progress":
                frac, text = msg[1], msg[2]
                if self._abort.is_set():
                    continue
                if self.progress.maximum() == 0:
                    self.progress.setRange(0, 1000)
                self.progress.setValue(int(1000 * frac))
                self._eta = f", ~{elapsed / frac - elapsed:.0f} s left" if frac > 0.15 and elapsed > 3 else ""
                if self._running:
                    self._status_base = text.rstrip(". ")
                    self._show_running()
                else:  # an export
                    self.status.setText(f"{text} ({elapsed:.0f} s{self._eta})")
            elif msg[0] == "size":
                self._size_text = msg[1]
            elif msg[0] == "exported":
                self.export_button.setEnabled(True)
                self.progress.hide()
                self.status.setText(msg[1])
                if not self._running:
                    self._timer.stop()
            elif msg[0] == "partial":
                if self._abort.is_set():
                    continue  # aborting: no more maps to draw on the way
                if self._queue.qsize() and any(m[0] in ("partial", "done") for m in list(self._queue.queue)):
                    continue  # a newer one is already waiting
                _, settings, result = msg
                result["cached"] = False
                self._apply(result, settings, self._get_t_index())
                self._partial_shown = True
                log(f"concentration panel: showing {int(result['ready'].sum())} of {len(result['ready'])} "
                    f"periods so far ({elapsed:.1f} s)")
            elif msg[0] == "confirm":
                problems, n_cells, n_periods, answer, done = msg[1:]
                reply = QMessageBox.warning(
                    self, "Large concentration job",
                    f"This job ({n_cells:,} cells" + (f" x {n_periods:,} periods" if n_periods else "") + ") needs "
                    + "; and ".join(problems) + ".\n"
                    "It may run out of space.\n\n"
                    "A coarser average, a larger cell size, fewer species or a smaller grid "
                    "makes it lighter. Compute anyway?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                answer["go"] = reply == QMessageBox.Yes
                log(f"concentration panel: large job, user answered {'go' if answer['go'] else 'no'}")
                done.set()
            elif msg[0] == "done":
                _, settings, out, error = msg
                self._timer.stop()
                self._running = False
                if self.on_busy is not None:
                    self.on_busy(False)
                self.apply_button.setText("Compute")
                self.apply_button.setEnabled(True)
                self.progress.setRange(0, 1000)
                self.progress.hide()
                if error == "aborted":
                    log(f"concentration panel: aborted after {elapsed:.1f} s")
                    self.status.setText("Aborted; the periods computed so far are shown, the others are empty."
                                        if self._partial_shown else "Aborted; the layers are unchanged.")
                elif error is not None:
                    log("concentration panel: recompute failed:\n" + error)
                    self.status.setText("Failed: " + error.strip().splitlines()[-1])
                else:
                    self._apply(out, settings, self._get_t_index())
                    self.status.setText(f"Done in {elapsed:.1f} s." + (f"\n{self._size_text}" if self._size_text else ""))
                    if first_sessions_hint("shift_click"):
                        self.status.setText(self.status.text() + "\n" + SHIFT_CLICK_HINT)
                        # a box that stays until closed: napari's notifications fade out in seconds
                        box = QMessageBox(QMessageBox.Information, "Tip", SHIFT_CLICK_HINT,
                                          QMessageBox.Ok, self.window())
                        box.setModal(False)
                        box.setAttribute(Qt.WA_DeleteOnClose)
                        box.show()
                    log(f"concentration panel: applied in {elapsed:.1f} s, RSS {_rss_gb():.1f} GB, "
                        f"free {(viewer_io.memory_available_bytes() or float('nan')) / 1e9:.1f} GB")
                    log(f"concentration maps ready in {elapsed:.0f} s"
                        + (" (from the cache)" if out.get("cached") else ""), show=True)
                return


class CellRankingWidget(QWidget):
    """Shift+click a concentration cell (mesh mode, --grid norkyst only) to
    rank which particles contributed mass to it during the currently
    displayed time window -- "who's responsible for this hotspot."

    The whole ranked set gets highlighted on the particles layer (via the
    same set_selected(rows) this widget's on_pick does NOT call -- that
    highlighting is done by the click handler itself, before this widget
    is even updated) and its timeseries all plotted together, overlaid, in
    the inspector (window zoomed to the ranking's own time window).
    Clicking one entry here switches the inspector to just that one
    particle's full-lifetime timeseries instead -- "Show all" below
    switches back to the overlaid group view, so both single and group
    inspection stay reachable without re-issuing the shift+click.
    """

    def __init__(self, on_pick, parent=None):
        super().__init__(parent)
        self.on_pick = on_pick
        self.on_show_all = None  # set per update_ranking() call
        self._ranked = []  # list of (row, share, hit_times)
        # Set by main() right after add_dock_widget() -- same pattern as
        # ParticleInspectorWidget._dock_widget, see its comment.
        self._dock_widget = None
        layout = QVBoxLayout(self)
        self.info_label = QLabel(
            "Shift+click a concentration cell (mesh/norkyst mode) to rank "
            "particles by mass contributed to it in the current time window."
        )
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)
        row = QHBoxLayout()
        row.addWidget(QLabel("Particles listed"))
        self.top_n = QSpinBox()
        self.top_n.setKeyboardTracking(False)  # a typed value on Enter or leaving the box
        self.top_n.setRange(0, 1_000_000)
        self.top_n.setSpecialValueText("all")  # shown for 0
        self.top_n.setValue(CELL_RANK_TOP_N)
        self.top_n.setToolTip("How many of the particles contributing most to the clicked cell to list; 0 = all")
        row.addWidget(self.top_n)
        layout.addLayout(row)
        self.list_widget = QListWidget()
        self.list_widget.itemClicked.connect(self._on_item_clicked)
        self.list_widget.currentRowChanged.connect(self._on_row_changed)  # also the arrow keys
        self._row_just_picked = None
        layout.addWidget(self.list_widget)
        self.show_all_button = QPushButton("Show all")
        self.show_all_button.clicked.connect(self._on_show_all_clicked)
        layout.addWidget(self.show_all_button)

    def _sync_dock_visibility(self, visible: bool):
        if self._dock_widget is not None:
            self._dock_widget.setVisible(visible)
            if visible:
                self._dock_widget.raise_()

    def update_ranking(self, cell_info: dict, ranked: list, pid_lookup, on_show_all):
        self._ranked = ranked
        self.on_show_all = on_show_all
        # water_value/sediment_value: real (not log1p-transformed)
        # concentration at this cell/window, from make_concentration_layers'
        # get_cell_value -- None for --conc-period none/--grid havtrykk,
        # where this info isn't available at all.
        water_value = cell_info.get("water_value")
        sediment_value = cell_info.get("sediment_value")
        conc_bits = []
        if water_value is not None:
            conc_bits.append(f"water {water_value:.3g} {WATER_CONCENTRATION_UNITS}")
        if sediment_value is not None:
            conc_bits.append(f"sediment {sediment_value:.3g} {SEDIMENT_CONCENTRATION_UNITS}")
        conc_text = f", conc: {', '.join(conc_bits)}" if conc_bits else ""
        # ranked_phase: which of water-/sediment-phase concentration the shares below are of
        ranked_phase = cell_info.get("ranked_phase")
        phase_text = f", share of the {ranked_phase} concentration" if ranked_phase else ""
        self.info_label.setText(
            f"Cell ~({cell_info['lat']:.3f}, {cell_info['lon']:.3f}), depth "
            f"{cell_info['depth']:.1f}m, window "
            f"{str(cell_info['t_start'])[:16]} .. {str(cell_info['t_end'])[:16]}: "
            f"{len(ranked)} particle(s){conc_text}{phase_text}"
        )
        self.list_widget.clear()
        for rank, (row, share, hit_times) in enumerate(ranked, start=1):
            pid_triple = pid_lookup.get(row)
            label = f"w{pid_triple[0]}_c{pid_triple[1]}_s{pid_triple[2]}" if pid_triple else str(row)
            self.list_widget.addItem(f"{rank}. {label}  {share:.1%}  ({len(hit_times)} steps in the cell)")
        self._sync_dock_visibility(True)

    def clear(self):
        self._ranked = []
        self.on_show_all = None
        self.list_widget.clear()
        self.info_label.setText(
            "Shift+click a concentration cell (mesh/norkyst mode) to rank "
            "particles by mass contributed to it in the current time window."
        )
        self._sync_dock_visibility(False)

    def _on_row_changed(self, index):
        self._row_just_picked = index
        self._pick(index)

    def _on_item_clicked(self, item):
        index = self.list_widget.row(item)
        # a click on a new row was already picked by _on_row_changed (press); a click on the
        # current row picks it again (e.g. after Show all)
        if index == self._row_just_picked:
            self._row_just_picked = None
            return
        self._pick(index)

    def _pick(self, index):
        if 0 <= index < len(self._ranked):
            row, _mass, hit_times = self._ranked[index]
            self.on_pick(row, hit_times)

    def _on_show_all_clicked(self):
        self._row_just_picked = None  # the current row is no longer shown alone
        if self.on_show_all is not None:
            self.on_show_all()


# "Base" face/border colors are NOT fixed constants -- they're read live
# from the layer's own current_face_color/current_border_color (same
# current_* mechanism already used for size/border_width) so the GUI's own
# color pickers actually have an effect; previously these were hardcoded,
# so any manual color change got silently overwritten on the next frame
# refresh (confirmed by a user: "I don't seem to be able to control fixed
# colors in the GUI"). Only the highlight color stays fixed/unrelated to
# the user's base choice, so "this is the selected one" stays an
# unambiguous cue regardless of what base color is picked.
HIGHLIGHT_RGBA = (1.0, 0.1, 0.1, 1.0)            # red, full opacity (the selected particle)
HIGHLIGHT_BORDER_ALPHA = 1.0                      # selected particle's border: user's color, full opacity

# De-emphasis was alpha-free for a while (everyone opaque, SIZE/COLOR
# VALUE only) on the suspicion that non-uniform alpha across the cloud
# was behind a real playback slowdown when a selection was active. That
# slowdown turned out to be unrelated -- several rounds of isolating
# tests (toggling layers, instrumenting every per-frame step) ruled out
# alpha/blending specifically, and the real causes were a handful of Qt/
# Shiboken cross-toolkit reentrancy bugs (matplotlib's deferred canvas
# repaint, an unguarded refresh() path, a Surface layer's own Qt-widget
# sync), all now fixed independently of this. Safe to bring transparency
# back for single mode's de-emphasized particles (see UNSELECTED_RGBA).
#
# Two distinct modes:
# "single" (click one particle): everyone else becomes a small,
# semi-transparent black dot -- de-emphasized but still positionally
# visible, like the user's own "small black dots" framing.
# "group" (shift+click a cell -> rank particles): everyone NOT in the
# ranked set is removed from the rendered frame ENTIRELY (not just
# shrunk/dimmed) -- the whole point of that mode is focusing on exactly
# the particles responsible for one cell, and rendering the rest added
# both visual noise and real cost for no benefit. Within the ranked set,
# every particle's dot is the same red and every trajectory the same
# thin yellow line (requested explicitly); rank #1 is still a slightly
# larger dot, but no longer a different color.
UNSELECTED_RGBA = (0.0, 0.0, 0.0, 0.35)           # single mode: everyone but the selected one
UNSELECTED_SIZE_SCALE = 0.35
GROUP_PRIMARY_SIZE_SCALE = 1.15                   # group mode: rank #1 particle dot (size only -- see _sizes)
START_STAR_SCALE = 1.8  # the seed star, this many times a particle's size (a star fills less of its size than a dot)
GROUP_SECONDARY_SIZE_SCALE = 0.55                 # group mode: ranks #2+ particle dot (size only)
GROUP_SECONDARY_COLOR_SCALE = 0.35                # group mode: ranks #2+ BORDER color, RGB multiplied toward black
GROUP_RANKED_FACE_COLOR = (1.0, 0.0, 0.0, 1.0)    # group mode: every ranked particle's dot, uniformly (requested
                                                    # explicitly -- no primary/secondary distinction for color)
GROUP_PATH_WIDTH_SCALE = 0.3                      # group mode: every ranked particle's trajectory line, uniformly thin


def _resolve_rgba(color, fallback):
    """napari's current_face_color/current_border_color can come back as a
    name string or an RGBA-like array depending on version -- normalize
    either to a plain (4,) float array via matplotlib, falling back to a
    fixed color if given something unparseable."""
    try:
        return np.array(to_rgba(color))
    except Exception:
        return np.array(fallback)


def make_selection_state(points_layer, path_layer, start_layer, selected_marker_layer, pid_lookup,
                          frames: viewer_io.PerFrameParticles, camera, projection: Projection,
                          velocity_arrow_layer=None, get_velocity_for_rows=None,
                          arrow_duration_s=ARROW_DURATION_SECONDS,
                          neighbor_velocity_layer=None, get_norkyst_neighbor_geo=None,
                          grid_points_layers=None, neighbor_radius=1,
                          time_control_box=None, max_particles_playing=None,
                          play_visible_only=False, canvas=None, show_counts=None):
    """Owns per-frame position/size/color updates AND the click-to-select
    highlight + path-line + seed-position-marker-with-ID-label behavior,
    since all four need the same current-frame 'rows' bookkeeping. Returns
    (update_frame(t_index), set_selected(rows), get_current_rows(),
    get_selected_rows(), refresh, set_color_by, get_current_t_index).

    selected_marker_layer: a separate always-on-top red dot (same style
    as a normal single-selection highlight, see HIGHLIGHT_RGBA) at the
    CURRENTLY selected particle's instantaneous position, kept in sync
    every frame by _update_frame_impl below -- its own layer (not just a
    highlighted point WITHIN points_layer) so it stays visible even if
    the user toggles the whole "particles" layer off (requested
    explicitly). Only populated in "single" focus mode (one particle
    actually clicked/picked) -- empty in "group" mode (shift+click cell
    ranking) and when nothing is selected.

    velocity_arrow_layer/get_velocity_for_rows: same "single" focus mode
    as selected_marker_layer (requested explicitly -- one particle's
    velocity at a time, not the whole ranked group at once; this covers
    both a plain particle click AND picking one entry in the cell-ranking
    list, since both call set_selected(row, mode="single") -- see
    get_velocity_for_rows' construction in main()). get_velocity_for_rows
    (rows, t_index) -> (u_east, v_north) m/s arrays, same length/order as
    rows -- NaN entries are skipped (no arrow drawn for that particle at
    that frame). Both None (the default) disables this entirely, e.g. for
    --grid havtrykk where no velocity source is wired up (see main()'s
    own comment).

    set_selected(rows, mode) accepts None (deselect), a single int (normal
    particle click, mode="single"), or a list/array of ints (the "rank
    particles for this concentration cell" feature, mode="group") -- see
    set_selected's own docstring for how the two modes render differently
    (de-emphasize everyone else vs. hide everyone else entirely).
    """
    state = {
        "rows": np.empty(0, dtype=int), "t_index": 0,
        "selected_rows": np.empty(0, dtype=int),
        "focus_mode": None,  # None | "single" | "group" -- see set_selected
        "others": "normal",  # single mode: the other particles "normal", "dimmed" or "hidden"
        "hide_others": False,  # others == "hidden"
        "path_rows": [], "start_rows": [],  # which row each path_layer/start_layer shape belongs to
        "color_by": None, "color_by_log": False, "color_by_colormap": "viridis",
        "color_by_range_cache": {},
        "neighbor_arrows_enabled": False,
        "neighbor_radius": neighbor_radius,  # kernel (2r+1)x(2r+1), changed in the Neighbour velocity panel
        "filter": None,  # (var, items, text): see set_filter_by
    }

    def _color_by_range(var):
        """Global (vmin, vmax) for var, across all particles/time -- computed
        once per variable and cached, so colors stay on a fixed scale across
        frames instead of rescaling (and visually jumping) every step."""
        cached = state["color_by_range_cache"].get(var)
        if cached is not None:
            return cached
        vmin, vmax = frames.value_range(var)
        if vmin == vmax:  # degenerate range (e.g. a constant variable) -- avoid a zero-width norm
            vmax = vmin + 1.0
        state["color_by_range_cache"][var] = (vmin, vmax)
        return vmin, vmax

    def _base_colors(rows, frame, color_attr, fallback):
        """The 'would-be' colors ignoring any selection -- fixed color or
        color-by-variable, whichever is active. Shared by _face_colors and
        _border_colors (pass points_layer.current_face_color/
        current_border_color as color_attr/fallback respectively)."""
        n = len(rows)
        color_by = state["color_by"]
        if color_by is None:
            base = _resolve_rgba(color_attr, fallback)
            return np.tile(base, (n, 1))
        vmin, vmax = _color_by_range(color_by)
        cmap = mpl_colormaps[state["color_by_colormap"]]
        values = np.asarray(frame[color_by], dtype=float)
        if state["color_by_log"] and vmin < 0 < vmax:  # both signs (velocities): log on each side of 0
            linthresh = max(-vmin, vmax) * 1e-2  # linear within 1/100 of the largest magnitude
            return cmap(SymLogNorm(linthresh, vmin=vmin, vmax=vmax, base=10)(values))
        if state["color_by_log"]:
            # from 0 (e.g. age): three decades below the largest; never positive (e.g. z): on the magnitude,
            # the same way round as linear
            sign = 1.0 if vmin >= 0 else -1.0
            lo, hi = sorted((sign * vmin, sign * vmax))
            norm = LogNorm(vmin=lo if lo > 0 else hi * 1e-3, vmax=hi, clip=True)
            scaled = np.asarray(norm(np.maximum(sign * values, norm.vmin)).filled(np.nan))
            return cmap(scaled if sign > 0 else 1 - scaled)
        return cmap(Normalize(vmin=vmin, vmax=vmax)(values))

    def _face_colors(rows, frame):
        n = len(rows)
        if n == 0:
            return np.empty((0, 4))
        colors = _base_colors(rows, frame, points_layer.current_face_color, (1.0, 1.0, 0.0, 1.0))
        mode = state["focus_mode"]
        selected = state["selected_rows"]
        if mode is None or len(selected) == 0:
            return colors
        if mode == "single":
            out = np.tile(UNSELECTED_RGBA, (n, 1)) if state["others"] == "dimmed" else colors
            match = np.nonzero(np.isin(rows, selected))[0]
            out[match] = HIGHLIGHT_RGBA
            return out
        # "group": rows here are ALREADY restricted to the ranked set (see
        # update_frame) -- every ranked particle shown at once gets the
        # same flat red, no primary/secondary distinction (requested
        # explicitly: trajectories all yellow+thin, ranked particles all
        # red, uniformly).
        return np.tile(GROUP_RANKED_FACE_COLOR, (n, 1))

    def _border_colors(rows):
        n = len(rows)
        if n == 0:
            return np.empty((0, 4))
        base = _resolve_rgba(points_layer.current_border_color, (0.41, 0.41, 0.41, 1.0))
        mode = state["focus_mode"]
        selected = state["selected_rows"]
        if mode is None or len(selected) == 0:
            return np.tile(base, (n, 1))
        if mode == "single":
            out = np.tile(UNSELECTED_RGBA if state["others"] == "dimmed" else base, (n, 1))
            match = np.nonzero(np.isin(rows, selected))[0]
            if len(match):
                highlight = base.copy()
                highlight[3] = HIGHLIGHT_BORDER_ALPHA
                out[match] = highlight
            return out
        dim = base.copy()
        dim[:3] *= GROUP_SECONDARY_COLOR_SCALE
        out = np.tile(dim, (n, 1))
        primary_match = np.nonzero(rows == selected[0])[0]
        if len(primary_match):
            highlight = base.copy()
            highlight[3] = HIGHLIGHT_BORDER_ALPHA
            out[primary_match] = highlight
        return out

    def _zoom_size_scale():
        """1/zoom (or 1.0 if zoom isn't usable yet) -- converts a screen
        pixel width to data units for the path layer, whose edge_width is in
        data units. The Points layers don't need this: their markers use
        fixed pixel sizes (see _use_fixed_pixel_size in main()).
        """
        zoom = camera.zoom
        if not zoom > 0:
            return 1.0
        # zoomed in past ~50 m per pixel, the lines grow a little (up to 1.6 times: the arrow stays narrower than
        # the particle) so they do not look thin
        return min(max(zoom / 2.0, 1.0) ** 0.5, 1.6) / zoom

    def _sizes(rows):
        base_size = points_layer.current_size
        n = len(rows)
        if n == 0:
            return np.empty(0)
        mode = state["focus_mode"]
        selected = state["selected_rows"]
        if mode == "single" and len(selected) > 0:
            sizes = np.full(n, base_size * (UNSELECTED_SIZE_SCALE if state["others"] == "dimmed" else 1.0))
            match = np.nonzero(np.isin(rows, selected))[0]
            sizes[match] = base_size
            return sizes
        if mode == "group" and len(selected) > 0:
            sizes = np.full(n, base_size * GROUP_SECONDARY_SIZE_SCALE)
            primary_match = np.nonzero(rows == selected[0])[0]
            if len(primary_match):
                sizes[primary_match] = base_size * GROUP_PRIMARY_SIZE_SCALE
            return sizes
        return np.full(n, base_size)

    # Reentrancy guard for the points_layer.data/size/face_color/border_color
    # mutation sequence in _update_frame_impl below. main()'s own
    # frame_update_busy guard only protects against Play's timer tick and
    # the time slider firing on_frame_changed concurrently -- but
    # update_frame is ALSO called directly by refresh() (see below), which
    # is wired to the camera's zoom event and to the point-size/border-
    # width/face-color/border-color GUI controls, none of which go through
    # on_frame_changed at all. Confirmed via a real crash: it fired after
    # only ~280 frames of plain Play with NO selection active, right as the
    # user was dragging the point-size slider -- exactly a refresh() call
    # (from current_size's change event) landing in the middle of a Play
    # tick's own update_frame call, both mutating the same Points layer
    # arrays at once. Same underlying hazard as the slider-vs-tick race
    # already fixed for on_frame_changed, just reached through a path that
    # guard doesn't cover -- so it needs its own, at the level both paths
    # actually share.
    _frame_busy = [False]
    _frame_pending = [None]
    _play_rank = [None]  # a fixed random rank per particle: playback draws the lowest, trajectories take them
    _only_rows = [None]  # boolean per particle: only these drawn (the trajectories shown), or None
    _play_view_bounds = [None]

    def play_rank():
        if _play_rank[0] is None:
            _play_rank[0] = np.random.default_rng(0).permutation(frames.lon.shape[0])
        return _play_rank[0]

    def draw_only(rows):
        """only the particles of rows (the trajectories shown) drawn, while playing at most the maximum of them
        by rank, the one the trajectories were taken by; None: all"""
        if rows is None or len(rows) == 0:
            if _only_rows[0] is not None:
                _only_rows[0] = None
                refresh()
            return
        _only_rows[0] = np.zeros(frames.lon.shape[0], dtype=bool)
        _only_rows[0][np.asarray(rows, dtype=int)] = True
        refresh()

    def update_play_view():
        """Set the view --play-visible-only filters to. Called once the camera
        has settled, not per tick, so Play keeps one stable set during a zoom;
        the next tick picks it up, no redraw needed here."""
        if play_visible_only:
            _play_view_bounds[0] = _camera_view_bounds(camera.center, camera.zoom, canvas.size)

    def update_frame(t_index: int):
        if _frame_busy[0]:
            _frame_pending[0] = t_index
            return
        _frame_busy[0] = True
        try:
            _update_frame_impl(t_index)
            while _frame_pending[0] is not None:
                next_t_index = _frame_pending[0]
                _frame_pending[0] = None
                _update_frame_impl(next_t_index)
        finally:
            _frame_busy[0] = False

    _active_counts = {}  # t_index -> particles active then

    def _update_frame_impl(t_index: int):
        state["t_index"] = t_index
        frame = frames.frame(t_index)
        if state["filter"] is not None:
            keep = np.ones(len(frame["rows"]), dtype=bool)
            for var, items, _text in state["filter"]:
                keep &= viewer_io.value_filter_mask(frame[var], items)
            keep |= np.isin(frame["rows"], state["selected_rows"])
            frame = {k: v[keep] for k, v in frame.items()}
        if _only_rows[0] is not None:
            keep = _only_rows[0][frame["rows"]] | np.isin(frame["rows"], state["selected_rows"])
            frame = {k: v[keep] for k, v in frame.items()}
        if (state["focus_mode"] == "group" or state["hide_others"]) and len(state["selected_rows"]) > 0:
            # (or single mode with the others hidden) Shift+click cell ranking: render ONLY the ranked particles,
            # not the whole active cloud -- every value in `frame` is a
            # 1D array aligned to the same active-particle order (rows,
            # lat, lon, any extras), so a single boolean mask restricts
            # all of them consistently. The point of this mode is
            # focusing on exactly who's responsible for one cell;
            # rendering everyone else alongside them was both visual
            # noise and (per a user's report) a real rendering cost.
            keep = np.isin(frame["rows"], state["selected_rows"])
            frame = {k: v[keep] for k, v in frame.items()}
        elif (
            time_control_box is not None and time_control_box[0] is not None
            and time_control_box[0].is_playing()
        ):
            # Thin the rendered set ONLY while Play is actively running --
            # continuous STEAM emission means active particle count keeps
            # growing through a run, so later frames have proportionally
            # more per-frame work; this is purely a playback-smoothness
            # mitigation, requested explicitly as Play-only (_on_play_stop in
            # main() re-renders the full set once when Play stops).
            cap = max_particles_playing() if callable(max_particles_playing) else max_particles_playing
            if play_visible_only or cap is not None:
                if play_visible_only and _play_view_bounds[0] is None:
                    update_play_view()
                keep = _thin_for_play(
                    frame["rows"], frame["row_disp"], frame["col_disp"], play_rank(),
                    view_bounds=_play_view_bounds[0], max_particles=cap,
                    always_keep=state["selected_rows"],
                )
                frame = {k: v[keep] for k, v in frame.items()}
        state["rows"] = frame["rows"]
        if show_counts is not None:
            if t_index not in _active_counts:
                _active_counts[t_index] = int(np.count_nonzero(np.isfinite(frames.lon[:, t_index])))
            show_counts(len(frame["rows"]), _active_counts[t_index])
        # row_disp/col_disp: precomputed once in main() via to_display_xy
        # (see that call site's own comment for why -- this is the hot
        # path, must not call pyproj per frame). frame["row_disp"]/
        # ["col_disp"] are already sliced to the same active-particle
        # subset as frame["lat"]/["lon"]/["rows"] by PerFrameParticles.
        # frame() itself (and, in "group" focus mode above, by the same
        # `keep` boolean mask applied uniformly to every key in `frame`).
        data = np.column_stack([frame["row_disp"], frame["col_disp"]])
        properties = {k: v for k, v in frame.items()
                      if k not in ("rows", "lat", "lon", "row_disp", "col_disp")}
        n = len(data)

        # napari's Points layer stores size/border_width/face_color as
        # PER-POINT arrays. Reassigning .data to a different set of points
        # each frame does NOT retroactively apply the GUI slider's current
        # value (or a new selection highlight) to already-present array
        # slots -- only newly-added ones pick it up (confirmed by a user
        # dragging the point-size slider: only new particles changed size).
        # Re-broadcasting on every frame keeps size/border/color in sync
        # regardless of how many points are active or which array slots
        # they land in.
        #
        # EACH of the assignments below fires its own change event, and
        # napari's vispy-visual sync callback (_on_data_change) runs
        # SYNCHRONOUSLY inside whichever one fires first, reading
        # self.data/_view_indices/size/border_color/face_color all
        # together. When the active particle count changes between
        # frames, that callback can run against a HALF-updated layer --
        # e.g. .data already at the new length but .border_width still at
        # the previous frame's -- and crash with an IndexError inside
        # napari's own _view_data (confirmed: an explicit refresh() called
        # between individual assignments did NOT prevent this; the crash
        # recurred on both growing and shrinking transitions, including
        # during Play). Blocking every relevant event for the whole group
        # of assignments, then refreshing exactly once at the end,
        # guarantees that sync callback only ever runs once, against a
        # fully self-consistent layer.
        #
        # face_color/border_color ALSO fire _on_data_change via a SECOND,
        # separate path: napari's VispyPointsLayer connects directly to
        # points_layer._face.events.colors / ._border.events.colors (the
        # underlying ColorManager's own event, not just the Points layer's
        # own face_color/border_color event) -- confirmed by checking
        # napari 0.9.2's actual source. Blocking only
        # points_layer.events.face_color/border_color (as before) missed
        # this second path entirely, so _on_data_change could still fire
        # mid-update through it.
        ev = points_layer.events
        blocked = [getattr(ev, name) for name in
                   ("data", "size", "border_width", "face_color", "border_color", "properties")
                   if hasattr(ev, name)]
        for color_manager_name in ("_face", "_border"):
            color_manager = getattr(points_layer, color_manager_name, None)
            if color_manager is not None and hasattr(color_manager.events, "colors"):
                blocked.append(color_manager.events.colors)
        with contextlib.ExitStack() as stack:
            for emitter in blocked:
                stack.enter_context(emitter.blocker())
            points_layer.data = data
            if properties:
                points_layer.properties = properties
            if n > 0:
                points_layer.size = _sizes(state["rows"])
                if hasattr(points_layer, "current_border_width"):
                    points_layer.border_width = np.full(
                        n, points_layer.current_border_width
                    )
            points_layer.face_color = _face_colors(state["rows"], frame)
            points_layer.border_color = _border_colors(state["rows"])
        # napari's Layer.refresh() only recomputes the view-slice cache
        # (_view_indices) when the layer is VISIBLE (`if self.visible:
        # self.set_view_slice()`, checked against the actual napari 0.9.2
        # source) -- while the particles layer is toggled off in the layer
        # list, _view_indices freezes at whatever it was and is never
        # resynced to the new frame's particle count, even though
        # _on_data_change (the vispy sync callback) fires regardless of
        # visibility. That left this stale after toggling particles off
        # (confirmed: "doesn't rewind if I deactivate particles" -- the
        # crash above happened whether toggled on or off, but silently
        # stalled instead of visibly erroring once off). Calling the
        # public set_view_slice() directly bypasses that visibility gate.
        points_layer.set_view_slice()
        points_layer.refresh()
        for after in update_frame.after:
            after(t_index)  # 3D view, transect: the same particles there

        # Single-select only (see this function's own docstring) -- track
        # that one particle's CURRENT position directly off frames.row_disp/
        # col_disp (the same precomputed arrays points_layer's own data
        # above uses), independent of whether that row is even in `frame`
        # right now (points_layer.frame() only includes currently-active
        # rows; a particle that's inactive-but-still-has-a-last-known-
        # position, e.g. stranded/settled, should still show a marker).
        if state["focus_mode"] == "single" and len(state["selected_rows"]) == 1:
            sel_row = int(state["selected_rows"][0])
            r_disp = frames.row_disp[sel_row, t_index]
            c_disp = frames.col_disp[sel_row, t_index]
            show_marker = np.isfinite(r_disp) and np.isfinite(c_disp)
        else:
            show_marker = False
        if show_marker:
            selected_marker_layer.data = np.array([[r_disp, c_disp]])
            # Explicit re-broadcast, not relying on "new points inherit
            # current_face_color/current_size" -- that's the exact
            # assumption points_layer's own update, just above, documents
            # as unreliable enough to need fixing (see its big comment
            # block: "does NOT retroactively apply... only newly-added
            # ones pick it up"). This layer regrows from 0 points on
            # every frame the particle isn't active, so every appearance
            # is technically a "newly-added" point -- setting these
            # explicitly here removes any doubt about whether that
            # inheritance path actually fires reliably for THIS layer too.
            selected_marker_layer.face_color = np.array([[1.0, 0.0, 0.0, 1.0]])
            selected_marker_layer.border_color = np.array([[0.0, 0.0, 0.0, 1.0]])
            selected_marker_layer.size = np.array([points_layer.current_size])
            selected_marker_layer.visible = True
        else:
            selected_marker_layer.data = np.empty((0, 2))

        # Single-select only (requested explicitly -- one particle at a
        # time, not the whole ranked group at once; picking one entry in
        # the cell-ranking list calls set_selected(row) with mode=
        # "single", same as a plain particle click, so this also covers
        # that path for free, no special-casing needed). One arrow at
        # that particle's CURRENT frame position, pointing in its current
        # velocity's direction. Disabled entirely (velocity_arrow_layer/
        # get_velocity_for_rows both None) unless main() actually wired
        # up a velocity source for this run -- see main()'s own comment
        # on why that's --grid norkyst only, "for now".
        if (velocity_arrow_layer is not None and get_velocity_for_rows is not None
                and state["focus_mode"] == "single" and len(state["selected_rows"]) > 0):
            rows = state["selected_rows"]
            r_disp = frames.row_disp[rows, t_index]
            c_disp = frames.col_disp[rows, t_index]
            active = np.isfinite(r_disp) & np.isfinite(c_disp)
            if active.any():
                active_rows = rows[active]
                u_east, v_north = get_velocity_for_rows(active_rows, t_index)
                have_vel = np.isfinite(u_east) & np.isfinite(v_north)
                if have_vel.any():
                    lon = frames.lon[active_rows[have_vel], t_index]
                    lat = frames.lat[active_rows[have_vel], t_index]
                    d_row, d_col = velocity_to_display_vector(
                        lon, lat, u_east[have_vel], v_north[have_vel], projection,
                        duration_s=arrow_duration_s)
                    starts = np.column_stack([r_disp[active][have_vel], c_disp[active][have_vel]])
                    vectors = np.column_stack([d_row, d_col])
                    velocity_arrow_layer.data = np.stack([starts, vectors], axis=1)
                else:
                    velocity_arrow_layer.data = np.empty((0, 2, 2))
            else:
                velocity_arrow_layer.data = np.empty((0, 2, 2))
        elif velocity_arrow_layer is not None:
            velocity_arrow_layer.data = np.empty((0, 2, 2))

        # Debounced -- see _request_neighbor_update's own comment. Cheap
        # to call unconditionally here (every frame change, including
        # every tick of Play/a slider drag): it only ever resets a timer,
        # the actual background fetch is what's gated.
        _request_neighbor_update()

    def set_selected(rows, mode="single", label_of=None, others="normal"):
        """label_of: optional {row: start-marker label}, instead of the slow per-row pid lookup.
        others: single mode, the other particles "normal" (as before the click), "dimmed" (small
        black dots) or "hidden" (see set_selected.others).

        rows=None (or empty) deselects: normal rendering restored, path
        lines + start markers cleared.

        mode="single" (default -- a normal particle click): the selected
        particle highlighted, the others as set by `others`.

        mode="group" (shift+click cell ranking): every particle NOT in
        rows is removed from the rendered frame entirely (see
        update_frame), not just de-emphasized -- the point of this mode is
        focusing on exactly who's responsible for one cell. rows[0] is
        treated as the #1/primary particle (the cell-ranking caller
        passes rows already sorted by mass, descending) and is emphasized
        (bigger, brighter, thicker path); the rest are smaller/darker,
        never transparent.
        """
        if rows is None:
            rows_arr = np.empty(0, dtype=int)
        else:
            rows_arr = np.atleast_1d(np.asarray(rows, dtype=int))
        state["selected_rows"] = rows_arr
        state["focus_mode"] = mode if len(rows_arr) > 0 else None
        state["others"] = others if mode == "single" and len(rows_arr) > 0 else "normal"
        state["hide_others"] = state["others"] == "hidden"

        if len(rows_arr) == 0:
            set_shapes_data(path_layer, [], "path")
            with start_layer.events.data.blocker():
                start_layer.data = np.empty((0, 2))
            start_layer.metadata["rows"] = []
            state["path_rows"] = []
            state["start_rows"] = []
        else:
            # Shapes/Points layers draw in list order, later = on top -- in
            # "group" mode rows_arr[0] is always the primary (rank #1,
            # selected[0]), so without reordering it ends up drawn FIRST,
            # i.e. underneath every secondary path/star instead of on top
            # of them. Move it to the end so it's always drawn last.
            if mode == "group" and len(rows_arr) > 1:
                rows_arr = np.concatenate([rows_arr[1:], rows_arr[:1]])
            paths = []
            path_rows = []
            starts = []
            start_rows = []
            labels = []
            for row in rows_arr:
                row = int(row)
                lon = frames.lon[row, :]
                lat = frames.lat[row, :]
                finite = np.isfinite(lon) & np.isfinite(lat)
                # Reuse the precomputed row_disp/col_disp (see main()'s
                # precompute comment) instead of re-transforming -- same
                # arrays the hot-path per-frame update already relies on,
                # so this stays consistent with it at zero extra cost.
                path = np.column_stack([frames.row_disp[row, :][finite], frames.col_disp[row, :][finite]])
                if len(path) >= 2:
                    paths.append(path)
                    path_rows.append(row)
                # path[0] is the particle's first finite (seed) position --
                # time axis isn't reordered anywhere upstream, so this is
                # genuinely chronologically first, not just spatially first.
                if len(path) >= 1:
                    starts.append(path[0])
                    start_rows.append(row)
                    if label_of is not None:
                        labels.append(label_of.get(row, ""))
                        continue
                    pid_triple = pid_lookup.get(row)
                    labels.append(
                        f"w{pid_triple[0]}_c{pid_triple[1]}_s{pid_triple[2]}" if pid_triple else str(row)
                    )
            state["path_rows"] = path_rows
            state["start_rows"] = start_rows
            # (paths, [types]) tuple, not a plain list + a follow-up
            # path_layer.shape_type= assignment: confirmed via napari's
            # actual source (Shapes.data's setter) that when the new data
            # has MORE shapes than the layer currently holds, the extra
            # ones fall back to get_default_shape_type(self.shape_type) --
            # and when the layer was just emptied (0 shapes, e.g. right
            # after a deselect), self.shape_type is [] too, so that
            # default is unconditionally 'polygon', not 'path'. That
            # silently mis-typed shape then gets eagerly FACE-triangulated
            # as a closed polygon as part of THIS SAME assignment, which
            # crashed outright (RuntimeError: Triangulation failed) for a
            # real multi-hundred-point particle trajectory -- by the time
            # a separate follow-up path_layer.shape_type= line could have
            # corrected it, the exception had already propagated out of
            # the assignment itself. Embedding the type directly in the
            # same assignment (supported via extract_shape_type's
            # (data, shape_type) tuple form) sidesteps that fallback
            # entirely -- no window where the wrong type is ever used.
            set_shapes_data(path_layer, paths, "path")
            # start_layer.data/.properties MUST land together, atomically --
            # confirmed real crash (IndexError in TextManager.view_text ->
            # Segmentation fault): .data's setter can trigger a Qt paint
            # event before the very next line runs, rendering the layer's
            # NEW point count against its OLD (stale-length, e.g. empty)
            # text/properties encoding. Same class of Qt-reentrancy issue
            # already fixed once for the concentration mesh layers'
            # vertex_values (see that fix's own comment) -- same blocker
            # pattern applied here.
            if starts:  # its data event is blocked below, which would otherwise list it
                list_when_used.now(start_layer)
            with start_layer.events.data.blocker():
                if starts:
                    start_layer.data = np.array(starts)
                    start_layer.properties = {"label": np.array(labels, dtype=object)}
                else:
                    start_layer.data = np.empty((0, 2))
            start_layer.metadata["rows"] = start_rows  # the 3D view's stars, at their start depth
        refresh()  # colors for the current frame + star/path sizing, don't move time
        _request_neighbor_update()

    # Neighbour-cell velocity arrows: computed on a BACKGROUND thread (one
    # live Norkyst his-file read, not free -- see fetch_norkyst_velocity_
    # at_points) and only ever applied to the napari layer from the main
    # thread via a poll timer, same division of labour as the shift+click
    # cell-ranking feature above (_rank_queue/_apply_rank_result). Two
    # extra things this needs that ranking didn't:
    #  - a generation counter, so a result for a frame/selection the user
    #    has already stepped past (e.g. several rapid Right-arrow presses
    #    before the first fetch even finished) is silently dropped instead
    #    of flashing onto the layer and then being overwritten -- "don't
    #    keep fetching data that isn't interesting anymore" means don't
    #    even START a fetch for every intermediate step, not just discard
    #    stale results after the fact; the _debounce wrapper below handles
    #    that half (only the LAST step in a fast burst actually triggers
    #    a fetch, ~150ms after the burst settles).
    #  - triggered from the regular per-frame path too (requested: "should
    #    refresh when stepping backward/forward"), not just selection
    #    change/Play-stop.
    _neighbor_queue = queue.Queue()
    _neighbor_generation = [0]

    def _compute_neighbor_velocity_data(row, t_index):
        """Pure numpy/IO, no napari/Qt calls -- safe to run off the main
        thread. Returns ((starts, vectors) stacked array for Vectors.data,
        or None if there's nothing to show, e.g. particle inactive, no
        in-bounds sea neighbours, or no velocity data at this time; the source's name)."""
        lon0 = frames.lon[row, t_index]
        lat0 = frames.lat[row, t_index]
        if not (np.isfinite(lon0) and np.isfinite(lat0)):
            return None, None
        z0 = frames.extra["z"][row, t_index] if "z" in frames.extra else 0.0
        if on_topaz(row, t_index):  # skip runs: the particle was on TOPAZ there (norkyst_out)
            topaz = viewer_io.fetch_topaz5_neighbour_velocities(lon0, lat0, z0, frames.time[t_index],
                                                                 radius=state["neighbor_radius"])
            if topaz is None:
                return None, "TOPAZ5 daily"
            n_lon, n_lat, u, v = topaz
            source = "TOPAZ5 daily"
        else:
            n_lon, n_lat, u, v, source = _norkyst_neighbours(row, lon0, lat0, z0, t_index)
            if n_lon is None:
                return None, source
        have = np.isfinite(u) & np.isfinite(v)
        if not have.any():
            return None, source
        d_row, d_col = velocity_to_display_vector(
            n_lon[have], n_lat[have], u[have], v[have], projection, duration_s=arrow_duration_s)
        starts_row, starts_col = to_display_xy(n_lon[have], n_lat[have], projection)
        starts = np.column_stack([starts_row, starts_col])
        vectors = np.column_stack([d_row, d_col])
        return np.stack([starts, vectors], axis=1), source

    def _norkyst_neighbours(row, lon0, lat0, z0, t_index):
        """(lon, lat, u_east, v_north, source) at the Norkyst cells around (lon0, lat0); lon None if none"""
        daily = None
        if viewer_io.NORKYST_DAILY and get_velocity_for_rows is not None:
            # skip runs: hourly near Norway, daily elsewhere, not recorded; the one closer to the
            # velocity the particle had (stored in the file)
            u0, v0 = get_velocity_for_rows(np.array([row]), t_index)
            stored = complex(u0[0], v0[0])
            if np.isfinite(stored):
                t = frames.time[t_index]
                miss = {}
                for d in (False, True):
                    u1, v1 = viewer_io.fetch_norkyst_velocity_at_points([lon0], [lat0], [z0], t, daily=d)
                    miss[d] = abs(complex(u1[0], v1[0]) - stored) if np.isfinite(u1[0] + v1[0]) else np.inf
                daily = miss[True] < miss[False]
        source = ("Norkyst THREDDS" if viewer_io.NORKYST_VELOCITY_URL
                  else "Norkyst daily" if (viewer_io.NORKYST_DAILY if daily is None else daily)
                  else "Norkyst hourly")
        geo, tree = get_norkyst_neighbor_geo()
        x0, y0 = geo["transformer"].transform(lon0, lat0)
        _, flat_idx = tree.query([x0, y0])
        neighbor_idx = [i for i in _neighbor_cell_flat_indices(flat_idx, geo["interior_shape"], radius=state["neighbor_radius"])
                        if geo["sea_mask"][i]]
        if not neighbor_idx:
            return None, None, None, None, source
        n_lon = geo["center_lon"][neighbor_idx]
        n_lat = geo["center_lat"][neighbor_idx]
        n_z = np.full(len(neighbor_idx), z0)
        u, v = viewer_io.fetch_norkyst_velocity_at_points(n_lon, n_lat, n_z, frames.time[t_index], daily=daily)
        return n_lon, n_lat, u, v, source

    def on_topaz(row, t_index):
        """skip runs: the particle was on TOPAZ at this step (norkyst_out 1), read one value"""
        if "norkyst_out" in frames.extra:
            return frames.extra["norkyst_out"][row, t_index] == 1
        if "norkyst_out" not in frames._ds.variables:
            return False
        with viewer_io._NETCDF_LOCK:
            return float(frames._ds["norkyst_out"].isel(trajectory=row, time=t_index).values) == 1

    def _neighbor_fetch_worker(generation, row, t_index):
        try:
            data, source = _compute_neighbor_velocity_data(row, t_index)
        except Exception as err:
            log(f"Neighbour-cell velocity fetch failed: {type(err).__name__}: {err}")
            data, source = None, None
        _neighbor_queue.put((generation, data, source))

    def _poll_neighbor_queue():
        pending = []
        while True:
            try:
                pending.append(_neighbor_queue.get_nowait())
            except queue.Empty:
                break
        if not pending:
            return
        # Only the newest QUEUED result is even considered -- and even
        # that one is dropped if the world has moved on again since its
        # fetch started (generation mismatch), rather than briefly
        # flashing a now-irrelevant frame/selection's arrows.
        _neighbor_busy["running"] = False
        if _neighbor_busy.pop("wanted", False):
            _start_neighbor_fetch()  # a request that came while this one ran: for the step shown now
        generation, data, source = pending[-1]
        if generation != _neighbor_generation[0]:
            return
        _neighbor_keys["shown"] = _neighbor_keys.pop(generation, None)
        neighbor_velocity_layer.data = data if data is not None else np.empty((0, 2, 2))
        if source and neighbor_velocity_layer.name != f"neighbor cell velocity ({source})":
            neighbor_velocity_layer.name = f"neighbor cell velocity ({source})"
    # NOTE: the poll QTimer for this is created in main(), not here --
    # it needs a persistent Qt PARENT widget (same reason as
    # _rank_poll_timer/_steam_poll_timer elsewhere in this file: a
    # parentless QTimer with no other surviving Python reference can be
    # silently garbage-collected once this function returns, silently
    # killing the poll loop) -- and no such widget exists yet at this
    # point, before main() has built the checkbox.

    def _clear_grid_points():
        if grid_points_layers is None:
            return
        for layer in grid_points_layers.values():
            layer.data = np.empty((0, 2))

    def _update_grid_points(row, t_index):
        """Diagnostic overlay: the actual native-grid rho/u/v POINTS in the
        same 5x5 window the neighbour-velocity arrows search -- shows
        exactly which grid points are real/land and how far u/v's own
        staggered locations sit from the rho cell people read as "the
        cell" (requested directly: "can still the 4 points interpolator
        pick some points on the other side of the bay?"). Pure numpy
        indexing into viewer_io's already-cached grid arrays -- fast
        enough to run synchronously on the main thread, unlike the
        neighbour-velocity fetch (a live Norkyst file read), so no
        background thread/queue needed here.
        """
        if grid_points_layers is None:
            return
        lon0 = frames.lon[row, t_index]
        lat0 = frames.lat[row, t_index]
        if not (np.isfinite(lon0) and np.isfinite(lat0)):
            _clear_grid_points()
            return
        win = viewer_io.get_norkyst_grid_window(lon0, lat0, radius=state["neighbor_radius"])
        if win is None:
            _clear_grid_points()
            return
        rho, u, v = win["rho"], win["u"], win["v"]
        rho_row, rho_col = to_display_xy(rho["lon"], rho["lat"], projection)
        grid_points_layers["rho"].data = np.column_stack([rho_row, rho_col])
        grid_points_layers["rho"].text = {
            "string": [f"({j},{i})" for j, i in zip(rho["j"], rho["i"])],
            "size": 8, "color": "yellow", "anchor": "upper_left",
        }
        grid_points_layers["rho"].face_color = [
            "dimgray" if m == 0 else "white" for m in rho["mask"]
        ]
        u_row, u_col = to_display_xy(u["lon"], u["lat"], projection)
        grid_points_layers["u"].data = np.column_stack([u_row, u_col])
        grid_points_layers["u"].face_color = [
            "dimgray" if m == 0 else "orange" for m in u["mask"]
        ]
        v_row, v_col = to_display_xy(v["lon"], v["lat"], projection)
        grid_points_layers["v"].data = np.column_stack([v_row, v_col])
        grid_points_layers["v"].face_color = [
            "dimgray" if m == 0 else "magenta" for m in v["mask"]
        ]

    def _start_neighbor_fetch():
        """The debounced trigger itself (see _request_neighbor_update
        below) -- reads state FRESH at the moment it actually fires, not
        at the moment it was scheduled, so a burst of rapid calls
        collapses to one fetch using the LAST step/selection, not the
        first."""
        if neighbor_velocity_layer is None or get_norkyst_neighbor_geo is None:
            return
        if (state["neighbor_arrows_enabled"] and len(neighbor_velocity_layer.data)
                and _neighbor_key() == _neighbor_keys["shown"]):
            return  # a redraw of the same step (zoom): the arrows shown are current
        _neighbor_generation[0] += 1
        generation = _neighbor_generation[0]
        if (not state["neighbor_arrows_enabled"] or state["focus_mode"] != "single"
                or len(state["selected_rows"]) == 0):
            neighbor_velocity_layer.data = np.empty((0, 2, 2))
            _clear_grid_points()
            return
        if time_control_box is not None and time_control_box[0] is not None and time_control_box[0].is_playing():
            return  # none while playing: fetched when Play stops
        if _neighbor_busy["running"]:
            # one fetch at a time (a THREDDS read takes ~1 s): fast stepping makes one more, for the
            # step shown when this one ends, not one per step
            _neighbor_busy["wanted"] = True
            return
        frames.ensure_loaded("z")
        row = int(state["selected_rows"][0])
        t_index = state["t_index"]
        _neighbor_keys[generation] = _neighbor_key()
        _neighbor_busy["running"] = True
        _update_grid_points(row, t_index)
        threading.Thread(
            target=_neighbor_fetch_worker, args=(generation, row, t_index), daemon=True,
        ).start()

    # ~150ms: long enough that a burst of Right-arrow presses (or a fast
    # slider drag) only ever starts ONE fetch, for wherever navigation
    # actually settles -- short enough to still feel responsive once it
    # does. Bumping _neighbor_generation on every call (inside
    # _start_neighbor_fetch, not here) also means any fetch already
    # in-flight from an earlier call in the same burst gets its result
    # silently discarded by _poll_neighbor_queue once it does complete.
    _neighbor_fetch_later = _debounce(_start_neighbor_fetch, delay_ms=150)

    _neighbor_busy = {"running": False}  # a fetch thread running; "wanted": another asked for meanwhile
    _neighbor_keys = {"shown": None}  # (row, t_index, radius) of the arrows shown; generation -> its key

    def _neighbor_key():
        rows = state["selected_rows"]
        return (int(rows[0]) if len(rows) else None, state["t_index"], state["neighbor_radius"])

    def _request_neighbor_update():
        """A new step/selection/kernel clears the arrows now (they belong to the old one); the new
        ones appear when they arrive. A redraw of the same (zoom) keeps them."""
        if (neighbor_velocity_layer is not None and len(neighbor_velocity_layer.data)
                and _neighbor_key() != _neighbor_keys["shown"]):
            _neighbor_generation[0] += 1  # a fetch in flight is for the old step too
            neighbor_velocity_layer.data = np.empty((0, 2, 2))
        _neighbor_fetch_later()

    set_selected.others = lambda: state["others"]

    def set_neighbor_arrows_enabled(enabled, radius=None):
        """Neighbour velocity panel callback (see main()): on/off, and the kernel radius"""
        state["neighbor_arrows_enabled"] = enabled
        if radius is not None:
            state["neighbor_radius"] = radius
        if not enabled:
            _neighbor_generation[0] += 1  # discard any in-flight fetch's result too
            if neighbor_velocity_layer is not None:
                neighbor_velocity_layer.data = np.empty((0, 2, 2))
        else:
            _request_neighbor_update()

    def refresh():
        """Re-run update_frame for the CURRENT t_index without changing time.

        Needed because update_frame (and its re-broadcast of current_size/
        current_border_width onto every visible point) only runs when the
        time slider moves -- dragging the GUI's own point-size/border-width
        controls doesn't go through that path at all, so without this,
        those changes only become visible on the next frame change (e.g.
        pressing Play). Call this from a listener on the layer's own
        current_size/current_border_width change events instead.

        Also keeps the seed-marker star(s) and selected-path line(s) sized
        to match the particles layer's current point size, so dragging
        that one slider keeps everything in sync rather than only
        matching at launch -- and, in "group" mode (see set_selected),
        applies the same #1-vs-rest emphasis to stars/paths as _sizes/
        _face_colors already apply to the particle dots themselves.
        """
        update_frame(state["t_index"])
        base_size = points_layer.current_size
        mode = state["focus_mode"]
        selected = state["selected_rows"]
        primary_row = int(selected[0]) if (mode == "group" and len(selected) > 0) else None

        if len(start_layer.data) > 0:
            if primary_row is not None:
                start_rows = state["start_rows"]
                sizes = np.full(len(start_layer.data), base_size * GROUP_SECONDARY_SIZE_SCALE)
                if primary_row in start_rows:
                    sizes[start_rows.index(primary_row)] = base_size * GROUP_PRIMARY_SIZE_SCALE
                start_layer.size = sizes * START_STAR_SCALE
            else:
                start_layer.size = np.full(len(start_layer.data), base_size * START_STAR_SCALE)

        if len(selected_marker_layer.data) > 0:
            selected_marker_layer.size = np.full(len(selected_marker_layer.data), base_size)

        _update_path_style()

    def _update_path_style():
        if velocity_arrow_layer is not None:  # 1.75 times the trajectory's width, with the particle size
            velocity_arrow_layer.edge_width = points_layer.current_size * _zoom_size_scale() * 0.25 * 1.75
        if len(path_layer.data) > 0:
            base_width = points_layer.current_size * _zoom_size_scale() * 0.25
            if state["focus_mode"] == "group" and len(state["selected_rows"]) > 0:
                # Group mode (shift+click cell ranking, or "Show all"):
                # every ranked particle's trajectory the same yellow, thin
                # line -- no primary/secondary distinction (requested
                # explicitly), matching the uniform red used for the
                # ranked particles' dots in _face_colors.
                path_layer.edge_width = [base_width * GROUP_PATH_WIDTH_SCALE] * len(path_layer.data)
                path_layer.edge_color = ["yellow"] * len(path_layer.data)
            else:
                path_layer.edge_width = [base_width] * len(path_layer.data)
                path_layer.edge_color = ["yellow"] * len(path_layer.data)

    def on_zoom_settled():
        """What a zoom actually has to change: marker sizes and borders are
        fixed pixels, so only the path width (in data units) follows it."""
        _update_path_style()
        log(f"zoom {camera.zoom:.3g}: selected path {np.max(path_layer.edge_width, initial=0) * camera.zoom:.2f} px, "
            f"arrow {(velocity_arrow_layer.edge_width if velocity_arrow_layer is not None else 0) * camera.zoom:.2f} px",
            verbose=True)

    def set_color_by(var, log_scale=False, colormap="viridis"):
        """var=None -> back to the fixed orange/dim/highlight scheme.
        Otherwise colors every particle by that variable's current value
        via the chosen colormap (one of COLORMAP_CHOICES), normalized
        (linear, or log if log_scale and the variable is strictly positive)
        to the variable's global (all particles, all time) min/max so the
        scale stays fixed across frames instead of rescaling every step.

        frames.ensure_loaded(var): PerFrameParticles only eager-loads a
        small default set of variables (see its own docstring -- loading
        every (trajectory,time) array a large run has is slow and mostly
        wasted); picking a variable here that isn't one of those needs it
        materialized now, before _face_colors/_color_by_range can read
        frame[var]/frames.extra[var]. One-time cost, cached after.
        """
        previous = state["color_by"]
        # a large run: the variable Color by loaded itself is let go again, one too large is read
        # from the file at each frame
        if previous is not None and previous == state.get("color_by_loaded") and previous != var \
                and previous not in {"z", "mass", "specie", *(v for v, _, _ in state["filter"] or [])}:
            frames.extra.pop(previous, None)
        if previous is not None and previous != var and previous not in ("z", "mass", "specie"):
            frames.release(previous)
        frames.streamed = None
        state["color_by_log"] = log_scale
        state["color_by_colormap"] = colormap
        state["color_by_wanted"] = var
        if var is None or (var in state["color_by_range_cache"] and var in frames.extra):
            state["color_by"] = var
            refresh()
            return
        # loading it and its range over every particle and time take a while on a large run: on a thread, the
        # fixed colours meanwhile
        state["color_by"] = None
        refresh()
        state["color_by_jobs"] = state.get("color_by_jobs", 0) + 1
        if set_color_by.on_busy:
            set_color_by.on_busy(True)
        done = queue.Queue()

        def work():
            try:
                loaded = var in frames.extra
                frames.load_or_stream(var)
                _color_by_range(var)
                done.put(loaded)
            except Exception as err:
                done.put(err)
        threading.Thread(target=work, daemon=True).start()

        def ready():
            try:
                loaded = done.get_nowait()
            except queue.Empty:
                QTimer.singleShot(100, ready)
                return
            state["color_by_jobs"] -= 1
            if set_color_by.on_busy and not state["color_by_jobs"]:
                set_color_by.on_busy(False)
            if isinstance(loaded, Exception):
                log(f"Color by {var}: failed ({type(loaded).__name__}: {loaded})", show=True)
                return
            state["color_by_loaded"] = None if loaded else var
            if state["color_by_wanted"] == var:  # not picked another meanwhile
                state["color_by"] = var
                refresh()
        ready()

    def set_filter_by(lines):
        """Show only particles whose variables at the shown time match every (var, text) line
        (viewer_io.parse_value_filter, e.g. "11907, 11910-11920, 119*"); none: all again. The
        selected particle stays. ValueError, naming the variable, for text it does not understand."""
        filters = []
        for var, text in lines:
            try:
                items = viewer_io.parse_value_filter(text)
            except ValueError as err:
                raise ValueError(f"{var}: {err}") from None
            frames.ensure_loaded(var)
            filters.append((var, items, text.strip()))
        state["filter"] = filters or None
        refresh()

    set_color_by.set_filter = set_filter_by
    set_color_by.on_busy = None  # called with True while a variable loads, False once it is there
    set_color_by.get_filter = lambda: state["filter"]
    set_color_by.value_range = lambda var: (frames.ensure_loaded(var), _color_by_range(var))[1]
    # Color by's colours of any particles at t_index, whether the map draws them or not; None without it
    set_color_by.colors_at = lambda rows, t_index: None if state["color_by"] is None else _base_colors(
        rows, {state["color_by"]: frames.values_at(state["color_by"], t_index, rows, wait=False)}, None, None)
    set_selected.path_rows = lambda: state["path_rows"]  # the particle of each selected path, in order

    update_frame.after = []  # each called with t_index after each redraw (3D view, transect)
    update_frame.play_rank = play_rank
    update_frame.draw_only = draw_only
    return (update_frame, set_selected, lambda: state["rows"], lambda: state["selected_rows"],
            refresh, set_color_by, lambda: state["t_index"],
            set_neighbor_arrows_enabled, _poll_neighbor_queue, on_zoom_settled, update_play_view)


def on_point_click(points_layer, get_current_rows, get_selected_rows, set_selected,
                    ds, pid_lookup, available_vars, inspector: ParticleInspectorWidget, *,
                    get_time_window, get_current_t_index, cell_ranking_widget, bounds, frames,
                    projection: Projection, set_cell_highlight=lambda cell_index: None,
                    get_cell_value=lambda cell_index, t_index: (None, None),
                    set_colorbar_marker=lambda water_value, sediment_value: None,
                    edge_crop_cells=0, top_n=CELL_RANK_TOP_N,
                    conc_water_layer=None, conc_sediment_layer=None, is_sediment_specie=None,
                    fetch_velocity_timeseries_async=lambda ts, token: None, rank_window="all",
                    get_filtered_conc=lambda: None, get_points3d=lambda: None, in_3d_map=lambda: False):
    """napari click handler for a Points layer: resolve the clicked LOCAL index
    (into the currently-displayed frame's .data, which changes every frame)
    back to the global trajectory row via get_current_rows(), then look up
    that one particle's full timeseries directly (stitched format guarantees
    exactly one row per real particle, so no search/join needed).

    Clicking the already-selected particle again, OR clicking anywhere that
    isn't a particle (open water, land, ...), deselects it (toggle): full
    opacity restored, path line cleared, inspector reset.

    napari only ever delivers canvas mouse events to whichever ONE layer is
    currently "active" (selected) in the layer list -- this callback is
    registered on EVERY layer in main() (not just points_layer), and
    always operates on points_layer explicitly inside (never on whichever
    layer object napari happened to pass in), so clicking still works
    exactly the same regardless of which layer is active. This matters in
    practice: selecting the concentration layer to change its colormap via
    napari's own layer-controls panel makes THAT layer active, and without
    this, both plain clicks and shift+clicks would silently stop doing
    anything until the particles layer was reselected (confirmed bug,
    "shift+click doesn't work" -- it only ever fired while points_layer
    itself happened to be the selected one).

    Shift+click instead resolves the click's geographic position (not
    whatever particle, if any, is under the cursor) to the nearest
    concentration cell, via viewer_io.cell_index_for_position.
    get_time_window(t_index) maps the currently displayed frame to the
    relevant time window for ranking (the daily/weekly/monthly period bin,
    or a near-instant window for --conc-period instantaneous); it returns None
    for --conc-period none or --grid havtrykk, where this feature isn't
    available (see make_concentration_layers/_make_concentration_layers_mesh).

    conc_water_layer/conc_sediment_layer/is_sediment_specie: the ranking
    list is filtered to whichever one of water-phase/sediment-phase mass
    matches whichever concentration layer is currently VISIBLE on screen
    (`.visible`, not napari's "active/selected" layer -- selection is
    about which layer's controls show in the side panel, not which one
    the user is actually looking at; requested explicitly). If both are
    visible at once, the sediment layer wins, since it's always added
    AFTER the water layer at construction and so is always the one
    rendered on top (same later-added-draws-in-front convention used
    throughout this file). Defaults to water-phase if neither is
    visible. See rank_particles_for_cell's own docstring for why this
    filtering matters at all: without it, ranking summed mass across
    BOTH phases combined, even though the water_value/sediment_value
    shown alongside it are already correctly phase-separated. None for
    any of these three disables the filter entirely (matches
    rank_particles_for_cell's own default).

    Written as a generator (napari's documented pattern for this) so a
    click can be told apart from the start of a pan/drag gesture: a plain
    mouse_press handler fires at the START of a pan too (confirmed by a
    user: deselect was firing just from panning). Yielding hands control
    back to napari for each subsequent mouse_move/release event; only once
    the button is released with minimal total movement is this treated as
    an actual click.
    """
    CLICK_DRAG_THRESHOLD_PX = 4
    CLICK_PICK_PX = 5  # 3D: at least this close to the line of sight, in screen pixels

    # rank_particles_for_cell can still take a few real seconds even after
    # the lifetime-bbox prefilter (a dense/wide ranking window, or a click
    # before that cache has finished warming up) -- long enough, run
    # synchronously on the GUI thread, to trip the OS's own "app not
    # responding" watchdog (confirmed by a user screenshot of exactly that
    # dialog, triggered by a shift+click). Run it on a background thread
    # instead and poll for the result via a QTimer on the main thread,
    # which keeps the Qt event loop pumping throughout (no more watchdog
    # dialog) and lets a wait cursor stand in as the "something's
    # happening" cue the user asked for. _rank_queue carries completed
    # (cell_index, geo, t_start, t_end, ranked) tuples out of the worker
    # thread; only _apply_rank_result (always running on the main thread,
    # via the QTimer) ever touches napari layers/Qt widgets from it --
    # the worker thread touches only plain numpy arrays, never napari/Qt.
    _rank_queue = queue.Queue()
    _rank_extra = {}  # var -> (rows, values): inspector variables read for the ranked particles only

    def _apply_rank_result():
        pending = []
        while True:
            try:
                pending.append(_rank_queue.get_nowait())
            except queue.Empty:
                break
        if not pending:
            return
        # One setOverrideCursor() was pushed per shift-click that started
        # a background rank job -- restore once per queued result so the
        # push/pop count stays balanced even if several clicks landed
        # before any of them finished (otherwise the cursor would get
        # stuck in "wait" after the first restore undoes only one of
        # several stacked pushes). Only the NEWEST result's ranking is
        # actually applied to the GUI -- an older, superseded one (e.g.
        # the user shift-clicked a second cell before the first finished)
        # would otherwise flash briefly before being overwritten anyway.
        for _ in pending:
            QApplication.restoreOverrideCursor()
        _last_rank[0] = pending[-1]
        _show_ranking(pending[-1])

    _last_rank = [None]  # the newest full ranking, re-shown when "particles listed" changes

    def _show_ranking(result):
        cell_index, geo, t_start, t_end, ranked, water_value, sediment_value, want_sediment = result
        ranked = ranked[:cell_ranking_widget.top_n.value() or None]
        if cell_index is None:
            # cell_index_for_position itself failed/raised in the
            # background thread (see _do_rank) -- nothing to highlight or
            # rank; the exception is already logged there.
            set_cell_highlight(None)
            set_colorbar_marker(None, None)
            return
        first, last = (str(t)[:16].replace("T", " ") for t in (t_start, np.datetime64(t_end, "ns") - np.timedelta64(1, "ns")))
        set_cell_highlight(cell_index, first if first == last else f"{first} – {last}")
        set_colorbar_marker(water_value, sediment_value)
        log(f"shift-click: cell_index={cell_index} window=[{t_start},{t_end}) "
            f"-> {len(ranked)} particle(s)")
        rows = [r for r, _mass, _hit_times in ranked]
        t_sel = time.perf_counter()
        set_selected(rows if rows else None, mode="group")
        log(f"shift-click: selection of {len(rows)} particle(s) in {time.perf_counter() - t_sel:.2f} s")
        cell_info = {
            "lat": float(geo["center_lat"][cell_index]),
            "lon": float(geo["center_lon"][cell_index]),
            "depth": float(geo["h"][cell_index]),
            "t_start": t_start, "t_end": t_end,
            "water_value": water_value, "sediment_value": sediment_value,
            # None when is_sediment_specie wasn't available (filter
            # disabled, see on_point_click) -- ranking is then the old,
            # unfiltered combined-mass behavior; update_ranking's own
            # label text should say so explicitly rather than guessing.
            "ranked_phase": ("sediment" if want_sediment else "water") if is_sediment_specie is not None else None,
        }
        t0 = time.perf_counter()
        if rows:
            entries = []
            for row, _mass, hit_times in ranked:
                ts = viewer_io.particle_timeseries_from_frames(frames, row)
                finite = np.isfinite(frames.lon[row]) & np.isfinite(frames.lat[row])
                for var, (extra_rows, values) in _rank_extra.items():
                    ts[var] = values[np.searchsorted(extra_rows, row)][finite]
                pid_triple = pid_lookup.get(row)
                label = (f"w{pid_triple[0]}_c{pid_triple[1]}_s{pid_triple[2]}"
                         if pid_triple else str(row))
                entries.append((ts, pid_triple, label, hit_times))
            inspector.update_particle_group(entries, t_start, t_end)

            def _show_all():
                inspector.update_particle_group(entries, t_start, t_end)
                set_selected(rows, mode="group")

            cell_ranking_widget.update_ranking(cell_info, ranked, pid_lookup, on_show_all=_show_all)
            log(f"shift-click: ranking of {len(rows)} particle(s) shown in {time.perf_counter() - t0:.2f} s "
                f"(after the selection)")
        else:
            inspector.clear()
            cell_ranking_widget.clear()

    # Parented to cell_ranking_widget (a persistent dock widget, already
    # passed in), not left as a bare local -- a QTimer with no Qt parent
    # and nothing else holding a Python reference to it would be garbage
    # collected the moment on_point_click() returns, silently killing the
    # poll loop before it ever fires. Qt's own parent-child ownership
    # keeps it alive for the dock widget's lifetime (i.e. the whole app
    # session) regardless of Python-side refcounting.
    _rank_poll_timer = QTimer(cell_ranking_widget)
    def _apply_rank_result_logged():
        try:
            _apply_rank_result()
        except Exception:
            import traceback
            log(f"shift-click: showing the ranking failed:\n{traceback.format_exc()}")

    _rank_poll_timer.timeout.connect(_apply_rank_result_logged)
    _reshow_ranking = _debounce(  # once the clicking stops
        lambda: _last_rank[0] is not None and _last_rank[0][0] is not None and _show_ranking(_last_rank[0]),
        delay_ms=400)
    cell_ranking_widget.top_n.valueChanged.connect(lambda _n: _reshow_ranking())
    _rank_poll_timer.start(80)  # fast enough to feel immediate, cheap enough to not matter when idle

    def _callback(_active_layer, event):
        # _active_layer is whichever layer napari delivered this event to
        # (because it's currently selected) -- deliberately unused below;
        # every lookup goes through points_layer explicitly instead (see
        # docstring above).
        # Whole body guarded, including the drag-detection yield loop, not
        # just the final click-processing block: an unhandled exception
        # anywhere in a generator-based napari callback can silently kill
        # the generator (it's just a raise propagating out of a yield) --
        # same "Qt/napari swallows it, click just stops working" risk as a
        # plain callback, just spread across more code now. Print a full
        # traceback so any failure is actually visible.
        try:
            # event.pos (vispy's own, inherited unchanged by napari's
            # NapariMouseEvent) is the raw canvas/widget PIXEL position --
            # NOT the same as event.position, which napari documents as
            # "the position of the mouse in the canvas mapped to DATA
            # coordinates." Comparing against event.position made the "4
            # pixel" drag threshold actually mean "4 DATA units," which
            # shrinks or grows in real screen-pixel terms with camera zoom
            # (confirmed bug: zoomed in close on a particle -- exactly
            # when you'd want to pan while keeping a selection -- a large,
            # deliberate on-screen pan corresponds to a tiny data-space
            # delta, so it never crossed the threshold and got treated as
            # a stationary click, deselecting on release). event.pos
            # doesn't have this problem since it's already in screen
            # pixels regardless of zoom.
            start_pos = np.array(event.pos)
            shift_held = "Shift" in event.modifiers
            ctrl_held = "Control" in event.modifiers
            log(f"click handler: press, shift_held={shift_held}, ctrl_held={ctrl_held}", verbose=True)
            top_n = 10**9  # all: the list shows the first "particles listed" (see _show_ranking)
            yield
            moved = False
            # Shift held -> more forgiving drag threshold: holding a
            # modifier key changes hand position on the mouse/trackpad
            # enough to add a bit more incidental movement than a plain
            # click, and there's no competing "shift+drag" gesture in
            # this app to protect against the way the plain threshold
            # protects a click from being mistaken for a pan (confirmed
            # bug: a real shift+click logged "press" and then NOTHING --
            # no further log line at all -- meaning it silently hit this
            # moved-return path without ever reaching the shift branch).
            threshold = CLICK_DRAG_THRESHOLD_PX * 4 if shift_held else CLICK_DRAG_THRESHOLD_PX
            while event.type == "mouse_move":
                if np.linalg.norm(np.array(event.pos) - start_pos) > threshold:
                    moved = True
                yield
            if moved:
                log(f"click handler: treated as drag (shift_held={shift_held}), ignoring", verbose=True)
                return

            position = np.asarray(event.position, dtype=float)
            if in_3d_map() and abs(event.view_direction[-3]) > 1e-6:
                # 3D: the maps are at sea level, where the line of sight through the click meets it, not
                # event.position (on a plane through the camera centre)
                position = position - position[-3] / event.view_direction[-3] * np.asarray(event.view_direction)
            data_coords = points_layer.world_to_data(position)

            if shift_held:
                # data_coords is (row, col) in the active Projection's
                # display units, same convention as everywhere else in
                # this module -- invert it to plain geographic degrees
                # for the cell lookup.
                lon, lat = from_display_xy(float(data_coords[-2]), float(data_coords[-1]), projection)  # (z,) row, col
                lon, lat = float(lon), float(lat)
                window = get_time_window(get_current_t_index())
                if window is None:
                    log("shift-click: no concentration cell active here "
                        "(mode=particles, or --grid havtrykk)")
                    return
                t_start, t_end = window
                # Ctrl+Shift+click: the other window than --rank-window
                if (rank_window == "all") != ctrl_held:  # any particle passing through the cell during the run
                    t_start, t_end = frames.time[0], frames.time[-1] + np.timedelta64(1, "ns")
                # Which phase to rank by -- the VISIBLE concentration
                # layer decides (requested explicitly), not napari's
                # "active/selected" layer (switched from that -- selection
                # is about which layer's controls show in the panel, not
                # which one the user is actually looking at on screen).
                # conc_sediment_layer is always added AFTER conc_water_
                # layer at construction (see make_concentration_layers/
                # _make_concentration_layers_mesh), so it's always the one
                # "on top" when both happen to be visible at once -- same
                # later-added-draws-in-front convention used throughout
                # this file (e.g. start_layer over points_layer). Defaults
                # to water-phase if neither is currently visible.
                # a map of only the filtered particles, when shown: its layers, values and the same filter
                filtered_conc = get_filtered_conc()
                water_layer, sediment_layer, cell_value = (
                    (filtered_conc.layers["water"], filtered_conc.layers["sediment"], filtered_conc.get_cell_value)
                    if filtered_conc is not None else (conc_water_layer, conc_sediment_layer, get_cell_value))
                particle_filter = filtered_conc.shown_filter() if filtered_conc is not None else None
                if particle_filter is not None:
                    log("shift-click: only the particles of the filtered map")
                if sediment_layer is not None and sediment_layer.visible:
                    want_sediment = True
                elif water_layer is not None and water_layer.visible:
                    want_sediment = False
                else:
                    want_sediment = False
                both_phases_visible = (sediment_layer is not None and sediment_layer.visible
                                       and water_layer is not None and water_layer.visible)
                log(f"shift-click: ranking by {'sediment' if want_sediment else 'water'}-phase mass "
                    f"(water visible={getattr(water_layer, 'visible', None)}, "
                    f"sediment visible={getattr(sediment_layer, 'visible', None)})")

                # Cursor set FIRST, before anything else in this branch --
                # confirmed by a user that the previous ordering (cursor
                # set only after cell_index_for_position had already run)
                # showed neither the wait cursor NOR kept the GUI
                # responsive: cell_index_for_position's own _mesh_lookup
                # builds a fresh cKDTree over the whole concentration mesh
                # on a cold cache (first shift-click for these bounds), a
                # real synchronous cost that was still running entirely on
                # the GUI thread, before the old code ever reached the
                # setOverrideCursor line. Both cell_index_for_position AND
                # rank_particles_for_cell now run inside the SAME
                # background thread below -- this closure only touches
                # plain numpy arrays, no napari/Qt object from the worker
                # thread.
                # shown once this handler returns (no processEvents here: it handled the next mouse events
                # inside napari's press handler, "EventEmitter loop detected")
                QApplication.setOverrideCursor(Qt.WaitCursor)
                log("shift-click: resolving cell + ranking particles in background...")

                def _do_rank(lon=lon, lat=lat, t_start=t_start, t_end=t_end,
                             t_index=get_current_t_index(), want_sediment=want_sediment):
                    cell_index = geo = None
                    water_value = sediment_value = None
                    try:
                        # mass/specie (and the inspector's variables below) only for the rows near the
                        # cell when not loaded: loading them for every row ran out of memory on a
                        # year's file (1 M particles x 365 times, the viewer at 25 GB of 32)
                        def lazy(var):
                            return frames.extra[var] if var in frames.extra else (
                                lambda rows: frames.row_values(var, rows))

                        def filtered_mass():
                            """mass, NaN where the map's particle filter leaves a particle out"""
                            base = lazy("mass")
                            if particle_filter is None:
                                return base
                            row_mask, var_filter = particle_filter

                            def get(rows):
                                m = np.array(base(rows) if callable(base) else base[rows, :], dtype=np.float32)
                                keep = np.ones(m.shape, dtype=bool)
                                if row_mask is not None:
                                    keep &= row_mask[rows][:, None]
                                for var, items, _text in var_filter or []:
                                    values = frames.extra[var][rows, :] if var in frames.extra else \
                                        frames.row_values(var, rows)
                                    keep &= viewer_io.value_filter_mask(np.asarray(values), items)
                                m[~keep] = np.nan
                                return m
                            return get
                        cell_index, geo = viewer_io.cell_index_for_position(
                            lon, lat, bounds=bounds, edge_crop_cells=edge_crop_cells
                        )
                        ranked = viewer_io.rank_particles_for_cell(
                            frames.lon, frames.lat, filtered_mass(), frames.time,
                            cell_index, t_start, t_end, bounds=bounds,
                            edge_crop_cells=edge_crop_cells, top_n=top_n,
                            specie=(lazy("specie") if is_sediment_specie is not None else None),
                            is_sediment_specie=is_sediment_specie,
                            want_sediment=(want_sediment if is_sediment_specie is not None else None),
                        )
                        # Both layers visible and the top one (sediment) has
                        # nothing in this cell: what's on screen there is the
                        # water layer showing through, so rank that instead
                        # of hiding the panels over an empty sediment result.
                        if not ranked and is_sediment_specie is not None and both_phases_visible:
                            want_sediment = not want_sediment
                            log(f"shift-click: no particles for the other phase, ranking by "
                                f"{'sediment' if want_sediment else 'water'}-phase mass")
                            ranked = viewer_io.rank_particles_for_cell(
                                frames.lon, frames.lat, filtered_mass(), frames.time,
                                cell_index, t_start, t_end, bounds=bounds,
                                edge_crop_cells=edge_crop_cells, top_n=top_n,
                                specie=lazy("specie"),
                                is_sediment_specie=is_sediment_specie,
                                want_sediment=want_sediment,
                            )
                        ranked_rows = np.sort([row for row, _, _ in ranked]).astype(int)
                        _rank_extra.clear()
                        if len(ranked_rows):
                            for var in inspector.active_vars:
                                if var not in frames.extra and var not in ("lon", "lat"):
                                    _rank_extra[var] = (ranked_rows, frames.row_values(var, ranked_rows))
                        water_value, sediment_value = cell_value(cell_index, t_index)
                    except Exception:
                        import traceback
                        log("shift-click: background ranking failed:\n" + traceback.format_exc())
                        ranked = []
                    _rank_queue.put((cell_index, geo, t_start, t_end, ranked, water_value, sediment_value,
                                      want_sediment))

                threading.Thread(target=_do_rank, daemon=True).start()
                return

            points3d = get_points3d()
            if points3d is not None and len(points3d.data) == len(points_layer.data):
                # 3D: event.position is on a plane through the camera centre, not where the particle under the
                # cursor is: the particle nearest the line of sight, within its marker (screen pixels)
                world = np.asarray(points3d.data) * np.asarray(points3d.scale) + np.asarray(points3d.translate)
                half_px = np.maximum(np.asarray(points_layer.size, dtype=float) / 2, CLICK_PICK_PX)
                value = viewer_io.nearest_on_ray(world, np.asarray(event.position)[-3:],
                                                 np.asarray(event.view_direction)[-3:], half_px / event.camera_zoom)
                log(f"3D click: {len(world)} particles, picked {value}")
            else:
                if points3d is not None:
                    log(f"3D click: {len(points3d.data)} particles in 3D, {len(points_layer.data)} on the map")
                # Not points_layer.get_value(): it reads .size as data units, but
                # these markers are in screen pixels (see _use_fixed_pixel_size in
                # main()). Same square hit box and last-drawn-wins, in pixels.
                half_size = points_layer.size * points_layer.scale_factor / 2
                hits = np.nonzero(np.all(
                    np.abs(points_layer.data - np.asarray(data_coords)) <= half_size[:, None], axis=1
                ))[0]
                value = hits[-1] if len(hits) else None
            if value is None:
                if len(get_selected_rows()) > 0:
                    set_selected(None)
                    inspector.clear()
                    cell_ranking_widget.clear()
                    _last_rank[0] = None
                    set_cell_highlight(None)
                    set_colorbar_marker(None, None)
                return
            local_index = int(value)
            rows = get_current_rows()
            if local_index >= len(rows):
                return
            row = int(rows[local_index])

            selected = get_selected_rows()
            # clicking the selected particle again: others as they were -> dimmed -> hidden -> deselected
            if len(selected) == 1 and selected[0] == row and set_selected.others() != "hidden":
                set_selected(row, others={"normal": "dimmed", "dimmed": "hidden"}[set_selected.others()])
                return
            if len(selected) == 1 and selected[0] == row:
                set_selected(None)
                inspector.clear()
                cell_ranking_widget.clear()
                _last_rank[0] = None
                set_cell_highlight(None)
                set_colorbar_marker(None, None)
                return

            t0 = time.perf_counter()
            ts = viewer_io.particle_timeseries_mixed(ds, frames, row, inspector.read_vars())
            t1 = time.perf_counter()
            inspector.fetch_missing = lambda var, row=row: viewer_io.particle_timeseries_mixed(
                ds, frames, row, [var]).get(var)
            pid_triple = pid_lookup.get(row)
            token = inspector.update_particle(ts, pid_triple)
            fetch_velocity_timeseries_async(ts, token)
            t2 = time.perf_counter()
            set_selected(row)
            log(f"click: particle row {row} shown in {time.perf_counter() - t0:.2f} s (read {t1 - t0:.2f} s, "
                f"inspector {t2 - t1:.2f} s, selection {time.perf_counter() - t2:.2f} s)")
            cell_ranking_widget.clear()
            _last_rank[0] = None
            set_cell_highlight(None)
            set_colorbar_marker(None, None)
        except Exception:
            import traceback
            log("click handler failed:\n" + traceback.format_exc())

    return _callback


CELL_HIGHLIGHT_EDGE_WIDTH = 2.0  # screen pixels, independent of the point-size slider


def _make_cell_highlight_layer(viewer, vertices, projection: Projection):
    """Shapes layer with a single polygon outlining whichever concentration
    cell was last shift-clicked (viewer_io.cell_index_for_position) --
    requested explicitly so the clicked cell itself is visually marked, not
    just inferred from which particles got ranked.

    `vertices` is the mesh's own (4*n_quads, 2) array (lat, lon degrees) --
    same per-quad indexing as _quad_mesh_geometry: quad `i`'s 4 corners live
    at vertices[4*i : 4*i+4] in (v00, v01, v10, v11) order, i.e. (row0,col0),
    (row0,col1), (row1,col0), (row1,col1) -- that's NOT perimeter order (v10
    and v11 are swapped relative to walking the boundary), so set_cell_
    highlight reorders them below; using the raw order would self-cross
    into a bowtie instead of a clean outline.

    Returns set_cell_highlight(cell_index) -- None clears it.
    """
    highlight_layer = list_when_used(viewer, keep_screen_width(viewer, napari.layers.Shapes(
        name="selected cell", shape_type="polygon", edge_color="black", face_color="transparent",
        features={"label": np.empty(0, dtype=object)}, text={"string": "{label}", "color": "black", "size": 9,
                                                             "anchor": "upper_left"},
    ), CELL_HIGHLIGHT_EDGE_WIDTH))
    mesh = {"vertices": vertices}

    def set_cell_highlight(cell_index, label=""):
        if cell_index is None:
            if len(highlight_layer.data) > 0:
                set_shapes_data(highlight_layer, [], "polygon")
            return
        v00, v01, v10, v11 = mesh["vertices"][4 * cell_index: 4 * cell_index + 4]
        corners = np.array([v00, v01, v11, v10])  # walk the actual perimeter
        poly = np.column_stack(to_display_xy(corners[:, 1], corners[:, 0], projection))
        # the label beside the cell: its text's upper left at a tiny unseen shape on the cell's upper right corner
        corner = np.array([poly[:, 0].min(), poly[:, 1].max()])
        set_shapes_data(highlight_layer, [poly, corner + 1e-6 * (poly - poly.min(axis=0))], "polygon")
        highlight_layer.features = {"label": np.array(["", f"  {label}"], dtype=object)}
        highlight_layer.edge_color = np.array([[0, 0, 0, 1], [0, 0, 0, 0]], dtype=float)

    # a new grid from the concentration panel
    set_cell_highlight.set_vertices = lambda v: mesh.update(vertices=v)
    return set_cell_highlight


def make_concentration_layers(viewer, ds, frames: viewer_io.PerFrameParticles, args, projection: Projection):
    """Add water/sediment concentration Image layers per --conc-period, and return
    (update_concentration(t_index), get_time_window(t_index),
    set_cell_highlight(cell_index), water_layer, sediment_layer,
    get_cell_value(cell_index, t_index), total_mass_layer,
    total_mass_sea_layer, total_mass_land_layer) to wire into the same
    frame-change path as the particles layer. All *_layer values are the
    actual napari layer objects (or None if that flag wasn't passed/--conc-period
    is particles/instantaneous) -- main() reads their .contrast_limits/
    .gamma/.colormap off of them live to build/refresh the colorbar dock
    widget, rather than snapshotting those once. A caller building a SECOND
    grid's layers (--extra-grids) must rename all of these before adding
    another -- napari silently appends " [1]" to a duplicate layer name
    instead of erroring, which is easy to miss (confirmed real case: the
    extra grid's total-mass layers weren't renamed at all, colliding with
    the primary grid's "{mode} total mass (sea)" etc.).

    get_time_window(t_index) -> (t_start, t_end) | None: the time window
    the currently displayed concentration corresponds to, for the "rank
    particles for this cell" click feature (see on_point_click) --
    returns None for --conc-period none and for --grid havtrykk (that
    feature is mesh/norkyst-only; see _make_concentration_layers_mesh).

    set_cell_highlight(cell_index) -> None: outline whichever cell was just
    shift-clicked (cell_index=None clears it) -- a real Shapes layer only
    for --grid norkyst (see _make_concentration_layers_mesh /
    _make_cell_highlight_layer); a no-op elsewhere, same reasoning as
    get_time_window returning None there.

    get_cell_value(cell_index, t_index) -> (water_value, sediment_value) |
    (None, None): the REAL (not log1p-transformed) concentration at that
    cell/frame, same units as WATER_CONCENTRATION_UNITS/
    SEDIMENT_CONCENTRATION_UNITS -- used by on_point_click's shift-click
    handler to show what's actually at the cell just clicked (see
    CellRankingWidget.update_ranking and ConcentrationColorbarWidget.
    set_marker). (None, None) for --conc-period none and --grid havtrykk,
    same scope as get_time_window/set_cell_highlight above.

    daily/weekly/monthly: precompute the full period stack once up front (slow-ish,
    paid once at startup) and reassign each Image layer's .data to that
    period's single (ny,nx) slice on frame change -- mapping the current
    raw (6h-resolution) timestep to the right period index via
    np.searchsorted against the stack's own bin edges, since consecutive
    raw timesteps commonly share one period bin (e.g. 28 six-hourly steps
    per week) and shouldn't trigger wasted recomputation.

    instantaneous: no precompute: bins the CURRENT frame's live particle
    positions fresh on every frame change (~44ms measured on a real run,
    well within interactive scrubbing budget) via
    viewer_io.instantaneous_concentration_frame.
    """
    bounds = tuple(args.passing_bounds) if args.passing_bounds else None
    if args.conc_period == "particles":
        if args.grid in ("norkyst", "auto", "latlon", "model"):
            # nothing shown until the concentration panel's first Apply
            return _make_concentration_layers_mesh(viewer, ds, frames, args, bounds, projection)
        return ((lambda t_index: None), (lambda t_index: None), (lambda cell_index: None),
                None, None, (lambda cell_index, t_index: (None, None)), None, None, None)

    # The mesh/Surface path reprojects per-vertex (works under any
    # --projection); the raster/Image path below cannot reproject (Image
    # supports only translate/scale), so it misplaces the layer under a
    # non-latlon projection. Route ALL grids through the mesh path for the
    # period modes (daily/weekly/monthly) so havtrykk/topaz5 reproject too.
    # The instantaneous mesh helper is still norkyst-only (its own
    # instantaneous_concentration_mesh_frame bins on the norkyst grid), so
    # non-norkyst instantaneous falls through to the raster path.
    if args.grid in ("norkyst", "auto", "latlon", "model") or args.conc_period in PERIOD_MODES:
        return _make_concentration_layers_mesh(viewer, ds, frames, args, bounds, projection)

    if args.conc_period in ("daily", "weekly", "monthly"):
        cache_params = {
            "mode": args.conc_period, "grid": args.grid, "zlevels": args.zlevels,
            "surface_only": args.surface_only, "bounds": bounds, "res_deg": args.conc_res_deg,
            **getattr(args, "subset_key", {}),
        }
        cache_path = viewer_io.concentration_cache_path(args.input, "raster", cache_params)
        cached = viewer_io.load_concentration_cache(cache_path, args.input)
        if cached is not None:
            log(f"Loaded cached {args.conc_period} concentration stack from {cache_path}")
            water_stack, sediment_stack = cached["water_stack"], cached["sediment_stack"]
            lat0, lon0, res = float(cached["lat0"]), float(cached["lon0"]), float(cached["res"])
            period_centers, t_edges = cached["period_centers"], cached["t_edges"]
        else:
            log(f"Precomputing {args.conc_period} concentration stack...")
            # ensure_loaded, then frames.lon/frames.extra[...], not ds[...]
            # directly: frames may already have these in memory (or can load
            # them once, cleanly), whereas a fresh ds["mass"].values here
            # would redundantly re-read from disk -- a real cost, especially
            # once --passing-bounds has left a scattered subset of trajectory rows
            # (see build_concentration_stack's own docstring).
            frames.ensure_loaded("z")
            frames.ensure_loaded("mass")
            frames.ensure_loaded("specie")
            name_species = viewer_io.species_names(ds)
            water_stack, sediment_stack, _total_mass_stack, lat0, lon0, res, period_centers, t_edges = (
                viewer_io.build_concentration_stack(
                    frames.lon, frames.lat, frames.extra["z"], frames.extra["mass"], frames.extra["specie"],
                    frames.time, name_species,
                    grid=args.grid, period=args.conc_period, zlevels=args.zlevels,
                    surface_only=args.surface_only, bounds=bounds, res_deg=args.conc_res_deg,
                )
            )
            viewer_io.save_concentration_cache(
                cache_path, water_stack=water_stack, sediment_stack=sediment_stack,
                lat0=lat0, lon0=lon0, res=res, period_centers=period_centers, t_edges=t_edges,
            )
            log(f"Cached {args.conc_period} concentration stack to {cache_path}")
        # Raw timestep -> period-bin index, computed once (not per frame):
        # np.searchsorted(..., side='right')-1 finds which [edge[i], edge[i+1])
        # bin a raw timestamp falls in; clip handles the exact-last-edge case.
        raw_times = frames.time.astype("datetime64[ns]").astype(np.int64)
        edges_i64 = t_edges.astype("datetime64[ns]").astype(np.int64)
        period_idx = np.clip(np.searchsorted(edges_i64, raw_times, side="right") - 1,
                              0, len(period_centers) - 1)

        # --grid havtrykk is out of scope for --projection: an Image
        # layer's translate/scale is a uniform affine only, can't
        # represent a true projection warp -- this raster always renders
        # in plain lat/lon (COORD_SCALE_LATLON, hardcoded) regardless of
        # --projection. Use --grid norkyst (native mesh, see
        # _make_concentration_layers_mesh) for a fully reprojectable
        # concentration overlay.
        # Layers are only ADDED (not just hidden) when explicitly
        # requested -- water_layer/sediment_layer stay None otherwise, so
        # neither appears in the layer list at all. The precompute above
        # (water_stack/sediment_stack) still always runs regardless, since
        # get_time_window (returned below) is used by the shift-click
        # cell-ranking feature independent of whether either layer is
        # actually shown.
        # Log-transform once for the whole stack (not per-frame) -- see
        # _conc_display's docstring for why a plain/gamma mapping
        # lost high-end structure.
        water_stack_log = _conc_display(water_stack)
        sediment_stack_log = _conc_display(sediment_stack)
        water_layer = None
        if args.show_water_concentration:
            water_layer = viewer.add_image(
                water_stack_log[0], name=conc_layer_name("water concentration", args.grid, args.conc_period),
                translate=(-lat0 * COORD_SCALE_LATLON, lon0 * COORD_SCALE_LATLON),
                scale=(-res * COORD_SCALE_LATLON, res * COORD_SCALE_LATLON),
                colormap=WATER_COLORMAP, gamma=_conc_gamma(CONCENTRATION_GAMMA), opacity=CONCENTRATION_OPACITY,
                contrast_limits=_concentration_contrast_limits(water_stack_log),
            )
            # contrast_limits_range is not an add_image kwarg in this napari
            # version -- set it after construction (same as _widen_contrast_range).
            water_layer.contrast_limits_range = _concentration_full_range(water_stack_log)
        sediment_layer = None
        if args.show_sediment_concentration:
            sediment_layer = viewer.add_image(
                sediment_stack_log[0], name=conc_layer_name("sediment concentration", args.grid, args.conc_period),
                translate=(-lat0 * COORD_SCALE_LATLON, lon0 * COORD_SCALE_LATLON),
                scale=(-res * COORD_SCALE_LATLON, res * COORD_SCALE_LATLON),
                colormap=SEDIMENT_COLORMAP, gamma=_conc_gamma(CONCENTRATION_GAMMA), opacity=CONCENTRATION_OPACITY,
                contrast_limits=_concentration_contrast_limits(sediment_stack_log),
            )
            sediment_layer.contrast_limits_range = _concentration_full_range(sediment_stack_log)

        last_period = [None]

        def update_concentration(t_index):
            p = int(period_idx[t_index])
            # Many consecutive frames (e.g. the ~720 hourly steps in one
            # month) share the same period bin -- skip the reassignment
            # entirely when p hasn't actually changed since last call,
            # instead of redoing a full Image.data swap (a GPU texture
            # re-upload) on every single slider tick regardless (same
            # redundant-work pattern fixed for the mesh/Surface path
            # below, just for an Image layer here).
            if p == last_period[0]:
                return
            last_period[0] = p
            if water_layer is not None:
                water_layer.data = water_stack_log[p]
            if sediment_layer is not None:
                sediment_layer.data = sediment_stack_log[p]

        return (update_concentration, (lambda t_index: None), (lambda cell_index: None),
                water_layer, sediment_layer, (lambda cell_index, t_index: (None, None)), None,
                None, None)

    # instantaneous -- --show-total-mass not implemented here, see its
    # own --help text (total_mass_layer always None in this branch).
    name_species = viewer_io.species_names(ds)
    first_water, first_sediment, lat0, lon0, res = viewer_io.instantaneous_concentration_frame(
        frames.lon[:, 0], frames.lat[:, 0], frames.extra["mass"][:, 0], frames.extra["specie"][:, 0],
        name_species, z_frame=(frames.extra["z"][:, 0] if "z" in frames.extra else None),
        grid=args.grid, zlevels=args.zlevels, surface_only=args.surface_only,
        bounds=bounds, res_deg=args.conc_res_deg,
    )
    water_layer = None
    if args.show_water_concentration:
        water_layer = viewer.add_image(
            _conc_display(first_water), name=conc_layer_name("water concentration", args.grid, "instantaneous", args.conc_res_km),
            translate=(-lat0 * COORD_SCALE_LATLON, lon0 * COORD_SCALE_LATLON),
            scale=(-res * COORD_SCALE_LATLON, res * COORD_SCALE_LATLON),
            colormap=WATER_COLORMAP, gamma=_conc_gamma(CONCENTRATION_GAMMA), opacity=CONCENTRATION_OPACITY,
            contrast_limits=_concentration_contrast_limits(_conc_display(first_water)),
        )
        water_layer.contrast_limits_range = _concentration_full_range(_conc_display(first_water))
    sediment_layer = None
    if args.show_sediment_concentration:
        sediment_layer = viewer.add_image(
            _conc_display(first_sediment), name=conc_layer_name("sediment concentration", args.grid, "instantaneous", args.conc_res_km),
            translate=(-lat0 * COORD_SCALE_LATLON, lon0 * COORD_SCALE_LATLON),
            scale=(-res * COORD_SCALE_LATLON, res * COORD_SCALE_LATLON),
            colormap=SEDIMENT_COLORMAP, gamma=_conc_gamma(CONCENTRATION_GAMMA), opacity=CONCENTRATION_OPACITY,
            contrast_limits=_concentration_contrast_limits(_conc_display(first_sediment)),
        )
        sediment_layer.contrast_limits_range = _concentration_full_range(_conc_display(first_sediment))

    def update_concentration(t_index):
        if water_layer is None and sediment_layer is None:
            return
        z_col = frames.extra["z"][:, t_index] if "z" in frames.extra else None
        water, sediment, _, _, _ = viewer_io.instantaneous_concentration_frame(
            frames.lon[:, t_index], frames.lat[:, t_index],
            frames.extra["mass"][:, t_index], frames.extra["specie"][:, t_index],
            name_species, z_frame=z_col, grid=args.grid, zlevels=args.zlevels,
            surface_only=args.surface_only, bounds=bounds, res_deg=args.conc_res_deg,
        )
        if water_layer is not None:
            water_log = _conc_display(water)
            water_layer.data = water_log
            _expand_contrast_range(water_layer, water_log)
        if sediment_layer is not None:
            sediment_log = _conc_display(sediment)
            sediment_layer.data = sediment_log
            _expand_contrast_range(sediment_layer, sediment_log)

    return (update_concentration, (lambda t_index: None), (lambda cell_index: None),
            water_layer, sediment_layer, (lambda cell_index, t_index: (None, None)), None,
            None, None)


def _visited_cells(total_stack):
    """(n_cells,) bool: cells with mass in any period; read one period at a time (the
    stack may be memory-mapped)"""
    keep = np.zeros(total_stack.shape[1], dtype=bool)
    for p in range(total_stack.shape[0]):
        keep |= np.asarray(total_stack[p]) > 0
    return keep


def _whole_file_cache(args, params):
    """(path, cache) of the whole file's period maps (as conc_stack.py makes them) cut to the
    --start/--end window, when the viewer runs on a time window of a file and that cache exists;
    else (None, None). --output-step/--every only thin what is loaded: the whole-file maps (every
    output time, every particle) are the better ones."""
    subset = params.get("subset")
    if subset is None or len(subset) != 4 or not (args.start or args.end):  # 4: not a LADiM subset
        return None, None
    whole = {k: v for k, v in params.items() if k != "subset"}
    path = viewer_io.concentration_cache_path(args.input, "mesh", whole)
    cached = viewer_io.load_concentration_cache(path, args.input)
    if cached is None or not cached.get("stacks_on_disk"):
        return None, None
    cached = viewer_io.cache_time_window(cached, args.start, args.end)
    if cached is not None:
        log(f"{params['mode']} concentration ({params['grid']}): the whole file's maps, "
            f"{len(cached['period_centers'])} periods in {args.start or '...'} .. {args.end or '...'}, from {path}")
    return (path, cached) if cached is not None else (None, None)


def _stack_stats(cached):
    """water_max/sediment_max/total_max of a loaded concentration cache (older caches: from the stacks)"""
    if "water_max" in cached:
        return {k: float(cached[k]) for k in ("water_max", "sediment_max", "total_max", "cell_size_m")
                if k in cached}
    stacks = {"water_max": "water_stack", "sediment_max": "sediment_stack", "total_max": "total_mass_stack"}
    return {k: float(np.nanmax(cached[v])) if np.isfinite(cached[v]).any() else 0.0 for k, v in stacks.items()}


def _make_concentration_layers_mesh(viewer, ds, frames: viewer_io.PerFrameParticles, args, bounds,
                                     projection: Projection):
    """--grid norkyst concentration overlay: triangulated Surface mesh on
    Norkyst's own native grid cells/projection (viewer_io.
    build_concentration_mesh_geometry), same construction as the land layer
    -- requested so concentration lines up exactly with land, instead of
    being resampled onto an approximate lat/lon raster the way
    make_concentration_layers's --grid havtrykk path still does (havtrykk
    has no native curvilinear grid of its own to render exactly).

    Per-frame/per-period updates reassign only `vertex_values` (not the
    whole `.data` tuple) -- geometry (vertices/faces) never changes after
    the layer is created, so there's no need to resend it every frame.

    Returns (update_concentration, get_time_window, set_cell_highlight) --
    see make_concentration_layers's docstring for the contracts.
    """
    # instantaneous on auto/model grids: precomputed too, one bin per output time
    lazy = args.conc_period == "particles"
    if lazy or args.conc_period in PERIOD_MODES or args.grid in ("auto", "latlon", "model"):
        cache_params = {
            "mode": args.conc_period, "zlevels": args.zlevels, "surface_only": args.surface_only,
            "bounds": bounds, "edge_crop_cells": args.edge_crop_cells, "grid": args.grid,
            "cell_assign": args.cell_assign, "cache_format": viewer_io.MESH_CACHE_FORMAT_VERSION,
            "res_km": args.conc_res_km, "grid_file": args.grid_file,
            "weights": (str(args.weights.resolve()), args.weights.stat().st_mtime) if args.weights else None,
            **getattr(args, "subset_key", {}),
            **({"coastline": args.coastline} if args.coastline != "gshhg" and args.grid in ("auto", "latlon") else {}),
            **({"auto_grid": 2} if args.grid == "auto" else {}),  # 2: global runs on Equal Earth
        }

        def _grid_bounds(grid, params):
            """The bounds a grid's maps are made on: --passing-bounds; else norkyst/topaz5/havtrykk cropped
            to the particles, unless their full-grid maps are cached already (e.g. by conc_stack.py)"""
            if bounds is not None or grid not in viewer_io.CROP_GRIDS or getattr(args, "extra_grid", False):
                return bounds
            full = dict(params, bounds=None)
            if (viewer_io.load_concentration_cache(viewer_io.concentration_cache_path(args.input, "mesh", full),
                                                   args.input) is not None
                    or _whole_file_cache(args, full)[1] is not None):
                return None
            return viewer_io.crop_bounds(frames.lon, frames.lat)

        cache_params["bounds"] = _grid_bounds(args.grid, cache_params)
        stats = None
        if lazy:
            vertices = faces = None
        else:
            cache_path = viewer_io.concentration_cache_path(args.input, "mesh", cache_params)
            cached = viewer_io.load_concentration_cache(cache_path, args.input)
            if cached is None:
                cache_path, cached = _whole_file_cache(args, cache_params)
            # A cache file saved before --show-total-mass/--show-total-mass-sea/
            # -land existed won't have these keys -- treat as stale/recompute
            # rather than KeyError later, same cache_params/filename so this
            # one-time recompute overwrites it with the new, complete set of
            # arrays.
            if cached is not None and ("total_mass_stack" not in cached or "sea_mask" not in cached
                                        or "edge_cropped" not in cached):
                cached = None
            if cached is not None:
                log(f"Loaded cached {args.conc_period} concentration mesh from {cache_path}")
                vertices, faces = cached["vertices"], cached["faces"]
                water_stack, sediment_stack = cached["water_stack"], cached["sediment_stack"]
                total_mass_stack = cached["total_mass_stack"]
                sea_mask = cached["sea_mask"]
                edge_cropped = cached["edge_cropped"]
                period_centers, t_edges = cached["period_centers"], cached["t_edges"]
                stats = _stack_stats(cached)
            else:
                # only the grid now; the values in the background from the
                # concentration panel (progress, Abort), saved to the cache there
                log(f"Building the {args.grid} grid; the {args.conc_period} concentration follows in the background")
                geo, _ = viewer_io.stack_mesh_geometry(
                    frames.lon, frames.lat, bounds=cache_params["bounds"], edge_crop_cells=args.edge_crop_cells,
                    grid=args.grid,
                    res_m=args.conc_res_km * 1000 if args.conc_res_km else None, source=args.grid_file)
                vertices, faces = geo["vertices"], geo["faces"]
                sea_mask, edge_cropped = geo["sea_mask"], geo["edge_cropped"]
                water_stack = None
        # everything that changes when the concentration panel recomputes
        st = {"mode": args.conc_period, "grid": args.grid, "res_km": args.conc_res_km,
              "bounds": cache_params["bounds"]}

        label = getattr(args, "layer_label", None)

        def _res_km(settings):
            """the cell size asked for, else the one the auto grid chose"""
            size = (st.get("stats") or {}).get("cell_size_m")
            return settings["res_km"] or (round(size / 1000, 3) if size else None)
        shown = {}  # layer key -> period its values are from
        watched = set()  # id() of layers whose visibility we follow

        def _install(water_stack, sediment_stack, total_mass_stack, period_centers, t_edges, stats, keep=None):
            # the stacks may be memory-mapped files: only the shown period is read
            keep = _visited_cells(total_mass_stack) if keep is None else keep
            if not keep.any():
                keep = np.ones_like(keep)
            raw_times = frames.time.astype("datetime64[ns]").astype(np.int64)
            edges_i64 = t_edges.astype("datetime64[ns]").astype(np.int64)
            st.update(
                water=water_stack, sediment=sediment_stack, total=total_mass_stack, t_edges=t_edges,
                period_idx=np.clip(np.searchsorted(edges_i64, raw_times, side="right") - 1,
                                   0, len(period_centers) - 1),
                stats=stats, keep=keep,
            )
            if not np.array_equal(keep, st.get("shown_keep")):
                st["shown_keep"] = keep
                _show_cells()

        def _show_cells():
            """Put only the cells that ever get mass in the layers: much less to send to the
            GPU at each period change on a big grid (e.g. all of Norkyst). Cell numbers
            elsewhere (click, highlight, values) stay those of the full grid."""
            mesh_vertices, faces = st["mesh"]
            keep = st["keep"]
            if len(keep) != len(mesh_vertices) // 4:
                return
            new_index = np.cumsum(keep) - 1
            f = faces[keep[faces[:, 0] // 4]]
            f = (new_index[f // 4] * 4 + f % 4).astype(np.int32)
            v = mesh_vertices.reshape(-1, 4, 2)[keep].reshape(-1, 2)
            st["kept_mesh"] = (v, f)
            for layer in layers.values():
                if layer is not None:
                    layer.data = (v, f, np.zeros(len(v)))
            shown.clear()
            log(f"concentration: drawing {int(keep.sum())} of {len(keep)} cells (the others never get mass)")

        def _period_values(key, p, s=st):
            if key == "total_sea":
                return np.where(s["real_sea"], s["total"][p], 0.0)
            if key == "total_land":
                return np.where(s["real_land"], s["total"][p], 0.0)
            return s[key][p]

        # (layer, key in st, name suffix, colormap, gamma)
        layer_specs = [
            ("water", args.show_water_concentration, "water concentration", WATER_COLORMAP, CONCENTRATION_GAMMA),
            ("sediment", args.show_sediment_concentration, "sediment concentration", SEDIMENT_COLORMAP,
             CONCENTRATION_GAMMA),
            ("total", args.show_total_mass, TOTAL_LABEL, TOTAL_MASS_COLORMAP, TOTAL_MASS_GAMMA),
            ("total_sea", args.show_total_mass_sea, f"{TOTAL_LABEL} (sea)", TOTAL_MASS_COLORMAP, TOTAL_MASS_GAMMA),
            ("total_land", args.show_total_mass_land, f"{TOTAL_LABEL} (land, leaked)", TOTAL_MASS_COLORMAP,
             TOTAL_MASS_GAMMA),
        ]
        layers = {key: None for key, *_ in layer_specs}
        # the layers of grids computed before, hidden but kept (shown again from the layer list): each
        # {"grid": (grid, res_km, bounds), "layers": {key: layer}, "st": its maps, "shown": {key: period}}
        kept = []
        highlight = [lambda cell_index, label="": None]

        sed_species = [n.lower().startswith("sed") for n in viewer_io.species_names(ds)]

        def _wanted(key, wanted, settings=None):
            """a layer to have: asked for (the panel's maps, else the command line), and for water/sediment
            some of its species chosen"""
            settings = settings or {}
            if settings.get("maps") is not None and key in ("water", "sediment", "total"):
                wanted = key in settings["maps"]
            species_mask = settings.get("species_mask")
            if not wanted or key not in ("water", "sediment") or species_mask is None:
                return wanted
            return any(on and sed == (key == "sediment") for on, sed in zip(species_mask, sed_species))

        def _new_layer(key, suffix, cmap, gamma, mesh, mode):
            return viewer.add_surface(
                (*mesh, np.zeros(len(mesh[0]))),
                name=conc_layer_name(suffix, st["grid"], mode, st["res_km"], label),
                colormap=cmap, gamma=_conc_gamma(gamma), opacity=CONCENTRATION_OPACITY,
            )

        def _add_layers(vertices, faces, sea_mask, edge_cropped, mode, settings=None):
            """Creates the layers, or puts a new mesh in them"""
            st["real_sea"] = sea_mask & ~edge_cropped
            st["real_land"] = (~sea_mask) & ~edge_cropped
            st["n_cells"] = len(sea_mask)
            mesh_vertices = np.column_stack(to_display_xy(vertices[:, 1], vertices[:, 0], projection))
            st["mesh"] = (mesh_vertices, faces)
            st["shown_keep"] = None  # the layers get the whole mesh below
            st["geo_vertices"] = vertices
            for key, wanted, suffix, cmap, gamma in layer_specs:
                if layers[key] is not None:
                    layers[key].data = (mesh_vertices, faces, np.zeros(len(mesh_vertices)))
                elif _wanted(key, wanted, settings):
                    layers[key] = _new_layer(key, suffix, cmap, gamma, (mesh_vertices, faces), mode)
            if hasattr(highlight[0], "set_vertices"):
                highlight[0](None)
                highlight[0].set_vertices(vertices)
            else:
                highlight[0] = _make_cell_highlight_layer(viewer, vertices, projection)

        def _set_limits(layers=layers, st=st):
            for key, layer in layers.items():
                if layer is not None:
                    # max of the log stack = log of the max; total's max bounds its sea/land parts
                    top = _conc_display(np.array([st["stats"][f"{key.split('_')[0]}_max"]]))
                    layer.contrast_limits_range = _concentration_full_range(top)
                    layer.contrast_limits = _concentration_contrast_limits(top)

        startup_job = None
        if not lazy:
            _add_layers(vertices, faces, sea_mask, edge_cropped, args.conc_period)
            if water_stack is not None:
                _install(water_stack, sediment_stack, total_mass_stack, period_centers, t_edges, stats)
                _set_limits()
            else:
                # main() starts it once the window is up
                startup_job = {"cache_path": cache_path}

        def update_concentration(t_index=None):
            """Values of the shown period, in the visible layers only (a hidden one catches up
            when it is shown)"""
            if t_index is None:
                t_index = st.get("t_index", 0)
            st["t_index"] = t_index
            if "period_idx" not in st or all(layer is None for layer in layers.values()):
                return
            p = int(st["period_idx"][t_index])
            with contextlib.ExitStack() as stack:
                for layer in layers.values():
                    if layer is not None and hasattr(layer.events, "data"):
                        stack.enter_context(layer.events.data.blocker())
                for key, layer in layers.items():
                    if layer is None:
                        continue
                    if id(layer) not in watched:
                        watched.add(id(layer))
                        layer.events.visible.connect(lambda event=None: update_concentration())
                    if layer.visible and shown.get(key) != p:
                        if st.get("ready") is not None and not st["ready"][p]:
                            # not computed yet: empty until it is
                            values = np.full(int(st["keep"].sum()), np.nan)
                        else:
                            values = _conc_display(np.asarray(_period_values(key, p))[st["keep"]])
                        _set_values(layer, values)
                        shown[key] = p
            for entry in list(kept):
                ks = entry["st"]
                p = int(ks["period_idx"][t_index])
                for key, layer in list(entry["layers"].items()):
                    if layer not in viewer.layers:  # deleted from the layer list
                        del entry["layers"][key]
                    elif layer.visible and entry["shown"].get(key) != p:
                        if ks.get("ready") is not None and not ks["ready"][p]:
                            values = np.full(int(ks["keep"].sum()), np.nan)
                        else:
                            values = _conc_display(np.asarray(_period_values(key, p, ks))[ks["keep"]])
                        _set_values(layer, values, ks.get("kept_mesh"))
                        entry["shown"][key] = p
                if not entry["layers"]:
                    kept.remove(entry)

        def _set_values(layer, values, mesh=None):
            """the cells' values, the empty ones (NaN) left out of the mesh: drawn transparent in 2D,
            but black in 3D (napari's lighting)"""
            mesh = st.get("kept_mesh") if mesh is None else mesh
            if mesh is None or len(mesh[0]) != 4 * len(values):
                layer.vertex_values = np.repeat(values, 4)
                return
            v, f = mesh
            filled = np.isfinite(values)
            f = f if filled.all() else f[filled[f[:, 0] // 4]]
            if len(f) == len(layer.faces) and np.array_equal(f, layer.faces):
                layer.vertex_values = np.repeat(values, 4)
            else:
                layer.data = (v, f, np.repeat(values, 4))

        def _particle_filter(settings):
            """(row_mask, (var, lo, hi)) of the filters shown now when settings asks for only the
            filtered particles, else None; plus a key and a description of it"""
            get = getattr(update_concentration, "particle_filter", None)
            if not settings.get("only_filtered") or get is None:
                return None, None, ""
            row_mask, var_filter = get()
            if row_mask is None and var_filter is None:
                return None, None, ""
            key = [hashlib.sha1(np.packbits(row_mask).tobytes()).hexdigest()[:12] if row_mask is not None
                   else None, [[var, text] for var, _items, text in var_filter] if var_filter is not None else None]
            text = []
            if row_mask is not None:
                text.append(f"start/target filter: {int(row_mask.sum()):,} of {len(row_mask):,} particles")
            if var_filter is not None:
                text.extend(f"{var}: {t}" for var, _items, t in var_filter)
            return (row_mask, var_filter), key, "; ".join(text)

        def cache_path_for(settings, filter_key=None):
            if settings.get("cache_path"):
                return settings["cache_path"]
            return viewer_io.concentration_cache_path(args.input, "mesh", cache_params_for(settings, filter_key))

        def cache_params_for(settings, filter_key=None):
            params = dict(cache_params, mode=settings["mode"], grid=settings["grid"],
                          res_km=settings["res_km"], grid_file=settings["grid_file"])
            if filter_key is not None:
                params["particle_filter"] = filter_key
            params.pop("coastline", None)
            params.pop("auto_grid", None)
            if settings["grid"] == "auto":
                params["auto_grid"] = 2
            if settings.get("coastline", "gshhg") != "gshhg" and settings["grid"] in ("auto", "latlon"):
                params["coastline"] = settings["coastline"]  # only the auto grid's land uses it
            if settings["depth_range"] is not None:
                params.update(zlevels=None, surface_only=False, depth_range=list(settings["depth_range"]),
                              species=[bool(x) for x in settings["species_mask"]])
            params["bounds"] = _grid_bounds(settings["grid"], params)
            return params

        def compute(settings, progress=None, check=None, partial=None, t_index=None):
            """New stacks for settings (mode, grid, res_km, depth_range,
            species_mask), from the cache when there; safe off the GUI thread.
            The stacks are written next to the cache and memory-mapped."""
            particle_filter, filter_key, filter_text = _particle_filter(settings)
            settings["filter_text"] = filter_text
            if filter_text:
                log(f"concentration panel: only the filtered particles ({filter_text})")
            grid_bounds = cache_params_for(settings, filter_key)["bounds"]
            path = cache_path_for(settings, filter_key)
            cached = viewer_io.load_concentration_cache(path, args.input)
            if cached is None and filter_key is None and not settings.get("cache_path"):
                whole_path, cached = _whole_file_cache(args, cache_params_for(settings))
                path = whole_path or path
            if cached is not None and cached.get("stacks_on_disk"):
                log(f"concentration panel: from cache {path}")
                out = tuple(cached[k] for k in ("vertices", "faces", "water_stack", "sediment_stack",
                                                 "total_mass_stack", "sea_mask", "edge_cropped",
                                                 "period_centers", "t_edges"))
                return {"out": out, "stats": _stack_stats(cached), "cache_path": path, "cached": True,
                        "keep": _visited_cells(out[4]), "particle_filter": particle_filter, "bounds": grid_bounds}
            missing = [v for v in ("z", "mass", "specie") if v not in frames.extra]
            advice = viewer_io.load_memory_advice(
                len(missing) * 4 * frames.n_slots, **_load_steps(ds, getattr(args, "every", 1)),
                what=" and ".join(missing))
            if advice:
                raise MemoryError(advice + " (restart the viewer with them)")
            started = time.time()
            for i, var in enumerate(("z", "mass", "specie")):
                if progress is not None:
                    progress(0.1 * i / 3, f"loading {var}")
                frames.ensure_loaded(var)
            loading = time.time() - started
            stats = {}
            mass = frames.extra["mass"]
            if particle_filter is not None:
                row_mask, var_filter = particle_filter
                if var_filter is not None:
                    for var, _items, _text in var_filter:
                        frames.ensure_loaded(var)
                    var_filter = [(frames.extra[var], items) for var, items, _text in var_filter]
                mass = viewer_io.FilteredColumns(mass, row_mask, var_filter)
            out = viewer_io.build_concentration_mesh_stack_in_process(
                frames.lon, frames.lat, frames.extra["z"], mass, frames.extra["specie"],
                frames.time, viewer_io.species_names(ds),
                period="step" if settings["mode"] == "instantaneous" else settings["mode"],
                bounds=grid_bounds, edge_crop_cells=args.edge_crop_cells, grid=settings["grid"],
                cell_assign=args.cell_assign, res_m=settings["res_km"] * 1000 if settings["res_km"] else None,
                source=settings["grid_file"], depth_range=settings["depth_range"],
                species_mask=settings["species_mask"],
                zlevels=args.zlevels if settings["depth_range"] is None else None,
                surface_only=args.surface_only if settings["depth_range"] is None else False,
                progress=(None if progress is None else lambda f, text: progress(0.1 + 0.9 * f, text)),
                check=(None if check is None else lambda *a: check(*a, os.path.dirname(path))),
                out_path=path, stats=stats,
                first_time=None if t_index is None else frames.time[t_index],
                on_batch=(None if partial is None else lambda out, so_far, visited, ready: partial(
                    {"out": out, "stats": so_far, "keep": visited.copy(), "ready": ready.copy()})),
            )
            timing = {"loading z, mass, specie": loading, **stats.pop("timing", {})}
            log(f"concentration panel: time per step ({viewer_io.CORES} cores, "
                f"{100 * stats.pop('filled_slots', 1.0):.0f}% of the slots hold a particle): "
                + ", ".join(f"{k} {v:.1f} s" for k, v in timing.items()))
            return {"out": out, "stats": stats, "cache_path": path, "cached": False, "keep": _visited_cells(out[4]),
                    "particle_filter": particle_filter, "bounds": grid_bounds}

        def apply(result, settings, t_index):
            """Swap in compute()'s result (GUI thread); a result with "ready" is a partial one:
            only those periods are shown, the others stay empty until the next"""
            vertices, faces, water, sediment, total, sea_mask, edge_cropped, centers, edges = result["out"]
            grid_key = (settings["grid"], settings["res_km"], result.get("bounds"))
            new_grid = grid_key != (st["grid"], st["res_km"], st.get("bounds"))
            if new_grid and "water" in st and any(layer is not None for layer in layers.values()):
                # keep this grid's layers and maps, hidden; a grid kept before gets its layers back
                kept.append({"grid": (st["grid"], st["res_km"], st.get("bounds")), "shown": {},
                             "layers": {k: layer for k, layer in layers.items() if layer is not None},
                             "st": {k: st[k] for k in ("water", "sediment", "total", "period_idx", "keep",
                                                       "kept_mesh", "real_sea", "real_land", "ready", "stats")
                                    if k in st}})
                for k in layers:
                    if layers[k] is not None:
                        layers[k].visible = False
                    layers[k] = None
                back = next((e for e in kept if e["grid"] == grid_key), None)
                if back is not None:
                    kept.remove(back)
                    layers.update(back["layers"])
                    st["restored"] = list(back["layers"].values())  # shown once its maps are in
            if "water" in st and (new_grid or len(sea_mask) != st["n_cells"]):
                _add_layers(vertices, faces, sea_mask, edge_cropped, settings["mode"], settings)
            if new_grid:
                st["grid"], st["res_km"], st["bounds"] = settings["grid"], settings["res_km"], result.get("bounds")
                args.grid, args.conc_res_km, args.grid_file = settings["grid"], settings["res_km"], settings["grid_file"]
                viewer_io.set_cell_grid(args.grid, res_m=args.conc_res_km * 1000 if args.conc_res_km else None,
                                        source=args.grid_file, lon=frames.lon, lat=frames.lat, bounds=st["bounds"])
            if "water" not in st:
                _add_layers(vertices, faces, sea_mask, edge_cropped, settings["mode"], settings)
            _install(water, sediment, total, centers, edges, result["stats"], keep=result.get("keep"))
            for layer in st.pop("restored", []):
                layer.visible = True
            # the maps chosen (water, sediment, total) and their species: a layer made for each one now
            # wanted, one not wanted hidden (no layer for an empty map); set when the choice changes, so a
            # layer hidden by hand stays hidden
            before = st.get("settings") or {}
            choice = lambda x: ([bool(v) for v in x["species_mask"]] if x.get("species_mask") is not None else None,
                                x.get("maps"))
            if not before or choice(before) != choice(settings):
                for key, wanted, suffix, cmap, gamma in layer_specs:
                    if key not in ("water", "sediment", "total"):
                        continue
                    if layers[key] is None and _wanted(key, wanted, settings) and st.get("kept_mesh") is not None:
                        layers[key] = _new_layer(key, suffix, cmap, gamma, st["kept_mesh"], settings["mode"])
                        shown.pop(key, None)
                    elif layers[key] is not None:
                        layers[key].visible = _wanted(key, True, settings)
            st["ready"] = result.get("ready")
            st["settings"] = settings
            st["particle_filter"] = result.get("particle_filter")
            _set_limits()
            st["mode"] = settings["mode"]
            if st["ready"] is not None:
                for key, wanted, suffix, _, _ in layer_specs:
                    if layers[key] is not None:
                        layers[key].name = conc_layer_name(suffix, settings["grid"], settings["mode"],
                                                           _res_km(settings), label)
                shown.clear()
                update_concentration(t_index)
                return
            if not result["cached"]:
                # the stacks are already in their .npy files; this completes the cache
                viewer_io.save_concentration_cache(
                    result["cache_path"], vertices=vertices, faces=faces, sea_mask=sea_mask,
                    edge_cropped=edge_cropped, period_centers=centers, t_edges=edges, stacks_on_disk=True,
                    **{k: np.float64(v) for k, v in result["stats"].items()},
                )
                log(f"Cached {settings['mode']} concentration mesh to {result['cache_path']}")
            for key, wanted, suffix, _, _ in layer_specs:
                if layers[key] is not None:
                    layers[key].name = conc_layer_name(suffix, settings["grid"], settings["mode"],
                                                       _res_km(settings), label)
            shown.clear()
            update_concentration(t_index)

        def rescale():
            """Redraw with the current CONC_SCALE"""
            for key, _wanted, _suffix, _cmap, gamma in layer_specs:
                for group in (layers, *(e["layers"] for e in kept)):
                    if group.get(key) is not None:
                        group[key].gamma = _conc_gamma(gamma)
            for entry in kept:
                if "stats" in entry["st"]:
                    _set_limits(entry["layers"], entry["st"])
                entry["shown"].clear()
            if "stats" in st:
                _set_limits()
                shown.clear()
                update_concentration()

        def export(path, progress=None, full=False):
            """Write the maps to path: .nc all computed periods, .csv the shown one; full: the .nc on
            the whole grid, else cut to the cells with particles. Returns a status text. Safe off the GUI thread."""
            if "water" not in st:
                return "Nothing to export yet: Compute first."
            settings = st.get("settings") or {"mode": args.conc_period, "grid": args.grid, "depth_range": None}
            species = viewer_io.species_names(ds)
            mask = settings.get("species_mask")
            mask = [True] * len(species) if mask is None else list(mask)
            depth = settings.get("depth_range")
            depth_text = (f"{depth[0]:g} m to " + ("the seafloor" if depth[1] is None else f"{depth[1]:g} m")
                          if depth is not None else f"zlevels {args.zlevels}"
                          + (", the surface band" if args.surface_only else ""))
            attrs = {"title": "Concentration maps from alibi", "source": str(args.input),
                     "grid": settings["grid"] + (f" ({settings.get('grid_file') or args.grid_file})"
                                                 if settings["grid"] == "model" else ""),
                     "averaging": settings["mode"], "depth": depth_text,
                     "species": ", ".join(n for n, on in zip(species, mask) if on),
                     "particles_loaded": f"1 in {int(ds.attrs.get('odv_every', 1))}",
                     "particle_filter": settings.get("filter_text") or "none: all particles",
                     "history": time.strftime("%Y-%m-%d %H:%M") + " exported by alibi"}
            stacks = {"water_concentration": (st["water"], WATER_CONCENTRATION_UNITS, "water concentration")}
            if any(n.lower().startswith("sed") for n in species):
                stacks["sediment_concentration"] = (st["sediment"], SEDIMENT_CONCENTRATION_UNITS,
                                                    "sediment concentration")
            stacks["total_mass"] = (st["total"], f"{viewer_io.particle_weight(ds)[2]}/m2",
                                    f"{viewer_io.weight_name(ds)} per area, all depths and species")
            ready = st.get("ready")
            edges = np.asarray(st["t_edges"]).astype("datetime64[s]")
            if str(path).lower().endswith(".csv"):
                p = int(st["period_idx"][st.get("t_index", 0)])
                if ready is not None and not ready[p]:
                    return "The shown period is not computed yet."
                n = viewer_io.export_concentration_csv(
                    path, st["geo_vertices"], {k: v[0][p] for k, v in stacks.items()},
                    [f"{k}: {v}" for k, v in attrs.items()]
                    + [f"period: {edges[p]} to {edges[p + 1]}"]
                    + [f"{k}: {v[1]}" for k, v in stacks.items()])
                log(f"concentration export: {n} cells of period {p} to {path}")
                return f"Wrote {n:,} cells of {edges[p]} to {os.path.basename(path)}."
            periods = np.arange(len(edges) - 1) if ready is None else np.nonzero(ready)[0]
            res_km = settings.get("res_km", args.conc_res_km)
            grid_args = dict(edge_crop_cells=args.edge_crop_cells, grid=settings["grid"],
                             res_m=res_km * 1000 if res_km else None,
                             source=settings.get("grid_file") or args.grid_file)
            geo, _ = viewer_io.stack_mesh_geometry(frames.lon, frames.lat, bounds=st.get("bounds"), **grid_args)
            keep = st["keep"]
            if geo["n_quads"] != len(keep):
                log(f"concentration export: grid rebuilt with {geo['n_quads']} cells, the maps have "
                    f"{len(keep)}; writing per cell")
                geo = {"vertices": st["geo_vertices"], "sea_mask": np.ones(len(keep), dtype=bool)}
            elif full:
                keep = None
                if st.get("bounds") is not None and settings["grid"] in viewer_io.CROP_GRIDS:
                    full_geo, _ = viewer_io.stack_mesh_geometry(frames.lon, frames.lat, bounds=None, **grid_args)
                    stacks = {k: (viewer_io.FullGridStack(v[0], geo, full_geo), *v[1:]) for k, v in stacks.items()}
                    geo = full_geo
                attrs["extent"] = "the whole grid"
            shape = viewer_io.export_concentration_netcdf(path, geo, stacks, st["t_edges"],
                                                          periods, attrs=attrs, progress=progress, keep=keep)
            log(f"concentration export: {len(periods)} periods, shape {shape} to {path}")
            note = "" if ready is None else f" (of {len(ready)}: the rest is still being computed)"
            return (f"Wrote {len(periods)} periods{note}, "
                    + (f"{shape[0]} x {shape[1]} cells" if len(shape) == 2 else f"{shape[0]:,} cells")
                    + f", to {os.path.basename(path)}.")

        update_concentration.compute = compute
        update_concentration.apply = apply
        update_concentration.export = export
        update_concentration.rescale = rescale
        update_concentration.layers = layers
        update_concentration.kept = kept
        update_concentration.startup = startup_job

        if not getattr(args, "extra_grid", False):
            viewer_io.set_cell_grid(args.grid, res_m=args.conc_res_km * 1000 if args.conc_res_km else None,
                                    source=args.grid_file, lon=frames.lon, lat=frames.lat, bounds=st["bounds"])

        def get_time_window(t_index):
            if "period_idx" not in st:
                return None
            p = int(st["period_idx"][t_index])
            t_edges = st["t_edges"]
            # the last period also holds its end time (period_edges)
            end = t_edges[p + 1] + np.timedelta64(1, "ns") if p == len(t_edges) - 2 else t_edges[p + 1]
            return t_edges[p], end

        def get_cell_value(cell_index, t_index):
            # Real (non-log) concentration, units WATER/SEDIMENT_CONCENTRATION_UNITS
            if "period_idx" not in st:
                return None, None
            p = int(st["period_idx"][t_index])
            return float(st["water"][p][cell_index]), float(st["sediment"][p][cell_index])

        def set_cell_highlight(cell_index, label=""):
            highlight[0](cell_index, label)

        update_concentration.get_cell_value = get_cell_value
        update_concentration.shown_filter = lambda: st.get("particle_filter")  # (row_mask, var_filter) or None
        update_concentration.shown_settings = lambda: st.get("settings")  # None until a map is made
        return (update_concentration, get_time_window, set_cell_highlight, layers["water"],
                layers["sediment"], get_cell_value, layers["total"],
                layers["total_sea"], layers["total_land"])

    # instantaneous
    name_species = viewer_io.species_names(ds)
    first_water, first_sediment, vertices, faces = viewer_io.instantaneous_concentration_mesh_frame(
        frames.lon[:, 0], frames.lat[:, 0], frames.extra["mass"][:, 0], frames.extra["specie"][:, 0],
        name_species, z_frame=(frames.extra["z"][:, 0] if "z" in frames.extra else None),
        zlevels=args.zlevels, surface_only=args.surface_only, bounds=bounds,
        edge_crop_cells=args.edge_crop_cells,
    )
    mesh_vertices = np.column_stack(to_display_xy(vertices[:, 1], vertices[:, 0], projection))
    water_layer = None
    if args.show_water_concentration:
        water_layer = viewer.add_surface(
            (mesh_vertices, faces, np.repeat(_conc_display(first_water), 4)),
            name=conc_layer_name("water concentration", args.grid, "instantaneous", args.conc_res_km),
            colormap=WATER_COLORMAP, gamma=_conc_gamma(CONCENTRATION_GAMMA), opacity=CONCENTRATION_OPACITY,
            contrast_limits=_concentration_contrast_limits(_conc_display(first_water)),
        )
        # add_surface() has no contrast_limits_range= constructor kwarg
        # (see the mesh-stack branch's own comment above, same TypeError) --
        # post-construction attribute instead.
        water_layer.contrast_limits_range = _concentration_full_range(_conc_display(first_water))
    sediment_layer = None
    if args.show_sediment_concentration:
        sediment_layer = viewer.add_surface(
            (mesh_vertices, faces, np.repeat(_conc_display(first_sediment), 4)),
            name=conc_layer_name("sediment concentration", args.grid, "instantaneous", args.conc_res_km),
            colormap=SEDIMENT_COLORMAP, gamma=_conc_gamma(CONCENTRATION_GAMMA), opacity=CONCENTRATION_OPACITY,
            contrast_limits=_concentration_contrast_limits(_conc_display(first_sediment)),
        )
        sediment_layer.contrast_limits_range = _concentration_full_range(_conc_display(first_sediment))

    def update_concentration(t_index):
        if water_layer is None and sediment_layer is None:
            return
        z_col = frames.extra["z"][:, t_index] if "z" in frames.extra else None
        water, sediment, _, _ = viewer_io.instantaneous_concentration_mesh_frame(
            frames.lon[:, t_index], frames.lat[:, t_index],
            frames.extra["mass"][:, t_index], frames.extra["specie"][:, t_index],
            name_species, z_frame=z_col, zlevels=args.zlevels,
            surface_only=args.surface_only, bounds=bounds, edge_crop_cells=args.edge_crop_cells,
        )
        if water_layer is not None:
            water_log = _conc_display(water)
            water_layer.vertex_values = np.repeat(water_log, 4)
            _expand_contrast_range(water_layer, water_log)
        if sediment_layer is not None:
            sediment_log = _conc_display(sediment)
            sediment_layer.vertex_values = np.repeat(sediment_log, 4)
            _expand_contrast_range(sediment_layer, sediment_log)

    def get_time_window(t_index):
        # No period-averaging in instantaneous mode -- a near-instant
        # window (this exact output timestamp, +1s) matching
        # rank_particles_for_cell's half-open [t_start, t_end) convention,
        # not a real period bin.
        t = frames.time[t_index]
        return t, t + np.timedelta64(1, "s")

    def get_cell_value(cell_index, t_index):
        # No cached stack in instantaneous mode -- recompute this one
        # frame fresh, same cost as update_concentration's own per-frame
        # recompute above (well within interactive budget).
        z_col = frames.extra["z"][:, t_index] if "z" in frames.extra else None
        water, sediment, _, _ = viewer_io.instantaneous_concentration_mesh_frame(
            frames.lon[:, t_index], frames.lat[:, t_index],
            frames.extra["mass"][:, t_index], frames.extra["specie"][:, t_index],
            name_species, z_frame=z_col, zlevels=args.zlevels,
            surface_only=args.surface_only, bounds=bounds, edge_crop_cells=args.edge_crop_cells,
        )
        return float(water[cell_index]), float(sediment[cell_index])

    set_cell_highlight = _make_cell_highlight_layer(viewer, vertices, projection)
    # --show-total-mass not implemented for instantaneous mode (see its
    # own --help text) -- always None here.
    return (update_concentration, get_time_window, set_cell_highlight, water_layer,
            sediment_layer, get_cell_value, None, None, None)


def _seafloor_mesh(depth, row, col, faces, m_per_unit):
    """Surface data of a seafloor (depth 0 on land), its land 2 m down: the land layers at sea level are
    drawn over it, and where their coast differs from the model's the gap is shallow sea, not a hole"""
    z = np.where(depth == 0, 2.0, depth)
    return (np.column_stack([-z / m_per_unit, row, col]), faces, depth)


# 3D: Norkyst cells of a seafloor mesh (coarse or detail), ~5 points each (a sea cell 3 x 3 quads, a land cell
# 2 triangles): ~2 M points, as many as a GL scene safely takes here
SEAFLOOR_CELLS_3D = 400_000
def _skirt(depth, row, col, faces, i, j, coarse_index, coarse_depth):
    """a seafloor detail's mesh with a wall along its outer edge, down (or up) to the coarse seafloor's depth
    there (coarse_index's (step, i, j) and depths, a grid of rho points): no slit between the two, where one
    is under the land and the other not"""
    from scipy.interpolate import RegularGridInterpolator
    _step, c_i, c_j = coarse_index
    iu, ju = np.unique(c_i), np.unique(c_j)
    coarse_at = RegularGridInterpolator((iu, ju), np.asarray(coarse_depth, dtype=np.float64).reshape(len(iu), len(ju)),
                                        bounds_error=False, fill_value=None)
    edges = viewer_io.open_edges(faces)
    rim = np.isclose(i, i.min()) | np.isclose(i, i.max()) | np.isclose(j, j.min()) | np.isclose(j, j.max())
    edges = edges[rim[edges].all(axis=1)]
    if not len(edges):
        return depth, row, col, faces
    ends = np.unique(edges)
    low = len(depth) + np.searchsorted(ends, edges)  # each end's copy at the coarse depth
    wall = np.concatenate([np.column_stack([edges[:, 0], edges[:, 1], low[:, 1]]),
                           np.column_stack([edges[:, 0], low[:, 1], low[:, 0]])])
    return (np.concatenate([depth, coarse_at(np.column_stack([i[ends], j[ends]])).astype(depth.dtype)]),
            np.concatenate([row, row[ends]]), np.concatenate([col, col[ends]]),
            np.concatenate([faces, wall]).astype(faces.dtype))


DETAIL_CELLS_3D = 120_000  # 3D: a seafloor detail's cells (the grid rectangle around the view and a margin): ~600 k points, ~0.3 s
# 3D: the 800 m seafloor by itself once the view is at most ~95 x 95 km (its grid rectangle up to ~2x: Norkyst's
# grid is turned)
AUTO_DETAIL_CELLS = 30_000


def _land_skirt(height, row, col, faces, coast_m=1.5, slope=None):
    """a land relief mesh with a wall from its open edges inland (both ends higher than coast_m: not the
    coast) down to sea level: no gap to see through where it meets another land mesh (the box's edge).
    slope (bool per point): such edges with both ends there lowered to 1 m instead, as at the coast: the
    relief slopes down to the flat land squares around it (a wall there shaded black)"""
    edges = viewer_io.open_edges(faces)
    edges = edges[(np.asarray(height)[edges] > coast_m).all(axis=1)]
    if slope is not None:
        down = slope[edges].all(axis=1)
        height = np.array(height, copy=True)
        height[np.unique(edges[down])] = 1.0
        edges = edges[~down]
    if not len(edges):
        return height, row, col, faces
    ends = np.unique(edges)
    low = len(height) + np.searchsorted(ends, edges)  # each end's copy at sea level
    wall = np.concatenate([np.column_stack([edges[:, 0], edges[:, 1], low[:, 1]]),
                           np.column_stack([edges[:, 0], low[:, 1], low[:, 0]])])
    return (np.concatenate([height, np.zeros(len(ends), dtype=np.asarray(height).dtype)]),
            np.concatenate([row, row[ends]]), np.concatenate([col, col[ends]]),
            np.concatenate([faces, wall]).astype(faces.dtype))
DEFAULT_EXAGGERATION_3D = 30.0
DEMO_EXAGGERATION_3D = 10.0  # --demo: deep water, the sinking shows at 10


def _seafloor_tiles(mesh, index, n=4):
    """a seafloor mesh on a grid of rho points (index: (step, i, j)) in n x n tiles: [(its points' indices
    in the mesh, (vertices, faces, values))], each triangle in one (drawn twice at the seams, the copies
    flickered)"""
    verts, faces, values = mesh
    _step, i, _j = index
    nx = len(i) // len(np.unique(i))
    vr, vc = np.divmod(faces[:, 0], nx)  # a triangle's first point: its cell's top left (build_seafloor_surface)
    rb = np.linspace(0, vr.max() + 1, n + 1).astype(int)
    cb = np.linspace(0, vc.max() + 1, n + 1).astype(int)
    out = []
    for a in range(n):
        for b in range(n):
            keep = (vr >= rb[a]) & (vr < rb[a + 1]) & (vc >= cb[b]) & (vc < cb[b + 1])
            if not keep.any():
                continue
            used, local = np.unique(faces[keep], return_inverse=True)
            out.append((used, (verts[used], local.reshape(-1, 3).astype(np.int32), values[used])))
    return out
TRANSECT_MIN_S = 0.25  # the transect plot redrawn at most 4 times a second while playing

# the 3D seafloor: light to a middle blue to deep navy, gamma < 1 so the shelf's few hundred metres get
# more of the colours than the deep ocean's thousands
SEA_DEPTH_COLORS = [[0.85, 0.93, 0.98, 1.0], [0.25, 0.55, 0.78, 1.0], [0.03, 0.12, 0.33, 1.0]]
SEA_DEPTH_GAMMA = 0.4
PARTICLES_THROUGH_OPACITY = 0.35  # 3D: the part of a particle the seafloor covers, this faint
PATH_2D_RGBA = [0.80, 0.72, 1.0, 0.5]  # trajectories on the map: light lavender, apart from the yellow particles
PATH_3D_RGB = (0.55, 0.0, 0.05)  # trajectories in 3D: dark red, seen on the light shelf and the deep blue
DEPTH_TINT_RGB = np.array([0.03, 0.15, 0.40])  # deep blue: particles and trajectories fade towards it with depth


def depth_tint_depth(z) -> float:
    """the depth (m, positive) most particles stay above (95th percentile, from about 5 million values):
    fully tinted from there"""
    values = viewer_io.flat_values(z)
    sample = values[::max(1, values.size // 5_000_000)]
    return max(float(np.nanpercentile(-sample, 95)), 1.0) if np.isfinite(sample).any() else 1.0


def depth_tinted(rgba, z, tint_depth) -> np.ndarray:
    """rgba (one colour or one per item) towards DEPTH_TINT_RGB with depth: z m (negative down), 3/4 of the
    way at tint_depth and below"""
    out = np.array(np.broadcast_to(np.asarray(rgba, dtype=float), (len(z), 4)))
    f = 0.75 * np.clip(np.nan_to_num(-np.asarray(z, dtype=float)) / tint_depth, 0.0, 1.0)[:, None]
    out[:, :3] = out[:, :3] * (1 - f) + DEPTH_TINT_RGB * f
    return out


def coarse_land_deg(args) -> float:
    """--coarse-land, else the config's [land] coarse_around_deg"""
    return float(args.coarse_land if getattr(args, "coarse_land", None) is not None
                 else alibi_config.settings()["land"]["coarse_around_deg"])


LAND_3D_COLORS = [[0.74, 0.62, 0.38, 1.0], [0.56, 0.40, 0.22, 1.0], [0.34, 0.22, 0.11, 1.0]]  # tan to dark brown


def meshes_3d(args, land_bounds, land):
    """_meshes_3d, kept in viewer_io.GRID_CACHE_DIR per box, land and coarse land (~11 s to make)"""
    parts = [[round(float(x), 6) for x in land_bounds], land, LAND_BOUNDS_MARGIN_DEG, coarse_land_deg(args),
             viewer_io.COASTLINE if land == "gshhg" else None, 8]
    key = hashlib.sha1(json.dumps(parts).encode()).hexdigest()[:16]
    # pickled: index is (step, i, j); written and read by alibi only, in the user's own cache folder
    path = os.path.join(viewer_io.GRID_CACHE_DIR, f"meshes_3d_{key}.pkl")
    import pickle
    try:
        with open(path, "rb") as f:
            out = pickle.load(f)
        log(f"3D: meshes from the cache {path}")
        return out
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError):
        pass
    out = _meshes_3d(args, land_bounds, land)
    if not {"sea", "relief"} <= set(out):  # a part failed (e.g. a download): made again next time
        return out
    try:
        os.makedirs(viewer_io.GRID_CACHE_DIR, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except (OSError, pickle.PicklingError) as err:
        log(f"3D: meshes not cached ({err})")
    return out


def _meshes_3d(args, land_bounds, land):
    """the 3D view's meshes in lon/lat (no napari, no projection: safe off the GUI thread, which only adds
    the layers): {"sea": (lon, lat, depth, faces, Norkyst index or None), "sea_grid", "topaz_sea",
    "relief", "sea_around", "relief_around": (lon, lat, values, faces)}, None where not made"""
    out = {}
    with viewer_io._NETCDF_LOCK:  # netCDF/HDF5 is not thread-safe: other threads read files too
        try:
            lon, lat, depth, faces, index, land_faces = viewer_io.build_seafloor_surface(
                land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG, with_index=True, with_land_faces=True)
            out["sea_grid"] = (lon, lat, depth, faces, land_faces, index)
            # drawn with the cells' corners: the seafloor meets the land squares (no cones under small islands)
            lon, lat, depth, _, index = viewer_io.build_seafloor_surface(
                land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG, max_vertices=SEAFLOOR_CELLS_3D, with_index=True)
            if index[0] == 1:
                lon, lat, depth, faces, index = viewer_io.seafloor_coast_mesh(lon, lat, depth, index)
            else:
                # coarser than the land squares: a smooth surface through every few rho points, at 0 only where
                # all the 800 m cells around are land (its slopes under the land squares, no light strips where
                # their coast differs); other land points at the nearest sea's depth (islets of less than a
                # coarse cell float)
                lon, lat, depth, faces, land_faces, index = out["sea_grid"]
                near_sea = np.zeros(len(depth), dtype=bool)
                near_sea[faces[~land_faces].ravel()] = True
                depth = viewer_io.sea_depth_under_land(depth, index, keep=~near_sea)
            faces = clip_faces(lat, lon, faces, land_bounds, LAND_BOUNDS_MARGIN_DEG)  # as the land
            out["sea"] = (lon, lat, depth, faces, index)
            log(f"3D: seafloor of {len(lon)} points, {len(faces)} faces")
        except (Exception, SystemExit) as err:  # SystemExit: off the Norkyst grid
            log(f"3D: no Norkyst seafloor ({err})")
            try:  # elsewhere ETOPO1's (the land relief's data)
                lon, lat, depth, faces = viewer_io.build_etopo_seafloor(land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG)
                out["sea"] = (lon, lat, depth, faces, None)
                log(f"3D: ETOPO1 seafloor of {len(lon)} points, {len(faces)} faces")
            except Exception as err:
                log(f"3D: no seafloor ({err})")
        try:
            try:
                outer_grid = viewer_io._load_topaz_grid()
            except (Exception, SystemExit) as err:
                outer_grid = None
                log(f"3D: no TOPAZ grid beyond Norkyst ({err})")
            lon, lat, height, faces, outer_sea = viewer_io.build_land_relief(
                land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG, sea_grid=out.get("sea_grid"), outer_grid=outer_grid,
                coast=viewer_io.roaring_landmask() if land == "gshhg" else None)
            out["relief"] = (lon, lat, height, clip_faces(lat, lon, faces, land_bounds, LAND_BOUNDS_MARGIN_DEG))
            log(f"3D: land relief of {len(out['relief'][3])} faces")
            if outer_sea is not None:
                o_faces = clip_faces(outer_sea[1], outer_sea[0], outer_sea[3], land_bounds, LAND_BOUNDS_MARGIN_DEG)
                if len(o_faces):
                    out["topaz_sea"] = (*outer_sea[:3], o_faces)
                    log(f"3D: TOPAZ seafloor of {len(o_faces)} faces beyond Norkyst")
        except (Exception, SystemExit) as err:  # SystemExit: off the Norkyst grid
            log(f"3D: no land relief ({err})")
        # beyond the box, under the coarse land around (its box or circle): ETOPO1's seafloor and the land
        # relief on, coarser (the relief within GSHHG's land), up to the box: triangles with a corner outside it
        around = min(coarse_land_deg(args), 60.0)
        around_lat = around / 2 if around < viewer_io.COARSE_LAND_CIRCLE_FROM_DEG else around  # as the coarse land
        if around <= 0:
            return out
        lat_min, lat_max, lon_min, lon_max = land_bounds
        m = LAND_BOUNDS_MARGIN_DEG
        outer = (max(lat_min - around_lat, -89.0), min(lat_max + around_lat, 89.0),
                 max(lon_min - around, -180.0), min(lon_max + around, 180.0))

        def around_faces(lon, lat, faces):
            within = (lat >= outer[0]) & (lat <= outer[1]) & (lon >= outer[2]) & (lon <= outer[3])
            if around_lat == around:  # a circle around the centre (great-circle distance)
                lat_c, lon_c = np.radians(0.5 * (lat_min + lat_max)), np.radians(0.5 * (lon_min + lon_max))
                cos_d = (np.sin(lat_c) * np.sin(np.radians(lat))
                         + np.cos(lat_c) * np.cos(np.radians(lat)) * np.cos(np.radians(lon) - lon_c))
                within &= cos_d >= np.cos(np.radians(around))
            inside = (lat >= lat_min - m) & (lat <= lat_max + m) & (lon >= lon_min - m) & (lon <= lon_max + m)
            return faces[within[faces].all(axis=1) & ~inside[faces].all(axis=1)]
        if "sea" in out:
            try:
                # everywhere: also under the land, which has holes where GSHHG has lakes
                lon, lat, depth, faces = viewer_io.build_etopo_seafloor(outer, max_vertices=200_000, everywhere=True)
                out["sea_around"] = (lon, lat, depth, around_faces(lon, lat, faces))
                log(f"3D: ETOPO1 seafloor of {len(out['sea_around'][3])} faces around")
            except Exception as err:
                log(f"3D: no seafloor around ({err})")
        if "relief" in out:
            try:
                lon, lat, height, faces, _ = viewer_io.build_land_relief(
                    outer, step_deg=0.1, coast=viewer_io.roaring_landmask(), cache_as=viewer_io.COASTLINE)
                out["relief_around"] = (lon, lat, height, around_faces(lon, lat, faces))
                log(f"3D: land relief of {len(out['relief_around'][3])} faces around")
            except Exception as err:
                log(f"3D: no land relief around ({err})")
    return out


def _setup_3d(viewer, args, frames, projection, land_bounds, points_layer, get_current_rows,
              get_current_t_index, fixed_pixel_size, add_dock, redraw, land="norkyst", view=None,
              on_switched=None, particles_wanted=lambda: True, depth_tint=None, meshes=None, hidden_vectors=None,
              selected_marker=None, get_selected_rows=lambda: (), starts=(), start_depth=None, active=lambda: True):
    """--3d: a "particles 3D" Points layer (depth, row, col) and a "seafloor" Surface, in the viewer
    only while napari shows 3D (the 2D particles layer is hidden then), the depth axis scaled by the
    exaggeration set in a "3D" panel. Returns update(t_index), called after each frame update.
    view: the 2D (centre, zoom) to show again, when built after napari has already switched to 3D.
    active(): this is the 3D view napari's 3D shows (not the globe)."""
    m_per_unit = 1 / COORD_SCALE_METERS if projection.transformer is not None else 111_000 / COORD_SCALE_LATLON

    def _in_3d():
        return viewer.dims.ndisplay == 3 and active()
    frames.ensure_loaded("z")
    layers = []
    # cut by the seafloor (a particle on the bottom shows half), and a faint copy over everything: what the
    # seafloor covers still shows, e.g. in narrow fjords, where the drawn seafloor (depth 0 at the coast's
    # corners) is shallower than the model's
    points3d = _no_hover_value(napari.layers.Points(np.empty((0, 3)), name="particles 3D", size=args.point_size,
                                                    face_color="yellow", border_width=0, blending="translucent"))
    through3d = _no_hover_value(napari.layers.Points(
        np.empty((0, 3)), name="particles 3D (through the seafloor)", size=args.point_size, face_color="yellow",
        border_width=0, blending="translucent_no_depth", opacity=PARTICLES_THROUGH_OPACITY))
    # the selected particle's red dot at its depth: the map's is 2D, drawn at the surface in 3D
    marker3d = napari.layers.Points(np.empty((0, 3)), name="selected particle 3D", face_color="red",
                                    border_color="black", border_width=0.1, size=args.point_size,
                                    blending="translucent_no_depth")
    particles3d = [points3d, through3d] if args.see_through else [points3d]
    layers.extend([*particles3d, marker3d])
    # the start positions (the selected particles' stars, all start positions) at their start depth, the same way;
    # shown in 3D as their map layer is in 2D: [map layer, its rows, 3D layer, map data shown]
    starts3d = []
    for layer2d, get_rows in starts:
        starts3d.append([layer2d, get_rows, napari.layers.Points(
            np.empty((0, 3)), name=f"{layer2d.name} 3D", symbol=layer2d.current_symbol,
            border_width=layer2d.current_border_width, border_width_is_relative=True,
            properties={k: np.array([], dtype=object) for k in layer2d.properties},
            text=({"string": "{label}", "size": 10, "color": "white", "anchor": "upper_left"}
                  if "label" in layer2d.properties else None),
            blending="translucent_no_depth", visible=False), None])
    starts_in_3d = [False]
    points3d.events.visible.connect(lambda event: setattr(through3d, "visible", points3d.visible))
    # the map's trajectories (a Vectors layer, which napari fails to draw in 3D) and selected paths, at the
    # particles' depth: set_paths, set_tracks
    paths3d = napari.layers.Vectors(np.empty((0, 2, 3)), name="trajectories 3D", edge_color=[*PATH_3D_RGB, 0.6],
                                    vector_style="line", edge_width=1.0)
    tracks3d = napari.layers.Vectors(np.empty((0, 2, 3)), name="selected path 3D", edge_color=[*PATH_3D_RGB, 1.0],
                                     vector_style="line", edge_width=1.0)
    layers.extend([paths3d, tracks3d])
    lines_3d = {}  # layer: (segments (n, 2, 2) row/col start and offset, z start (n), z offset (n)), z in m
    if meshes is None:
        meshes = meshes_3d(args, land_bounds, land)
    extent_m, deep_m, sea_grid = None, None, meshes.get("sea_grid")
    seafloor, coarse, coarse_index, detail_layer, seafloor_tiles = None, None, None, [None], []
    # depth 0 (the coast, where the seafloor meets the land) in the land's colour: a steep coast slope fades
    # from it to the seafloor's (colours per point, blended over a triangle), not from the shallow white
    sea_colormap = NapariColormap([LAND_3D_COLORS[0]] + SEA_DEPTH_COLORS, controls=[0.0, 1e-4, 0.5, 1.0],
                                  name="sea depth")
    if meshes.get("sea") is not None:
        lon, lat, depth, faces, coarse_index = meshes["sea"]
        row, col = to_display_xy(lon, lat, projection)
        extent_m = max(np.ptp(row), np.ptp(col)) * m_per_unit
        deep_m = float(np.percentile(depth[depth > 0], 99)) if np.any(depth > 0) else None
        # the colours span the shelf and trenches (darkest from the 99th percentile down), not the deep ocean
        sea_limits = (0.0, deep_m or max(float(depth.max()), 1.0))
        coarse = _seafloor_mesh(depth, row, col, faces, m_per_unit)
        name = "seafloor" if coarse_index is not None else "seafloor (ETOPO1)"
        # coarser than 800 m: in tiles, so a seafloor detail only sends the few it cuts again
        tiles = (_seafloor_tiles(coarse, coarse_index) if coarse_index is not None and coarse_index[0] > 1
                 else [(None, coarse)])
        for k, (used, data) in enumerate(tiles):
            layer = napari.layers.Surface(data, name=name if len(tiles) == 1 else f"{name} {k + 1}/{len(tiles)}",
                                          colormap=sea_colormap, shading="smooth", gamma=SEA_DEPTH_GAMMA,
                                          contrast_limits=sea_limits)
            seafloor_tiles.append({"layer": layer, "used": used, "data": data, "cut": False})
            layers.append(layer)
        seafloor = seafloor_tiles[0]["layer"]
    relief_factor = 0.08  # land heights at 1/12.5 of the depth exaggeration: mountains stay hills
    relief, relief_mesh, detail_relief, relief_cut = None, None, [None], [False]
    if seafloor is not None and meshes.get("topaz_sea") is not None:
        o_lon, o_lat, o_depth, o_faces = meshes["topaz_sea"]
        o_row, o_col = to_display_xy(o_lon, o_lat, projection)
        layers.append(napari.layers.Surface(
            _seafloor_mesh(o_depth, o_row, o_col, o_faces, m_per_unit), name="seafloor (TOPAZ)",
            colormap=sea_colormap, contrast_limits=tuple(seafloor.contrast_limits), shading="smooth",
            gamma=SEA_DEPTH_GAMMA))
    terrain = NapariColormap(LAND_3D_COLORS, name="terrain")
    if meshes.get("relief") is not None:
        lon, lat, height, faces = meshes["relief"]
        row, col = to_display_xy(lon, lat, projection)
        lat_min, lat_max, lon_min, lon_max = land_bounds
        m = LAND_BOUNDS_MARGIN_DEG - 0.05  # inside the box: the relief's edge there borders the flat land
        height, row, col, faces = _land_skirt(height, row, col, faces, slope=(
            (lat > lat_min - m) & (lat < lat_max + m) & (lon > lon_min - m) & (lon < lon_max + m)))
        relief = napari.layers.Surface((np.column_stack([height / m_per_unit, row, col]), faces, height),
                                       name="land relief", colormap=terrain, shading="smooth",
                                       contrast_limits=(0, max(float(height.max()), 1.0)))
        layers.append(relief)
        relief_mesh = tuple(np.asarray(a) for a in relief.data)  # all of it: the detail cuts its faces
    # beyond the box, under the coarse land around: ETOPO1's seafloor and the land relief on, coarser
    for key, name in (("sea_around", "seafloor (ETOPO1, around)"), ("relief_around", "land relief (around)")):
        base = seafloor if key == "sea_around" else relief
        if base is None or meshes.get(key) is None:
            continue
        lon, lat, values, faces = meshes[key]
        row, col = to_display_xy(lon, lat, projection)
        faces = faces[np.isfinite(row[faces]).all(axis=1) & np.isfinite(col[faces]).all(axis=1)]
        if not len(faces):
            continue
        if key == "relief_around":
            values, row, col, faces = _land_skirt(values, row, col, faces)
        data = (_seafloor_mesh(values, row, col, faces, m_per_unit) if key == "sea_around"
                else (np.column_stack([values / m_per_unit, row, col]), faces, values))
        layers.append(napari.layers.Surface(data, name=name, colormap=base.colormap, shading="smooth",
                                            contrast_limits=tuple(base.contrast_limits), gamma=base.gamma))
    if extent_m is None or not deep_m:
        r0, r1, c0, c1 = frames.disp_extent
        extent_m = max(r1 - r0, c1 - c0) * m_per_unit
        deep_m = max(float(np.nanmax(-viewer_io.flat_values(frames.extra["z"]))), 1.0)
    exag = args.three_d or (DEMO_EXAGGERATION_3D if args.demo else DEFAULT_EXAGGERATION_3D)
    log(f"3D: vertical exaggeration {exag:g} (extent {extent_m / 1000:.0f} km, deep {deep_m:.0f} m)")

    panel = QWidget()
    row_layout = QHBoxLayout(panel)
    row_layout.addWidget(QLabel("vertical exaggeration"))
    exag_now = [exag]

    line_rgba = {paths3d: (*PATH_3D_RGB, 0.6), tracks3d: (*PATH_3D_RGB, 1.0)}

    def _put_lines(layer):
        segments, z0, dz = lines_3d.get(layer, (np.empty((0, 2, 2)), np.empty(0), np.empty(0)))
        k = exag_now[0] / m_per_unit
        layer.data = np.concatenate([np.stack([z0 * k, dz * k], axis=1)[..., None], segments], axis=-1)
        _color_lines(layer)

    def _color_lines(layer):
        """PATH_3D_RGB, towards deep blue with the depth of each segment's middle when depth tint is on"""
        _segments, z0, dz = lines_3d.get(layer, (None, np.empty(0), np.empty(0)))
        if len(z0) == 0:
            return
        layer.edge_color = (depth_tinted(line_rgba[layer], z0 + 0.5 * dz, depth_tint["depth"])
                            if depth_tint["on"] else np.tile(line_rgba[layer], (len(z0), 1)))

    def _scale(value):
        exag_now[0] = value
        for layer in (paths3d, tracks3d):
            _put_lines(layer)
        for layer in layers:
            if layer in (paths3d, tracks3d):  # exaggerated in their data: a stretched line's width hangs down
                continue
            layer.scale = (value * (relief_factor if layer.name.startswith("land relief") else 1), 1, 1)
    # applied once the clicking stops, a typed value on Enter or leaving the field
    row_layout.insertWidget(1, _StepBox(exag, step="log", fast=None, lo=1, hi=100_000, on_change=_scale,
                                        tooltip="Depth drawn this many times deeper than the horizontal scale"))
    _scale(exag)
    # particles and trajectories fade to deep blue down to the depth most particles stay above; depth_tint:
    # {"on", "depth", "changed"} shared with the map's trajectories
    depth_tint = depth_tint if depth_tint is not None else {"on": True}
    if depth_tint.get("depth") is None:
        depth_tint["depth"] = depth_tint_depth(frames.extra["z"])
    tint_depth = depth_tint["depth"]
    tint = QCheckBox("depth tint")
    tint.setChecked(depth_tint["on"])
    tint.setToolTip(f"Particles and trajectories darken towards deep blue with depth, fully at {tint_depth:.0f} m")

    def _tint_toggled(on):
        depth_tint["on"] = on
        redraw()
        for layer in (paths3d, tracks3d):
            _color_lines(layer)
        if depth_tint.get("changed"):
            depth_tint["changed"]()
    tint.toggled.connect(_tint_toggled)
    row_layout.addWidget(tint)
    detail_btn = QCheckBox("seafloor detail")
    detail_btn.setToolTip("On: the seafloor in view at Norkyst's full resolution (800 m), made again when the view "
                          "stops moving, zoomed in enough (GNOME Shell on Wayland has crashed while zooming with "
                          "it, and without alibi too: off by default there). Off: the coarse one")
    # at 800 m too when the coarse one is the smooth grid, not the coast mesh (whose i/j are fractions)
    coarse_is_coast = coarse_index is not None and bool(np.any(np.mod(coarse_index[1], 1) != 0))
    detail_btn.setEnabled(sea_grid is not None and (coarse_index[0] > 1 or not coarse_is_coast))
    if sea_grid is not None and coarse_index[0] == 1 and coarse_is_coast:
        detail_btn.setToolTip("The seafloor is already at Norkyst's full resolution (800 m)")
    # GNOME Shell (Wayland) crashed the second a detail was shown, 3 times
    detail_btn.setChecked(detail_btn.isEnabled() and os.environ.get("XDG_SESSION_TYPE") != "wayland")
    detail_btn.toggled.connect(lambda on: _seafloor_detail() if on else _detail_off())
    row_layout.addWidget(detail_btn)
    detail_state = {"busy": False, "again": False, "bounds": None, "step": None}

    def _view_bounds(margin=0.25):
        height, width = viewer.window._qt_viewer.canvas.size  # napari: (height, width)
        r0, r1, c0, c1 = _camera_view_bounds(cam.center, cam.zoom, (height, width), margin=margin)
        rr, cc = np.meshgrid(np.linspace(r0, r1, 9), np.linspace(c0, c1, 9))
        v_lon, v_lat = from_display_xy(rr.ravel(), cc.ravel(), projection)
        return float(np.min(v_lat)), float(np.max(v_lat)), float(np.min(v_lon)), float(np.max(v_lon))

    def _seafloor_detail(auto=False):
        """the Norkyst seafloor in view at full resolution (at most DETAIL_CELLS_3D cells), cut out of the
        coarse one; made on a thread. auto (the view stopped moving): only zoomed in to at most
        AUTO_DETAIL_CELLS 800 m cells (with the margin) and when the view is not already inside the 800 m detail"""
        if not _in_3d() or not detail_btn.isChecked():
            return
        def cells_800m(b):
            return (b[1] - b[0]) * (b[3] - b[2]) * 111.2 ** 2 * np.cos(np.radians(0.5 * (b[0] + b[1]))) / 0.64

        bounds = _view_bounds()
        if auto:
            old = detail_state["bounds"]
            if (cells_800m(bounds) > AUTO_DETAIL_CELLS
                    or (old is not None and detail_state["step"] == 1 and old[0] <= bounds[0]
                        and bounds[1] <= old[1] and old[2] <= bounds[2] and bounds[3] <= old[3])):
                return
        # built wider than the view, so panning stays inside it a while: the widest margin still at 800 m
        # (Norkyst's grid is turned: its rectangle around an area is up to 2x as large)
        bounds = next((b for b in map(_view_bounds, (1.0, 0.75, 0.5))
                       if 2 * cells_800m(b) <= DETAIL_CELLS_3D), bounds)
        if detail_state["busy"]:
            detail_state["again"] = True
            return
        detail_state["busy"] = True
        result = queue.Queue()

        started = time.time()

        def work():
            try:
                with viewer_io._NETCDF_LOCK:
                    d_lon, d_lat, d_depth, _faces, d_index = viewer_io.build_seafloor_surface(
                        bounds, max_vertices=DETAIL_CELLS_3D, with_index=True)
                d_relief = None
                if relief_mesh is not None and d_index[0] <= coarse_index[0]:
                    try:
                        d_relief = _detail_relief(d_lon, d_lat, d_depth, d_index)
                    except Exception as err:
                        log(f"3D: no land heights for the seafloor detail ({err})")
                d_lon, d_lat, d_depth, d_faces, (d_step, d_i, d_j) = viewer_io.seafloor_coast_mesh(
                    d_lon, d_lat, d_depth, d_index)
                if d_step > coarse_index[0] or (d_step == coarse_index[0] and coarse_is_coast):
                    result.put(None)
                    return
                d_faces = clip_faces(d_lat, d_lon, d_faces, land_bounds, LAND_BOUNDS_MARGIN_DEG)
                d_row, d_col = to_display_xy(d_lon, d_lat, projection)
                d_depth, d_row, d_col, d_faces = _skirt(d_depth, d_row, d_col, d_faces, d_i, d_j, coarse_index,
                                                        coarse[2])
                result.put((_seafloor_mesh(d_depth, d_row, d_col, d_faces, m_per_unit), d_step, d_i, d_j,
                            len(d_lon), time.time() - started, d_relief))
            except (Exception, SystemExit) as err:
                result.put(err)
        threading.Thread(target=work, daemon=True).start()

        def poll():
            try:
                r = result.get_nowait()
            except queue.Empty:
                QTimer.singleShot(100, poll)
                return
            detail_state["busy"] = False
            if isinstance(r, BaseException):
                log(f"3D: no seafloor detail here ({r})")
            elif r is None:
                if not auto:
                    log("3D: seafloor detail: the view is too large for more detail, zoom in")
            elif _in_3d() and detail_btn.isChecked():
                _show_detail(bounds, *r)
            if detail_state["again"]:
                detail_state["again"] = False
                detail_timer.start()
        QTimer.singleShot(100, poll)

    def _detail_relief(lon, lat, depth, index):
        """the seafloor detail's land relief (a Surface's data), and the coarse relief's faces without those
        within the detail's area (its land covered the fjords narrower than its triangles)"""
        from scipy.spatial import cKDTree
        r_lon, r_lat, height, faces = viewer_io.detail_land_relief(lon, lat, depth, index)
        faces = clip_faces(r_lat, r_lon, faces, land_bounds, LAND_BOUNDS_MARGIN_DEG)
        row, col = to_display_xy(r_lon, r_lat, projection)
        # the coarse relief goes only well inside: near the edge it stays under this one's (no gap, no wall)
        ny = len(np.unique(index[1]))
        inner = np.s_[3:-3, 3:-3]
        points = np.column_stack([a.reshape(ny, -1)[inner].ravel() for a in to_display_xy(lon, lat, projection)])
        tree = cKDTree(points)
        spacing = float(np.median(tree.query(points[::max(1, len(points) // 2000)], k=2)[0][:, 1]))
        inside = tree.query(relief_mesh[0][:, 1:], distance_upper_bound=1.5 * spacing)[0] < np.inf
        keep = relief_mesh[1][~inside[relief_mesh[1]].all(axis=1)]
        return (np.column_stack([height / m_per_unit, row, col]), faces, height), keep

    def _add_terrain(layer):
        layers.append(layer)
        active = viewer.layers.selection.active
        viewer.add_layer(layer)
        # an added layer becomes the active one: clicks then miss the particles, and napari's hover
        # readout on a surface whose mesh is being replaced fails (IndexError in _get_value_3d)
        viewer.layers.selection.active = active

    def _show_detail(bounds, detail, d_step, d_i, d_j, n_points, made_s, d_relief):
        shown = time.time()
        _cut_tiles((d_i.min(), d_i.max(), d_j.min(), d_j.max()))
        if d_relief is not None:
            data, keep = d_relief
            relief.data = (relief_mesh[0], keep, relief_mesh[2])
            relief_cut[0] = True
            if detail_relief[0] is None:
                detail_relief[0] = napari.layers.Surface(data, name="land relief (detail)", colormap=relief.colormap,
                                                         contrast_limits=tuple(relief.contrast_limits),
                                                         shading="smooth", scale=relief.scale)
                _add_terrain(detail_relief[0])
                _terrain_first()
                _points_on_top()
            else:
                detail_relief[0].data = data
            detail_relief[0].visible = relief.visible
        if detail_layer[0] is None:
            detail_layer[0] = napari.layers.Surface(detail, name="seafloor (detail)", colormap=seafloor.colormap,
                                                    gamma=SEA_DEPTH_GAMMA,
                                                    contrast_limits=tuple(seafloor.contrast_limits),
                                                    shading="smooth", scale=seafloor.scale)
            _add_terrain(detail_layer[0])
            _terrain_first()
            _points_on_top()
        else:
            detail_layer[0].data = detail
            detail_layer[0].visible = True
        detail_state["bounds"], detail_state["step"] = bounds, d_step
        log(f"3D: seafloor detail at {800 * d_step} m: {n_points} points, "
            f"{bounds[0]:.2f}-{bounds[1]:.2f}N {bounds[2]:.2f}-{bounds[3]:.2f}E, made in {made_s:.2f} s "
            f"(background), shown in {time.time() - shown:.2f} s")
    def _cut_tiles(box=None):
        """the coarse seafloor's tiles without their triangles inside box (i0, i1, j0, j1, the detail's grid
        rectangle; None: whole), sending again only the ones that change"""
        _, c_i, c_j = coarse_index
        for tile in [t for t in seafloor_tiles if t["used"] is not None]:
            ti, tj = c_i[tile["used"]], c_j[tile["used"]]
            over = box is not None and ti.max() > box[0] and ti.min() < box[1] and tj.max() > box[2] and tj.min() < box[3]
            if not over and not tile["cut"]:
                continue
            verts, faces, values = tile["data"]
            if over:
                inside = (ti > box[0]) & (ti < box[1]) & (tj > box[2]) & (tj < box[3])
                faces = faces[~inside[faces].all(axis=1)]
            tile["layer"].data = (verts, faces, values)
            tile["cut"] = over

    def _detail_off():
        if detail_layer[0] is not None:
            detail_layer[0].visible = False
        if detail_relief[0] is not None:
            detail_relief[0].visible = False
        if relief_cut[0]:
            relief.data = relief_mesh
            relief_cut[0] = False
        _cut_tiles()
        detail_state["bounds"] = detail_state["step"] = None
    # by itself 0.8 s after the view stops zooming, moving or tilting
    detail_timer = QTimer(panel)
    detail_timer.setSingleShot(True)
    detail_timer.setInterval(800)
    detail_timer.timeout.connect(lambda: _seafloor_detail(auto=True))
    dock = add_dock(panel, name="3D", area="left")  # shown in 3D only

    def update(t_index):
        rows = np.asarray(get_current_rows())
        xy = np.asarray(points_layer.data)
        if len(rows) != len(xy):
            return
        z = np.asarray(frames.extra["z"][rows, t_index], dtype=np.float64) if len(rows) else np.empty(0)
        data = np.column_stack([np.nan_to_num(z) / m_per_unit, xy]) if len(rows) else np.empty((0, 3))
        face = None
        if len(data):
            face = np.array(points_layer.face_color, dtype=float)
            if tint.isChecked():
                face = depth_tinted(face, z, tint_depth)
        for layer in particles3d:
            ev = layer.events
            with contextlib.ExitStack() as stack:
                for name in ("data", "size", "face_color", "border_color", "border_width"):
                    if hasattr(ev, name):
                        stack.enter_context(getattr(ev, name).blocker())
                for name in ("_face", "_border"):
                    manager = getattr(layer, name, None)
                    if manager is not None and hasattr(manager.events, "colors"):
                        stack.enter_context(manager.events.colors.blocker())
                layer.data = data
                if len(data):
                    layer.size = np.asarray(points_layer.size)
                    layer.face_color = face
            layer.refresh()
        _put_marker()
        _put_starts()

    def _put_starts(changed=False):
        for entry in starts3d:
            layer2d, get_rows, layer3d, shown = entry
            data2d = layer2d.data
            if not _in_3d() or (data2d is shown and not changed):
                continue
            entry[3] = data2d
            rows = np.asarray(get_rows(), dtype=np.int64)
            with layer3d.events.data.blocker():  # data and labels together (see start_layer in main())
                if len(data2d) and len(rows) == len(data2d):
                    z = np.asarray(start_depth(rows), dtype=np.float64)
                    layer3d.data = np.column_stack([np.nan_to_num(z) / m_per_unit, np.asarray(data2d)[:, -2:]])
                    layer3d.properties = layer2d.properties
                    layer3d.size = np.asarray(layer2d.size)
                    layer3d.face_color = np.asarray(layer2d.face_color)
                    layer3d.border_color = np.asarray(layer2d.border_color)
                else:
                    layer3d.data = np.empty((0, 3))
            layer3d.refresh()

    for layer2d, *_ in starts3d:  # resized (the point-size control) without new data
        layer2d.events.size.connect(lambda event=None: _put_starts(changed=True))

    def _put_marker(event=None):
        rows = get_selected_rows()
        if (selected_marker is None or not _in_3d() or not len(selected_marker.data)
                or len(rows) != 1):
            marker3d.data = np.empty((0, 3))
            return
        z = np.asarray(frames.extra["z"][np.asarray(rows[:1]), get_current_t_index()], dtype=np.float64)
        marker3d.data = np.array([[np.nan_to_num(z[0]) / m_per_unit, *np.asarray(selected_marker.data)[0, -2:]]])
        marker3d.size = np.asarray(selected_marker.size)

    if selected_marker is not None:
        selected_marker.events.data.connect(_put_marker)

        def _marker_2d_off(event=None):
            if selected_marker.visible and _in_3d():
                selected_marker.visible = False
        selected_marker.events.visible.connect(_marker_2d_off)

    shown_3d = [False]
    # and the 2D arrows: napari fails to draw a Vectors layer in 3D, on every repaint (given: those hidden
    # while this view was being built)
    hidden_vectors = [] if hidden_vectors is None else hidden_vectors

    def _vectors_added(event):
        layer = event.value
        if (_in_3d() and isinstance(layer, napari.layers.Vectors) and layer.visible
                and layer not in layers):
            layer.visible = False
            hidden_vectors.append(layer)
    viewer.layers.events.inserted.connect(_vectors_added)
    # a land mask or concentration map added in 3D (e.g. OSM's, built then): in the same order, without the depth test
    viewer.layers.events.inserted.connect(
        lambda event: QTimer.singleShot(0, lambda: (_terrain_first(), _points_on_top()))
        if _in_3d() and isinstance(event.value, napari.layers.Surface)
        and event.value not in layers and event.value is not detail_layer[0] else None)

    def _vectors_off_first(event=None):
        """before napari's own switch: its first 3D draw failed on them ("Last dimension should be 3 not 4")"""
        if not _in_3d():
            return
        for layer in viewer.layers:
            if layer.visible and isinstance(layer, napari.layers.Vectors) and layer not in layers:
                layer.visible = False
                hidden_vectors.append(layer)
    viewer.dims.events.ndisplay.connect(_vectors_off_first, position="first")
    # in 3D only the land the relief was made for: a finer coastline's does not meet the relief's coast
    own_land = f"land ({viewer_io.COASTLINE_NAMES[args.coastline]})" if land == "gshhg" else LAND_LAYER_NAMES[land]
    land_shown = {}  # the land layers' visibility in 2D, while in 3D
    land_colormaps = {}  # the land layers' 2D colormaps while in 3D
    land_heights = {}  # their points' nearest relief heights, for the 3D colours

    def _on_ndisplay(event=None):
        on = _in_3d()
        if on == shown_3d[0]:
            return
        shown_3d[0] = on
        # after napari has finished its own switch
        QTimer.singleShot(0, lambda: _switch(on))

    flat_blending = {}  # the map's surfaces' own blending while in 3D

    def _terrain_first():
        """the seafloor drawn first; then the map's surfaces (land masks, concentration maps: all at sea level)
        without the depth test, one over the other in their order as on the map (with it they flicker, at the
        same height; a concentration map's empty cells hid what was under them); then the land relief, over
        them by the depth test (they leave none): nothing below sea level is in front of them"""
        surfaces = [layer for layer in viewer.layers if isinstance(layer, napari.layers.Surface)]
        terrain = [layer for layer in surfaces if layer in layers or layer is detail_layer[0]]
        sea = [layer for layer in terrain if layer.name.startswith("seafloor")]
        for k, layer in enumerate(sea):
            viewer.layers.move(viewer.layers.index(layer), k)
        flat = [layer for layer in surfaces if layer not in terrain and np.asarray(layer.data[0]).shape[1] == 2]
        for layer in flat:
            flat_blending.setdefault(layer, layer.blending)
            layer.blending = "translucent_no_depth"
        if flat:
            for layer in [layer for layer in terrain if layer not in sea]:
                viewer.layers.move(viewer.layers.index(layer), max(viewer.layers.index(f) for f in flat) + 1)

    def _points_on_top():
        """particles 3D drawn last, their faint copy (without the depth test) after them, the selected one's dot
        last"""
        for layer in (*particles3d, *(entry[2] for entry in starts3d), marker3d):
            if layer in viewer.layers and viewer.layers.index(layer) != len(viewer.layers) - 1:
                viewer.layers.move(viewer.layers.index(layer), len(viewer.layers))

    def _switch(on):
        if on != (_in_3d()):
            return  # switched again meanwhile; that switch's own call does it
        dock.setVisible(on)
        try:
            log(f"3D: switching to {'3D' if on else '2D'}")
            t_switch = time.time()
            # added once and then only hidden in 2D: removing them crashed napari (segmentation fault)
            # each layer added changes the dims' range, and napari then re-slices every layer there (the
            # seafloor's millions of faces again each time: 14 s for the six): blocked while adding, then once
            from contextlib import ExitStack
            update_layers = getattr(viewer, "_update_layers", None)
            with ExitStack() as stack:
                for name in ("current_step", "point"):
                    emitter = getattr(viewer.dims.events, name, None)
                    if emitter is not None and update_layers is not None:
                        stack.enter_context(emitter.blocker(update_layers))
                for layer in layers:
                    layer.visible = on and (layer not in (points3d, through3d) or particles_wanted())
                    if on and layer not in viewer.layers:
                        viewer.add_layer(layer)
                        if layer in (points3d, through3d, marker3d):
                            fixed_pixel_size(layer)
                for layer2d, _, layer3d, _ in starts3d:
                    if on and layer3d not in viewer.layers:
                        viewer.add_layer(layer3d)
                        fixed_pixel_size(layer3d)
                    if on != starts_in_3d[0]:  # the map layer's visibility carried over, both ways
                        if on:
                            layer3d.visible, layer2d.visible = layer2d.visible, False
                        else:
                            layer2d.visible, layer3d.visible = layer3d.visible, False
                starts_in_3d[0] = on
            if update_layers is not None:
                update_layers()
            points_layer.visible = not on
            if selected_marker is not None:
                selected_marker.visible = not on
            _put_marker()
            _put_starts(changed=True)
            log(f"3D: switch, layers added and shown in {time.time() - t_switch:.1f} s")
            # the active layer is the shown particles: napari reads the active layer's value under the
            # mouse, and the hidden one's sizes are not kept up (an error at each mouse move)
            if on and viewer.layers.selection.active is points_layer:
                viewer.layers.selection.active = points3d
            elif not on and viewer.layers.selection.active is points3d:
                viewer.layers.selection.active = points_layer
            if on:
                _terrain_first()
                _points_on_top()
                log(f"3D: switch, layers ordered at {time.time() - t_switch:.1f} s")
            else:
                for layer, blending in flat_blending.items():
                    if layer in viewer.layers:
                        layer.blending = blending
                flat_blending.clear()
            # concentration maps stay as in 2D, in the surface plane (the particles 3D are drawn over them)
            if on:
                late = [layer for layer in viewer.layers if layer.visible
                        and isinstance(layer, napari.layers.Vectors) and layer not in layers]
                for layer in late:
                    layer.visible = False
                hidden_vectors.extend(late)
            else:
                for layer in hidden_vectors:
                    if layer in viewer.layers:
                        layer.visible = True
                hidden_vectors.clear()
            # (the flat TOPAZ land outside Norkyst is in the land relief)
            if on:
                for layer in viewer.layers:
                    if (isinstance(layer, napari.layers.Surface) and layer.name.startswith("land (")
                            and layer.name != COARSE_LAND_NAME):
                        land_shown[layer.name] = layer.visible
                        layer.visible = layer.name == own_land
            else:
                for name, shown in land_shown.items():
                    if name in viewer.layers:
                        viewer.layers[name].visible = shown
                land_shown.clear()
            # the flat land shown in the relief's colours in 3D (its nearest point's), its own in 2D
            for layer in [layer for layer in viewer.layers if isinstance(layer, napari.layers.Surface)
                          and layer.name.startswith("land (") and layer.name != "land (TOPAZ5 beyond Norkyst)"]:
                if on and layer.visible and layer.name not in land_colormaps:
                    land_colormaps[layer.name] = (layer.colormap, layer.shading, tuple(layer.contrast_limits),
                                                  layer.vertex_values)
                    if relief is not None:  # each point the colour of the relief's nearest point
                        if len(land_heights.get(layer.name, ())) != len(layer.data[0]):  # new, or remade (coarse land)
                            from scipy.spatial import cKDTree
                            r_verts = np.asarray(relief.data[0])
                            _, near = cKDTree(r_verts[:, 1:3]).query(np.asarray(layer.data[0])[:, -2:])
                            land_heights[layer.name] = np.asarray(relief.data[2], dtype=np.float32)[near]
                        layer.vertex_values = land_heights[layer.name]
                        layer.colormap, layer.contrast_limits = relief.colormap, tuple(relief.contrast_limits)
                    else:
                        layer.colormap = NapariColormap([LAND_3D_COLORS[0], LAND_3D_COLORS[0]], name="sand")
                    layer.shading = "smooth"  # lit as the relief, or it shows lighter next to its flat parts
                elif not on and layer.name in land_colormaps:
                    layer.colormap, layer.shading, limits, values = land_colormaps.pop(layer.name)
                    layer.vertex_values = values
                    layer.contrast_limits = limits
            log(f"3D: switch, land recoloured at {time.time() - t_switch:.1f} s")
            cam.mouse_pan = not on  # 3D: dragging is the turntable above
            cam.mouse_zoom = not on  # 3D: the wheel is _zoom_to_pointer
            _restore_view()
            QTimer.singleShot(100, _restore_view)  # again after the first draw, which can move it
            log(f"3D: particles 3D has {len(points3d.data)} particles, particles {len(points_layer.data)}")
            # the depth axis of the hidden layers would get a slider in 2D; the Filter panel's Depth is the one
            viewer.window._qt_viewer.dims.setVisible(on)
            redraw()  # both views from the same, current particles
        except Exception:
            import traceback
            log(f"3D: switching failed:\n{traceback.format_exc()}")
        if on_switched is not None:
            on_switched()
    # napari keeps the centre and zoom between 2D and 3D only with its synced camera (napari's
    # "Sync 2D/3D camera", a user setting): otherwise the first 3D view shows the whole scene
    cam = _camera(viewer)
    cam.synced = True
    # and the same area again ourselves: adding the 3D layers (a new depth axis) still moved it
    left_view = [view]
    left_angles = [(0.0, 0.0, 0.0)]  # its 3D angles when last left (napari's first: straight down); the globe turns

    def _view_before_switch(event=None):
        if _in_3d() or shown_3d[0]:  # not to or from the globe
            left_view[0] = (tuple(cam.center[-2:]), cam.zoom)
        if shown_3d[0] and not _in_3d():
            left_angles[0] = tuple(cam.angles)
        elif _in_3d() and not shown_3d[0]:  # before napari's first 3D draw, not after it (the globe turns)
            cam.angles = left_angles[0]
    viewer.dims.events.ndisplay.connect(_view_before_switch, position="first")

    def _restore_view():
        if left_view[0] is None:
            return
        (r, c), zoom = left_view[0]
        cam.center = (0.0, r, c) if viewer.dims.ndisplay == 3 else (r, c)
        cam.zoom = zoom
        if viewer.dims.ndisplay == 3:
            cam.angles = left_angles[0]

    # Drag pans, as on the map (and in Google Earth); Shift+, Ctrl+ or right-drag is a turntable
    # instead of napari's free (arcball) rotation, which tips the sea surface when dragged near the
    # panel's edge: a horizontal drag turns around the vertical, a vertical drag tilts (up: towards a
    # side view, down: back to straight down); the Up/Down keys tilt too; the wheel zooms towards the pointer.
    def _view_angles():
        """(azimuth, elevation from straight down) in degrees, of the current view"""
        v = np.asarray(cam.view_direction, dtype=float)
        u = np.asarray(cam.up_direction, dtype=float)
        el = float(np.degrees(np.arccos(np.clip(-v[0], -1.0, 1.0))))
        h = u if el < 1.0 else v - v[0] * np.array([1.0, 0.0, 0.0])
        return float(np.degrees(np.arctan2(h[2], h[1]))), float(np.clip(el, 0.0, 89.0))

    def _set_view_angles(az, el):
        az, el = np.radians(az), np.radians(np.clip(el, 0.0, 89.0))
        hor = np.array([0.0, np.cos(az), np.sin(az)])
        vert = np.array([1.0, 0.0, 0.0])
        cam.set_view_direction(tuple(-np.cos(el) * vert + np.sin(el) * hor), tuple(np.cos(el) * hor + np.sin(el) * vert))

    def _turntable(viewer_, event):
        if not _in_3d():
            return
        v = np.asarray(cam.view_direction, dtype=float)
        u = np.asarray(cam.up_direction, dtype=float)
        az0, el0 = _view_angles()
        center0 = np.asarray(cam.center, dtype=float)
        pos0 = np.asarray(event.pos, dtype=float)
        turn = event.button == 2 or "Shift" in event.modifiers or "Control" in event.modifiers
        yield
        while event.type == "mouse_move":
            dx, dy = np.asarray(event.pos, dtype=float) - pos0
            if turn:
                _set_view_angles(az0 - 0.3 * dx, el0 - 0.3 * dy)
            else:  # over the ground, not along the screen: tilted, screen-up also points into the depth
                cam.center = tuple(center0 - _ground_offset(v, u, dx, dy) / cam.zoom)
            yield
    viewer.mouse_drag_callbacks.append(_turntable)

    def _ground_offset(v, u, dx, dy):
        """the ground's offset (world, at zoom 1) under a screen offset of dx, dy pixels from the centre"""
        right = np.cross(v, u)
        right[0] = 0.0
        forward = np.array([0.0, u[1], u[2]])  # the up direction's horizontal part
        tilt = max(float(np.hypot(u[1], u[2])), 0.2)  # cos of the tilt: the ground foreshortened
        right /= max(float(np.linalg.norm(right)), 1e-9)
        forward /= max(float(np.linalg.norm(forward)), 1e-9)
        return dx * right - dy / tilt * forward

    def _zoom_to_pointer(viewer_, event):
        """3D: the wheel zooms towards the ground under the mouse pointer, as the map does"""
        if not _in_3d():
            return
        height, width = viewer.window._qt_viewer.canvas.size  # napari: (height, width)
        dx, dy = np.asarray(event.pos, dtype=float) - 0.5 * np.array([width, height])
        factor = 1.15 ** float(np.asarray(event.delta, dtype=float)[-1])
        center = np.asarray(cam.center, dtype=float)
        under = center + _ground_offset(np.asarray(cam.view_direction, dtype=float),
                                        np.asarray(cam.up_direction, dtype=float), dx, dy) / cam.zoom
        cam.zoom = cam.zoom * factor
        cam.center = tuple(under + (center - under) / factor)
        event.handled = True
    viewer.mouse_wheel_callbacks.append(_zoom_to_pointer)

    def _keep_napari_drag_off(event=None):  # napari turns it back on with the selected layer: it would rotate too
        if _in_3d() and cam.mouse_pan:
            cam.mouse_pan = False
        if _in_3d() and cam.mouse_zoom:  # the wheel: _zoom_to_pointer
            cam.mouse_zoom = False
    cam.events.mouse_pan.connect(_keep_napari_drag_off)
    cam.events.mouse_zoom.connect(_keep_napari_drag_off)
    for ev in (cam.events.zoom, cam.events.center, cam.events.angles):
        ev.connect(lambda event=None: detail_timer.start()
                   if _in_3d() and detail_btn.isChecked() else None)

    # Up/Down tilt (held: keep tilting), wherever the focus is but in widgets that use them
    from qtpy.QtWidgets import QAbstractItemView, QAbstractSlider, QAbstractSpinBox, QPlainTextEdit, QTextEdit

    class _TiltKeys(QObject):
        def eventFilter(self, obj, event):
            if (event.type() != QEvent.KeyPress or event.key() not in (Qt.Key_Up, Qt.Key_Down)
                    or event.modifiers() & ~Qt.KeypadModifier or not _in_3d()):
                return False
            main_window = getattr(viewer.window, "_qt_window", None)
            focus = QApplication.focusWidget()
            if (main_window is None or QApplication.activePopupWidget() is not None
                    or QApplication.activeWindow() is not main_window):
                return False
            if isinstance(focus, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit, QComboBox,
                                  QAbstractItemView, QAbstractSlider)) or (
                    focus is not None and isinstance(focus.parent(), (QAbstractSpinBox, QComboBox))):
                return False
            az, el = _view_angles()
            _set_view_angles(az, el + (3.0 if event.key() == Qt.Key_Up else -3.0))  # up: towards a side view
            return True

    _tilt_keys = _TiltKeys(panel)
    QApplication.instance().installEventFilter(_tilt_keys)

    def _only_in_3d(event=None):
        if points3d.visible and not _in_3d():
            points3d.visible = False  # in 2D napari would show only a depth slice of it
    points3d.events.visible.connect(_only_in_3d)
    # every dims event, not only events.ndisplay: the way back to 2D did not always arrive there
    viewer.dims.events.connect(_on_ndisplay)
    # colours changed without a frame change (Color by, selection)
    points_layer.events.face_color.connect(lambda event=None: update(get_current_t_index()))
    _vectors_off_first()  # built during the first switch to 3D, before napari draws it
    _on_ndisplay()  # built after the switch to 3D: show it now

    def _set_lines(layer, segments, z0, dz, width):
        segments = np.asarray(segments, dtype=float).reshape(-1, 2, 2)
        if z0 is None:  # at the surface
            z0 = dz = np.zeros(len(segments))
        lines_3d[layer] = (segments, np.nan_to_num(np.asarray(z0, dtype=float)),
                           np.nan_to_num(np.asarray(dz, dtype=float)))
        _put_lines(layer)
        if width is not None:
            layer.edge_width = width

    def set_paths(segments, width=None, z0=None, dz=None):
        """the map's trajectory segments, (n, 2, 2) row/col start and offset, at depth z0 (m, OpenDrift's z,
        negative down) going dz; without z0 at the surface"""
        _set_lines(paths3d, segments, z0, dz, width)

    def set_tracks(segments, z0, dz, width=None):
        """the selected particles' paths, as set_paths"""
        _set_lines(tracks3d, segments, z0, dz, width)
    update.set_paths = set_paths
    update.set_tracks = set_tracks
    update.points3d = points3d
    return update


GLOBE_STEP_DEG = 0.25  # the globe's land/sea cells, without the land's polygons (shapely < 2.1)
GLOBE_SEA_STEP_DEG = 1.0  # the sea sphere's cells under the land's polygons
GLOBE_EXAGGERATION = 50.0  # depth on the globe: the ocean is 4 km deep on a 6371 km sphere
EARTH_RADIUS_M = 6_371_000.0
GLOBE_SEA_RGBA = [0.16, 0.36, 0.58, 1.0]


def globe_mesh():
    """the globe's meshes: a lon/lat sphere (lon, lat, land (bool), faces), faces counter-clockwise seen from
    outside (east x north = up), and the land's polygons (lon, lat, faces) over it, with sharp coasts; without
    them (shapely < 2.1) the sphere's own points are land or sea. No napari, safe off the GUI thread"""
    land_mesh = viewer_io.build_globe_land_mesh()
    step = GLOBE_STEP_DEG if land_mesh is None else GLOBE_SEA_STEP_DEG
    lat = np.arange(-90.0, 90.0 + step / 2, step)
    lon = np.arange(-180.0, 180.0 + step / 2, step)
    lon2, lat2 = np.meshgrid(lon, lat)
    land = (viewer_io.roaring_landmask().contains_many(lon2.ravel().astype(float), lat2.ravel().astype(float))
            if land_mesh is None else np.zeros(lon2.size))
    ny, nx = lat2.shape
    a = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    faces = np.concatenate([np.column_stack([a, a + 1, a + nx + 1]), np.column_stack([a, a + nx + 1, a + nx])])
    return lon2.ravel(), lat2.ravel(), np.asarray(land, dtype=bool), faces.astype(np.int32), land_mesh


def _setup_globe(viewer, args, frames, mesh, points_layer, get_current_rows, get_current_t_index,
                 fixed_pixel_size, add_dock, redraw, view=None, on_switched=None, particles_wanted=lambda: True,
                 depth_tint=None, active=lambda: True):
    """the 3D view of a global run (or of any, with the globe button): the particles on a globe at their depth (exaggerated), over a land/sea
    sphere whose sea is pulled down to the depth most particles stay above; drag rotates (napari's own
    3D camera), the wheel zooms. Same interface as _setup_3d: update(t_index), .points3d, .set_paths,
    .set_tracks (trajectories are not drawn on the globe yet). active(): the globe is what napari's 3D shows."""

    def _in_3d():
        return viewer.dims.ndisplay == 3 and active()
    unit_m = 1 / COORD_SCALE_METERS  # display units as the map's: one per 100 m
    r_disp = EARTH_RADIUS_M / unit_m
    cam = _camera(viewer)
    # napari >= 0.5: the axes' screen directions; pinned so the globe is never mirrored. Without it (older
    # napari, left-handed) the first axis is flipped instead
    flip = 1.0
    if hasattr(cam, "orientation"):
        cam.orientation = ("towards", "down", "right")
    else:
        flip = -1.0
    log(f"Globe: camera orientation {getattr(cam, 'orientation', 'unset, first axis flipped')}")

    def xyz(lon, lat, depth_m):
        """display (d0, d1, d2) of lon/lat at depth_m (positive down, exaggerated): Earth's x (towards 0E
        0N), north up (-d1) and east to the right when lon 0 faces the viewer"""
        r = r_disp * (1.0 - exag_now[0] * np.asarray(depth_m, dtype=float) / EARTH_RADIUS_M)
        la, lo = np.radians(lat), np.radians(lon)
        x, y, z = r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)
        return np.column_stack([flip * x, -z, y])

    g_lon, g_lat, g_land, g_faces, land_mesh = mesh
    if flip < 0:  # mirrored axes: the faces' outside turns with them
        g_faces = g_faces[:, ::-1]
    z_all = frames.extra["z"] if "z" in frames.extra else None
    depth_tint = depth_tint if depth_tint is not None else {"on": True}
    if depth_tint.get("depth") is None and z_all is not None:
        depth_tint["depth"] = depth_tint_depth(z_all)
    # the sea's floor: under the depth most particles stay above, so they show over it
    sea_m = max(float(depth_tint.get("depth") or 100.0), 100.0)
    exag_now = [args.three_d or GLOBE_EXAGGERATION]
    sphere = napari.layers.Surface((np.zeros((len(g_lon), 3)), g_faces, g_land.astype(np.float32)),
                                   name="globe", shading="smooth", contrast_limits=(0, 1),
                                   colormap=NapariColormap([GLOBE_SEA_RGBA, LAND_3D_COLORS[0]], name="globe"))
    points3d = _no_hover_value(napari.layers.Points(np.empty((0, 3)), name="particles 3D", size=args.point_size,
                                                    face_color="yellow", border_width=0, blending="translucent"))
    layers = [sphere, points3d]
    if land_mesh is not None:  # at sea level, over the sea pulled down
        l_lon, l_lat, l_faces = land_mesh
        layers.insert(1, napari.layers.Surface(
            (xyz(l_lon, l_lat, np.zeros(len(l_lon))), l_faces[:, ::-1] if flip < 0 else l_faces,
             np.ones(len(l_lon), dtype=np.float32)), name="globe land", shading="smooth", contrast_limits=(0, 1),
            colormap=NapariColormap([LAND_3D_COLORS[0], LAND_3D_COLORS[0]], name="globe land")))

    def _put_sphere():
        sphere.data = (xyz(g_lon, g_lat, np.where(g_land, 0.0, sea_m)), g_faces, g_land.astype(np.float32))

    def update(t_index):
        rows = np.asarray(get_current_rows())
        if not shown[0] or len(rows) != len(points_layer.data):
            return
        if len(rows):
            lon = np.asarray(frames.lon[rows, t_index], dtype=float)
            lat = np.asarray(frames.lat[rows, t_index], dtype=float)
            z = (np.nan_to_num(np.asarray(z_all[rows, t_index], dtype=float)) if z_all is not None
                 else np.zeros(len(rows)))
            data = xyz(lon, lat, -z)
            face = np.array(points_layer.face_color, dtype=float)
            if depth_tint["on"] and depth_tint.get("depth"):
                face = depth_tinted(face, z, depth_tint["depth"])
        else:
            data = np.empty((0, 3))
        ev = points3d.events
        with contextlib.ExitStack() as stack:
            for name in ("data", "size", "face_color"):
                if hasattr(ev, name):
                    stack.enter_context(getattr(ev, name).blocker())
            points3d.data = data
            if len(data):
                points3d.size = np.asarray(points_layer.size)
                points3d.face_color = face
        points3d.refresh()

    panel = QWidget()
    row_layout = QHBoxLayout(panel)
    row_layout.addWidget(QLabel("depth exaggeration"))

    def _scale(value):
        exag_now[0] = value
        _put_sphere()
        update(get_current_t_index())
    row_layout.addWidget(_StepBox(exag_now[0], step="log", fast=None, lo=1, hi=100_000, on_change=_scale,
                                  tooltip="Depth drawn this many times deeper than the Earth's own scale"))
    tint = QCheckBox("depth tint")
    tint.setChecked(depth_tint["on"])

    def _tint_toggled(on):
        depth_tint["on"] = on
        redraw()
        if depth_tint.get("changed"):
            depth_tint["changed"]()
    tint.toggled.connect(_tint_toggled)
    row_layout.addWidget(tint)
    north_btn = QPushButton("North up")
    north_btn.setToolTip("Turn the globe so north points up, looking at the same place")
    row_layout.addWidget(north_btn)
    dock = add_dock(panel, name="Globe", area="left")  # shown in 3D only

    def _look_at(direction):
        """the camera towards the globe's centre from direction (display coordinates), north up"""
        v = -np.asarray(direction, dtype=float)
        v /= max(float(np.linalg.norm(v)), 1e-9)
        north = np.array([0.0, -1.0, 0.0])
        up = north - float(north @ v) * v
        if np.linalg.norm(up) < 1e-6:  # looking at a pole
            up = np.array([0.0, 0.0, 1.0])
        cam.set_view_direction(tuple(v), tuple(up / np.linalg.norm(up)))

    north_btn.clicked.connect(lambda: _look_at(-np.asarray(cam.view_direction, dtype=float)))

    def _turned(vec, axis, angle):
        """vec turned by angle (radians) around the unit axis"""
        return vec * np.cos(angle) + np.cross(axis, vec) * np.sin(angle) + axis * (axis @ vec) * (1 - np.cos(angle))

    def _drag(viewer_, event):
        """drag: the globe turns so the ground under the pointer follows it, at any zoom (napari's own turned
        it as much per pixel zoomed in as out: far too fast zoomed in)"""
        if not _in_3d():
            return
        last = np.asarray(event.pos, dtype=float)
        yield
        while event.type == "mouse_move":
            pos = np.asarray(event.pos, dtype=float)
            dx, dy = (pos - last) / (cam.zoom * r_disp)  # radians: a pixel is 1 / zoom display units
            last = pos
            v = np.asarray(cam.view_direction, dtype=float)
            u = np.asarray(cam.up_direction, dtype=float)
            right = np.cross(v, u)
            v, u = _turned(v, u, dx), u  # sideways: around the screen's up
            v, u = _turned(v, right, dy), _turned(u, right, dy)  # up and down: around the screen's right
            cam.set_view_direction(tuple(v), tuple(u))
            yield
    viewer.mouse_drag_callbacks.append(_drag)
    # napari turns its own drag back on with the selected layer: it would turn the globe too
    cam.events.mouse_pan.connect(lambda event=None: setattr(cam, "mouse_pan", False)
                                 if _in_3d() and cam.mouse_pan else None)

    def _fit():
        height, width = viewer.window._qt_viewer.canvas.size  # napari: (height, width)
        cam.center = (0.0, 0.0, 0.0)
        cam.zoom = 0.42 * min(height, width) / r_disp

    hidden = []  # the map's visible layers, hidden while the globe shows
    left_view = [view]
    globe_view = [None]  # the camera (center, zoom, angles) when last left
    shown = [False]

    def _before_switch(event=None):
        """before napari's own switch (it fails to draw a Vectors layer in 3D): the map's layers off"""
        if _in_3d() and not shown[0]:
            left_view[0] = (tuple(cam.center[-2:]), cam.zoom)
            if globe_view[0] is not None:  # before napari's first 3D draw
                cam.update(globe_view[0])
            for layer in viewer.layers:
                if layer.visible and layer not in layers:
                    layer.visible = False
                    hidden.append(layer)
        elif viewer.dims.ndisplay == 2 and shown[0]:
            globe_view[0] = {"center": tuple(cam.center), "zoom": cam.zoom, "angles": tuple(cam.angles)}
    viewer.dims.events.ndisplay.connect(_before_switch, position="first")

    def _added(event):  # a layer added while the globe shows (e.g. a concentration map): on the map only
        layer = event.value
        if _in_3d() and layer not in layers and layer.visible:
            layer.visible = False
            hidden.append(layer)
    viewer.layers.events.inserted.connect(_added)

    def _switch(on):
        if on != (_in_3d()) or on == shown[0]:
            return
        shown[0] = on
        dock.setVisible(on)
        try:
            for layer in layers:  # added once, then only hidden: removing 3D layers crashed napari
                layer.visible = on and (layer is not points3d or particles_wanted())
                if on and layer not in viewer.layers:
                    viewer.add_layer(layer)
                    if layer is points3d:
                        fixed_pixel_size(layer)
            points_layer.visible = not on
            if on:
                if viewer.layers.selection.active is points_layer:
                    viewer.layers.selection.active = points3d
                cam.mouse_pan, cam.mouse_zoom = False, True  # drag: _drag; the wheel: napari's zoom
                _fit()
                if globe_view[0] is None:  # first time: looking at the particles' middle
                    rows = np.asarray(get_current_rows())
                    t = get_current_t_index()
                    if len(rows):
                        p = xyz(np.asarray(frames.lon[rows, t], dtype=float),
                                np.asarray(frames.lat[rows, t], dtype=float), np.zeros(len(rows)))
                        p = p[np.isfinite(p).all(axis=1)]
                    _look_at(p.mean(axis=0) if len(rows) and len(p) and np.linalg.norm(p.mean(axis=0)) > 1
                             else xyz([10.0], [50.0], [0.0])[0])
                else:
                    cam.update(globe_view[0])
                globe_view[0] = {"center": tuple(cam.center), "zoom": cam.zoom, "angles": tuple(cam.angles)}
                # again after the first draw, which can move it (as the flat 3D view's)
                QTimer.singleShot(100, lambda: cam.update(globe_view[0]) if shown[0] else None)
            else:
                if viewer.layers.selection.active is points3d:
                    viewer.layers.selection.active = points_layer
                for layer in hidden:
                    if layer in viewer.layers:
                        layer.visible = True
                hidden.clear()
                cam.mouse_pan = True  # the map's drag
                if left_view[0] is not None:
                    cam.center, cam.zoom = left_view[0]
            viewer.window._qt_viewer.dims.setVisible(False)  # no slider for the globe's axes
            redraw()
            log(f"Globe: {'shown' if on else 'back to the map'}, {len(points3d.data)} particles")
        except Exception:
            import traceback
            log(f"Globe: switching failed:\n{traceback.format_exc()}")
        if on_switched is not None:
            on_switched()

    def _on_ndisplay(event=None):
        on = _in_3d()
        if on != shown[0]:
            QTimer.singleShot(0, lambda: _switch(on))  # after napari has finished its own switch
    viewer.dims.events.connect(_on_ndisplay)
    points3d.events.visible.connect(
        lambda event=None: setattr(points3d, "visible", False) if points3d.visible and not _in_3d()
        else None)
    points_layer.events.face_color.connect(lambda event=None: update(get_current_t_index()))
    _put_sphere()
    log(f"Globe: {len(g_lon)} points, {len(g_faces)} faces" + (f", land {len(land_mesh[2])} faces" if land_mesh else "")
        + f", sea floor drawn at {sea_m:.0f} m, "
        f"depth exaggeration {exag_now[0]:g}")
    _before_switch()  # built during the first switch: the map's layers off before napari draws
    _on_ndisplay()
    update.points3d = points3d
    update.set_paths = lambda *a, **k: None
    update.set_tracks = lambda *a, **k: None
    return update


class _StepBox(QWidget):
    """[-] value [+]: a click steps by `step`, quick clicks (within 0.4 s of the last) by `fast`, to a multiple
    of it (step="log": one significant digit, ... 800 900 1000 2000 ...); the value can also be typed (Enter or leaving the field). on_change(value) is called once the
    clicking or typing stops; set_value(value) changes it without calling on_change.
    A plain text field, not a spin box: napari's style sheet left a spin box without arrows no room for text."""

    def __init__(self, value, *, step, fast, lo, hi, decimals=0, suffix="", tooltip="", on_change,
                 width_text=None, button_width=26, label=None, compact=False):
        super().__init__()
        self.step, self.fast, self.lo, self.hi, self._last = step, fast, lo, hi, 0.0
        self.decimals, self.suffix, self.compact = decimals, suffix, compact  # compact: 10k, 2M
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        if label:
            row.addWidget(QLabel(label))
        self.field = QLineEdit()
        self.field.setAlignment(Qt.AlignCenter)
        self.field.setToolTip(tooltip)
        longest = width_text or max((self._text(v) for v in (lo, hi)), key=len)  # the field's width
        self.field.setMinimumWidth(self.field.fontMetrics().horizontalAdvance(longest) + (12 if label else 24))
        self.field.editingFinished.connect(lambda: self._set(self._parse(), notify=True))
        for sign, text in ((-1, "-"), (1, "+")):
            btn = QPushButton(text)
            btn.setFixedWidth(button_width)
            btn.setToolTip(tooltip if step == "log" else
                           f"{tooltip}: a click {'-' if sign < 0 else '+'}{step:g}, quick clicks "
                           f"{'-' if sign < 0 else '+'}{fast:g}")
            btn.clicked.connect(lambda _checked=False, sg=sign: self._click(sg))
            row.addWidget(btn)
            if sign < 0:
                row.addWidget(self.field)
        self._settled = _debounce(lambda: on_change(self.value), delay_ms=400)
        self.value = None
        self.set_value(value)

    def _text(self, value):
        if self.compact and value >= 1e6:
            return f"{value / 1e6:.3g}M{self.suffix}"
        if self.compact and value >= 1e4:
            return f"{value / 1e3:.3g}k{self.suffix}"
        return f"{value:.{self.decimals}f}{self.suffix}"

    def _parse(self):
        text = self.field.text().replace(self.suffix.strip(), "").replace(",", ".").strip()
        scale = {"k": 1e3, "m": 1e6}.get(text[-1:].lower(), 1.0) if self.compact else 1.0
        try:
            return float(text[:-1] if scale != 1.0 else text) * scale
        except ValueError:
            return self.value  # not a number: back to the value before

    def set_value(self, value):
        self._set(value, notify=False)

    def _set(self, value, notify):
        value = round(float(np.clip(value, self.lo, self.hi)), self.decimals)
        if self.decimals == 0:
            value = int(value)
        changed = value != self.value
        self.value = value
        self.field.setText(self._text(value))
        if notify and changed:
            self._settled()

    def _click(self, sign):
        now = time.monotonic()
        value = self.value
        if self.step == "log":  # to the next value with one significant digit
            if sign > 0:
                unit = 10.0 ** np.floor(np.log10(max(value, 1)))
                value = (np.floor(value / unit + 1e-9) + 1) * unit
            else:
                unit = 10.0 ** np.floor(np.log10(max(value - 1, 1)))
                value = (np.ceil(value / unit - 1e-9) - 1) * unit
        elif now - self._last < 0.4:
            value = (np.floor(value / self.fast + 1e-9) + 1) * self.fast if sign > 0 \
                else (np.ceil(value / self.fast - 1e-9) - 1) * self.fast
        else:
            value += sign * self.step
        self._last = now
        self._set(value, notify=True)


# ChemicalDrift's species as shown (name_species keeps the names of the radionuclide module it comes from)
SPECIE_LABELS = {"LMM": "dissolved", "Humic colloid": "DOC", "Particle reversible": "SPM",
                 "Particle slowly reversible": "SPM, slowly reversible", "Sediment reversible": "sediment",
                 "Sediment slowly reversible": "sediment, slowly reversible"}
SPECIE_COLORS = {"LMM": "midnightblue", "Humic colloid": "royalblue", "Particle reversible": "palegreen",
                 "Particle slowly reversible": "seagreen", "Sediment reversible": "orange",
                 "Sediment slowly reversible": "saddlebrown"}  # as ChemicalDrift's plot_mass
REMOVED_MASS = {"mass_degraded": ("degraded", "0.55"), "mass_volatilized": ("volatilized", "0.8")}


def _setup_mass(frames, add_dock, input_path, cache_params, name_species, units, compound=""):
    """Mass panel (runs with species, e.g. ChemicalDrift): the mass in each specie over time, stacked, and
    the degraded and volatilized mass on top; a line at the current frame and its numbers below. Computed
    the first time the panel is shown, on a thread, and cached like the concentration maps.
    Returns update(t_index), with .dock"""
    removed = [v for v in REMOVED_MASS if v in frames._ds.variables]
    panel = QWidget()
    layout = QVBoxLayout(panel)
    figure = Figure(figsize=(5, 3), layout="constrained")
    canvas = FigureCanvasQTAgg(figure)
    canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    layout.addWidget(canvas)
    status = QLabel("")
    status.setWordWrap(True)
    layout.addWidget(status)
    dock = add_dock(panel, name="Mass", area="right", visible=False)
    state = {"sums": None, "started": False, "t_index": 0, "line": None, "progress": 0.0}
    done = queue.Queue()
    times = np.asarray(frames.time).astype("datetime64[ns]")
    path = viewer_io.concentration_cache_path(input_path, "mass", dict(cache_params, removed=removed))

    def _scale(values):
        """(factor, unit) so that the largest of values is shown in a readable unit"""
        top = float(np.nanmax(values)) if np.size(values) else 0.0
        if units == "ug":
            for f, u in ((1e-9, "kg"), (1e-6, "g"), (1e-3, "mg")):
                if top * f >= 1:
                    return f, u
        return 1.0, units

    def _start():
        if state["started"]:
            return
        state["started"] = True
        cached = viewer_io.load_concentration_cache(path, input_path)
        if cached is not None:
            done.put({k: cached[k] for k in ["mass"] + removed})
            return

        def work():  # the species first, shown while the removed mass (slower to read) is summed
            try:
                with frames._load_lock:
                    state["pass"] = "the species"
                    sums = frames.mass_by_specie(len(name_species),
                                                 progress=lambda f: state.__setitem__("progress", f))
                    if removed:
                        done.put(dict(sums, **{v: np.zeros(len(times)) for v in removed}, partial=True))
                        state["pass"], state["progress"] = " and ".join(REMOVED_MASS[v][0] for v in removed), 0.0
                        sums.update(frames.mass_by_specie(0, removed,
                                                          progress=lambda f: state.__setitem__("progress", f)))
                viewer_io.save_concentration_cache(path, **sums)
                done.put(sums)
            except Exception as err:
                done.put(err)
        threading.Thread(target=work, daemon=True).start()

    def _poll():
        try:
            result = done.get_nowait()
        except queue.Empty:
            text = f"Summing {state.get('pass', 'the mass')} over the particles… {100 * state['progress']:.0f} %"
            if state["sums"] is None:
                status.setText(text)
            else:
                state["pending"] = text
                update(state["t_index"])
            QTimer.singleShot(300, _poll)
            return
        if isinstance(result, Exception):
            status.setText(f"Mass failed: {result}")
            update.on_busy(False)
            return
        partial = result.pop("partial", False)
        state["sums"], state["pending"] = result, None
        _plot()
        update(state["t_index"])
        if partial:
            QTimer.singleShot(300, _poll)
        else:
            update.on_busy(False)

    def _plot():
        sums = state["sums"]
        shown = [k for k in range(len(name_species)) if np.nanmax(sums["mass"][k]) > 0]
        rem = [v for v in removed if np.nanmax(sums[v]) > 0]
        f, unit = _scale(sums["mass"].sum(axis=0) + sum(sums[v] for v in rem))
        figure.clear()
        ax = figure.add_subplot()
        ax.stackplot(times, *[sums["mass"][k] * f for k in shown], *[sums[v] * f for v in rem],
                     labels=[SPECIE_LABELS.get(name_species[k], name_species[k]) for k in shown]
                     + [REMOVED_MASS[v][0] for v in rem],
                     colors=[SPECIE_COLORS.get(name_species[k], f"C{k}") for k in shown]
                     + [REMOVED_MASS[v][1] for v in rem])
        ax.set_ylabel(f"mass ({unit})")
        if compound:
            ax.set_title(compound, fontsize=9)
        ax.set_xlim(times[0], times[-1])
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
        ax.legend(loc="upper left", fontsize="small")
        state["line"] = ax.axvline(times[0], color="k", lw=1)
        state["shown"], state["rem"], state["scale"] = shown, rem, (f, unit)

    def update(t_index):
        state["t_index"] = t_index
        if not dock.isVisible() or state["sums"] is None:
            return
        sums, (f, unit) = state["sums"], state["scale"]
        state["line"].set_xdata([times[t_index]] * 2)
        canvas.draw_idle()
        total = sum(sums["mass"][k][t_index] for k in state["shown"])
        parts = [f"{SPECIE_LABELS.get(name_species[k], name_species[k])} {sums['mass'][k][t_index] * f:.3g}"
                 + (f" ({100 * sums['mass'][k][t_index] / total:.0f} %)" if total > 0 else "")
                 for k in state["shown"]]
        parts += [f"{REMOVED_MASS[v][0]} {sums[v][t_index] * f:.3g}" for v in state["rem"]]
        status.setText(f"{str(times[t_index])[:16]}, {unit}: " + ", ".join(parts)
                       + (f"\n{state['pending']}" if state.get("pending") else ""))

    def _shown(visible):
        if visible and not state["started"]:
            update.on_busy(True)
            _start()
            QTimer.singleShot(0, _poll)
        elif visible:
            update(state["t_index"])
    dock.visibilityChanged.connect(_shown)
    update.dock = dock
    update.on_busy = lambda on: None  # told when the summing starts and ends (the Mass button's spinner)
    return update


def _setup_transect(viewer, frames, projection, points_layer, get_current_rows, get_current_t_index,
                    add_dock, time_labels, name_species, conc_period, get_filters, width_km=2.0, compound="",
                    seafloor_beyond="etopo1", colors_at=None):
    """Transect panel: a line drawn on the map (a napari path; its points can be dragged) and, within a band
    around it, the particles at their distance along the line and their depth, and their water concentration
    (weight per m3 of water, this frame or the mean over the viewer's period), over the seafloor.
    Returns update(t_index), called after each frame update."""
    from matplotlib.colors import LogNorm
    import pyproj
    line_layer = list_when_used(viewer, keep_screen_width(viewer, napari.layers.Shapes(
        name="transect", edge_color="cyan", face_color="transparent"), 2.0))
    band_layer = list_when_used(viewer, napari.layers.Shapes(
        name="transect band", edge_color=[0.0, 1.0, 1.0, 0.0], face_color=[0.0, 1.0, 1.0, 0.3],
        blending="translucent_no_depth"), below="transect")
    state = {"geom": None, "width": width_km * 1000.0, "layer_before": None, "conc_cache": None, "sel": None,
             "widths": []}  # sel: the transect shown (index in line_layer.data); widths: each one's band (m)
    is_sediment = np.array([str(n).lower().startswith("sed") for n in name_species])
    cells = {"along": 20, "depth": 20}  # concentration cells along the transect and from surface to seafloor
    # this frame, or the mean over the period (of --conc-period first) that the frame is in
    periods = list(dict.fromkeys([p for p in (conc_period, "daily", "weekly", "monthly") if p in PERIOD_MODES]))
    period_edges = {}

    panel = QWidget()
    layout = QVBoxLayout(panel)
    buttons = QHBoxLayout()
    draw_btn = QPushButton("Draw transect")
    draw_btn.setToolTip("Click the transect's points on the map, double-click the last one. Then drag the line to "
                        "move it, an end to turn and stretch it around the other end, the band's edge to change "
                        "its width, its points with the layer's vertex tool. Several can be drawn: a click on one shows it "
                        "here, Ctrl+C / Ctrl+V on the map copy and paste it, Delete removes it (also with a right "
                        "click on it). "
                        "From the 3D view it switches to the map first")
    clear_btn = QPushButton("Clear")
    clear_btn.setToolTip("Remove the transect shown (the selected one, cyan on the map)")
    buttons.addWidget(draw_btn)
    buttons.addWidget(clear_btn)
    save_btn, load_btn = QPushButton("Save"), QPushButton("Load")
    save_btn.setToolTip("Save the transect shown (line, band width, cells) as GeoJSON")
    load_btn.setToolTip("Load a transect saved with Save (or any GeoJSON line), added to the others")
    buttons.addWidget(save_btn)
    buttons.addWidget(load_btn)
    buttons.addStretch()
    layout.addLayout(buttons)
    # a form: the settings' names on the left, their controls lined up on the right
    form = QGridLayout()
    form.setColumnStretch(2, 1)
    show_box = QComboBox()
    show_box.addItems(["particles", "concentration", "both"])
    show_box.setCurrentText("both")
    conc_box = QComboBox()
    conc_box.addItems(["this frame"] + [f"{p} mean" for p in periods])
    conc_box.setToolTip("Water concentration of the frame shown, or its mean over the period the frame is in")
    width_box = _StepBox(width_km, step=0.1, fast=1.0, lo=0.1, hi=50.0, decimals=1, suffix=" km",
                         tooltip="Width of the band around the transect (a new one: 5 % of its length)",
                         on_change=lambda v: _on_width(v))
    filtered_btn = ParticlesChoice(only=True, tip="Only the particles that pass the filters (Filter panel: "
                                                  "variables, areas), as on the map, or all of them; the others "
                                                  "then light gray")
    filtered_btn.toggled.connect(lambda on: update())
    cell_boxes = {
        "along": _StepBox(cells["along"], step=1, fast=5, lo=2, hi=500,
                          tooltip="Concentration cells along the transect", on_change=lambda v: _on_cells("along", v)),
        "depth": _StepBox(cells["depth"], step=1, fast=5, lo=2, hi=500,
                          tooltip="Concentration cells from the surface to the seafloor",
                          on_change=lambda v: _on_cells("depth", v)),
    }
    controls = [
        ("show", show_box),
        ("particles", filtered_btn),
        ("concentration", conc_box),
        ("band width", width_box),
        ("cells along", cell_boxes["along"]),
        ("cells in depth", cell_boxes["depth"]),
    ]
    for i, (name, widget) in enumerate(controls):
        form.addWidget(QLabel(name), i, 0)
        form.addWidget(widget, i, 1)
    layout.addLayout(form)
    figure = Figure(figsize=(5, 3), layout="constrained")
    canvas = FigureCanvasQTAgg(figure)
    canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    layout.addWidget(canvas)
    dock = add_dock(panel, name="Transect", area="right", visible=False)

    def _geometry():
        """the transect in metres (azimuthal equidistant around it): vertices, cumulative distance, transformer"""
        if state["sel"] is None or state["sel"] >= len(line_layer.data):
            return None
        v = np.asarray(line_layer.data[state["sel"]])[:, -2:]
        lon, lat = from_display_xy(v[:, 0], v[:, 1], projection)
        crs = pyproj.CRS(proj="aeqd", lat_0=float(np.mean(lat)), lon_0=float(np.mean(lon)), datum="WGS84")
        to_m = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        xy = np.column_stack(to_m.transform(lon, lat))
        xy = xy[np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 0]]
        if len(xy) < 2:
            return None
        cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        # the seafloor every ~1/400 of the length
        s = np.linspace(0.0, cum[-1], 400)
        sx, sy = np.interp(s, cum, xy[:, 0]), np.interp(s, cum, xy[:, 1])
        s_lon, s_lat = to_m.transform(sx, sy, direction="INVERSE")
        return {"xy": xy, "cum": cum, "to_m": to_m, "s": s, "seafloor": viewer_io.seafloor_depth_at(s_lon, s_lat, seafloor_beyond)}

    def _along(geom, px, py):
        """distance along the transect and from it (m) of points; NaN beyond its two ends"""
        return viewer_io.transect_along(geom["xy"], geom["cum"], px, py)

    def _draw_band():
        if viewer.dims.ndisplay == 3:  # napari cannot add 2D shapes in 3D: drawn back on the map
            state["band_pending"] = True
            return
        state["band_pending"] = False
        geom, half = state["geom"], state["width"] / 2
        band_layer.data = []
        if geom is None:
            return
        ring = _band_ring(geom["xy"], half)
        # ~200 points along the outline, so it follows the map projection
        seg = np.hypot(*np.diff(ring, axis=0).T)
        step = max(np.sum(seg) / 200, 1e-9)
        ring = np.vstack([ring[k] + np.linspace(0.0, 1.0, max(int(np.ceil(seg[k] / step)), 1), endpoint=False)[:, None]
                          * (ring[k + 1] - ring[k]) for k in range(len(seg))] + [ring[-1:]])
        r_lon, r_lat = geom["to_m"].transform(ring[:, 0], ring[:, 1], direction="INVERSE")
        band_layer.add_polygons([np.column_stack(to_display_xy(r_lon, r_lat, projection))])

    def _band_ring(xy, half):
        """outline of the points within half of the line (m): round on the outside of a bend,
        a corner on the inside, flat at the two ends; closed"""
        d = np.diff(xy, axis=0)
        n = np.column_stack([-d[:, 1], d[:, 0]]) / np.hypot(*d.T)[:, None]  # left normals
        sides = []
        for s in (1.0, -1.0):
            pts = [xy[0] + s * half * n[0]]
            for k in range(1, len(xy) - 1):
                na, nb = s * n[k - 1], s * n[k]
                if s * (d[k - 1, 0] * d[k, 1] - d[k - 1, 1] * d[k, 0]) > 0:  # inside of the bend: the edges meet
                    pts.append(xy[k] + half * (na + nb) / max(1.0 + na @ nb, 0.25))
                else:
                    a0 = np.arctan2(na[1], na[0])
                    da = (np.arctan2(nb[1], nb[0]) - a0 + np.pi) % (2 * np.pi) - np.pi
                    a = a0 + np.linspace(0.0, da, max(int(abs(da) / 0.15), 1) + 1)
                    pts.extend(xy[k] + half * np.column_stack([np.cos(a), np.sin(a)]))
            pts.append(xy[-1] + s * half * n[-1])
            sides.append(np.array(pts))
        return np.vstack([sides[0], sides[1][::-1], sides[0][:1]])

    viewer.dims.events.ndisplay.connect(
        lambda event: QTimer.singleShot(0, _draw_band) if viewer.dims.ndisplay == 2 and state.get("band_pending") else None)

    def _in_band(rows, t_index):
        """(index into rows, distance along the transect in m) of the rows inside the band at t_index"""
        geom = state["geom"]
        lon, lat = frames.lon[rows, t_index], frames.lat[rows, t_index]
        # a box around the band first, in degrees
        g_lon, g_lat = geom["to_m"].transform(geom["xy"][:, 0], geom["xy"][:, 1], direction="INVERSE")
        m_lat = state["width"] / 2 / 111_000 * 1.5
        m_lon = m_lat / max(np.cos(np.radians(np.max(np.abs(g_lat)))), 0.05)
        near = np.nonzero((lon >= np.min(g_lon) - m_lon) & (lon <= np.max(g_lon) + m_lon)
                          & (lat >= np.min(g_lat) - m_lat) & (lat <= np.max(g_lat) + m_lat))[0]
        if not len(near):
            return near, np.empty(0)
        px, py = geom["to_m"].transform(lon[near], lat[near])
        along, across = _along(geom, np.asarray(px), np.asarray(py))
        inside = np.isfinite(along) & (across <= state["width"] / 2)
        return near[inside], along[inside]

    def _filters_active():
        row_mask, var_filter = get_filters()
        return row_mask is not None or var_filter is not None

    def _rows_at(t_index, rows):
        """rows (of the given ones) that pass the variable filters at t_index"""
        _, var_filter = get_filters()
        keep = np.ones(len(rows), dtype=bool)
        for var, items, _text in var_filter or []:
            frames.ensure_loaded(var)
            keep &= viewer_io.value_filter_mask(frames.extra[var][rows, t_index], items)
        return rows[keep]

    def _band_points():
        """(distance along, seafloor depth, area) of points on a regular grid (at most ~40000) over the band,
        in m; for the water volume of the concentration cells"""
        geom, half = state["geom"], state["width"] / 2
        key = (id(geom), half)
        if state.get("band_points") is not None and state["band_points"][0] == key:
            return state["band_points"][1]
        px, py, along, area = viewer_io.transect_band_grid(geom["xy"], geom["cum"], half)
        p_lon, p_lat = geom["to_m"].transform(px, py, direction="INVERSE")
        floor = (np.nan_to_num(viewer_io.seafloor_depth_at(p_lon, p_lat, seafloor_beyond)) if len(px)
                 else np.empty(0))
        out = (along, floor, area)
        state["band_points"] = (key, out)
        return out

    def _conc_section(t_index):
        """(distance edges km, depth edges m, water concentration (depth, distance)), weight per m3 of water;
        the mean over the period of t_index with a period mean chosen"""
        geom = state["geom"]
        length = geom["cum"][-1]
        x_edges = np.linspace(0.0, length, cells["along"] + 1)
        p_along, p_floor, p_area = _band_points()
        deep = max(float(p_floor.max()) if len(p_floor) else 0.0, 1.0)
        z_edges = np.linspace(0.0, deep, cells["depth"] + 1)
        if conc_box.currentIndex() > 0:
            period = periods[conc_box.currentIndex() - 1]
            if period not in period_edges:
                period_edges[period] = viewer_io.period_edges(
                    frames.time, viewer_io.PERIOD_FREQ[period]).values.astype("datetime64[ns]")
            edges = period_edges[period]
            k = int(np.clip(np.searchsorted(edges, frames.time[t_index], side="right") - 1, 0, len(edges) - 2))
            t_list = np.nonzero((frames.time >= edges[k]) & (frames.time < edges[k + 1]))[0]
            k, label = (period, k), f"{period} mean"
        else:
            k, t_list, label = None, [t_index], "this frame"
        filtered = filtered_btn.isChecked() and _filters_active()
        row_mask, var_filter = get_filters()
        key = (id(geom), state["width"], tuple(cells.values()), k if k is not None else ("frame", t_index),
               filtered and (id(row_mask), str(var_filter)))
        if state["conc_cache"] is not None and state["conc_cache"][0] == key:
            return state["conc_cache"][1]
        all_rows = np.arange(frames.lon.shape[0])
        rows = all_rows[row_mask] if filtered and row_mask is not None else all_rows
        mass = np.zeros((len(z_edges) - 1, len(x_edges) - 1))

        def band_mass(t):
            rows_t = _rows_at(t, rows) if filtered else rows
            idx, along = _in_band(rows_t, t)
            if not len(idx):
                return None
            r = rows_t[idx]
            # the output time from the file when the run is too large to load all (each ~4 bytes per
            # particle and output time)
            w = np.nan_to_num(np.asarray(frames.values_at("mass", t, r, wait=False), dtype=float))
            depth = -np.nan_to_num(np.asarray(frames.values_at("z", t, r, wait=False), dtype=float))
            water = np.ones(len(r), dtype=bool)
            if len(is_sediment):
                sp = np.clip(np.nan_to_num(frames.values_at("specie", t, r, wait=False)), 0, len(is_sediment) - 1).astype(int)
                water = ~is_sediment[sp]
            return viewer_io.transect_mass(along[water], depth[water], w[water], x_edges, z_edges)

        # a period mean on CORES threads (a week of 2-hourly output: 2.3 -> 0.4 s) when the values are in
        # memory; read from the file (a large run) one output time after the other
        in_memory = all(v in frames.extra for v in ("mass", "z", "specie")[:3 if len(is_sediment) else 2])
        if filtered:
            for var, _items, _text in var_filter or []:
                in_memory &= frames.ensure_loaded(var)
        if in_memory and len(t_list) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(viewer_io.CORES) as pool:
                parts = list(pool.map(band_mass, t_list))
        else:
            parts = map(band_mass, t_list)
        for h in parts:
            if h is not None:
                mass += h
        mass /= max(len(t_list), 1)
        volume = viewer_io.transect_volume(x_edges, z_edges, p_along, p_floor, p_area)
        with np.errstate(divide="ignore", invalid="ignore"):
            conc = np.where(volume > 0, mass / volume, np.nan)
        out = (x_edges / 1000, z_edges, conc, label)
        state["conc_cache"] = (key, out)
        return out

    # frame updates (playback, held arrows) at most every TRANSECT_MIN_S, the latest frame then: a full
    # matplotlib redraw per frame held the map back; other updates at once
    throttle = {"last": 0.0, "pending": None}
    throttle_timer = QTimer(dock)
    throttle_timer.setSingleShot(True)
    throttle_timer.timeout.connect(lambda: update(throttle["pending"], now=True))

    def update(t_index=None, now=False):
        try:
            if not dock.isVisible():
                return
        except RuntimeError:  # the panel deleted (napari's ×)
            return
        if t_index is not None and not now:
            wait = throttle["last"] + TRANSECT_MIN_S - time.monotonic()
            if wait > 0:
                throttle["pending"] = t_index
                if not throttle_timer.isActive():
                    throttle_timer.start(int(wait * 1000) + 1)
                return
        throttle_timer.stop()
        throttle["last"] = time.monotonic()
        t_index = get_current_t_index() if t_index is None else t_index
        filtered_btn.set_active(_filters_active(), quiet=True)
        geom = state["geom"]
        figure.clear()
        ax = figure.add_subplot()
        ax.set_xlabel("distance along the transect (km)")
        ax.set_ylabel("depth (m)")
        if geom is None:
            ax.set_title("Draw a transect on the map", fontsize=9)
            canvas.draw_idle()
            return
        show = show_box.currentText()
        title = [p for p in (compound, time_labels[t_index]) if p]
        if show in ("concentration", "both"):
            x_km, z_edges, conc, label = _conc_section(t_index)
            top = np.nanmax(conc) if np.isfinite(conc).any() else 0.0
            # the colour range kept while playing, raised only when a time step goes above it; anew for
            # another transect, band width or concentration
            key = (id(geom), state["width"], label)
            if state.get("conc_top_key") != key or top > state.get("conc_top", 0.0):
                state["conc_top_key"], state["conc_top"] = key, top
            if top > 0:
                top = state["conc_top"]
                mesh = ax.pcolormesh(x_km, z_edges, np.where(conc > 0, conc, np.nan), cmap="YlOrRd",
                                     norm=LogNorm(vmin=top / 1e4, vmax=top), zorder=1.5)
                figure.colorbar(mesh, ax=ax, label=f"{WATER_CONCENTRATION_UNITS} ({label})", pad=0.01)
            else:
                title.append(f"no water concentration ({label})")
        n_shown = 0
        active = _filters_active()
        # every particle the filters let through, not only the map's (thinned while playing: at most its
        # max particles, all over the domain or in the view)
        row_mask, _ = get_filters()
        rows = np.arange(frames.lon.shape[0])
        rows = _rows_at(t_index, rows[row_mask] if row_mask is not None else rows)
        if show in ("particles", "both") and active and not filtered_btn.isChecked():
            # all particles: the ones the filters leave out light gray, under the filtered ones
            idx_all, along_all = _in_band(np.arange(frames.lon.shape[0]), t_index)
            others = ~np.isin(idx_all, rows)
            if others.any():
                z_o = np.asarray(frames.values_at("z", t_index, idx_all[others], wait=False), dtype=float)
                ax.scatter(along_all[others] / 1000, -np.nan_to_num(z_o), s=6, c="0.75", edgecolors="none",
                           zorder=3)
                n_shown += int(others.sum())
        if show in ("particles", "both") and len(rows):
            idx, along = _in_band(rows, t_index)
            if len(idx):
                z = np.asarray(frames.values_at("z", t_index, rows[idx], wait=False), dtype=float)
                # Color by's colours (of every one, drawn on the map or not), else dark gray on the white plot
                colors = colors_at(rows[idx], t_index) if colors_at is not None else None
                if colors is None:
                    colors = "0.25"
                ax.scatter(along / 1000, -np.nan_to_num(z), s=6, c=colors, edgecolors="none", zorder=3)
                n_shown += len(idx)
            title.append(f"{n_shown} particles")
        s_km, floor = geom["s"] / 1000, geom["seafloor"]
        deep = float(np.nanmax(floor)) if np.isfinite(floor).any() else 0.0
        # from the seafloor only (the deepest in the band, as the concentration cells), not the particles:
        # the depth axis stays put while they move
        band_along, band_floor = _band_points()[:2]
        bottom = max(deep, float(band_floor.max()) if len(band_floor) else 0.0, 10.0) * 1.05
        if np.isfinite(floor).any():
            # dark: below the deepest water across the band (no concentration cell there); light: the band
            # deeper than under the line (cells there over it)
            floor = np.nan_to_num(floor, nan=0.0)
            deepest = floor.copy()
            np.maximum.at(deepest, np.clip(np.searchsorted(geom["s"], band_along), 0, len(floor) - 1), band_floor)
            ax.fill_between(s_km, floor, deepest, color="0.82", zorder=1, linewidth=0)
            ax.fill_between(s_km, deepest, bottom, color="0.55", zorder=2, linewidth=0)
        for c in np.linspace(0.0, geom["cum"][-1] / 1000, cells["along"] + 1)[1:-1]:  # the cells along
            ax.axvline(c, color="0.7", linestyle=":", linewidth=0.8)
        bends = geom["cum"][1:-1] / 1000
        if len(bends):  # the transect's bends: marks on the surface
            ax.plot(bends, np.zeros(len(bends)), "v", color="0.3", markersize=5, clip_on=False, zorder=4)
        ax.set_xlim(0, geom["cum"][-1] / 1000)
        ax.set_ylim(bottom, 0)
        title.append(f"within {state['width'] / 2000:g} km")
        ax.set_title(", ".join(title), fontsize=9)
        canvas.draw_idle()

    def _on_cells(axis, value):
        cells[axis] = int(value)
        update()

    def _on_width(value):
        state["width"] = value * 1000.0
        if state["sel"] is not None and state["sel"] < len(state["widths"]):
            state["widths"][state["sel"]] = state["width"]
        _draw_band()
        update()

    def _recolor():
        """the selected transect cyan, the others gray"""
        if len(line_layer.data):
            colors = np.tile([0.7, 0.7, 0.7, 0.8], (len(line_layer.data), 1))
            if state["sel"] is not None:
                colors[state["sel"]] = [0.0, 1.0, 1.0, 1.0]
            line_layer.edge_color = colors

    def _select(i):
        """transect i (None: none) the one in the panel, with its band on the map"""
        state["sel"] = i
        _recolor()
        try:
            frames.load_in_background("z")  # until then each output time's depth from the file
            state["geom"] = _geometry()
        except Exception:
            import traceback
            log(f"transect failed:\n{traceback.format_exc()}")
            state["geom"] = None
        if i is not None:
            if state["widths"][i] is None:  # a new one: a band 5 % of its length wide
                length = state["geom"]["cum"][-1] if state["geom"] is not None else 0.0
                state["widths"][i] = float(np.clip(round(0.05 * length / 100) / 10, 0.1, 50.0)) * 1000.0
            state["width"] = state["widths"][i]
            width_box.set_value(state["width"] / 1000)
        _draw_band()
        update()

    def _on_line_changed():
        if getattr(line_layer, "_is_creating", False):
            return
        if line_layer.mode == "add_polyline":
            line_layer.mode = "pan_zoom"
            if state["layer_before"] is not None:
                viewer.layers.selection.active = state["layer_before"]
        n, widths, sel = len(line_layer.data), state["widths"], state["sel"]
        if n > len(widths):  # drawn (or pasted with napari's own tools): the newest selected
            widths.extend([None] * (n - len(widths)))
            sel = n - 1
        elif n < len(widths):  # removed with napari's own tools
            del widths[n:]
        if sel is not None and sel >= n:
            sel = n - 1 if n else None
        _select(sel)

    def _on_draw():
        if viewer.dims.ndisplay == 3:  # napari draws shapes on the map only: back to it, then draw
            viewer.dims.ndisplay = 2
            QTimer.singleShot(300, _on_draw)
            return
        dock.setVisible(True)
        list_when_used.now(line_layer)
        if viewer.layers.selection.active is not line_layer:
            state["layer_before"] = viewer.layers.selection.active
        viewer.layers.selection.active = line_layer
        line_layer.mode = "add_polyline"

    def _on_clear():
        """the selected transect removed, the last of the others selected"""
        i = state["sel"]
        if i is None or i >= len(line_layer.data):
            return
        del state["widths"][i]
        data = list(line_layer.data)
        del data[i]
        state["sel"] = len(data) - 1 if data else None
        line_layer.data = data

    def _feature():
        """the selected transect as a GeoJSON feature (line, band width, cells); None without one"""
        if state["sel"] is None or state["sel"] >= len(line_layer.data):
            return None
        v = np.asarray(line_layer.data[state["sel"]])[:, -2:]
        lon, lat = from_display_xy(v[:, 0], v[:, 1], projection)
        return {"type": "Feature",
                "geometry": {"type": "LineString",
                             "coordinates": [[round(float(a), 6), round(float(b), 6)] for a, b in zip(lon, lat)]},
                "properties": {"band_width_km": state["width"] / 1000, "cells_along": cells["along"],
                               "cells_depth": cells["depth"]}}

    def _line_of(obj):
        """(lon/lat coordinates, properties) of the first line in GeoJSON obj"""
        features = obj.get("features", [obj]) if obj.get("type") == "FeatureCollection" else [obj]
        feature = next(f for f in features if (f.get("geometry") or f).get("type") == "LineString")
        coords = np.asarray((feature.get("geometry") or feature)["coordinates"], dtype=float)
        return coords, feature.get("properties") or {}

    def _add(coords, props, apart=False):
        """a transect of lon/lat coords added and selected, its band width from props (else 5 % of its
        length); apart: moved down and right off any transect at the same place (a paste)"""
        row, col = to_display_xy(coords[:, 0], coords[:, 1], projection)
        v = np.column_stack([row, col])
        step = 20.0 / max(_camera(viewer).zoom, 1e-12)  # 20 pixels
        while apart and any(len(w) == len(v) and np.allclose(np.asarray(w)[:, -2:], v, atol=step / 4)
                            for w in line_layer.data):
            v = v + step
        width = props.get("band_width_km")
        state["widths"].append(None if width is None else float(np.clip(float(width), 0.1, 50.0)) * 1000)
        state["sel"] = len(state["widths"]) - 1
        list_when_used.now(line_layer)
        line_layer.add_paths([v])

    def _on_save():
        feature = _feature()
        if feature is None:
            return
        path, _ = QFileDialog.getSaveFileName(panel, "Save transect", state.get("dir", ""), "GeoJSON (*.geojson)")
        if not path:
            return
        if not path.lower().endswith((".geojson", ".json")):
            path += ".geojson"
        with open(path, "w") as fh:
            json.dump(feature, fh, indent=1)
        state["dir"] = os.path.dirname(path)
        log(f"transect saved: {path}")

    def _on_load():
        path, _ = QFileDialog.getOpenFileName(panel, "Load transect", state.get("dir", ""),
                                              "GeoJSON (*.geojson *.json)")
        if not path:
            return
        state["dir"] = os.path.dirname(path)
        try:
            with open(path) as fh:
                coords, props = _line_of(json.load(fh))
        except (OSError, ValueError, KeyError, StopIteration, AttributeError) as err:
            QMessageBox.warning(panel, "Load transect", f"No transect line in {path}:\n{err}")
            return
        for axis in cells:
            if f"cells_{axis}" in props:
                cells[axis] = int(np.clip(int(props[f"cells_{axis}"]), 2, 500))
                cell_boxes[axis].set_value(cells[axis])
        _add(coords, props)
        log(f"transect loaded: {path}")

    def _on_copy():  # as GeoJSON text: pasted in this or another alibi, or anywhere as text
        feature = _feature()
        if feature is not None:
            QApplication.clipboard().setText(json.dumps(feature))
            log("transect copied")

    def _on_paste():
        try:
            coords, props = _line_of(json.loads(QApplication.clipboard().text()))
        except (ValueError, KeyError, StopIteration, AttributeError, TypeError):
            log("paste: no transect in the clipboard")
            return
        dock.setVisible(True)
        _add(coords, props, apart=True)
        log("transect pasted")

    def _on_delete():
        """Delete on the map: the selected transect removed, once confirmed; with a layer's tool on (an area
        being edited, ...) napari's own Delete instead, which this key would otherwise take from it"""
        active = viewer.layers.selection.active
        if getattr(active, "mode", "pan_zoom") != "pan_zoom":
            if hasattr(active, "remove_selected"):
                active.remove_selected()
            return
        _confirm_delete()

    def _confirm_delete():
        if state["sel"] is None:
            return
        answer = QMessageBox.question(panel, "Delete transect", "Delete the selected transect (cyan on the map)?",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer == QMessageBox.Yes:
            _on_clear()

    def _px_from(v, pos):
        """distance (screen pixels) of display position pos from the line through display points v"""
        a, d = v[:-1], np.diff(v, axis=0)
        t = np.clip(((pos - a) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-30), 0.0, 1.0)
        return float(np.min(np.hypot(*(a + t[:, None] * d - pos).T))) * _camera(viewer).zoom

    def _grab(event):
        """('end0'/'end1', None) with the pointer on an end of the selected transect, ('width', None) on its
        band's edge, ('move', None) on it, ('pick', i) on transect i, another one (within a few pixels),
        else (None, None)"""
        active = viewer.layers.selection.active
        if (not len(line_layer.data) or viewer.dims.ndisplay == 3 or not line_layer.visible
                or getattr(active, "mode", "pan_zoom") != "pan_zoom"):  # not while a layer's tool is on
            return None, None
        pos = np.asarray(event.position, dtype=float)[list(viewer.dims.displayed)]
        sel, geom = state["sel"], state["geom"]
        if sel is not None and geom is not None:
            ends = np.asarray(line_layer.data[sel], dtype=float)[[0, -1], -2:]
            in_px = np.hypot(*(ends - pos).T) * _camera(viewer).zoom
            if in_px.min() < 8:
                return f"end{int(np.argmin(in_px))}", None
            near = pos + [0.0, 6.0 / max(_camera(viewer).zoom, 1e-12)]  # 6 pixels to the right
            lon, lat = from_display_xy([pos[0], near[0]], [pos[1], near[1]], projection)
            x, y = geom["to_m"].transform(lon, lat)
            tol = float(np.hypot(x[1] - x[0], y[1] - y[0]))
            _, across = _along(geom, np.array([x[0]]), np.array([y[0]]))
            across, half = float(across[0]), state["width"] / 2
            if abs(across - half) < tol and abs(across - half) < across:
                return "width", None
            if across < tol:
                return "move", None
        for i, v in enumerate(line_layer.data):
            if i != sel and len(v) > 1 and _px_from(np.asarray(v, dtype=float)[:, -2:], pos) < 6:
                return "pick", i
        return None, None

    def _hover(_viewer, event):
        if event.is_dragging:
            return
        kind, _ = _grab(event)
        if kind == state.get("hover"):
            return
        state["hover"] = kind
        active = viewer.layers.selection.active
        viewer.cursor.style = ({"move": "pointing", "pick": "pointing", "width": "cross", "end0": "crosshair",
                                "end1": "crosshair"}.get(kind) or getattr(active, "cursor", "standard"))
        set_canvas_status(viewer, "transect", {"move": "drag: move the transect",
                                               "pick": "click: this transect in the panel, drag: move it",
                                               "width": "drag: the band's width",
                                               "end0": "drag: turn and stretch it around the other end",
                                               "end1": "drag: turn and stretch it around the other end"}.get(kind, ""))

    def _set_line(line):
        data = list(line_layer.data)
        data[state["sel"]] = line
        line_layer.data = data

    def _drag(_viewer, event):
        """drag the selected transect (on it), an end (turned and stretched around the other end) or the
        band's edge (its width), not the map; another transect: selected, and dragged too"""
        kind, i = _grab(event)
        if kind is not None and event.button == 2:  # right click on a transect: its menu
            if kind == "pick":
                _select(i)
            from qtpy.QtGui import QCursor
            menu = QMenu(viewer.window._qt_viewer.canvas.native)
            menu.addAction("Copy\tCtrl+C", _on_copy)
            menu.addAction("Paste\tCtrl+V", _on_paste)
            menu.addAction("Delete…\tDelete", _confirm_delete)
            menu.popup(QCursor.pos())  # not exec(): no nested event loop inside napari's mouse event
            state["menu"] = menu  # kept alive while shown
            return
        if kind is None or event.button != 1:
            return
        if kind == "pick":
            _select(i)
            kind = "move"
        displayed = list(viewer.dims.displayed)
        start = np.asarray(event.position, dtype=float)[displayed]
        line0 = np.asarray(line_layer.data[state["sel"]], dtype=float)
        band0 = [np.asarray(b, dtype=float) for b in band_layer.data]
        pan = _camera(viewer).mouse_pan
        _camera(viewer).mouse_pan = False
        try:
            yield
            while event.type == "mouse_move":
                pos = np.asarray(event.position, dtype=float)[displayed]
                if kind == "move":  # the band along with it; its plot once the line stops
                    _set_line(line0 + np.r_[np.zeros(line0.shape[1] - 2), pos - start])
                    band_layer.data = [b + np.r_[np.zeros(b.shape[1] - 2), pos - start] for b in band0]
                elif kind in ("end0", "end1"):  # every point turned and scaled around the other end, as on screen
                    to_c = lambda rc: rc[..., 0] + 1j * rc[..., 1]
                    grabbed, pivot = (line0[0, -2:], line0[-1, -2:]) if kind == "end0" else (line0[-1, -2:], line0[0, -2:])
                    if np.hypot(*(grabbed - pivot)) > 0 and np.hypot(*(pos - pivot)) > 0:
                        z = to_c(pivot) + (to_c(line0[:, -2:]) - to_c(pivot)) * (to_c(pos) - to_c(pivot)) / (to_c(grabbed) - to_c(pivot))
                        line = line0.copy()
                        line[:, -2], line[:, -1] = z.real, z.imag
                        _set_line(line)
                        band_layer.data = []  # drawn again for the new line once it stops
                else:
                    geom = state["geom"]
                    lon, lat = from_display_xy([pos[0]], [pos[1]], projection)
                    x, y = geom["to_m"].transform(lon, lat)
                    _, across = _along(geom, np.asarray(x), np.asarray(y))
                    if np.isfinite(across[0]):
                        width_km = float(np.clip(round(2 * across[0] / 100) / 10, 0.1, 50.0))
                        if width_km != width_box.value:
                            width_box.set_value(width_km)
                            state["width"] = width_km * 1000.0
                            _draw_band()
                yield
        finally:
            _camera(viewer).mouse_pan = pan
        if kind == "width":
            _on_width(state["width"] / 1000)

    viewer.mouse_move_callbacks.append(_hover)
    viewer.mouse_drag_callbacks.append(_drag)
    # Ctrl+C / Ctrl+V / Delete on the map, while the panel is shown
    try:
        from qtpy.QtGui import QShortcut
    except ImportError:
        from qtpy.QtWidgets import QShortcut
    from qtpy.QtGui import QKeySequence
    from qtpy.QtWidgets import QApplication
    shortcuts = []
    for keys, action in ((QKeySequence.Copy, _on_copy), (QKeySequence.Paste, _on_paste),
                         (Qt.Key_Delete, _on_delete)):
        shortcut = QShortcut(QKeySequence(keys), viewer.window._qt_viewer.canvas.native)
        shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        shortcut.setEnabled(False)
        shortcut.activated.connect(action)
        shortcuts.append(shortcut)
    draw_btn.clicked.connect(_on_draw)
    clear_btn.clicked.connect(_on_clear)
    save_btn.clicked.connect(lambda: _on_save())
    load_btn.clicked.connect(lambda: _on_load())
    show_box.currentTextChanged.connect(lambda _text: update())
    conc_box.currentIndexChanged.connect(lambda _i: update())
    line_layer.events.data.connect(_debounce(_on_line_changed, delay_ms=200))
    def _panel_shown(visible):  # the transect line and band only with the panel
        for layer in (line_layer, band_layer):
            layer.visible = visible
        for shortcut in shortcuts:
            shortcut.setEnabled(visible)
        if visible:
            update()
    dock.visibilityChanged.connect(_panel_shown)

    def _on_top():  # over everything, the particles too (in 3D drawn last too, after the particles 3D)
        top = [layer for layer in (band_layer, line_layer) if layer in viewer.layers]
        n = len(viewer.layers)
        if top and [viewer.layers.index(layer) for layer in top] != list(range(n - len(top), n)):
            for layer in top:
                viewer.layers.move(viewer.layers.index(layer), len(viewer.layers))
    for event in (viewer.layers.events.inserted, viewer.layers.events.moved):
        event.connect(lambda event: QTimer.singleShot(0, _on_top))  # after the change itself
    update.dock = dock
    return update


def main():
    # Mitigation, not a real fix, for a native "Fatal Python error:
    # none_dealloc" crash seen repeatedly during long sustained Play
    # sessions -- confirmed via 3 separate crash tracebacks to land at 3
    # DIFFERENT call sites (napari's dock-widget sizeHint, our own
    # _tick/_set_frame, napari's qt_main_window eventFilter), all several
    # thousand frames into Play, all bottoming out in the same generic Qt
    # dispatch chain (qtpy's possibly_static_exec -> qt_event_loop.run).
    # That pattern -- same symptom, different unrelated call site each
    # time, always deep in Qt/Shiboken's own machinery -- matches CPython's
    # cyclic GC racing with PySide6/Shiboken's object lifecycle: a GC pass
    # corrupts a Qt-backed object's refcount, and the crash only surfaces
    # later, at whatever unrelated spot next touches it. Disabling the
    # cyclic collector removes the only window that race has to occur in.
    # Trade-off: reference cycles (Qt signal/slot closures, matplotlib
    # Figure/Axes back-references -- both common in this file) won't be
    # automatically reclaimed anymore, so memory can grow slowly over a
    # very long session; acceptable here since this is an interactive
    # desktop viewer, not a long-lived server.
    import gc
    gc.disable()

    args = parse_args()
    args.land, args.extra_land = args.land[0], [k for k in dict.fromkeys(args.land[1:]) if k not in (args.land[0], "auto")]
    if args.land == "osm":
        args.land, args.coastline = "gshhg", "osm"
    config_file = viewer_io.apply_config(args.config)
    if args.demo:
        import make_demo
        demo = Path(alibi_config.settings()["cache"]["dir"]) / "alibi_demo.nc"
        if not demo.exists() or demo.stat().st_mtime < Path(make_demo.__file__).stat().st_mtime:
            make_demo.write(demo)
        args.input = demo
    viewer_io.COASTLINE = args.coastline
    LAND_LAYER_NAMES["gshhg"] = f"land ({viewer_io.COASTLINE_NAMES[args.coastline]})"
    args.max_particles_playing = args.max_particles_playing or None  # 0: no cap
    if args.sprite:  # each picture is drawn on the CPU
        args.max_particles_playing = min(args.max_particles_playing or 1000, 1000)
    CONC_SCALE["log"] = args.conc_scale == "log"
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = args.log_file or Path("alibi_logs") / f"alibi_{stamp}.log"
    _DEBUG[0] = args.debug
    _VERBOSE_LOG[0] = args.verbose_log
    _setup_crash_logging(log_path, sys.argv)
    log(f"args: {vars(args)}")
    log(f"settings: {config_file or 'built-in defaults (no config file)'}")
    viewer_io.MESSAGE = lambda msg: log(msg, show=True)  # downloads, copies: worth seeing
    viewer_io.CONC_CACHE_PLACE = alibi_config.settings()["cache"]["concentration"]

    if args.clear_cache:
        removed = viewer_io.clear_concentration_cache(args.input)
        log(f"--clear-cache: removed {removed} cached concentration file(s)")

    projection = None if args.projection == "auto" else Projection(args.projection)  # auto: once the particles are read
    if projection is not None:
        log(f"Display projection: {projection.name} (scale={projection.scale})")
    if args.projection != "latlon" and args.grid == "havtrykk":
        log("WARNING: --grid havtrykk's concentration raster cannot be "
            "reprojected (napari Image layers only support affine "
            "scale+translate) -- it will render in plain lat/lon while "
            "other layers use --projection; use --grid norkyst for a "
            "fully consistent projected view.", show=True)

    import ladim_io
    import parcels_io
    if parcels_io.parcels_path(args.input):
        ds = parcels_io.open_parcels(args.input, step_hours=args.output_step, every=args.every,
                                     start=args.start, end=args.end)
        args.subset_key = {"subset": (args.start, args.end, args.output_step, args.every, str(args.input))}
        lon = ds.attrs["odv_ragged"]["lon"]
        fill = lon.spans.n_values / lon.size
        args.compact = 8 * lon.size > 1e9 and fill < 0.5
        if args.compact:
            log(f"Particles in {fill:.0%} of the (particle, output time) slots: kept compact, each particle's "
                f"active output times only")
    elif ladim_io.ladim_files(args.input):
        ds = ladim_io.open_ladim(args.input, step_hours=args.output_step or 1, every=args.every,
                                 grid_file=args.grid_file, start=args.start, end=args.end)
        args.subset_key = {"subset": (args.start, args.end, args.output_step, args.every, args.grid_file,
                                      str(args.input))}
    else:
        files = viewer_io.opendrift_files(args.input)
        if not files:
            raise SystemExit(f"no files match {args.input}")
        if len(files) == 1:
            ds = viewer_io.open_trajectory_dataset(viewer_io.local_tmp_copy(
                files[0], skip_copy=not args.local_copy, tmp_dir=args.tmp_dir))
        else:
            ds = viewer_io.open_trajectory_files(files)
            args.subset_key = {"files": str(args.input)}
        ds_opened, key_opened = ds, getattr(args, "subset_key", {})
        while True:
            ds = ds_opened
            if args.start or args.end or args.output_step or args.every > 1:
                ds = viewer_io.subset_dataset(ds, start=args.start, end=args.end, step_hours=args.output_step,
                                              every=args.every)
                if args.start or args.end:
                    n_rows = ds.sizes["trajectory"]
                    ds = viewer_io.trim_inactive_rows(ds)
                    log(f"Rows with particles in the window: {ds.sizes['trajectory']} of {n_rows}")
                args.subset_key = {**key_opened, "subset": (args.start, args.end, args.output_step, args.every)}
                log(f"Loading {ds.sizes['trajectory']} particles x {ds.sizes['time']} output times "
                    f"({ds.time.values[0]} .. {ds.time.values[-1]})")
            # lon, lat, plus z, mass, specie when a concentration map is made at startup; float32 each; wanted:
            # with depth (transect, 3D) and the map positions when they are kept
            n_vars = 2 if args.conc_period == "particles" else 5
            n_values = ds.sizes["trajectory"] * ds.sizes["time"]
            # compact (each particle's active output times only) when large and mostly empty slots, e.g.
            # a long run with continuous release
            args.compact = False
            if 8 * n_values > 1e9:
                fill = viewer_io.estimate_fill(ds)
                args.compact = fill < 0.5
                log(f"Particles in about {fill:.0%} of the (particle, output time) slots"
                    + (": kept compact, each particle's active output times only" if args.compact else ""))
                if args.compact:
                    n_values = int(n_values * min(1.0, fill * 1.1))  # with a margin: a span can have gaps
            steps = _load_steps(ds, args.every)
            choices = viewer_io.load_memory_choices(n_vars * 4 * n_values, (n_vars + 3) * 4 * n_values, **steps)
            if choices is None:
                break
            message, fits, reductions = choices
            log(message)
            options = ["Continue as it is" if fits else "Load anyway (may run out of memory)"]
            for step, every, gb, gb_needed, lean in reductions:
                what = [f"--output-step {step:g}"] if step != steps["step_hours"] else []
                what += [f"--every {every}"] if every != args.every else []
                options.append(f"{' '.join(what)} + optimized memory: {gb_needed:.1f} GB (slower playback)" if lean
                               else f"{' '.join(what)}: about {gb:.1f} GB")
            options.append("Exit")
            picked = _choose_in_terminal(message + ".", options, default=0 if fits or len(options) == 2 else 1)
            if picked is None:  # no terminal: as before, the advice
                if not fits:
                    viewer_io.check_load_memory(n_vars * 4 * n_values, **steps)
                print(viewer_io.load_memory_hint((n_vars + 3) * 4 * n_values, **steps), flush=True)
                break
            if picked == len(options) - 1:
                raise SystemExit(0)
            if picked == 0:
                break
            step, every = reductions[picked - 1][:2]
            if step != steps["step_hours"]:
                args.output_step = step
            args.every = every
            log(f"Loading less, chosen at start-up: {options[picked].split(':')[0].split(' + ')[0]}")
            print(f"Next time, the same with: {options[picked].split(':')[0].split(' + ')[0]}", flush=True)
    viewer_io.validate_stitched_or_raise(ds)
    # the run's own Norkyst source: its local his files when reachable, else its THREDDS reader
    _his_dir = viewer_io.norkyst_his_dir_from_readers(ds)
    if _his_dir:
        viewer_io.NORKYST_HIS_DIR = _his_dir
        log(f"Norkyst velocities (neighbour arrows, current panel) from the run's his files in {_his_dir}")
    viewer_io.NORKYST_VELOCITY_URL = None if _his_dir else viewer_io.norkyst_url_from_readers(ds)
    if viewer_io.NORKYST_VELOCITY_URL:
        log(f"Norkyst velocities (neighbour arrows, current panel) from the run's reader "
            f"{viewer_io.NORKYST_VELOCITY_URL}")
    # skip runs (ocean_readers): Norkyst daily means by default; which reader a skip run used where
    # (hourly near Norway, daily elsewhere) is not in its output yet
    if (not _his_dir and not viewer_io.NORKYST_VELOCITY_URL and "ocean_readers" in ds.attrs
            and viewer_io._norkyst_daily_file_for_time(ds["time"].values[0])[0] is not None):
        viewer_io.NORKYST_DAILY = True
        log(f"Norkyst velocities (neighbour arrows, current panel): skip run, daily means in "
            f"{viewer_io.NORKYST_DAILY_DIR}; TOPAZ5 where the particle was on TOPAZ (norkyst_out)")
    # Norkyst velocities can be read: the run's THREDDS reader, or local files covering the run
    norkyst_velocities = (bool(viewer_io.NORKYST_VELOCITY_URL)
                          or viewer_io._norkyst_file_for_time(ds["time"].values[0])[0] is not None)
    if not norkyst_velocities:
        log("Norkyst velocities: not available (no Norkyst THREDDS reader in the run's metadata, "
            "no local his file for its first time in data.norkyst_his_dir)")
    global WATER_CONCENTRATION_UNITS, SEDIMENT_CONCENTRATION_UNITS, TOTAL_LABEL
    TOTAL_LABEL = f"total {viewer_io.weight_name(ds)}"
    _weight_units = viewer_io.particle_weight(ds)[2]
    if _weight_units != "ug":
        WATER_CONCENTRATION_UNITS = f"{_weight_units}/m³".strip()
        SEDIMENT_CONCENTRATION_UNITS = f"{_weight_units}/kg d.w.".strip()
    log(f"Concentration weight: {viewer_io.particle_weight(ds)}, species {viewer_io.species_names(ds)}")
    if not (
            args.show_water_concentration or args.show_sediment_concentration or args.show_total_mass
            or args.show_total_mass_sea or args.show_total_mass_land):
        # no concentration layer asked for: water, and sediment if there is any
        args.show_water_concentration = True
        args.show_sediment_concentration = any(
            n.lower().startswith("sed") for n in viewer_io.species_names(ds))
        log(f"No concentration layer asked for: water"
            f"{' and sediment' if args.show_sediment_concentration else ''} concentration")
    if args.grid is None:
        import model_grid
        source = args.grid_file or model_grid.model_grid_source(ds, primary_only=True)
        args.grid = "auto"
        if source is not None:
            try:
                import xarray as xr
                viewer_io._run_with_timeout(lambda: xr.open_dataset(source, decode_times=False).close(), 20)
                args.grid, args.grid_file = "model", source
            except Exception as e:
                log(f"Model grid {source} could not be opened ({e!r}); using --grid equal-area", show=True)
        log(f"No --grid given: {args.grid}")
    if args.grid == "model":
        import model_grid
        args.grid_file = args.grid_file or model_grid.model_grid_source(ds)
        if args.grid_file is None:
            raise SystemExit("--grid model: the output records no model file or URL (readers: "
                             f"{ds.attrs.get('readers')}); give it with --grid-file, or use --grid equal-area")
        log(f"Model grid source: {args.grid_file}")
    # row_mask, NOT ds.isel(trajectory=...): see bbox_particle_mask's own
    # docstring -- physically subsetting ds's trajectory axis here used
    # to make every later .values read (mass/z/specie, or even lon/lat a
    # second time) a scattered disk read instead of a contiguous one,
    # confirmed minutes slower on a real run. row_mask instead gets ANDed
    # into PerFrameParticles.frame's own finite check, and ds/all row
    # indices (LazyPidLookup, particle_timeseries, cell-ranking, ...)
    # stay in ds's native, single indexing throughout -- nothing to keep
    # in sync across two different index spaces.
    row_mask = viewer_io.bbox_particle_mask(ds, tuple(args.passing_bounds)) if args.passing_bounds is not None else None

    log("Loading particle arrays...", show=True)
    pid_lookup = viewer_io.LazyPidLookup(ds)
    available_vars = viewer_io.discover_timeseries_vars(ds)
    extra_vars = [v for v in available_vars if v not in ("lon", "lat")]
    # mass/specie are only a HARD eager requirement for --conc-period
    # instantaneous (its concentration binning reads frames.extra["mass"]/
    # ["specie"] unconditionally every frame -- see PerFrameParticles'
    # own docstring). Every other mode -- including plain "particles"
    # with fixed colors, which is what most sessions start in -- has no
    # such requirement: nothing there touches frames.extra at all unless
    # the user actually picks a variable in "Color by," which lazily
    # loads it then. So there's nothing to eager-load upfront outside
    # instantaneous mode.
    eager_vars = ("z", "mass", "specie") if args.conc_period == "instantaneous" else ()
    weights = None
    if args.weights is not None:
        weights = np.load(args.weights) if args.weights.suffix == ".npy" else np.loadtxt(args.weights)
        n_file = ds.attrs.get("odv_n_trajectory_file", ds.sizes["trajectory"])
        if weights.shape != (n_file,):
            raise SystemExit(f"--weights: {weights.shape[0]} values, the file has {n_file} particles")
        if "odv_n_trajectory_file" in ds.attrs:
            weights = weights[::args.every]
        if "odv_rows" in ds.attrs:
            weights = weights[slice(*ds.attrs["odv_rows"])]
    t_load = time.time()
    frames = viewer_io.PerFrameParticles(ds, variables=extra_vars, eager_variables=eager_vars,
                                          row_mask=row_mask, weights=weights, compact=getattr(args, "compact", False))
    if isinstance(frames.lon, viewer_io.Ragged):
        log(f"Positions loaded compact in {time.time() - t_load:.0f} s: {frames.n_slots:,} of "
            f"{frames.lon.size:,} slots ({8 * frames.n_slots / 1e9:.1f} GB instead of {8 * frames.lon.size / 1e9:.1f})")
    seed_cache = {}

    def apply_seed_filter(workers, bounds, area=None):
        """frames.row_mask = --passing-bounds mask AND the seed filter AND area (a (trajectory,) bool mask of
        seeds inside the drawn shapes); all None clears the seed filter"""
        m = viewer_io.seed_particle_mask(ds, frames.lon, frames.lat, workers=workers, bounds=bounds,
                                         cache=seed_cache)
        if area is not None:
            m = area if m is None else m & area
        if m is None:
            frames.row_mask = row_mask
        else:
            frames.row_mask = m if row_mask is None else row_mask & m
        return None if frames.row_mask is None else int(frames.row_mask.sum())

    if args.start_workers and "pid_worker" not in ds.variables:
        raise SystemExit("--start-workers: this file has no pid_worker (only skip's tiled runs have it)")
    if args.start_workers or args.start_bounds:
        apply_seed_filter(args.start_workers, tuple(args.start_bounds) if args.start_bounds else None)
    # Velocity-arrow length should represent "where this particle will be
    # at the NEXT output snapshot" -- derive the actual output interval
    # from the file's own timestamps instead of assuming a fixed 6h
    # (several real skip runs use -output_step_hours 2, not 6). Falls back
    # to the historical 6h default if the file has only one timestep.
    _time_vals = ds["time"].values
    if len(_time_vals) > 1:
        arrow_duration_s = float((_time_vals[1] - _time_vals[0]) / np.timedelta64(1, "s"))
    else:
        arrow_duration_s = ARROW_DURATION_SECONDS
    # Pre-transform the FULL (n_particles, n_time) lon/lat arrays to
    # display coordinates ONCE here -- a single vectorized Transformer
    # call -- rather than inside the per-frame update path. The particles
    # Points layer's per-frame update (_update_frame_impl, below) is the
    # hot path: it runs on every timestep change, including every tick of
    # Play and every pixel of a slider drag. Calling pyproj there instead
    # would mean a real per-frame reprojection cost for a projected CRS
    # (confirmed: --projection latlon's own identity case is already
    # special-cased in to_display_xy to avoid this, but a real
    # Transformer.transform() is meaningfully more expensive than plain
    # arithmetic) -- attaching the precomputed arrays directly onto
    # `frames` (read by PerFrameParticles.frame()'s own row_disp/col_disp
    # branch) keeps the hot path doing exactly the same O(active-particle-
    # count) slicing it always did, regardless of --projection.
    if projection is None:
        lon_v, lat_v = viewer_io.flat_values(frames.lon), viewer_io.flat_values(frames.lat)
        lon_c = 0.5 * (float(np.nanmin(lon_v)) + float(np.nanmax(lon_v)))
        lat_c = 0.5 * (float(np.nanmin(lat_v)) + float(np.nanmax(lat_v)))
        if float(np.nanmax(lon_v)) - float(np.nanmin(lon_v)) > 180:
            # global: Equal Earth with its seam on the dateline, where the land polygons are split too
            projection = Projection("+proj=eqearth +lon_0=0 +datum=WGS84 +units=m +no_defs")
            log(f"Display projection: auto, Equal Earth for particles all round the globe (scale={projection.scale})")
        else:
            projection = Projection(f"+proj=laea +lat_0={lat_c:.1f} +lon_0={lon_c:.1f} +datum=WGS84 +units=m +no_defs")
            log(f"Display projection: auto, equal-area centred on {lat_c:.1f}N {lon_c:.1f}E (scale={projection.scale})")
    log("Projecting the particle positions...", show=True)
    log(f"Pre-transforming particle positions for display (projection={projection.name})...")
    # kept when they take at most a quarter of the free memory, else converted when shown (~4 ms per
    # 35000 particles); frames.disp_extent: (row min, row max, col min, col max) over the whole run
    free = viewer_io.memory_available_bytes()
    keep_disp = not free or 8 * frames.n_slots <= 0.25 * free
    block = max(1, 20_000_000 // frames.lon.shape[1])
    compact = isinstance(frames.lon, viewer_io.Ragged)
    if compact:  # converted from the packed values (no full arrays), the extent from them or a sample
        lon_v, lat_v = frames.lon.values, frames.lat.values
        if keep_disp:
            row_v, col_v = np.empty_like(lon_v), np.empty_like(lon_v)
            to_display_xy_into(lon_v, lat_v, projection, row_v, col_v)
            frames.row_disp, frames.col_disp = frames.lon.like(row_v), frames.lon.like(col_v)
        else:
            frames.row_disp, frames.col_disp = _DisplayCoord.pair(frames, projection)
            k = max(1, len(lon_v) // 5_000_000)
            row_v, col_v = to_display_xy(lon_v[::k], lat_v[::k], projection)
        frames.disp_extent = _display_extent(np.asarray(row_v)[None], np.asarray(col_v)[None], 1)
        if not keep_disp:
            log(f"Map positions converted when shown, not kept ({8 * frames.n_slots / 1e9:.1f} GB saved)")
    else:
        frames.row_disp, frames.col_disp = _DisplayCoord.pair(frames, projection)
        # the extent from a sample of the output times, the last one included (the widest spread)
        n_time = frames.lon.shape[1]
        sample = np.unique(np.r_[np.arange(0, n_time, max(1, frames.lon.size // 5_000_000)), n_time - 1])
        frames.disp_extent = _display_extent(*to_display_xy(frames.lon[:, sample], frames.lat[:, sample],
                                                            projection), block)
        if keep_disp:
            # all of them in the background (~6 s for 330 M positions), meanwhile converted when shown;
            # in blocks of particles into float32 (a few mm off): all at once, pyproj's float64 copies
            # took ~40 bytes per particle and time step, and a large run was killed for memory
            def _project_all():
                started = time.time()
                row = np.empty(frames.lon.shape, dtype=np.float32)
                col = np.empty(frames.lon.shape, dtype=np.float32)
                to_display_xy_into(frames.lon, frames.lat, projection, row, col)
                frames.row_disp, frames.col_disp = row, col
                frames.disp_extent = _display_extent(row, col, block)
                log(f"Map positions projected in the background in {time.time() - started:.1f} s")

            threading.Thread(target=_project_all, daemon=True).start()
        else:
            log(f"Map positions converted when shown, not kept ({8 * frames.lon.size / 1e9:.1f} GB saved)")
    time_labels = [str(t)[:16] for t in ds["time"].values]

    # Warm rank_particles_for_cell's lifetime-bbox cache (see its own
    # docstring) on a background thread, started as early as possible so
    # the rest of startup (land mesh, concentration precompute, viewer
    # window construction) overlaps with it -- by the time the GUI is
    # actually up and a shift+click is possible, this has usually already
    # finished, instead of the first click itself paying a multi-second
    # pause. Pure numpy, no Qt calls, so safe off the main thread.
    threading.Thread(
        target=viewer_io.warm_particle_lifetime_bbox_cache,
        args=(frames.lon, frames.lat), daemon=True,
    ).start()

    # ALWAYS the particles' own observed lifetime extent, never args.passing_bounds
    # directly -- even with --passing-bounds narrowing which particles are loaded
    # (row_mask, at seed time), those particles still drift/spread well
    # outside that box over the course of the run (confirmed: a user
    # watching playback saw particles end up outside a tight --passing-bounds
    # box). Cropping the land mesh to the tight --passing-bounds box instead of
    # this wider observed extent left land missing exactly where
    # particles later travel -- no coastline to render near them there.
    # Reuses frames.lon/frames.lat (already loaded above for
    # PerFrameParticles, which needs them unconditionally) instead of a
    # separate ds["lon"].values/ds["lat"].values call -- that used to be
    # a second full load of the exact same ~1.6GB arrays (confirmed cost:
    # ~24s on a real 180k-particle run).
    land_bounds = viewer_io.finite_extent(frames.lat, frames.lon)
    # the run's own land when OpenDrift's auto landmask (global_landmask: roaring_landmask GSHHG) gave it
    auto_landmask = "global_landmask" in str(ds.attrs.get("reader_land_binary_mask", ds.attrs.get("readers", "")))
    if args.land != "auto":
        land = args.land
    elif auto_landmask:
        land = "gshhg"
        log("Land: the run used OpenDrift's auto landmask (global_landmask), so GSHHG land is shown")
    else:
        land = GRID_LAND.get(args.grid, "gshhg")
    if land == "model" and args.grid_file is None:
        import model_grid
        args.grid_file = model_grid.model_grid_source(ds)
        if args.grid_file is None:
            log("--land model: no model file recorded (give --grid-file); using gshhg", show=True)
            land = "gshhg"

    def build_land(kind, grid_file):
        """(vertices, faces, values) of one land backdrop, within the coarse land's hole"""
        return clip_land(_build_land(kind, grid_file), land_bounds, LAND_BOUNDS_MARGIN_DEG)

    def _build_land(kind, grid_file):
        if kind == "norkyst":
            return viewer_io.build_land_mesh(land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG)
        if kind == "topaz5":
            return viewer_io.build_topaz_land_mesh(land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG,
                                                   outside_norkyst=False)
        if kind == "model":
            return viewer_io.build_model_land_mesh(grid_file, land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG)
        return viewer_io.build_gshhg_land_mesh(land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG)

    log(f"Building land ({land})...", show=True)
    try:
        vertices, faces, values = build_land(land, args.grid_file)
    except (Exception, SystemExit) as err:  # e.g. offline, the model's grid never downloaded
        if land == "gshhg":
            raise
        log(f"Land ({land}) not available ({type(err).__name__}: {err}); GSHHG land instead", show=True)
        land = "gshhg"
        vertices, faces, values = build_land(land, args.grid_file)
    log(f"Land backdrop ({land}) built: {len(vertices)} vertices, {len(faces)} faces (bounds={land_bounds})")

    # Title the window with the RUN FOLDER name (args.input.parent), not
    # just the filename -- every run uses the same
    # concatenated[_stitched].nc filename, so that alone doesn't tell two
    # runs apart; the parent directory (skip_2023-<stamp>-...) is the
    # actual identifying info.
    _fix_empty_vectors_in_3d()  # before any layer is drawn
    viewer = napari.Viewer(
        title=" -- ".join(p for p in ("alibi", viewer_io.compound_name(ds),
                                       f"{args.input.resolve().parent.name}/{args.input.name}") if p)
    )
    window_menu = viewer.window.window_menu  # our docks get a show/hide entry there too
    our_docks = []

    def _fit_docks():
        """Our visible docks at their natural height and the rest of the column to napari's own
        (layer list/controls), so hiding a panel packs ours up instead of leaving empty space in
        them. A column with only our docks is left to Qt."""
        from qtpy.QtWidgets import QDockWidget
        main_window = getattr(viewer.window, "_qt_window", None)
        if main_window is None:  # the window closing: its panels hide
            return
        for area in (Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea):
            docks = [d for d in main_window.findChildren(QDockWidget) if d.isVisible() and not d.isFloating()
                     and main_window.dockWidgetArea(d) == area]
            others = [d for d in docks if d not in our_docks]
            if not others or len(others) == len(docks):
                continue
            sizes = {d: d.sizeHint().height() for d in docks if d in our_docks}
            rest = max(sum(d.height() for d in docks) - sum(sizes.values()), 0)
            sizes.update({d: rest // len(others) for d in others})
            main_window.resizeDocks(docks, [sizes[d] for d in docks], Qt.Vertical)

    def _widen(dock):
        """a right-hand panel that appears: about a third of the window wide (narrower ones only)"""
        main_window = getattr(viewer.window, "_qt_window", None)
        if (main_window is None or not dock.isVisible() or dock.isFloating()
                or main_window.dockWidgetArea(dock) != Qt.RightDockWidgetArea):
            return
        width = main_window.width() // 3
        if dock.width() < 0.9 * width:
            main_window.resizeDocks([dock], [width], Qt.Horizontal)

    def add_dock(widget, *, name, area, visible=True):
        dock = viewer.window.add_dock_widget(widget, name=name, area=area, menu=window_menu)
        # napari's × deletes the panel (later updates then failed on it): hidden instead, the View panel's
        # button brings it back
        for close in dock.findChildren(QPushButton, "QTitleBarCloseButton"):
            close.clicked.disconnect()
            close.clicked.connect(lambda _checked=False, d=dock: d.setVisible(False))
        dock.setVisible(visible)
        dock.setProperty("alibi_shown_at_start", visible)
        our_docks.append(dock)
        dock.visibilityChanged.connect(lambda _visible: QTimer.singleShot(0, _fit_docks))
        dock.visibilityChanged.connect(lambda visible: visible and QTimer.singleShot(0, lambda: _widen(dock)))
        return dock

    # Every layer below goes through to_display_xy(lon, lat, projection),
    # same convention as the particles Points layer (napari renders row 0
    # / low y at the top of screen -- under the default 'latlon'
    # projection this negates lat so geographic north is up; under a real
    # projected CRS the equivalent negation is applied to projected y
    # instead, see to_display_xy's own docstring -- "north up" isn't a
    # single fixed direction for e.g. a pole-centered projection).

    # coarse GSHHG land around the detailed land (a hole where that is), so the map does not end at the
    # run's box when zoomed out: drawn only, the land tests use the detailed land
    coarse_deg = coarse_land_deg(args)
    grid_rings = {}  # kind: its grid's outline, None when it could not be read

    def coarse_mesh(kinds):
        """the coarse land's (display xy, faces, values) with a hole where the detailed land of kinds
        (grid kinds; None: all of the box) is drawn, None when empty"""
        covered = None
        if kinds is not None:
            for kind in kinds:
                if kind not in grid_rings:
                    try:
                        grid_rings[kind] = viewer_io.detailed_grid_rings(
                            (kind,), args.grid_file, land_bounds, LAND_BOUNDS_MARGIN_DEG)[0]
                    except (Exception, SystemExit) as err:  # SystemExit: a grid not reachable
                        log(f"Coarse land: no {kind} grid outline ({type(err).__name__}: {err})")
                        grid_rings[kind] = None
            covered = [grid_rings[k] for k in sorted(kinds)]
            covered = None if any(r is None for r in covered) else covered
        coarse = viewer_io.build_coarse_land_mesh(land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG,
                                                  around_deg=coarse_deg, covered=covered)
        if coarse is None or not len(coarse[1]):
            return None
        xy = np.column_stack(to_display_xy(coarse[0][:, 1], coarse[0][:, 0], projection))
        # no unplaced points, and with --projection latlon no triangles across the date line (in an
        # azimuthal projection those around a pole are fine)
        keep = np.isfinite(xy[coarse[1]]).all(axis=(1, 2))
        if args.projection == "latlon":
            keep &= np.ptp(coarse[0][coarse[1], 1], axis=1) < 180.0
        return (xy, coarse[1][keep], coarse[2]) if keep.any() else None

    coarse_meshes = {}  # the detailed land's grid kinds: the coarse land around it
    if coarse_deg > 0:
        try:
            # inside the box too where the detailed land's grids do not reach (e.g. beyond TOPAZ5's corner)
            kinds = {"norkyst": ("norkyst", "topaz5"), "topaz5": ("topaz5",), "model": ("model",)}.get(land)
            coarse = coarse_meshes[kinds] = coarse_mesh(kinds)
            if coarse is not None:
                viewer.add_surface(
                    coarse,
                    name=COARSE_LAND_NAME, colormap="gray", opacity=1.0, contrast_limits=LAND_CONTRAST_LIMITS,
                    metadata={"land_detail_m": viewer_io.COARSE_LAND_TOLERANCE_DEG * 111_000})
                log(f"Coarse land: {len(coarse[1])} faces, " + (
                    f"a circle {coarse_deg:g} degrees around" if coarse_deg >= viewer_io.COARSE_LAND_CIRCLE_FROM_DEG
                    else f"a box {coarse_deg:g} degrees beyond (half north and south)") + " the particles")
        except Exception as err:
            log(f"Coarse land skipped ({type(err).__name__}: {err})")

    # TOPAZ landmask layer: added FIRST, so it sits BELOW the Norkyst layer
    # below (napari stacks later-added layers in front of earlier ones).
    # This mirrors the real run's own landmask priority (skip_readers.py's
    # -landmask norkyst + TOPAZ fallback): Norkyst wins everywhere it has
    # real coverage, TOPAZ's cruder depth-threshold mask only ever matters
    # beyond Norkyst's native grid edge (~75.7N, e.g. Svalbard). Best-
    # effort: TOPAZ5 is a remote THREDDS fetch, so a network hiccup here
    # shouldn't take down the rest of the viewer.
    try:
        if land != "norkyst":
            raise RuntimeError(f"land backdrop is {land}")
        log("Building land (TOPAZ5 beyond Norkyst)...", show=True)
        topaz_vertices, topaz_faces, topaz_values = clip_land(viewer_io.build_topaz_land_mesh(
            land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG), land_bounds, LAND_BOUNDS_MARGIN_DEG)
        topaz_mesh_vertices = np.column_stack(
            to_display_xy(topaz_vertices[:, 1], topaz_vertices[:, 0], projection)
        )
        # Empty when every TOPAZ land cell in view is inside Norkyst.
        if len(topaz_faces):
            viewer.add_surface(
                (topaz_mesh_vertices, topaz_faces, topaz_values), name="land (TOPAZ5 beyond Norkyst)",
                colormap="gray", opacity=1.0, contrast_limits=LAND_CONTRAST_LIMITS,
                metadata={"land_detail_m": land_detail_m(topaz_vertices, topaz_faces)},
            )
        log(f"TOPAZ land mesh built: {len(topaz_vertices)} vertices, {len(topaz_faces)} faces")
    except (Exception, SystemExit) as err:  # SystemExit: a grid not reachable
        log(f"TOPAZ land mesh skipped ({type(err).__name__}: {err})")

    mesh_vertices = np.column_stack(to_display_xy(vertices[:, 1], vertices[:, 0], projection))
    # Land cells only, so land is fully opaque and sea fully transparent
    # (no sea geometry). TOPAZ land inside Norkyst's footprint is left out by
    # build_topaz_land_mesh, as this layer's sea no longer hides it. Explicit
    # contrast_limits: every value is 1.0, so auto limits would be degenerate.
    if len(faces):
        viewer.add_surface(
            (mesh_vertices, faces, values), name=LAND_LAYER_NAMES[land],
            colormap="gray", opacity=1.0, contrast_limits=LAND_CONTRAST_LIMITS,
            metadata={"land_detail_m": land_detail_m(vertices, faces)},
        )
    for kind in args.extra_land:
        coastline = {"gshhg": "gshhg", "osm": "osm"}.get(kind)
        name = f"land ({viewer_io.COASTLINE_NAMES[coastline]})" if coastline else LAND_LAYER_NAMES[kind]
        if name in viewer.layers or (kind == "model" and args.grid_file is None):
            continue
        saved = viewer_io.COASTLINE
        try:
            viewer_io.COASTLINE = coastline or saved
            log(f"Building {name}...", show=True)
            land_v, land_f, land_vals = build_land("gshhg" if coastline else kind, args.grid_file)
            detail = land_detail_m(land_v, land_f)
        except (Exception, SystemExit) as err:  # SystemExit: a grid not reachable
            log(f"{name} skipped ({type(err).__name__}: {err})")
            continue
        finally:
            viewer_io.COASTLINE = saved
        if len(land_f):
            viewer.add_surface(
                (np.column_stack(to_display_xy(land_v[:, 1], land_v[:, 0], projection)), land_f, land_vals),
                name=name, colormap="gray", opacity=1.0, contrast_limits=LAND_CONTRAST_LIMITS, visible=False,
                metadata={"land_detail_m": detail})
            log(f"{name} built (hidden): {len(land_v)} vertices, {len(land_f)} faces, detail ~{detail:.0f} m")
    sort_land_layers(viewer)
    log("Building the layers and panels...", show=True)

    # the coarse land's hole follows the detailed land shown (e.g. none where TOPAZ5's is hidden)
    coarse_kinds = [{"norkyst": ("norkyst", "topaz5"), "topaz5": ("topaz5",), "model": ("model",)}.get(land)]
    coarse_done = queue.Queue()

    def _shown_kinds():
        shown = {n for n in all_land_names() if n != COARSE_LAND_NAME and n in viewer.layers
                 and viewer.layers[n].visible}
        if shown - {LAND_LAYER_NAMES["norkyst"], LAND_LAYER_NAMES["topaz5"], LAND_LAYER_NAMES["model"],
                    "land (TOPAZ5 beyond Norkyst)"}:
            return None  # GSHHG or OSM: all of the box
        kinds = {"model"} if LAND_LAYER_NAMES["model"] in shown else set()
        if LAND_LAYER_NAMES["norkyst"] in shown:
            kinds.add("norkyst")
            if "land (TOPAZ5 beyond Norkyst)" in shown:
                kinds.add("topaz5")
        if LAND_LAYER_NAMES["topaz5"] in shown:
            kinds.add("topaz5")
        return tuple(sorted(kinds))

    def _follow_land(event=None):
        if COARSE_LAND_NAME not in viewer.layers or viewer.dims.ndisplay == 3:  # 3D swaps the TOPAZ land
            return
        kinds = _shown_kinds()
        if kinds == coarse_kinds[0]:
            return
        coarse_kinds[0] = kinds
        if kinds in coarse_meshes:
            _set_coarse(kinds)
            return

        def work():
            try:
                coarse_done.put((kinds, coarse_mesh(kinds)))
            except Exception as err:
                coarse_done.put((kinds, err))
        threading.Thread(target=work, daemon=True).start()
        QTimer.singleShot(200, _poll_coarse)

    def _poll_coarse():
        try:
            kinds, mesh = coarse_done.get_nowait()
        except queue.Empty:
            QTimer.singleShot(200, _poll_coarse)
            return
        if isinstance(mesh, Exception):
            log(f"Coarse land not remade ({type(mesh).__name__}: {mesh})")
            return
        coarse_meshes[kinds] = mesh
        if kinds == coarse_kinds[0]:
            _set_coarse(kinds)

    def _set_coarse(kinds):
        mesh = coarse_meshes[kinds]
        layer = viewer.layers[COARSE_LAND_NAME]
        layer.data = mesh if mesh is not None else (np.zeros((3, 2)), np.zeros((1, 3), dtype=int), np.zeros(3))
        log(f"Coarse land: hole for {', '.join(kinds) if kinds else 'no' if kinds is not None else 'all the'}"
            f" detailed land")

    def _watch_land(layer):
        if layer.name in all_land_names() and layer.name != COARSE_LAND_NAME:
            layer.events.visible.connect(_follow_land)

    for layer in list(viewer.layers):
        _watch_land(layer)
    viewer.layers.events.inserted.connect(lambda event: (_watch_land(event.value), _follow_land()))

    # Optional seafloor-depth backdrop (--show-bathymetry) -- Norkyst's
    # own native grid only (same grid/crop/mesh geometry as the land mesh
    # just above, so the two sit perfectly on top of each other with no
    # re-triangulation). Added right after "land (Norkyst)" so it renders
    # on top of the land mesh's gray (NaN over land -> transparent there,
    # letting the land color show through) but still below every particle/
    # path/marker layer added further down.
    if args.show_bathymetry:
        if args.grid != "norkyst":
            log("--show-bathymetry ignored: only supported for --grid norkyst")
        else:
            try:
                bathy_vertices, bathy_faces, bathy_values = viewer_io.build_bathymetry_mesh(
                    land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG
                )
            except (Exception, SystemExit) as err:  # e.g. offline, the Norkyst grid never downloaded
                log(f"--show-bathymetry: not available ({type(err).__name__}: {err})", show=True)
            else:
                bathy_mesh_vertices = np.column_stack(
                    to_display_xy(bathy_vertices[:, 1], bathy_vertices[:, 0], projection)
                )
                viewer.add_surface(
                    (bathy_mesh_vertices, bathy_faces, bathy_values), name="bathymetry",
                    colormap="viridis", opacity=0.8,
                )
                log(f"Bathymetry mesh built: {len(bathy_vertices)} vertices, {len(bathy_faces)} faces")

    # OpenStreetMap coastline CONTOUR: an optional reference overlay (real
    # coastline geometry, not a filled model grid) to compare against the
    # Norkyst/TOPAZ meshes above -- off by default, not built at all unless
    # --show-osm. Best-effort for the same reason as TOPAZ above
    # (roaring-landmask's OSM provider, no network fetch but still worth
    # not taking down the viewer if it fails).
    if args.show_osm:
        try:
            osm_segs = viewer_io.build_osm_land_contour(land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG)
            osm_shapes = [
                np.column_stack(to_display_xy(seg[:, 1], seg[:, 0], projection))
                for seg in osm_segs
            ]
            viewer.add_shapes(
                osm_shapes, shape_type="path", name="OSM coastline (contour)",
                edge_color="yellow", edge_width=1.0, visible=True,
            )
            log(f"OSM coastline contour built: {len(osm_shapes)} segment(s)")
        except Exception as err:
            log(f"OSM coastline contour skipped ({type(err).__name__}: {err})")

    # Per-reader coverage outlines: exactly which readers this specific run
    # actually used, and their real spatial coverage -- not a filled area
    # (so it doesn't obscure particles/land under it), one layer per
    # reader so each can be toggled independently. Off by default, same
    # reasoning as OSM above. Source data comes straight from this file's
    # own 'readers' global attribute (OpenDrift's own stock metadata, see
    # viewer_io.reader_source_list) -- no separate log file or run
    # directory lookup needed, so this works the same regardless of
    # whether the run directory uses the flat or workers/W{n}/ layout.
    _READER_COLORS = {
        "norkyst": "deepskyblue", "topaz4": "orange", "topaz5": "orange",
        "wind": "lightgreen", "spm": "magenta", "doc": "white",
    }
    if args.show_reader_coverage:
        try:
            reader_shapes_ok, reader_shapes_failed = viewer_io.reader_coverage_shapes(
                ds, on_progress=lambda kind, src: log(f"Reader coverage: fetching {kind} ({src[:60]})...")
            )
            for kind, src, (plat, plon) in reader_shapes_ok:
                poly = np.column_stack(to_display_xy(np.array(plon), np.array(plat), projection))
                reader_shape_layer = viewer.add_shapes(
                    [poly], shape_type="polygon", name=f"reader coverage: {kind}",
                    edge_color=_READER_COLORS.get(kind, "white"), face_color="transparent",
                    # edge_width is in the SAME display units as everything
                    # else here (see Projection) -- these polygons span tens
                    # of thousands of those units across, so a small value
                    # like the old
                    # 1.5 (~150m) rendered as a fraction of a pixel: the GUI's
                    # own edge-width slider LOOKED broken (no visible change
                    # across its whole range) when really the default was
                    # just far too thin to begin with. 2x point size is
                    # clearly visible without dominating the view.
                    edge_width=LINE_WIDTH_UNIT * 2.0, visible=True,
                )
                keep_screen_width(viewer, reader_shape_layer, 2.0)
                log(f"Reader coverage outline built: {kind} ({src[:60]})")
            for kind, src, err in reader_shapes_failed:
                log(f"Reader coverage outline SKIPPED for {kind} ({src[:60]}): {type(err).__name__}: {err}")
        except Exception as err:
            log(f"Reader coverage outlines skipped ({type(err).__name__}: {err})")

    # Worker tile partition (W0, W1, ... matching Output/.../workers/W{n}/):
    # skip's own spatial tiling for rebalanced runs, read from this run's
    # run_meta.txt (tiles=NLATxNLON, bounds=...), not from the trajectory
    # data itself -- so this works even before any particle has drifted
    # into a given tile. Off by default, not built at all unless
    # --show-tile-partition. None for classic (non-rebalanced) runs or if
    # run_meta.txt is missing -- nothing to show, not an error.
    if args.show_tile_partition:
        try:
            tile_result = viewer_io.tile_shapes_for_run(args.input)
            if tile_result is not None:
                worker_ids, polygons, approximate = tile_result
                tile_polys = [
                    np.column_stack(to_display_xy(np.array(plon), np.array(plat), projection))
                    for plat, plon in polygons
                ]
                labels = [f"W{w}" for w in worker_ids]
                name = "tile partition (workers)"
                if approximate:
                    name += " [approximate: adaptive/steam tiling]"
                tile_shape_layer = viewer.add_shapes(
                    tile_polys, shape_type="polygon", name=name,
                    edge_color="cyan", face_color="transparent",
                    edge_width=LINE_WIDTH_UNIT * 1.0, visible=True,
                    properties={"worker": labels},
                    text={"string": "{worker}", "size": 10, "color": "cyan", "anchor": "center"},
                )
                keep_screen_width(viewer, tile_shape_layer, 1.5)
                log(f"Tile partition built: {len(worker_ids)} tiles"
                    + (" (approximate: adaptive/steam tiling)" if approximate else ""))
            else:
                log("Tile partition skipped (classic run or no run_meta.txt)")
        except Exception as err:
            log(f"Tile partition skipped ({type(err).__name__}: {err})")

    # skip's TOPAZ-Norkyst hysteresis bands (-norkyst_hysteresis and friends), from run_meta.txt
    if args.show_hysteresis:
        try:
            bands = viewer_io.hysteresis_lines_for_run(args.input)
            if bands is None:
                log("Hysteresis bands skipped (no run_meta.txt or no -norkyst_hysteresis)")
            for kind, color, shown in (("out", "orange", True), ("in", "lime", True),
                                       ("wide out", "gold", True), ("wide in", "palegreen", True),
                                       ("far", "white", False), ("adaptive far", "silver", False),
                                       ("coast", "deepskyblue", False)):
                if not bands or not bands.get(kind):
                    continue
                paths = [np.column_stack(to_display_xy(np.asarray(plon), np.asarray(plat), projection))
                         for plat, plon in bands[kind]]
                title = {"out": "to TOPAZ (out band)", "in": "back to Norkyst (in band)",
                         "wide out": "to TOPAZ, wide (adaptive)", "wide in": "back to Norkyst, wide (adaptive)",
                         "far": "back after the switch limit", "adaptive far": "back after the switch limit, wide",
                         "coast": "always Norkyst near its land"}[kind]
                layer = viewer.add_shapes(paths, shape_type="path", name=f"hysteresis: {title}",
                                          edge_color=color, edge_width=LINE_WIDTH_UNIT * 1.0, visible=shown)
                keep_screen_width(viewer, layer, 1.5)
            if bands:
                log("Hysteresis bands built: " + ", ".join(f"{k} {len(v)}" for k, v in bands.items()))
        except Exception as err:
            log(f"Hysteresis bands skipped ({type(err).__name__}: {err})")

    # Domain outline: the run's configured -bounds (e.g. the full Havtrykk
    # box), from run_meta.txt -- unlike land_bounds above (particles' own
    # observed extent), this is the domain the user actually asked skip to
    # simulate, shown in full regardless of where particles ended up. Off
    # by default, not built at all unless --show-domain-outline. None for
    # runs missing run_meta.txt -- nothing to show, not an error.
    if args.show_domain_outline:
        try:
            outline = viewer_io.domain_outline_for_run(args.input)
            if outline is not None:
                plat, plon = outline
                poly = np.column_stack(to_display_xy(np.array(plon), np.array(plat), projection))
                domain_outline_layer = viewer.add_shapes(
                    [poly], shape_type="polygon", name="domain outline",
                    edge_color="magenta", face_color="transparent",
                    edge_width=LINE_WIDTH_UNIT * 1.0, visible=True,
                )
                keep_screen_width(viewer, domain_outline_layer, 1.5)
                log(f"Domain outline built: bounds={outline}")
            else:
                log("Domain outline skipped (no run_meta.txt)")
        except Exception as err:
            log(f"Domain outline skipped ({type(err).__name__}: {err})")

    # Havtrykk's REAL domain shape (area_categories>1 "required sea"),
    # traced as a contour -- not just the rectangular bounding box above.
    # A fixed reference shape from the havtrykk depth file itself, shown
    # regardless of which -region/-bounds this particular run used (not
    # per-run metadata). Off by default, not built at all unless
    # --show-havtrykk-contour.
    if args.show_havtrykk_contour:
        try:
            havtrykk_segs = viewer_io.build_havtrykk_domain_contour()
            havtrykk_polys = [
                np.column_stack(to_display_xy(seg[:, 1], seg[:, 0], projection))
                for seg in havtrykk_segs
            ]
            havtrykk_layer = viewer.add_shapes(
                havtrykk_polys, shape_type="path", name="Havtrykk domain (contour)",
                edge_color="magenta", edge_width=LINE_WIDTH_UNIT * 1.0, visible=True,
            )
            keep_screen_width(viewer, havtrykk_layer, 1.5)
            log(f"Havtrykk domain contour built: {len(havtrykk_segs)} segment(s)")
        except Exception as err:
            log(f"Havtrykk domain contour skipped ({type(err).__name__}: {err})")

    # Same real Havtrykk shape, as a filled translucent overlay instead of
    # an outline -- an alternative to the contour above when a shaded
    # region reads more clearly than tracing a many-segment line. Quads
    # outside the shape are dropped entirely (see build_havtrykk_domain_
    # mesh), so nothing renders outside the real domain at all -- true
    # transparency, not just a dim/colored "outside" value. Off by
    # default, not built at all unless --show-havtrykk-mask; independent
    # of the contour above.
    if args.show_havtrykk_mask:
        try:
            havtrykk_mesh_vertices, havtrykk_mesh_faces = viewer_io.build_havtrykk_domain_mesh()
            havtrykk_mesh_coords = np.column_stack(
                to_display_xy(havtrykk_mesh_vertices[:, 1], havtrykk_mesh_vertices[:, 0], projection)
            )
            viewer.add_surface(
                (havtrykk_mesh_coords, havtrykk_mesh_faces,
                 np.ones(len(havtrykk_mesh_coords), dtype=np.float32)),
                name="Havtrykk domain (mask)", colormap="magenta", opacity=0.25, visible=True,
            )
            log(f"Havtrykk domain mask built: {len(havtrykk_mesh_vertices)} vertices, "
                f"{len(havtrykk_mesh_faces)} faces")
        except Exception as err:
            log(f"Havtrykk domain mask skipped ({type(err).__name__}: {err})")

    # Concentration layers added here, right after land and before
    # path/particles/start -- napari stacks later-added layers in front of
    # earlier ones, so this keeps the concentration overlay below the
    # particle cloud by default (requested: it was ending up on top when
    # added after particles further down).
    bounds = tuple(args.passing_bounds) if args.passing_bounds else None
    (update_concentration, get_time_window, set_cell_highlight,
     conc_water_layer, conc_sediment_layer, get_cell_value, conc_total_mass_layer,
     conc_total_mass_sea_layer, conc_total_mass_land_layer) = (
        make_concentration_layers(viewer, ds, frames, args, projection)
    )

    # --extra-grids: compute concentration ALSO on each additional grid, each
    # as its own display-only layer. Only the primary --grid keeps the
    # cell-ranking / colorbar / shift-click features; the extras are purely
    # visual (toggle them on to compare grids). Default off/hidden so they
    # don't clutter the view until toggled. Stacked BELOW the primary (moved
    # down below), so the primary (e.g. norkyst) draws on top.
    #
    # NOTE: each grid keeps its OWN independent colorscale (its layer's own
    # auto-computed contrast_limits), NOT a shared one -- per-cell
    # concentration scales with cell size (topaz5's 6.25km cells read ~150x
    # lower than norkyst's 0.8km cells for the same mass), so a single shared
    # scale would blank the coarse grid or saturate the fine one.
    extra_conc_updates = []
    _total_mass_units = f"{viewer_io.particle_weight(ds)[2]}/m²"
    # (layer, units) for the hover readout; see _setup_hover_readout below.
    hover_layers = [
        (conc_water_layer, WATER_CONCENTRATION_UNITS),
        (conc_sediment_layer, SEDIMENT_CONCENTRATION_UNITS),
        (conc_total_mass_layer, _total_mass_units),
        (conc_total_mass_sea_layer, _total_mass_units),
        (conc_total_mass_land_layer, _total_mass_units),
    ]
    all_water_layers = [(args.grid, conc_water_layer)] if conc_water_layer is not None else []
    all_sediment_layers = [(args.grid, conc_sediment_layer)] if conc_sediment_layer is not None else []
    for _g in args.extra_grids:
        if _g == args.grid:
            continue  # already the primary
        _g_args = argparse.Namespace(**vars(args))
        _g_args.grid = _g
        _g_args.extra_grids = []
        _g_args.extra_grid = True
        try:
            _g_upd, _, _, _g_water, _g_sed, _, _g_total, _g_total_sea, _g_total_land = (
                make_concentration_layers(viewer, ds, frames, _g_args, projection)
            )
        except Exception as err:
            log(f"No {_g} concentration ({type(err).__name__}: {err})")
            continue
        if getattr(_g_upd, "startup", None) is not None:
            # not cached: computed now (the panel only drives the primary grid)
            log(f"Computing the {args.conc_period} concentration on the extra grid {_g}...")
            _g_settings = {"mode": args.conc_period, "grid": _g, "res_km": args.conc_res_km,
                           "grid_file": _g_args.grid_file, "depth_range": None,
                           "species_mask": np.ones(len(viewer_io.species_names(ds)), dtype=bool),
                           **_g_upd.startup}
            try:
                _g_upd.apply(_g_upd.compute(_g_settings), _g_settings, 0)
            except MemoryError as err:
                # an extra grid is not worth stopping the viewer for
                log(f"No {_g} concentration: {err}")
                for _layer in (_g_water, _g_sed, _g_total, _g_total_sea, _g_total_land):
                    if _layer is not None and _layer in viewer.layers:
                        viewer.layers.remove(_layer)
                continue
        if _g_water is not None:
            _g_water.name = conc_layer_name("water concentration", _g, args.conc_period, args.conc_res_km)
            _g_water.visible = False
            all_water_layers.append((_g, _g_water))
        if _g_sed is not None:
            _g_sed.name = conc_layer_name("sediment concentration", _g, args.conc_period, args.conc_res_km)
            _g_sed.visible = False
            all_sediment_layers.append((_g, _g_sed))
        # Same collision as water/sediment above: without a grid-specific
        # name, a second grid's total-mass layer(s) get the SAME default
        # name as the primary's (napari then silently appends " [1]"
        # instead of erroring, e.g. "monthly total mass (sea) [1]") --
        # confirmed live for --extra-grids topaz5 + --show-total-mass-sea.
        if _g_total is not None:
            _g_total.name = conc_layer_name(TOTAL_LABEL, _g, args.conc_period, args.conc_res_km)
            _g_total.visible = False
        if _g_total_sea is not None:
            _g_total_sea.name = conc_layer_name(f"{TOTAL_LABEL} (sea)", _g, args.conc_period, args.conc_res_km)
            _g_total_sea.visible = False
        if _g_total_land is not None:
            _g_total_land.name = conc_layer_name(f"{TOTAL_LABEL} (land, leaked)", _g, args.conc_period,
                                                 args.conc_res_km)
            _g_total_land.visible = False
        # One-directional live sync: adjusting contrast/gamma/colormap on
        # the PRIMARY (e.g. norkyst) layer pushes the same value onto this
        # extra grid's equivalent layer automatically. Not the reverse --
        # manually tweaking the extra grid's own layer doesn't sync back.
        _sync_layer_from_primary(conc_water_layer, _g_water)
        _sync_layer_from_primary(conc_sediment_layer, _g_sed)
        _sync_layer_from_primary(conc_total_mass_layer, _g_total)
        _sync_layer_from_primary(conc_total_mass_sea_layer, _g_total_sea)
        _sync_layer_from_primary(conc_total_mass_land_layer, _g_total_land)
        extra_conc_updates.append(_g_upd)
        hover_layers += [
            (_g_water, WATER_CONCENTRATION_UNITS), (_g_sed, SEDIMENT_CONCENTRATION_UNITS),
            (_g_total, _total_mass_units), (_g_total_sea, _total_mass_units),
            (_g_total_land, _total_mass_units),
        ]
        # Move this extra's layers below the primary water layer so the
        # primary stays on top (napari: lower index = drawn behind). Each
        # successive extra is moved below the previous, so the grids passed
        # later (coarser, e.g. topaz5 after havtrykk) end up lowest. Total-
        # mass layers were missing from this move (only water/sediment were
        # handled) -- confirmed a real case: --extra-grids topaz5 +
        # --show-total-mass-sea left the topaz5 layer on TOP of Norkyst's
        # own, since it's added later in this loop and napari stacks
        # later-added layers in front by default.
        if conc_water_layer is not None:
            for _lyr in (_g_water, _g_sed):
                if _lyr is not None and _lyr in viewer.layers and conc_water_layer in viewer.layers:
                    viewer.layers.move(
                        list(viewer.layers).index(_lyr),
                        list(viewer.layers).index(conc_water_layer),
                    )
        for _lyr, _primary in (
            (_g_total, conc_total_mass_layer),
            (_g_total_sea, conc_total_mass_sea_layer),
            (_g_total_land, conc_total_mass_land_layer),
        ):
            if _lyr is not None and _primary is not None and _lyr in viewer.layers and _primary in viewer.layers:
                viewer.layers.move(
                    list(viewer.layers).index(_lyr),
                    list(viewer.layers).index(_primary),
                )

    # Landmasks on top of the concentration/mass layers by default: those
    # were added after the land, so napari stacked them in front. Move them
    # down to just below the lowest land layer (keeping their own order),
    # rather than moving the land up, so outlines/coastline/tiles added
    # after the land stay visible on top of it. The "total mass (land,
    # leaked)" layers stay above the land -- they only have values on land
    # cells. Bathymetry (opaque over sea) goes to the very bottom so it
    # doesn't hide the concentration.
    _land_names = [_n for _n in all_land_names() if _n in viewer.layers]
    if _land_names:
        _below = min(viewer.layers.index(_n) for _n in _land_names)
        _conc_layers = sorted(
            (_l for _l, _u in hover_layers
             if _l is not None and _l in viewer.layers and "(land, leaked" not in _l.name),
            key=viewer.layers.index,
        )
        for _l in _conc_layers:
            _i = viewer.layers.index(_l)
            if _i > _below:
                viewer.layers.move(_i, _below)
                _below += 1
        backdrop_to_bottom(viewer)

    hover_add = _setup_hover_readout(viewer, hover_layers)

    # --sync-colorscale: each layer was just built with its own independent
    # auto-scaled contrast (see make_concentration_layers' own comment on
    # why that's the default) -- override to one shared (0, max) range per
    # water/sediment, max taken across all grids' own already-computed
    # contrast_limits_range (the true per-layer max in display units), so
    # dense/uniform regions (e.g. Kattegat) where concentration should
    # genuinely converge across grids actually look converged instead of
    # each grid being stretched to its own unrelated peak elsewhere in the
    # domain.
    if args.sync_colorscale:
        for _named_layers in (all_water_layers, all_sediment_layers):
            _layers = [_l for _n, _l in _named_layers if _l is not None]
            if len(_layers) < 2:
                continue
            _shared_max = max(float(_l.contrast_limits_range[1]) for _l in _layers)
            for _l in _layers:
                _l.contrast_limits_range = _concentration_full_range(np.array([_shared_max]))
                _l.contrast_limits = _concentration_contrast_limits(np.array([_shared_max]))
    # For rank_particles_for_cell's specie filter (see on_point_click's
    # call site below, and rank_particles_for_cell's own docstring) --
    # same is_sediment convention as build_concentration_mesh_stack/
    # instantaneous_concentration_frame ("sed"-prefixed species name),
    # computed independently here since those functions' own local
    # name_species/is_sediment aren't in scope at this call site.
    _name_species_main = viewer_io.species_names(ds)
    is_sediment_specie = np.array([n.lower().startswith("sed") for n in _name_species_main])

    # Colorbar dock, only added if at least one concentration layer
    # actually exists (same "don't appear in the list at all unless
    # requested" convention as every other diagnostic layer here). Passes
    # the live layer objects themselves, ALL grids' (see
    # ConcentrationColorbarWidget), so the bar tracks whichever layer is
    # actually visible/on top instead of being pinned to the primary
    # --grid regardless of what's shown.
    _colorbar_groups = {}
    if all_water_layers:
        _colorbar_groups["Water"] = [
            (name, layer, WATER_CONCENTRATION_UNITS) for name, layer in all_water_layers
        ]
    if all_sediment_layers:
        _colorbar_groups["Sediment"] = [
            (name, layer, SEDIMENT_CONCENTRATION_UNITS) for name, layer in all_sediment_layers
        ]
    colorbar_widget = None

    def _ensure_colorbar(groups):
        """Make the colorbar for these groups, or update it; also once the Concentration
        panel has made layers that did not exist at startup"""
        nonlocal colorbar_widget
        if not groups:
            return
        if colorbar_widget is not None:
            colorbar_widget.set_groups(groups)
            return
        ConcentrationColorbarWidget.compound = viewer_io.compound_name(ds)
        colorbar_widget = ConcentrationColorbarWidget(viewer, groups)
        # Docked into the existing left panel, alongside Playback/Color by
        # (requested -- a separate bottom dock took up too much vertical
        # space).
        # name=" " (one space), not "" -- confirmed on a real run that an
        # empty string isn't treated as "no name," it falls back to
        # napari's own auto-generated "Dock widget 1" default. A single
        # space is truthy enough to skip that fallback while still
        # rendering as blank.
        _colorbar_dock = add_dock(colorbar_widget, name=" ", area="left", visible=False)
        _colorbar_dock.toggleViewAction().setText("Colorbar")  # the dock's own title stays blank
        log(f"colorbar: made for {', '.join(groups)}")

    _ensure_colorbar(_colorbar_groups)

    # napari stacks later-added layers in front of earlier ones -- build
    # path (back) before particles (front) so the dots render on top of the
    # trajectory line, not hidden under it (confirmed by a user: with
    # points_layer added first, the path line covered the dots).
    path_layer = list_when_used(viewer, napari.layers.Shapes(
        name="selected path", shape_type="path", edge_color="yellow",
        edge_width=LINE_WIDTH_UNIT * 0.25,
    ), below="particles")

    # Empty at construction -- populated via update_frame(0) below, so there's
    # one single code path for "set the displayed frame" (initial load, slider
    # drag, play tick, and post-selection color refresh all go through it).
    points_layer = viewer.add_points(
        np.empty((0, 2)), size=args.point_size, name="particles",
        # face_color/border_color still get re-broadcast per-frame in
        # update_frame (via _face_colors/_border_colors) to support the
        # click-to-dim-others highlight, but setting them here too seeds
        # current_face_color/current_border_color -- those are what
        # _face_colors/_border_colors read back as the "base" color every
        # frame, so without this they fell back to whatever napari's own
        # Points layer default is, not yellow/black.
        face_color="yellow", border_color="black",
        # Relative, not absolute: an absolute border width sized for
        # napari's "normal" default point size looks comically thick once
        # point size is shrunk to fit a degree-based coordinate system
        # (confirmed: this exact mismatch after shrinking point size for the
        # huge-dots fix). Relative mode keeps the border proportional to
        # whatever point size is active, including live slider changes.
        # Even if border_width_is_relative turns out not to behave as
        # expected, the fallback (absolute, in display units -- see
        # Projection) is still small (~10m under the default latlon
        # projection) rather than the whole-degree-scale disaster it
        # would've been pre-rescaling.
        border_width=args.border_width, border_width_is_relative=True,
    )
    # start_layer added last -- stays in front of both, so the seed star is
    # never hidden under a regular particle dot.
    def _fixed_pixel_size(layer):
        # see the points_layer loop below for why
        viewer.window._qt_viewer.layer_to_visual[layer].node.scaling = False

    start_layer = list_when_used(viewer, napari.layers.Points(
        np.empty((0, 2)), name="start position", symbol="star",
        face_color="lime", border_color="black", border_width=0.15,
        border_width_is_relative=True, size=args.point_size,
        properties={"label": np.array([], dtype=object)},
        text={"string": "{label}", "size": 10, "color": "white", "anchor": "upper_left"},
    ), on_listed=_fixed_pixel_size)
    # Static reference layer: every particle's OWN seed (first finite)
    # position, all at once -- requested explicitly, separate from
    # start_layer above (which only ever shows the CURRENTLY selected/
    # ranked particle(s)' seed star, with a pid label). This one has no
    # selection logic and never changes after being built once here: a
    # row with no finite step anywhere (never actually seeded, e.g.
    # excluded by --passing-bounds's row_mask) has an all-False `finite` row, so
    # argmax's "first True index" trick would otherwise silently return
    # index 0 -- has_seed filters those out rather than plotting a bogus
    # point at that row's (NaN) t=0 position.
    all_has_seed, all_first_idx = viewer_io.first_positions(frames.lon, frames.lat)

    def seed_rows_shown():
        return np.nonzero(all_has_seed if frames.row_mask is None else all_has_seed & frames.row_mask)[0]

    def seed_layer_data():
        seed_rows = seed_rows_shown()
        first_idx = all_first_idx[seed_rows]
        return np.column_stack([frames.row_disp[seed_rows, first_idx], frames.col_disp[seed_rows, first_idx]])

    # Reuse the precomputed row_disp/col_disp (see main()'s precompute
    # comment) rather than re-transforming.
    all_seeds_layer = viewer.add_points(
        seed_layer_data(),
        name="all start positions", visible=False,
        face_color="cyan", border_color="black", border_width=0.1,
        border_width_is_relative=True, size=args.point_size * 0.5,
    )
    # Size set ONCE above, never re-broadcast per-frame the way points_layer's
    # own size is (this layer is static, there's no per-frame update_frame
    # call for it) -- napari's point-size GUI slider only ever changes
    # current_size, which (confirmed already for points_layer, same napari
    # quirk) does NOT retroactively apply to already-present points, only
    # to newly added ones. Without this, the slider would silently do
    # nothing visible on this layer at all. Re-broadcasts onto every
    # existing point once the slider stops moving -- debounced like
    # points_layer's own _debounced_refresh: re-sizing all ~250k seeds on
    # every pixel of a drag, during Play, segfaulted the viewer natively.
    all_seeds_layer.events.current_size.connect(_debounce(
        lambda: setattr(
            all_seeds_layer, "size", np.full(len(all_seeds_layer.data), all_seeds_layer.current_size)
        )
    ))
    log(f"All start positions layer: {len(all_seeds_layer.data)} particle(s)")

    # Own layer, not just a highlighted point WITHIN points_layer -- the
    # selected particle's own highlight (see _face_colors/_sizes in
    # make_selection_state) disappears the moment the user toggles the
    # whole "particles" layer off (requested: "the instantaneous position
    # of the selected particle should always be visible, even if
    # particles layer is toggled off"). Added last, so it's drawn ON TOP
    # of everything above; updated every frame by make_selection_state
    # (single-select mode only -- see its own comment there), independent
    # of points_layer's own visibility.
    selected_marker_layer = list_when_used(viewer, napari.layers.Points(
        np.empty((0, 2)), name="selected particle",
        # "red" (a plain color-name string), not HIGHLIGHT_RGBA (a bare
        # 4-float tuple) -- confirmed on a real run: napari's color-manager
        # validation can't disambiguate a raw 4-tuple as "one RGBA color"
        # vs. "one color per point" when the layer starts with 0 points
        # (ValueError: face_color should be the name of a color...).
        # points_layer itself already uses the same string-literal
        # convention for its own construction-time face_color, for the
        # same reason.
        face_color="red", border_color="black",
        border_width=0.1, border_width_is_relative=True, size=args.point_size,
    ), on_listed=_fixed_pixel_size)
    selected_marker_layer.events.current_size.connect(
        lambda event: setattr(
            selected_marker_layer, "size",
            np.full(len(selected_marker_layer.data), selected_marker_layer.current_size)
        )
    )

    # Velocity arrows (requested explicitly) -- one per ranked particle in
    # the shift+click cell-ranking "group" selection, pointing in its
    # current velocity's direction (see velocity_to_display_vector/
    # make_selection_state's own group-mode block). "For now" only wired
    # up for --grid norkyst (requested explicitly) -- --grid havtrykk has
    # no equivalent fast direct-from-source fallback implemented
    # (viewer_io.fetch_norkyst_velocity_at_points is Norkyst-specific),
    # and no run has x_sea_water_velocity/y_sea_water_velocity saved yet
    # either way at the time this was written.
    velocity_arrow_layer = list_when_used(viewer, napari.layers.Vectors(
        np.empty((0, 2, 2)), name="particle velocity", edge_color="magenta", edge_width=2.0,
        vector_style="arrow",
    ), below="particles")
    _has_velocity_vars = "x_sea_water_velocity" in ds.variables and "y_sea_water_velocity" in ds.variables
    if not _has_velocity_vars:
        def get_velocity_for_rows(rows, t_index):
            """No velocity in the file: the move to the next output time as a velocity, so the
            arrow (velocity x output interval) ends at the particle's next position"""
            if t_index + 1 >= frames.n_time:
                return np.full(len(rows), np.nan), np.full(len(rows), np.nan)
            lon0, lat0 = frames.lon[rows, t_index], frames.lat[rows, t_index]
            lon1, lat1 = frames.lon[rows, t_index + 1], frames.lat[rows, t_index + 1]
            dt = float((frames.time[t_index + 1] - frames.time[t_index]) / np.timedelta64(1, "s"))
            u = (lon1 - lon0) * _METERS_PER_DEG_LAT * np.cos(np.radians(lat0)) / dt
            v = (lat1 - lat0) * _METERS_PER_DEG_LAT / dt
            return u * dt / arrow_duration_s, v * dt / arrow_duration_s
    else:
        def get_velocity_for_rows(rows, t_index):
            # in the output file: the EXACT value OpenDrift's own reader used that step
            # (see skip_2023.py's EXPORT_VARS_REBALANCE)
            if "x_sea_water_velocity" in frames.extra and "y_sea_water_velocity" in frames.extra:
                return (frames.extra["x_sea_water_velocity"][rows, t_index],
                        frames.extra["y_sea_water_velocity"][rows, t_index])
            # read just these rows at this step (not the whole arrays: GBs for a big run, on the GUI thread)
            rows = np.asarray(rows, dtype=int)
            unique, back = np.unique(rows, return_inverse=True)
            with viewer_io._NETCDF_LOCK:
                u = ds["x_sea_water_velocity"].isel(trajectory=unique, time=t_index).values
                v = ds["y_sea_water_velocity"].isel(trajectory=unique, time=t_index).values
            return u[back], v[back]

    # Neighbour-cell velocity arrows (requested explicitly, --grid norkyst
    # only -- same scope as the single-particle arrow above, and for the
    # same reason: needs a real Norkyst grid to find "up to 25 surrounding
    # cells (5x5)" in). Geometry (cell centres/sea_mask/interior_shape) is
    # built lazily, only on first actual use -- a second Norkyst grid load
    # this feature may never be toggled on for shouldn't cost every run
    # its startup time.
    neighbor_velocity_layer = None
    get_norkyst_neighbor_geo = None
    grid_points_layers = None
    if norkyst_velocities:
        neighbor_velocity_layer = list_when_used(viewer, napari.layers.Vectors(
            np.empty((0, 2, 2)), name="neighbor cell velocity", edge_color="darkcyan",
            edge_width=1.0, vector_style="arrow",
        ))
        # Diagnostic overlay (see _update_grid_points): the actual native
        # rho/u/v grid POINTS in the neighbour-arrow search window, with
        # rho cell (j,i) index labels -- shows exactly which points the
        # interpolator/neighbour-fetch can reach, distinct from the
        # rho-cell-CENTER-based neighbor_velocity_layer arrows above.
        # Shares the same "Show neighbour-cell velocities" toggle/trigger
        # (see _update_grid_points/_start_neighbor_fetch), not a separate
        # checkbox -- same diagnostic session, one less thing to toggle.
        # Gated behind --show-arakawa-grid (default off): these layers
        # aren't built at all unless asked for, same convention as
        # --show-bathymetry/--show-osm/etc -- most sessions never need
        # this, no reason to pay for 3 extra napari layers by default.
        grid_points_layers = None
        if args.show_arakawa_grid:
            grid_points_layers = {
                "rho": list_when_used(viewer, napari.layers.Points(
                    np.empty((0, 2)), name="grid rho points", size=4,
                    face_color="white", border_color="black", border_width=0.2,
                    text={"string": [], "size": 8, "color": "yellow", "anchor": "upper_left"},
                )),
                "u": list_when_used(viewer, napari.layers.Points(
                    np.empty((0, 2)), name="grid u points", size=3,
                    face_color="orange", border_color="black", border_width=0.2,
                    symbol="diamond",
                )),
                "v": list_when_used(viewer, napari.layers.Points(
                    np.empty((0, 2)), name="grid v points", size=3,
                    face_color="magenta", border_color="black", border_width=0.2,
                    symbol="triangle_up",
                )),
            }
        _neighbor_geo_cache = [None]

        def get_norkyst_neighbor_geo():
            if _neighbor_geo_cache[0] is None:
                log("Building Norkyst grid geometry for neighbour-cell velocity arrows...")
                geo = viewer_io.build_concentration_mesh_geometry(
                    bounds, 0.0, edge_crop_cells=args.edge_crop_cells, grid="norkyst")
                tree = cKDTree(geo["cell_xy"])
                _neighbor_geo_cache[0] = (geo, tree)
            return _neighbor_geo_cache[0]

    # napari routes mouse clicks to whichever layer is currently selected in
    # the layers list, and a newly-added layer becomes the active selection
    # by default -- adding path_layer/start_layer/all_seeds_layer after
    # points_layer likely steals click focus away from the particles layer
    # (confirmed symptom: clicking particles stopped working right after
    # the path-line feature was added).
    viewer.layers.selection.active = points_layer
    # and so it stays: napari makes each added layer the active one (e.g. the concentration maps' layers, after
    # Compute), and clicks go to the active layer only; drawing on a layer makes it active by itself
    viewer.layers._activate_on_insert = False

    # Box, not a plain name, because make_selection_state's returned
    # update_frame(0) (called further down, via TimeControl's own
    # constructor) can fire before `time_control = TimeControl(...)` has
    # happened -- same ordering issue as _run_frame_update's own box below,
    # just needed one closure earlier. Filled in right after TimeControl's
    # construction.
    time_control_box = [None]

    _n_loaded = frames.lon.shape[0]
    _loaded_text = f"{_n_loaded:,} loaded" + (f" (1 in {args.every})" if args.every > 1 else "")

    def _show_particle_counts(n_shown, n_active):
        set_canvas_status(viewer, "particles",
                          f"Particles: {n_shown:,} shown, {n_active:,} active now, {_loaded_text}")

    (update_frame, set_selected, get_current_rows, get_selected_rows, refresh, set_color_by,
     get_current_t_index, set_neighbor_arrows_enabled, poll_neighbor_queue, on_zoom_settled,
     update_play_view) = (
        make_selection_state(points_layer, path_layer, start_layer, selected_marker_layer,
                              pid_lookup, frames, _camera(viewer), projection,
                              velocity_arrow_layer=velocity_arrow_layer,
                              get_velocity_for_rows=get_velocity_for_rows,
                              arrow_duration_s=arrow_duration_s,
                              neighbor_velocity_layer=neighbor_velocity_layer,
                              get_norkyst_neighbor_geo=get_norkyst_neighbor_geo,
                              grid_points_layers=grid_points_layers,
                              neighbor_radius=args.neighbor_radius,
                              time_control_box=time_control_box,
                              max_particles_playing=lambda: args.max_particles_playing,
                              play_visible_only=args.play_visible_only,
                              canvas=viewer.canvas, show_counts=_show_particle_counts)
    )
    update_frame(0)
    # refresh() re-runs the full per-frame update pipeline -- confirmed
    # expensive enough that calling it on every single tick of a drag/zoom
    # gesture (rather than once when it settles) made these controls
    # visibly laggy (reported directly for the point-size slider). One
    # shared debounced wrapper for all of them -- see _debounce's own
    # docstring.
    _debounced_refresh = _debounce(refresh)
    # Fixed-pixel markers: size is in screen pixels, not data units, so it
    # needs no correction on zoom. The shader's "visual" scaling computes
    # on-screen size as transform(pos + size) - transform(pos) in float32;
    # with coordinates ~1e4 and size = px/zoom that difference loses all its
    # digits at strong zoom and napari's 2px canvas_size_limits floor takes
    # over. Fixed scaling skips that arithmetic. No public napari API for
    # this, hence layer_to_visual (checked against napari 0.9.2 and 0.10.0).
    # (start_layer/selected_marker_layer: when they are first listed, see list_when_used)
    viewer.window._qt_viewer.layer_to_visual[points_layer].node.scaling = False
    _no_hover_value(points_layer)
    _debounced_zoom_settled = _debounce(on_zoom_settled)
    _camera(viewer).events.zoom.connect(_debounced_zoom_settled)
    if args.play_visible_only:
        _debounced_play_view = _debounce(update_play_view, delay_ms=PLAY_VIEW_SETTLE_MS)
        _camera(viewer).events.zoom.connect(_debounced_play_view)
        _camera(viewer).events.center.connect(_debounced_play_view)
        viewer.canvas.events.size.connect(_debounced_play_view)
    # Re-broadcast size/border/color onto all visible points when the GUI's
    # own point-size/border-width controls change, not just on the next
    # time-frame change (confirmed by a user: without this, dragging the
    # slider while paused had no visible effect until pressing Play).
    points_layer.events.current_size.connect(_debounced_refresh)
    if hasattr(points_layer.events, "current_border_width"):
        points_layer.events.current_border_width.connect(_debounced_refresh)
    if hasattr(points_layer.events, "current_face_color"):
        points_layer.events.current_face_color.connect(_debounced_refresh)
    if hasattr(points_layer.events, "current_border_color"):
        points_layer.events.current_border_color.connect(_debounced_refresh)

    # Enabled whenever EITHER velocity source could ever apply: already
    # saved in the output file (grid-independent -- just a column, works
    # the same regardless of --grid) or the Norkyst-direct-from-source
    # fallback (--grid norkyst only, same scoping as the velocity-arrow
    # feature -- requested "for now" there, kept consistent here).
    _velocity_panel_enabled = (
        ("x_sea_water_velocity" in ds.variables and "y_sea_water_velocity" in ds.variables)
        or norkyst_velocities
    )
    inspector = ParticleInspectorWidget(available_vars, viewer_io.TIMESERIES_VARS,
                                         velocity_panel_enabled=_velocity_panel_enabled)
    view_control = ViewControl()

    def bind_dock(name, dock):  # the View panel's button `name` shows and hides this panel
        view_control.bind(name, dock.setVisible, dock.isVisible, dock.visibilityChanged.connect)
    add_dock(view_control, name="View", area="left")
    inspector_dock = add_dock(inspector, name="Particle inspector", area="right")
    # Hidden until a particle or concentration cell is actually selected
    # (clear()/update_particle()/update_particle_group() toggle this from
    # here on) -- an empty "Click a particle to inspect" panel taking up
    # permanent screen space wasn't wanted by default.
    inspector._dock_widget = inspector_dock
    inspector_dock.setVisible(False)
    inspector_dock.setProperty("alibi_shown_at_start", False)

    # Background fetch for the inspector's "current speed/direction"
    # panel, when x_sea_water_velocity/y_sea_water_velocity aren't
    # already in the clicked particle's own ts (update_particle already
    # handled the synchronous, already-in-file case) -- a particle's
    # FULL active-lifetime timeseries can span many Norkyst his-files
    # (see fetch_norkyst_velocity_timeseries's own docstring: up to ~92
    # file opens for a long-lived particle in a 92-day run), real enough
    # latency that running it on the GUI thread would reintroduce the
    # same "slow and unresponsive" class of problem already fixed for
    # the per-frame arrow lookup -- same background-thread + poll-timer
    # pattern as shift-click cell ranking elsewhere in this file.
    _velocity_ts_queue = queue.Queue()

    def _fetch_velocity_timeseries_async(ts, token):
        if not _velocity_panel_enabled or not norkyst_velocities:
            log(f"current timeseries: skipped (velocity_panel_enabled={_velocity_panel_enabled}, "
                f"grid={args.grid})")
            return
        if "x_sea_water_velocity" in ts:
            log("current timeseries: skipped (x_sea_water_velocity already in ts, synchronous path used)")
            return
        if "lon" not in ts or "lat" not in ts:
            log(f"current timeseries: skipped (lon/lat missing from ts, keys={list(ts.keys())})")
            return
        log(f"current timeseries: starting background fetch, token={token}, n_steps={len(ts['time'])}")

        def _do_fetch(ts=ts, token=token):
            try:
                z = ts["z"] if "z" in ts else np.zeros(len(ts["time"]))
                u, v = viewer_io.fetch_norkyst_velocity_timeseries(ts["lon"], ts["lat"], z, ts["time"])
            except Exception:
                import traceback
                log("current speed/direction timeseries fetch failed:\n" + traceback.format_exc())
                return
            n_finite = int(np.isfinite(u).sum())
            log(f"current timeseries: fetch done, token={token}, {n_finite}/{len(u)} finite values")
            _velocity_ts_queue.put((token, u, v))

        threading.Thread(target=_do_fetch, daemon=True).start()

    def _poll_velocity_ts():
        while True:
            try:
                token, u, v = _velocity_ts_queue.get_nowait()
            except queue.Empty:
                return
            log(f"current timeseries: applying result, token={token}, "
                f"inspector.current_token={inspector._current_token}")
            inspector.set_current_velocity(u, v, token)

    # Parented to inspector (persistent dock widget, already created
    # above), same reason as _rank_poll_timer/_steam_poll_timer elsewhere
    # in this file -- a bare local QTimer with nothing else holding a
    # Python reference to it would be garbage collected almost
    # immediately.
    _velocity_ts_poll_timer = QTimer(inspector)
    _velocity_ts_poll_timer.timeout.connect(_poll_velocity_ts)
    _velocity_ts_poll_timer.start(80)

    def _on_cell_rank_pick(row, hit_times=None):
        # Clicking one entry in the ranked list switches the MAP highlight
        # to just that one particle too (set_selected(row), single row) --
        # it should visibly stand out there, not just in the inspector,
        # with everyone else (including the rest of the ranked group)
        # faded out the same way a normal single-particle click does.
        # "Show all" in the ranking panel is the way back to
        # the whole-group highlight. hit_times (that particle's own
        # in-cell timestamps) still gets marked in the inspector even in
        # this single-particle, full-lifetime view.
        ts = viewer_io.particle_timeseries_mixed(ds, frames, row, inspector.read_vars())
        inspector.fetch_missing = lambda var, row=row: viewer_io.particle_timeseries_mixed(
            ds, frames, row, [var]).get(var)
        pid_triple = pid_lookup.get(row)
        token = inspector.update_particle(ts, pid_triple, hit_times=hit_times)
        _fetch_velocity_timeseries_async(ts, token)
        set_selected(row)

    cell_ranking_widget = CellRankingWidget(on_pick=_on_cell_rank_pick)
    cell_ranking_widget.top_n.setValue(args.rank_top)
    cell_ranking_dock = add_dock(cell_ranking_widget, name="Cell ranking", area="right")

    def land_meshes(kind, grid_file):
        """off the GUI thread: the layer names of land `kind` (gshhg: the current coastline's) and the meshes
        of those not in the viewer yet; the TOPAZ land beyond Norkyst's edge goes with Norkyst's"""
        names = (["land (TOPAZ5 beyond Norkyst)"] if kind == "norkyst" else []) + [LAND_LAYER_NAMES[kind]]
        meshes = {}
        for name in names:
            if name not in viewer.layers:
                try:
                    meshes[name] = (clip_land(viewer_io.build_topaz_land_mesh(
                        land_bounds, margin_deg=LAND_BOUNDS_MARGIN_DEG), land_bounds, LAND_BOUNDS_MARGIN_DEG)
                        if name == "land (TOPAZ5 beyond Norkyst)" else build_land(kind, grid_file))
                except (Exception, SystemExit) as err:  # SystemExit: a grid not reachable
                    log(f"{name} skipped ({type(err).__name__}: {err})")
        return names, meshes

    def add_land(names, meshes):
        """land_meshes' result added with the other land and shown instead of it (the coarse land around stays:
        it is the background beyond any detailed land)"""
        land_names = all_land_names()
        shown = [viewer.layers[n] for n in land_names
                 if n != COARSE_LAND_NAME and n in viewer.layers and viewer.layers[n].visible]
        at = min((viewer.layers.index(n) for n in land_names if n in viewer.layers), default=0)
        for name, (land_v, land_f, land_vals) in meshes.items():
            if len(land_f):
                viewer.layers.insert(at, napari.layers.Surface(  # with the land, so under nothing new
                    (np.column_stack(to_display_xy(land_v[:, 1], land_v[:, 0], projection)), land_f, land_vals),
                    name=name, colormap="gray", opacity=1.0, contrast_limits=LAND_CONTRAST_LIMITS, visible=False,
                    metadata={"land_detail_m": land_detail_m(land_v, land_f)}))
                log(f"{name} built: {len(land_v)} vertices, {len(land_f)} faces, "
                    f"detail ~{viewer.layers[name].metadata['land_detail_m']:.0f} m")
        if any(n in viewer.layers for n in names):
            for layer in shown:
                layer.visible = False
            for name in names:
                if name in viewer.layers:
                    viewer.layers[name].visible = True
        sort_land_layers(viewer)
        backdrop_to_bottom(viewer)

    if hasattr(update_concentration, "compute"):
        _filtered_upd = []
        _last_upd = [update_concentration]

        def _conc_target(settings):
            """The updater a panel computation goes to: the full-particle layers, or for "only
            filtered particles" a second set of layers named "... (filtered)", made the first time"""
            if not settings.get("only_filtered"):
                return update_concentration
            if not _filtered_upd:
                f_args = argparse.Namespace(**vars(args))
                f_args.conc_period, f_args.extra_grids = "particles", []
                f_args.extra_grid, f_args.layer_label = True, "filtered"
                upd = _make_concentration_layers_mesh(viewer, ds, frames, f_args, bounds, projection)[0]
                upd.particle_filter = lambda: (frames.row_mask, set_color_by.get_filter())
                _filtered_upd.append(upd)
                extra_conc_updates.append(upd)
            return _filtered_upd[0]

        def _compute_concentration(settings, progress=None, check=None, **kw):
            return _conc_target(settings).compute(settings, progress, check, **kw)

        # one colormap per kind of map (water, sediment, total), the same on all its layers (every grid,
        # the kept ones, the filtered set): a name, a napari Colormap (picked in the layer controls), or
        # None for the kind's own
        conc_cmaps = {"water": CONC_COLORMAP, "sediment": CONC_COLORMAP, "total": CONC_COLORMAP}
        own_cmaps = {"water": WATER_COLORMAP, "sediment": SEDIMENT_COLORMAP, "total": TOTAL_MASS_COLORMAP}
        cmap_watched = set()  # id() of layers whose colormap changes are followed
        cmap_syncing = [False]

        def _conc_layers():
            """(kind, layer) of every concentration layer there is"""
            for upd in (update_concentration, *extra_conc_updates):
                groups = [getattr(upd, "layers", {})] + [e["layers"] for e in getattr(upd, "kept", [])]
                for group in groups:
                    for key, layer in group.items():
                        if layer is not None and layer in viewer.layers:
                            yield key.split("_")[0], layer

        def _napari_cmap(cmap):
            if isinstance(cmap, str) and cmap in mpl_colormaps:
                return NapariColormap(mpl_colormaps[cmap](np.linspace(0.0, 1.0, 256)), name=cmap)
            return cmap

        def _set_conc_colormap(kinds, name):
            for kind in kinds:
                conc_cmaps[kind] = name
            _recolor_conc(kinds)

        def _recolor_conc(kinds=None):
            """every concentration layer of kinds (all: None) in its kind's colormap; also follows
            colormaps picked in the layer controls"""
            cmap_syncing[0] = True
            try:
                for kind, layer in _conc_layers():
                    if id(layer) not in cmap_watched:
                        cmap_watched.add(id(layer))
                        layer.events.colormap.connect(lambda event=None, layer=layer, kind=kind:
                                                      _picked_in_layer(kind, layer))
                    if kinds is None or kind in kinds:
                        cmap = conc_cmaps[kind]
                        layer.colormap = _napari_cmap(own_cmaps[kind] if cmap is None else cmap)
            finally:
                cmap_syncing[0] = False

        def _picked_in_layer(kind, layer):
            """a colormap picked in the layer controls: the same on every layer of its kind, and in the panel"""
            if cmap_syncing[0]:
                return
            conc_cmaps[kind] = layer.colormap
            _recolor_conc([kind])
            try:
                conc_panel.show_colormap(kind, layer.colormap.name)
            except NameError:  # before the panel is made
                pass

        def _apply_concentration(result, settings, t_index):
            target = _conc_target(settings)
            target.apply(result, settings, t_index)
            _recolor_conc()  # layers made now take the chosen colormap too
            _show_conc_set(target)
            for key, layer in target.layers.items():
                hover_add(layer, {"water": WATER_CONCENTRATION_UNITS,
                                  "sediment": SEDIMENT_CONCENTRATION_UNITS}.get(key, _total_mass_units))
            _apply_land(target)
            if viewer.dims.ndisplay == 2:  # the layers just added took the active one: clicks no longer picked particles
                viewer.layers.selection.active = points_layer

        def _show_conc_set(target):
            """target's layers shown, the other set's hidden"""
            _last_upd[0] = target
            if _filtered_upd:
                # the set just computed is shown; a filtered one hides every other concentration
                # layer (all grids), as those would show through wherever it has no mass; a full
                # one hides the filtered set
                hide = ([u for u in (update_concentration, *extra_conc_updates) if u is not target]
                        if target is _filtered_upd[0] else [_filtered_upd[0]])
                hidden = [layer for upd in hide for layer in getattr(upd, "layers", {}).values()]
                if target is _filtered_upd[0]:
                    hidden += [layer for layer, _units in hover_layers]  # also extra grids' raster layers
                for layer in hidden:
                    if layer is not None and layer not in target.layers.values():
                        layer.visible = False
                maps = (getattr(target, "shown_settings", lambda: None)() or {}).get("maps")
                for key, layer in target.layers.items():
                    if layer is not None and (maps is None or key not in ("water", "sediment", "total")
                                              or key in maps):
                        layer.visible = True

        def _on_only_filtered(on):
            """the button: the other map at once when it was made already, else a click on Compute makes it"""
            target = _filtered_upd[0] if on and _filtered_upd else None if on else update_concentration
            shown = getattr(target, "shown_settings", lambda: None)() if target is not None else None
            if shown is None:
                return
            _show_conc_set(target)
            _apply_land(target)
            conc_panel.status.setText("Showing the map of all particles" if not on else
                                      f"Showing the map of only the filtered particles ({shown.get('filter_text', '')}): "
                                      "Compute makes it again for the filters now")
            target(get_current_t_index())

        def _apply_land(target):
            """the concentration under the land, target's colorbar"""
            # concentration under the land (opaque on land cells only), as at startup
            land_idx = [viewer.layers.index(n) for n in all_land_names()
                        if n in viewer.layers]
            if land_idx:
                below = min(land_idx)
                for layer in sorted((l for l in target.layers.values()
                                     if l is not None and "(land, leaked" not in l.name), key=viewer.layers.index):
                    i = viewer.layers.index(layer)
                    if i > below:
                        viewer.layers.move(i, below)
                        below += 1
            backdrop_to_bottom(viewer)
            groups = dict(_colorbar_groups)
            for role, key, units in (("Water", "water", WATER_CONCENTRATION_UNITS),
                                     ("Sediment", "sediment", SEDIMENT_CONCENTRATION_UNITS)):
                # the panel's layer, labelled with its current grid, and those of the grids kept before
                grid = (getattr(target, "shown_settings", lambda: None)() or {}).get("grid", args.grid)
                entries = [(grid, target.layers.get(key), units)] + [
                    (e["grid"][0], e["layers"].get(key), units) for e in getattr(target, "kept", [])]
                entries = [e for e in entries if e[1] is not None]
                if entries:
                    groups[role] = entries + [e for e in groups.get(role, [])
                                              if all(e[1] is not x[1] for x in entries)]
            _ensure_colorbar(groups)

        surface_band = args.surface_only and args.zlevels
        model_source = args.grid_file
        if model_source is None:
            import model_grid
            model_source = model_grid.model_grid_source(ds)
        def _set_conc_scale(on):
            CONC_SCALE["log"] = bool(on)
            log(f"concentration scale: {'log' if on else 'linear'}")
            for upd in (update_concentration, *extra_conc_updates):
                if hasattr(upd, "rescale"):
                    upd.rescale()

        if update_concentration.startup is not None:  # the concentration asked for on the command line
            panel_start = dict(
                mode=args.conc_period, depth_range=(0.0, -max(args.zlevels)) if surface_band else (0.0, None),
                grid=args.grid, res_km=args.conc_res_km)
        else:  # none: the panel starts from daily means of the top 20 m on a 10 km auto grid
            panel_start = dict(mode="daily", depth_range=(0.0, 20.0), grid="auto",
                               res_km=args.conc_res_km or 10.0)
        conc_panel = ConcentrationSettingsWidget(
            _compute_concentration, _apply_concentration, get_current_t_index,
            viewer_io.species_names(ds), panel_start["mode"], panel_start["depth_range"],
            viewer_io.available_grids(model_source), panel_start["grid"], panel_start["res_km"], model_source,
            on_log_scale=_set_conc_scale, export=lambda *a, **k: _last_upd[0].export(*a, **k),
            export_dir=str(Path(str(args.input)).parent), on_colormap=_set_conc_colormap,
        )
        conc_panel.only_filtered.toggled.connect(_on_only_filtered)
        filter_watch = QTimer(conc_panel)  # "only filtered" clickable while a filter is set
        filter_watch.timeout.connect(lambda: conc_panel.only_filtered.set_active(
            frames.row_mask is not None or bool(set_color_by.get_filter())))
        filter_watch.start(500)
        conc_panel.on_busy = lambda on: view_control.busy("Concentration", on)
        conc_dock = add_dock(conc_panel, name="Concentration", area="left", visible=False)
        conc_hidden = []  # the concentration layers the button hid, shown again with it

        def _conc_button(on):  # the panel, and the maps with it
            conc_dock.setVisible(on)
            if not on:
                conc_hidden[:] = [layer for layer in viewer.layers if layer.visible and layer.name.startswith(
                    ("water concentration", "sediment concentration", "total "))]
                for layer in conc_hidden:
                    layer.visible = False
            else:
                for layer in conc_hidden:
                    if layer in viewer.layers:
                        layer.visible = True
                conc_hidden.clear()
        view_control.bind("Concentration", _conc_button, conc_dock.isVisible, conc_dock.visibilityChanged.connect)
        if update_concentration.startup is not None:
            # the --conc-period/--grid/--zlevels concentration asked for on the command line
            startup_settings = dict(conc_panel.settings(), depth_range=None, **update_concentration.startup,
                                    species_mask=np.ones(len(conc_panel.species), dtype=bool), maps=None)
            QTimer.singleShot(0, lambda: conc_panel._start(startup_settings))
    # Hidden until a concentration cell is actually shift-clicked (same
    # reasoning/pattern as inspector_dock above).
    cell_ranking_widget._dock_widget = cell_ranking_dock
    cell_ranking_dock.setVisible(False)
    cell_ranking_dock.setProperty("alibi_shown_at_start", False)
    # below the inspector, not a tab behind it: a shift+click shows the ranking and its particles together
    viewer.window._qt_window.splitDockWidget(inspector_dock, cell_ranking_dock, Qt.Vertical)

    # STEAM emission source reference layer (requested explicitly): shows
    # the actual emission SOURCE data (SCRUB_W_OPEN, summed over this
    # run's own time range), not the simulated/binned RESULT the rest of
    # this viewer shows. Not added at all unless --show-steam (same "skip
    # entirely, not just hidden" convention as every other diagnostic
    # layer here). Once added, still lazy-loaded in the background the
    # first time it's toggled visible, not eagerly -- confirmed (see
    # viewer_io.load_steam_emission_raster's own docstring) that even a
    # single combined read can take 15-20+ real seconds for a --passing-bounds-
    # sized region on this particular large, unchunked file, long enough
    # to repeat the exact "blocks the GUI thread" mistake already fixed
    # once this session for shift-click. Starts as a tiny empty
    # placeholder; the real data (and correct translate/scale, derived
    # from the cropped region's own returned lat/lon, not assumed) are
    # filled in by _poll_steam_load once the background thread finishes.
    if args.show_steam:
        steam_layer = viewer.add_image(
            np.full((1, 1), np.nan, dtype=np.float32),
            name="STEAM",
            visible=False, colormap="magma", opacity=CONCENTRATION_OPACITY,
        )
        _steam_loaded = [False]
        _steam_queue = queue.Queue()

        def _load_steam_background():
            if _steam_loaded[0]:
                return
            # Set immediately, before the thread even starts -- toggling
            # visible off/on repeatedly must not re-trigger this.
            _steam_loaded[0] = True
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
            log(f"Loading STEAM emission raster ({args.steam_file}) in background (first time only)...")
            t_start, t_end = frames.time.min(), frames.time.max()

            def _do_load():
                try:
                    result = viewer_io.load_steam_emission_raster(
                        land_bounds, t_start, t_end, path=args.steam_file
                    )
                except Exception:
                    import traceback
                    log("STEAM raster load failed:\n" + traceback.format_exc())
                    result = None
                _steam_queue.put(result)

            threading.Thread(target=_do_load, daemon=True).start()

        def _poll_steam_load():
            try:
                result = _steam_queue.get_nowait()
            except queue.Empty:
                return
            QApplication.restoreOverrideCursor()
            if result is None:
                return
            values, lat, lon = result
            dlat = float(lat[1] - lat[0])
            dlon = float(lon[1] - lon[0])
            # Out of scope for --projection (see Projection/to_display_xy
            # module comment): an Image layer's translate/scale is a uniform
            # affine only, can't represent a true projection warp -- this
            # layer always renders in plain lat/lon regardless of --projection.
            steam_layer.translate = (-float(lat[0]) * COORD_SCALE_LATLON, float(lon[0]) * COORD_SCALE_LATLON)
            steam_layer.scale = (-dlat * COORD_SCALE_LATLON, dlon * COORD_SCALE_LATLON)
            steam_layer.data = values
            log(f"STEAM emission raster loaded: {values.shape}")

        steam_layer.events.visible.connect(
            lambda event: _load_steam_background() if steam_layer.visible else None
        )
        # Parented to cell_ranking_widget (persistent dock widget, already
        # created above), same reason as _rank_poll_timer elsewhere in this
        # file -- a bare local QTimer with nothing else holding a Python
        # reference to it would be garbage collected almost immediately.
        _steam_poll_timer = QTimer(cell_ranking_widget)
        _steam_poll_timer.timeout.connect(_poll_steam_load)
        _steam_poll_timer.start(80)

    # Registered on EVERY layer, not just points_layer: napari only ever
    # delivers canvas clicks to whichever ONE layer is currently "active"
    # in the layer list, and the user needs to be able to select OTHER
    # layers too (e.g. the concentration layer, to change its colormap via
    # napari's own layer-controls panel) without that silently breaking
    # clicking -- see on_point_click's own docstring for the confirmed bug
    # this fixes.
    def _filtered_conc():
        """the topmost map of only the filtered particles that is shown, else None"""
        return next((u for u in reversed(extra_conc_updates) if getattr(u, "shown_filter", None) is not None
                     and u.shown_filter() is not None
                     and any(u.layers[k] is not None and u.layers[k].visible for k in ("water", "sediment"))), None)

    click_callback = on_point_click(
        points_layer, get_current_rows, get_selected_rows, set_selected,
        ds, pid_lookup, available_vars, inspector,
        get_time_window=get_time_window, get_current_t_index=get_current_t_index,
        cell_ranking_widget=cell_ranking_widget, bounds=bounds, frames=frames,
        projection=projection, set_cell_highlight=set_cell_highlight,
        get_cell_value=get_cell_value,
        set_colorbar_marker=lambda water_value, sediment_value: (
            colorbar_widget.set_marker(water_value, sediment_value) if colorbar_widget is not None else None),
        edge_crop_cells=args.edge_crop_cells,
        conc_water_layer=conc_water_layer, conc_sediment_layer=conc_sediment_layer,
        is_sediment_specie=is_sediment_specie,
        fetch_velocity_timeseries_async=_fetch_velocity_timeseries_async,
        rank_window=args.rank_window, top_n=args.rank_top or 10**9, get_filtered_conc=_filtered_conc,
        get_points3d=lambda: view_3d[0].points3d if viewer.dims.ndisplay == 3 and view_3d[0] is not None else None,
        in_3d_map=lambda: viewer.dims.ndisplay == 3 and view_3d[0] is not None and not globe(),
    )
    for layer in list(viewer.layers):
        layer.mouse_drag_callbacks.append(click_callback)
    # layers added later (paths, ...) get it too: napari only sends clicks to
    # the active layer. Not the drawing layers for the filter areas and the transect.
    viewer.layers.events.inserted.connect(
        lambda event: event.value.mouse_drag_callbacks.append(click_callback)
        if not event.value.name.endswith("filter areas") and not event.value.name.startswith("transect")
        else None)

    time_values = ds["time"].values

    # time_control_box was created earlier (right before make_selection_state)
    # for the same reason _run_frame_update below needs it -- TimeControl's
    # own constructor fires the first on_frame_changed(0) call (via
    # _set_frame(0)) before `time_control = TimeControl(...)` has happened,
    # so a direct closure over a bare name would NameError on that first
    # call. Filled in right after construction, below.

    def _run_frame_update(t_index):
        # Logged in 3 steps, not one line before/after, so a native crash's
        # LAST log line pinpoints which specific sub-step it happened in
        # (particle styling vs. concentration vs. inspector) rather than
        # just "somewhere in this frame" -- see log()'s own docstring for
        # why this matters here (no catchable Python traceback for that
        # class of crash).
        log(f"frame t_index={t_index}/{frames.n_time - 1}: update_frame...", verbose=True)
        update_frame(t_index)
        log(f"frame t_index={t_index}: update_concentration (mode={args.conc_period})...", verbose=True)
        update_concentration(t_index)
        for _extra_upd in extra_conc_updates:
            _extra_upd(t_index)
        inspector.set_current_time(time_values[t_index])
        log(f"frame t_index={t_index}: done, n_active={len(get_current_rows())}, RSS {_rss_gb():.1f} GB", verbose=True)

    # Reentrancy guard. Confirmed via a real crash traceback: while dragging
    # the time slider, state["t_index"] was found to be AHEAD of the
    # t_index actually being processed a few lines later in THIS SAME call
    # -- proof that a second, nested on_frame_changed call ran to
    # completion (mutating the shared `state` dict and points_layer) WHILE
    # the first call was still executing, between two of its own per-point
    # array assignments. That nesting is possible because napari's vispy
    # GPU sync (triggered synchronously by those assignments) can pump
    # Qt's event queue, which delivers an already-queued slider
    # valueChanged signal -- i.e. real same-thread re-entrancy, not a
    # simple ordering bug (the earlier event-blocking fix helps with
    # ordering WITHIN one call, but can't prevent a second call from
    # starting altogether). Rather than letting calls nest and corrupt
    # shared state, a call arriving while one is already in progress just
    # records the latest requested frame and returns immediately,
    # untouched; the in-progress call picks up whatever was last requested
    # once it finishes, looping until nothing new came in -- so the
    # final displayed frame always catches up to the user's last slider
    # position, with at most one update ever actually running.
    frame_update_busy = [False]
    pending_t_index = [None]

    def on_frame_changed(t_index):
        if frame_update_busy[0]:
            pending_t_index[0] = t_index
            return
        frame_update_busy[0] = True
        try:
            _run_frame_update(t_index)
            while pending_t_index[0] is not None:
                next_t_index = pending_t_index[0]
                pending_t_index[0] = None
                _run_frame_update(next_t_index)
        finally:
            frame_update_busy[0] = False

    inspector.set_current_time(time_values[0])

    def _on_play_stop():
        # Show every particle again right away: Play's thinning only
        # applies while is_playing(), and TimeControl.stop()
        # has already stopped its timer by the time it calls this, so this
        # one re-render draws the full set without waiting for a zoom or a
        # frame change.
        # Also requests the neighbour-cell velocity arrows, which are not fetched while playing.
        update_frame(get_current_t_index())

    # Neighbour-cell velocity arrows toggle -- off by default (requires
    # live Norkyst reads; greyed out without a source; see make_selection_state's
    # own comment). Debounced refresh on selection change/stepping (see
    # make_selection_state), never on every frame while playing.
    _neighbor_panel = QWidget()
    _neighbor_row = QHBoxLayout(_neighbor_panel)
    _neighbor_arrows_checkbox = QCheckBox("Show neighbour-cell velocities (slow)")
    _neighbor_kernel = QComboBox()
    for _r in range(1, 6):
        _neighbor_kernel.addItem(f"{2 * _r + 1}x{2 * _r + 1}", _r)
    _neighbor_kernel.setCurrentIndex(max(0, _neighbor_kernel.findData(args.neighbor_radius)))
    _neighbor_kernel.setToolTip("Cells around the selected particle's cell")

    def _neighbor_settings_changed(*_):
        set_neighbor_arrows_enabled(_neighbor_arrows_checkbox.isChecked(), _neighbor_kernel.currentData())

    _neighbor_arrows_checkbox.stateChanged.connect(_neighbor_settings_changed)
    _neighbor_kernel.currentIndexChanged.connect(_neighbor_settings_changed)
    _neighbor_row.addWidget(_neighbor_arrows_checkbox)
    _neighbor_row.addWidget(QLabel("kernel"))
    _neighbor_row.addWidget(_neighbor_kernel)
    if neighbor_velocity_layer is None:
        _neighbor_panel.setEnabled(False)
        _neighbor_panel.setToolTip("No Norkyst velocities for this run: neither a Norkyst THREDDS reader in "
                                   "its metadata nor local his files (data.norkyst_his_dir) for its dates")
    # off by default: switched on from the Window menu
    add_dock(_neighbor_panel, name="Neighbour velocity", area="left", visible=False)
    # Parented to the checkbox (a persistent QWidget) rather than
    # created with no parent -- same reason as _rank_poll_timer
    # elsewhere in this file: a parentless QTimer can be silently
    # garbage-collected, which is exactly what was killing this
    # feature's poll loop (arrows never appeared, no error either).
    _neighbor_poll_timer = QTimer(_neighbor_panel)
    _neighbor_poll_timer.timeout.connect(poll_neighbor_queue)
    _neighbor_poll_timer.start(100)

    view_3d = [None]  # the 3D view's update(t_index), with .set_paths and .points3d, once built
    early_hidden = []  # 2D Vectors layers (trajectories, arrows) hidden in 3D before the 3D view is built

    def _vectors_off_until_built(event=None):
        """_setup_3d's own switch hook, until it is there: napari fails to draw a Vectors layer in 3D
        ("Last dimension should be 3 not 4", then a crash), and the first 3D view is built in the background"""
        if view_3d[0] is not None:
            return
        if viewer.dims.ndisplay == 3:
            for layer in viewer.layers:
                if layer.visible and isinstance(layer, napari.layers.Vectors):
                    layer.visible = False
                    early_hidden.append(layer)
        else:
            for layer in early_hidden:
                if layer in viewer.layers:
                    layer.visible = True
            early_hidden.clear()
    viewer.dims.events.ndisplay.connect(_vectors_off_until_built, position="first")

    def _vector_added_until_built(event):
        layer = event.value
        if (view_3d[0] is None and viewer.dims.ndisplay == 3 and isinstance(layer, napari.layers.Vectors)
                and layer.visible):
            layer.visible = False
            early_hidden.append(layer)
    viewer.layers.events.inserted.connect(_vector_added_until_built)
    # particles (3D) and trajectories (3D and map) towards deep blue with depth; the 3D panel's checkbox
    depth_tint = {"on": True, "depth": None, "changed": lambda: _tint_map_paths()}

    # all round the globe: the globe instead of the flat 3D view; for any run with the globe button
    globe_only = land_bounds[3] - land_bounds[2] > 180
    three_d_kind = ["globe" if globe_only else "flat"]  # the 3D view napari's 3D shows
    views_3d = {}  # each kind's view, once built

    def globe():
        return three_d_kind[0] == "globe"

    def _choose_3d(kind):  # on the map only: the 3D view the next switch shows
        three_d_kind[0] = kind
        view_3d[0] = views_3d.get(kind)

    def _build_3d(view=None, meshes=None):
        if globe():
            for layer in early_hidden:  # the globe hides the map's layers itself
                if layer in viewer.layers:
                    layer.visible = True
            early_hidden.clear()
            view_3d[0] = _setup_globe(viewer, args, frames, meshes or globe_mesh(), points_layer,
                                      get_current_rows, get_current_t_index, _fixed_pixel_size, add_dock,
                                      redraw=lambda: update_frame(get_current_t_index()), view=view,
                                      on_switched=_switched_3d,
                                      particles_wanted=lambda: view_control.buttons["Particles"].isChecked(),
                                      depth_tint=depth_tint, active=globe)
        else:
            view_3d[0] = _setup_3d(viewer, args, frames, projection, land_bounds, points_layer,
                                   get_current_rows, get_current_t_index, _fixed_pixel_size, add_dock,
                                   redraw=lambda: update_frame(get_current_t_index()), land=land, view=view,
                                   on_switched=_switched_3d,
                                   particles_wanted=lambda: view_control.buttons["Particles"].isChecked(),
                                   depth_tint=depth_tint, meshes=meshes, hidden_vectors=early_hidden,
                                   selected_marker=selected_marker_layer, get_selected_rows=get_selected_rows,
                                   starts=[(start_layer, lambda: start_layer.metadata.get("rows", [])),
                                           (all_seeds_layer, seed_rows_shown)],
                                   start_depth=lambda rows: frames.extra["z"][rows, all_first_idx[rows]],
                                   active=lambda: not globe())
        views_3d[three_d_kind[0]] = view_3d[0]
        update_frame.after.append(view_3d[0])
        QTimer.singleShot(0, lambda: _paths_to_3d())  # defined further down (--3d builds it right away)
        # only in 3D: on the way back to the map they are hidden while the map's are still hidden too
        view_3d[0].points3d.events.visible.connect(
            lambda event: view_control.sync() if viewer.dims.ndisplay == 3 else None)
    update_transect = _setup_transect(viewer, frames, projection, points_layer, get_current_rows,
                                      get_current_t_index, add_dock, time_labels, viewer_io.species_names(ds),
                                      args.conc_period, lambda: (frames.row_mask, set_color_by.get_filter()),
                                      compound=viewer_io.compound_name(ds),
                                      seafloor_beyond=viewer_io.seafloor_beyond_norkyst(ds),
                                      colors_at=set_color_by.colors_at)
    log(f"transect: the seafloor beyond Norkyst from {viewer_io.seafloor_beyond_norkyst(ds).upper()}")
    update_frame.after.append(update_transect)
    for _name, _dock in (("Transect", update_transect.dock), ("Inspector", inspector_dock)):
        bind_dock(_name, _dock)
    if {"specie", "name_species"} <= set(ds.variables) and viewer_io.particle_weight(ds)[0] == "mass":
        update_mass = _setup_mass(frames, add_dock, args.input,
                                  {"n_times": len(frames.time), "t0": str(frames.time[0]), "t1": str(frames.time[-1]),
                                   "n_rows": frames.lon.shape[0], **getattr(args, "subset_key", {})},
                                  viewer_io.species_names(ds), viewer_io.particle_weight(ds)[2],
                                  viewer_io.compound_name(ds))
        update_frame.after.append(update_mass)
        bind_dock("Mass", update_mass.dock)
        update_mass.on_busy = lambda on: view_control.busy("Mass", on)
    # the 3D button's label: 2D once the 3D view is there (built and switched), not at the click
    switched_3d = []

    note_timer = []

    def _overlay_note(text):  # a note at the top left of the map with dots counting up, None to hide it
        while note_timer:
            note_timer.pop().stop()
        try:
            canvas = getattr(viewer, "canvas", None)  # napari >= 0.9; text_overlay before (deprecated)
            if canvas is None:
                overlay = viewer.text_overlay
            else:  # its own: napari's text overlay is the status box bottom left, rewritten at every frame
                if "note" not in canvas.overlays:
                    from napari.components.overlays import TextOverlay
                    canvas.overlays["note"] = TextOverlay()
                overlay = canvas.overlays["note"]
            overlay.text = text or ""
            overlay.position = "top_left"
            overlay.font_size = 14
            overlay.color = "white"
            overlay.visible = bool(text)
        except Exception as err:  # napari without a text overlay: the status bar still says it
            log(f"3D: no text overlay ({err})")
            return
        if text:
            viewer.window._qt_viewer.canvas.native.repaint()  # drawn now: the switch after it blocks the window
            dots = [0]

            def _tick():
                dots[0] = dots[0] % 4 + 1
                overlay.text = text + " " + "." * dots[0]
            timer = QTimer()
            timer.timeout.connect(_tick)
            timer.start(400)
            note_timer.append(timer)
            _tick()

    def _switched_3d():
        _overlay_note(None)
        view_control.busy("3D", False)
        for f in switched_3d:
            f()

    def _set_3d(on, kind=None):
        """the switch, after the button shows it is working (the first 3D view takes a while to build); kind:
        the 3D view to show (flat or globe), else the last one"""
        if (viewer.dims.ndisplay == 3) == on:
            return
        if on and kind and not view_control.is_busy("3D"):
            _choose_3d(kind)
        if not view_control.is_busy("3D"):
            QTimer.singleShot(300_000, lambda: view_control.is_busy("3D") and _switched_3d())  # never stuck
        view_control.busy("3D", True, "3D" if on else "2D")
        first = on and three_d_kind[0] not in built
        _overlay_note(("Building the 3D globe" if globe() else "Building the 3D view: seafloor and land relief") if first
                      else "Showing the 3D view" if on else "Back to the map")
        QTimer.singleShot(50, lambda: setattr(viewer.dims, "ndisplay", 3 if on else 2))  # once that is drawn
    built = set()  # the kinds of 3D view built or being built
    view_control.bind("3D", lambda on: _set_3d(on, "globe" if globe_only else "flat"),
                      lambda: viewer.dims.ndisplay == 3, switched_3d.append, on_text="2D")

    def _set_globe(on):
        """the globe button: the globe, or back to the map; from the flat 3D view through the map"""
        if viewer.dims.ndisplay == 3:
            if view_control.is_busy("3D"):
                return
            to_globe = on and not globe()
            _set_3d(False)

            def _then():
                if view_control.is_busy("3D") or viewer.dims.ndisplay == 3:
                    QTimer.singleShot(100, _then)
                    return
                _set_3d(True, "globe")
            if to_globe:
                QTimer.singleShot(100, _then)
        elif on:
            _set_3d(True, "globe")
    view_control.bind("Globe", _set_globe, lambda: viewer.dims.ndisplay == 3 and globe(), switched_3d.append)
    # built at the first switch to 3D (--3d: the View panel's switch, once the window is up), off the GUI thread

    def _no_3d_view():  # nothing switches: the label follows napari's own switch
        _switched_3d()
        viewer.dims.events.ndisplay.connect(lambda event: _switched_3d())

    meshes_made = {}  # each kind's queue its meshes come in, once their thread has started

    def _make_meshes(kind=None):
        """a 3D view's meshes off the GUI thread, started once: at start-up, or at the first switch to it"""
        kind = kind or three_d_kind[0]
        if kind not in meshes_made:
            made = queue.Queue()

            def _make():
                try:
                    made.put(globe_mesh() if kind == "globe" else meshes_3d(args, land_bounds, land))
                except Exception:
                    import traceback
                    made.put(traceback.format_exc())
            threading.Thread(target=_make, daemon=True).start()
            meshes_made[kind] = made
        return meshes_made[kind]
    meshes_got = {}

    def _meshes_ready(kind=None):
        """the meshes of kind (the 3D view's kind now) once made (their making started if not yet), else None"""
        kind = kind or three_d_kind[0]
        if kind not in meshes_got:
            try:
                meshes_got[kind] = _make_meshes(kind).get_nowait()
            except queue.Empty:
                return None
        return meshes_got[kind]
    if not args.no_3d_prebuild and "z" in ds.variables:  # once the window is up; switched to only with --3d
        QTimer.singleShot(3000, lambda: meshes_made or (log("3D: building the meshes in the background"),
                                                        _make_meshes()))

    def _lazy_3d(event=None):
        kind = three_d_kind[0]
        if kind in built or viewer.dims.ndisplay != 3:
            return
        built.add(kind)
        cam = _camera(viewer)
        view = (tuple(cam.center[-2:]), cam.zoom)  # still the 2D view: connected first
        if not frames.ensure_loaded("z"):
            log("3D: no z in the output, the 3D view stays flat")
            _no_3d_view()
            return
        log("3D: building the 3D view")
        t_build = time.time()
        viewer.status = "Building the 3D view..."
        if not note_timer:  # napari's own 2D/3D button: no note from the click
            _overlay_note("Building the 3D globe" if globe() else "Building the 3D view: seafloor and land relief")


        def _build():
            meshes = _meshes_ready(kind)
            if meshes is None:
                QTimer.singleShot(100, _build)
                return
            try:
                if isinstance(meshes, str):
                    raise RuntimeError(meshes)
                _build_3d(view, meshes)  # the layers, on the GUI thread
                _overlay_note("Showing the 3D view")  # until switched
                viewer.status = "Ready"
                log(f"3D view ready in {time.time() - t_build:.0f} s", show=True)
                if viewer.dims.ndisplay != 3:  # back on the map meanwhile: no switch to wait for
                    _switched_3d()
            except Exception:
                import traceback
                log(f"3D: building failed:\n{traceback.format_exc()}")
                viewer.status = "Building the 3D view failed, see the log"
                _overlay_note(None)
                _no_3d_view()
        QTimer.singleShot(100, _build)
    viewer.dims.events.ndisplay.connect(_lazy_3d, position="first")

    # the seafloor's depth as the map's backdrop: the 3D view's seafloor (made once for both), and ETOPO1's where
    # Norkyst has no sea (e.g. the Baltic); a second click adds depth lines, a third hides both
    seafloor_2d, depth_lines, seafloor_state, seafloor_source = [], [], [0], [""]
    seafloor_parts = []  # [(row, col, depth, faces, KD-tree of the points, reach, faces for the lines)], Norkyst first
    around_part = []  # the coarse land's area: ETOPO1 coarser, last in seafloor_parts, under the others
    sea_btn = view_control.buttons["Seafloor"]

    def _seafloor_visible():
        on_map = viewer.dims.ndisplay == 2
        for layer in seafloor_2d:
            layer.visible = seafloor_state[0] > 0 and on_map
        if depth_lines:
            depth_lines[0].visible = seafloor_state[0] == 2 and on_map
        sea_btn.setChecked(seafloor_state[0] > 0)
        sea_btn.setEnabled(on_map)  # the 3D view has its own seafloor
        set_canvas_status(viewer, "seafloor", f"seafloor: {seafloor_source[0]}"
                          if seafloor_2d and seafloor_state[0] > 0 and on_map else "")
        sea_btn.setText("Depth lines" if seafloor_state[0] == 2 else "Seafloor")

    def _around_box():
        """lat/lon box of the coarse land around (see viewer_io.build_coarse_land_mesh)"""
        lat_min, lat_max, lon_min, lon_max = land_bounds
        d = min(coarse_deg, 170.0)
        if d < viewer_io.COARSE_LAND_CIRCLE_FROM_DEG:
            box = (lat_min - d / 2, lat_max + d / 2, lon_min - d, lon_max + d)
        else:
            lat_c, lon_c = 0.5 * (lat_min + lat_max), 0.5 * (lon_min + lon_max)
            half = (180.0 if d >= 90.0 - abs(lat_c)
                    else np.degrees(np.arcsin(np.sin(np.radians(d)) / np.cos(np.radians(lat_c)))))
            box = (lat_c - d, lat_c + d, lon_c - half, lon_c + half)
        return max(box[0], -89.0), min(box[1], 89.0), max(box[2], -180.0), min(box[3], 180.0)

    def _make_seafloor_parts(sea):
        """off the GUI thread: seafloor_parts (and ETOPO1's in the coarse land's area) and the source text"""
        from scipy.spatial import cKDTree
        source = _detailed_seafloor_parts(sea)
        if coarse_deg <= 0:
            return source
        try:
            a_lon, a_lat, a_depth, a_faces = viewer_io.build_etopo_seafloor(_around_box(), max_vertices=600_000)
        except Exception as err:
            log(f"seafloor on the map: no ETOPO1 around ({err})")
            return source
        lat0, lat1, lon0, lon1 = _around_box()  # ETOPO1's is read in whole degrees: cut to the coarse land's
        inside = (a_lat >= lat0) & (a_lat <= lat1) & (a_lon >= lon0) & (a_lon <= lon1)
        a_row, a_col = to_display_xy(a_lon, a_lat, projection)
        a_faces = a_faces[(inside & np.isfinite(a_row) & np.isfinite(a_col))[a_faces].all(axis=1)]
        wet = [np.column_stack([p[0], p[1]])[p[2] > 0] for p in seafloor_parts]
        # under the finer seafloor (no gap at its edge); its depth lines only beyond it
        beyond = viewer_io.faces_beyond(np.concatenate(wet), np.column_stack([a_row, a_col]), a_faces,
                                        seafloor_parts[-1][5] / 2)
        points = np.column_stack([a_row, a_col])
        spacing = np.median(np.linalg.norm(points[a_faces[:1000, 0]] - points[a_faces[:1000, 1]], axis=1))
        seafloor_parts.append((a_row, a_col, a_depth, a_faces, cKDTree(points), 2 * spacing, beyond))
        around_part.append(len(seafloor_parts) - 1)
        return f"{source}, ETOPO1 around"

    def _detailed_seafloor_parts(sea):
        """seafloor_parts within the detailed land's area, and their source text"""
        from scipy.spatial import cKDTree

        def part(lon, lat, depth, faces):
            row, col = to_display_xy(lon, lat, projection)
            points = np.column_stack([row, col])
            spacing = np.median(np.linalg.norm(points[faces[:1000, 0]] - points[faces[:1000, 1]], axis=1))
            return row, col, depth, faces, cKDTree(points), 2 * spacing, faces
        lon, lat, depth, faces, index = sea
        # not the land at 0 m the 3D view has: on the map that is Norkyst's land, real sea elsewhere (the Baltic)
        seafloor_parts.append(part(lon, lat, depth, faces[(depth[faces] > 0).any(axis=1)]))
        if index is None:
            return "ETOPO1 (1 arc-minute)"
        source = ("Norkyst 800 m" if index[0] == 1
                  else f"Norkyst 800 m, every {index[0]}{ {2: 'nd', 3: 'rd'}.get(index[0], 'th')} point")
        try:
            e_lon, e_lat, e_depth, e_faces = viewer_io.build_etopo_seafloor(land_bounds,
                                                                            margin_deg=LAND_BOUNDS_MARGIN_DEG)
        except Exception as err:
            log(f"seafloor on the map: no ETOPO1 beyond Norkyst ({err})")
            return source
        row, col, depth, _, _, reach, _ = seafloor_parts[0]
        wet = depth > 0
        e_row, e_col = to_display_xy(e_lon, e_lat, projection)
        # all of it under Norkyst (no gap at Norkyst's edge); its depth lines only beyond Norkyst's sea
        beyond = viewer_io.faces_beyond(np.column_stack([row[wet], col[wet]]), np.column_stack([e_row, e_col]),
                                        e_faces, reach / 2)
        if len(beyond):
            seafloor_parts.append((*part(e_lon, e_lat, e_depth, e_faces)[:6], beyond))
            source += ", ETOPO1 beyond"
        return source

    def _set_seafloor(state):
        seafloor_state[0] = state
        _seafloor_visible()
        if not state or view_control.is_busy("Seafloor") or (seafloor_2d and (state == 1 or depth_lines)):
            return
        view_control.busy("Seafloor", True)
        made = queue.Queue()

        def _show():
            meshes = _meshes_ready("flat")
            if meshes is None:
                QTimer.singleShot(100, _show)
                return
            sea = meshes.get("sea") if isinstance(meshes, dict) else None
            if sea is None:
                view_control.busy("Seafloor", False)
                view_control.status.setText("No seafloor here, see the log")
                _set_seafloor(0)
                return
            if seafloor_2d:
                _lines()
                return
            threading.Thread(target=lambda: made.put(_make_seafloor_parts(sea)), daemon=True).start()
            _add_layers()

        def _add_layers():
            try:
                seafloor_source[0] = made.get_nowait()
            except queue.Empty:
                QTimer.singleShot(100, _add_layers)
                return
            # the colours' range from the particles' area, not the ocean around
            depth = np.concatenate([p[2] for k, p in enumerate(seafloor_parts) if k not in around_part])
            deep = float(np.percentile(depth[depth > 0], 99)) if np.any(depth > 0) else 1.0
            for k, (row, col, depth, faces, *_) in enumerate(seafloor_parts):
                seafloor_2d.append(napari.layers.Surface(
                    (np.column_stack([row, col]), faces, depth), name="seafloor (map)" if k == 0 else
                    "seafloor (map, around)" if k in around_part else "seafloor (map, ETOPO1)", colormap=NapariColormap(SEA_DEPTH_COLORS, name="sea depth (map)"),
                    gamma=SEA_DEPTH_GAMMA, contrast_limits=(0.0, deep)))
                viewer.layers.insert(0, seafloor_2d[-1])
            backdrop_to_bottom(viewer)
            log(f"seafloor on the map ({seafloor_source[0]}): "
                f"{sum(len(p[3]) for p in seafloor_parts)} faces, colours to {deep:.0f} m")
            _lines()

        def _lines():
            if seafloor_state[0] < 2:
                view_control.busy("Seafloor", False)
                _seafloor_visible()
                return
            deep = seafloor_2d[0].contrast_limits[1]
            threading.Thread(target=lambda: made.put([viewer_io.depth_lines(*p[:3], p[6], deep, SEA_DEPTH_GAMMA)
                                                      for p in seafloor_parts]),
                             daemon=True).start()
            _add_lines()

        def _add_lines():
            try:
                parts = made.get_nowait()
            except queue.Empty:
                QTimer.singleShot(100, _add_lines)
                return
            view_control.busy("Seafloor", False)
            segments = np.concatenate([p[0] for p in parts])
            depth_lines.append(keep_screen_width(viewer, napari.layers.Vectors(
                segments, name="depth lines", edge_color=np.concatenate([p[1] for p in parts]),
                vector_style="line"), 1.0))
            viewer.layers.insert(0, depth_lines[0])
            backdrop_to_bottom(viewer)
            _seafloor_visible()
            log(f"depth lines at {', '.join(f'{v:g}' for v in max((p[2] for p in parts), key=len))} m: "
                f"{len(segments)} segments")
        _show()

    def _depth_text(point):
        """the mouse over the map with the seafloor shown and no concentration: the depth at the nearest point"""
        if not (seafloor_2d and seafloor_2d[0].visible):
            return ""
        for _, _, depth, _, tree, reach, _ in seafloor_parts:
            dist, i = tree.query(point)
            if dist <= reach and depth[i] > 0:
                return f"seafloor depth: {depth[i]:.0f} m"
        return ""
    if globe_only:
        sea_btn.setToolTip("No seafloor on the map for a run all round the globe")
    else:
        sea_btn.setEnabled(True)
        sea_btn.clicked.connect(lambda: _set_seafloor((seafloor_state[0] + 1) % 3))
        hover_add.fallback = _depth_text
        viewer.dims.events.ndisplay.connect(lambda event: _seafloor_visible())

    # the land drawn on the map, picked from the Land button's menu and built the first time (off the GUI thread)
    land_btn = view_control.buttons["Land"]
    def _reaches(box):  # a model's grid reaches the land's box
        lat_min, lat_max, lon_min, lon_max = land_bounds
        m = LAND_BOUNDS_MARGIN_DEG
        return (box[0] <= lat_max + m and lat_min - m <= box[1]
                and box[2] <= lon_max + m and lon_min - m <= box[3])
    land_choices = {**viewer_io.COASTLINE_NAMES,
                    **{key: text for key, text in (("norkyst", "Norkyst (TOPAZ5 beyond)"), ("topaz5", "TOPAZ5"))
                       if _reaches(MODEL_LAND_BOXES[key])},
                    **({"model": "model grid"} if args.grid_file else {}), "off": "off"}

    def _land_layer(key):
        return f"land ({viewer_io.COASTLINE_NAMES[key]})" if key in viewer_io.COASTLINE_NAMES else LAND_LAYER_NAMES[key]

    def _fill_land_menu():
        shown = next((key for key in land_choices if key != "off" and _land_layer(key) in viewer.layers
                      and viewer.layers[_land_layer(key)].visible), "off")
        menu = land_btn.menu()
        menu.clear()
        for key, text in land_choices.items():
            action = menu.addAction(text, lambda key=key: _set_land(key))
            action.setCheckable(True)
            action.setChecked(key == shown)

    def _set_land(key):
        if view_control.is_busy("Land"):
            return
        if key == "off":
            for name in all_land_names():
                if name in viewer.layers:
                    viewer.layers[name].visible = False
            return
        if COARSE_LAND_NAME in viewer.layers:
            viewer.layers[COARSE_LAND_NAME].visible = True
        kind = "gshhg" if key in viewer_io.COASTLINE_NAMES else key
        if kind == "gshhg":
            viewer_io.COASTLINE = key
            LAND_LAYER_NAMES["gshhg"] = _land_layer(key)
        made = queue.Queue()
        threading.Thread(target=lambda: made.put(land_meshes(kind, args.grid_file)), daemon=True).start()
        view_control.busy("Land", True)

        def _add():
            try:
                names, meshes = made.get_nowait()
            except queue.Empty:
                QTimer.singleShot(100, _add)
                return
            view_control.busy("Land", False)
            add_land(names, meshes)
            if not any(n in viewer.layers for n in names):
                view_control.status.setText(f"No {land_choices[key]} land within {LAND_BOUNDS_MARGIN_DEG:g} degree "
                                            "of the particles: only the coarse land around")
        _add()
    land_btn.menu().aboutToShow.connect(_fill_land_menu)
    land_btn.setEnabled(True)
    viewer.dims.events.ndisplay.connect(lambda event: land_btn.setEnabled(viewer.dims.ndisplay == 2))
    time_control = TimeControl(frames.n_time, time_labels, on_frame_changed, on_stop=_on_play_stop)
    time_control_box[0] = time_control
    bind_dock("Playback", add_dock(time_control, name="Playback", area="left"))

    # Click anywhere on the inspector plot -> jump playback to that time,
    # same effect as dragging the TimeControl slider (requested
    # explicitly). Snap to the nearest actual frame (time_values), not
    # the clicked x position itself -- the panel's x-axis isn't
    # guaranteed to have a point exactly under the cursor.
    def _on_inspector_time_click(t):
        t_ns = time_values.astype("datetime64[ns]").astype(np.int64)
        click_ns = np.datetime64(t).astype("datetime64[ns]").astype(np.int64)
        idx = int(np.argmin(np.abs(t_ns - click_ns)))
        time_control._set_frame(idx)
    inspector.set_time_jump_callback(_on_inspector_time_click)

    # Right/Left arrow -> step one frame forward/backward on a plain
    # press; holding the key repeats at a fixed cadence (below) until
    # released, i.e. a "fast forward"/"fast rewind" -- requested
    # explicitly. Implemented as napari's generator-style bind_key (code
    # before `yield` runs on press, code after `yield` runs on release)
    # rather than relying on the OS's own keyboard-repeat, since that
    # repeat rate varies by platform/user settings and some platforms
    # don't deliver repeated press events for a held key the same way at
    # all -- a QTimer started on press and stopped on release gives
    # identical, predictable behavior everywhere. No default napari
    # action binds these keys (checked against the actual 0.9.2 source --
    # nothing in key_bindings.py/_app_model touches Left/Right), so this
    # doesn't shadow any existing behavior.
    # A plain tap-and-release almost always takes longer than a short fixed
    # repeat interval (confirmed: a normal quick press took >80ms, so a
    # fixed-80ms repeat timer fired once more before release was
    # processed -- 2 steps instead of 1). Delaying repeat-start by
    # _HOLD_STEP_INITIAL_DELAY_MS means a quick tap releases before the
    # repeat timer is even running; only a genuinely held key reaches it.
    _HOLD_STEP_INITIAL_DELAY_MS = 350
    _HOLD_STEP_START_INTERVAL_MS = 120  # repeat rate right as holding begins
    _HOLD_STEP_MIN_INTERVAL_MS = 20     # fastest rate reached the longer it's held
    _HOLD_STEP_ACCEL_FACTOR = 0.85      # interval *= this on every repeat tick

    _hold = {"direction": 0}
    _repeat_timer = QTimer(time_control)
    _delay_timer = QTimer(time_control)
    _delay_timer.setSingleShot(True)
    _delay_timer.timeout.connect(_repeat_timer.start)

    def _on_repeat():
        time_control.step(_hold["direction"])
        # Speeds up every tick while held, down to the floor --
        # setInterval() on an already-running timer takes effect
        # for its next firing, so this smoothly accelerates
        # instead of jumping straight to the fastest rate.
        _repeat_timer.setInterval(max(_HOLD_STEP_MIN_INTERVAL_MS,
                                      int(_repeat_timer.interval() * _HOLD_STEP_ACCEL_FACTOR)))

    _repeat_timer.timeout.connect(_on_repeat)

    def _hold_start(direction):
        _hold["direction"] = direction
        time_control.step(direction)  # immediate single step on press
        _repeat_timer.stop()
        _repeat_timer.setInterval(_HOLD_STEP_START_INTERVAL_MS)
        _delay_timer.start(_HOLD_STEP_INITIAL_DELAY_MS)

    def _hold_stop():
        _hold["direction"] = 0
        _delay_timer.stop()
        _repeat_timer.stop()

    # Application-wide, not napari's bind_key (that only fires while the canvas has focus): after a
    # click on a panel button, slider or combo box the arrows would go to that widget. Left alone
    # for widgets that take typing (text/number fields), open menus/popups and other windows
    # (dialogs); the key's own auto-repeat is ignored, the timers above do the repeating.
    from qtpy.QtCore import QObject, QEvent
    from qtpy.QtWidgets import QAbstractSpinBox, QTextEdit, QPlainTextEdit

    class _ArrowStepFilter(QObject):
        def eventFilter(self, obj, event):
            kind = event.type()
            if kind not in (QEvent.KeyPress, QEvent.KeyRelease) or event.key() not in (Qt.Key_Left, Qt.Key_Right):
                return False
            if event.modifiers() & ~Qt.KeypadModifier:
                return False
            main_window = getattr(viewer.window, "_qt_window", None)
            focus = QApplication.focusWidget()
            if (main_window is None or QApplication.activePopupWidget() is not None
                    or QApplication.activeWindow() is not main_window):
                return False
            if isinstance(focus, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)) or (
                    focus is not None and isinstance(focus.parent(), QAbstractSpinBox)):
                return False
            if event.isAutoRepeat():
                return True
            if kind == QEvent.KeyPress:
                _hold_start(1 if event.key() == Qt.Key_Right else -1)
            else:
                _hold_stop()
            return True

    _arrow_filter = _ArrowStepFilter(time_control)
    QApplication.instance().installEventFilter(_arrow_filter)

    # Zen: only the map, full screen; what was shown comes back as it was
    zen = {"on": False}

    def _set_zen(on):
        from qtpy.QtWidgets import QDockWidget
        main_window = getattr(viewer.window, "_qt_window", None)
        if main_window is None or on == zen["on"]:
            return
        zen["on"] = on
        if on:
            zen["docks"] = [d for d in main_window.findChildren(QDockWidget) if d.isVisible()]
            zen["bars"] = [b for b in (main_window.menuBar(), main_window.statusBar()) if b.isVisible()]
            zen["layers"] = [layer for layer in viewer.layers if layer.name.startswith("transect") and layer.visible]
            zen["full"] = main_window.isFullScreen()
            for widget in zen["docks"] + zen["bars"]:
                widget.hide()
            for layer in zen["layers"]:
                layer.visible = False
            hide_canvas_status(viewer, True)
            main_window.showFullScreen()
            log("zen: on")

            def _notice():  # once full screen: napari places it in the window's corner as it is then
                try:
                    from napari.utils.notifications import show_info
                    show_info("Zen: Esc or F11 to leave; Space plays, the arrows step")
                except Exception:
                    pass
            QTimer.singleShot(500, _notice)
        else:
            if not zen["full"]:
                main_window.showNormal()
                main_window.showMaximized()
            for widget in zen["docks"] + zen["bars"]:
                widget.show()
            for layer in zen["layers"]:
                layer.visible = True
            hide_canvas_status(viewer, False)
            log("zen: off")

    view_control.zen.clicked.connect(lambda: _set_zen(True))
    left_hidden = []  # the left panels Ctrl+B or dragging their edge hid, shown again by Ctrl+B

    # on the map's left edge while they are hidden; the main window's child, out of its layout (napari's
    # QtViewer is a QSplitter: a child there becomes a pane)
    show_left = QPushButton("▶", viewer.window._qt_window)
    show_left.setFixedSize(16, 48)
    show_left.setToolTip("Show the panels on the left again (Ctrl+B)")
    show_left.hide()

    def _place_show_left():
        centre = viewer.window._qt_window.centralWidget().geometry()
        show_left.move(centre.x(), centre.y() + (centre.height() - show_left.height()) // 2)
        show_left.raise_()

    def _toggle_left():
        from qtpy.QtWidgets import QDockWidget
        main_window = viewer.window._qt_window
        if left_hidden:
            for dock in left_hidden:
                dock.show()
            left_hidden.clear()
            show_left.hide()
            return
        left_hidden.extend(d for d in main_window.findChildren(QDockWidget) if d.isVisible() and not d.isFloating()
                           and main_window.dockWidgetArea(d) == Qt.LeftDockWidgetArea)
        for dock in left_hidden:
            dock.hide()
        if left_hidden:
            QTimer.singleShot(0, lambda: (_place_show_left(), show_left.show()))  # once the map has widened
    show_left.clicked.connect(_toggle_left)

    class _CollapseLeft(QObject):
        """the left panels' splitter dragged well past their minimum width: they hide (as Ctrl+B; Ctrl+B or ▶ back)"""
        dragging = False

        def eventFilter(self, obj, event):
            kind = event.type()
            if obj is not viewer.window._qt_window:  # the map's area: ▶ on its edge, once it has moved there
                if kind in (QEvent.Resize, QEvent.Move) and show_left.isVisible():
                    QTimer.singleShot(0, _place_show_left)
                return False
            if kind == QEvent.MouseButtonPress:
                # Qt shows the split cursor over the docks' splitter; the left one is in the window's left half
                self.dragging = (obj.cursor().shape() == Qt.SplitHCursor and event.button() == Qt.LeftButton
                                 and event.position().x() < obj.width() / 2)
            elif kind == QEvent.MouseButtonRelease:
                self.dragging = False
            elif kind == QEvent.Resize and show_left.isVisible():
                QTimer.singleShot(0, _place_show_left)
            elif kind == QEvent.MouseMove and self.dragging and not left_hidden:
                from qtpy.QtWidgets import QDockWidget
                docks = [d for d in obj.findChildren(QDockWidget) if d.isVisible() and not d.isFloating()
                         and obj.dockWidgetArea(d) == Qt.LeftDockWidgetArea]
                if docks and event.position().x() < 0.5 * min(d.minimumSizeHint().width() for d in docks):
                    self.dragging = False
                    _toggle_left()
            return False

    _collapse_left = _CollapseLeft(view_control)
    viewer.window._qt_window.installEventFilter(_collapse_left)
    viewer.window._qt_window.centralWidget().installEventFilter(_collapse_left)

    class _ZenKeys(QObject):
        """F11 in and out of Zen, Esc out; in Zen Space plays and pauses. Not while typing in a field.
        Ctrl+B hides and shows the left panels."""

        def eventFilter(self, obj, event):
            if event.type() != QEvent.KeyPress or event.isAutoRepeat():
                return False
            key = event.key()
            main_window = getattr(viewer.window, "_qt_window", None)
            if key == Qt.Key_B and event.modifiers() == Qt.ControlModifier and not zen["on"] \
                    and main_window is not None and QApplication.activeWindow() is main_window:
                _toggle_left()
                return True
            if key not in (Qt.Key_F11, Qt.Key_Escape, Qt.Key_Space) or (key != Qt.Key_F11 and not zen["on"]):
                return False
            if main_window is None or QApplication.activeWindow() is not main_window:
                return False
            if key == Qt.Key_Space and isinstance(QApplication.focusWidget(), (QLineEdit, QAbstractSpinBox)):
                return False
            if key == Qt.Key_Space:
                time_control.stop() if time_control.is_playing() else time_control.play()
            else:
                _set_zen(key == Qt.Key_F11 and not zen["on"])
            return True

    _zen_keys = _ZenKeys(time_control)
    QApplication.instance().installEventFilter(_zen_keys)

    # extra_vars (every available variable), not frames.extra.keys() (only
    # the few loaded eagerly) -- the dropdown must show the full set since
    # picking one of the lazy ones is exactly what triggers loading it
    # (see set_color_by's frames.ensure_loaded call).
    color_by_control = ColorByControl(extra_vars, set_color_by)
    bind_dock("Color by", add_dock(color_by_control, name="Color by", area="left", visible=False))
    set_color_by.on_busy = lambda on: view_control.busy("Color by", on)
    filter_by_control = FilterByControl(extra_vars, set_color_by.set_filter, set_color_by.value_range)
    for upd in (update_concentration, *extra_conc_updates):
        upd.particle_filter = lambda: (frames.row_mask, set_color_by.get_filter())

    # Seed filter: workers typed in the panel, areas drawn with the mouse on two Shapes layers
    # (display coordinates, so any --projection). A particle is kept if its seed position is inside
    # any "seed" shape and it is inside any "target" shape at some output time.
    from matplotlib.path import Path as MplPath
    area_layers = {
        "seed": list_when_used(viewer, keep_screen_width(viewer, napari.layers.Shapes(
            name="start filter areas", edge_color="yellow", face_color=[1.0, 1.0, 0.0, 0.08],
            blending="translucent_no_depth"), 2.0)),
        "target": list_when_used(viewer, keep_screen_width(viewer, napari.layers.Shapes(
            name="target filter areas", edge_color="magenta", face_color=[1.0, 0.0, 1.0, 0.08],
            blending="translucent_no_depth"), 2.0)),
    }
    if args.start_bounds:
        la0, la1, lo0, lo1 = args.start_bounds
        e = np.linspace(0.0, 1.0, 50)
        blon = np.concatenate([lo0 + (lo1 - lo0) * e, np.full(50, lo1), lo1 - (lo1 - lo0) * e, np.full(50, lo0)])
        blat = np.concatenate([np.full(50, la0), la0 + (la1 - la0) * e, np.full(50, la1), la1 - (la1 - la0) * e])
        br, bc = to_display_xy(blon, blat, projection)
        area_layers["seed"].add_polygons([np.column_stack([br, bc])])

    def _seed_area_mask():
        if len(area_layers["seed"].data) == 0:
            return None
        if "sdisp" not in seed_cache:
            rows = np.arange(len(all_first_idx))
            seed_cache["sdisp"] = np.column_stack([frames.row_disp[rows, all_first_idx],
                                                   frames.col_disp[rows, all_first_idx]])
        pts = seed_cache["sdisp"]
        ok = np.isfinite(pts).all(axis=1) & all_has_seed
        m = np.zeros(len(pts), dtype=bool)
        for v in area_layers["seed"].data:
            m[ok] |= MplPath(np.asarray(v)[:, -2:]).contains_points(pts[ok])
        return m

    def _target_mask(candidates):
        """Rows (of candidates, None: all) inside any target shape at some output time; a bounding-box
        pass over each row block first, the exact polygon test only on its hits."""
        if len(area_layers["target"].data) == 0:
            return None
        n_rows = frames.row_disp.shape[0]
        rows_c = np.arange(n_rows) if candidates is None else np.nonzero(candidates)[0]
        m = np.zeros(n_rows, dtype=bool)
        for v in area_layers["target"].data:
            v = np.asarray(v)[:, -2:]
            path = MplPath(v)
            (r0, c0), (r1, c1) = v.min(axis=0), v.max(axis=0)
            todo = rows_c[~m[rows_c]]
            for i in range(0, len(todo), 4096):
                rr = todo[i:i + 4096]
                R, C = frames.row_disp[rr], frames.col_disp[rr]
                ri, ti = np.nonzero((R >= r0) & (R <= r1) & (C >= c0) & (C <= c1))
                if len(ri) == 0:
                    continue
                inside = path.contains_points(np.column_stack([R[ri, ti], C[ri, ti]]))
                m[rr[np.unique(ri[inside])]] = True
        return m

    def _on_seed_filter(workers):
        n = apply_seed_filter(workers, None, _seed_area_mask())
        tgt = _target_mask(frames.row_mask)
        if tgt is not None:
            frames.row_mask = tgt if frames.row_mask is None else frames.row_mask & tgt
            n = int(frames.row_mask.sum())
        all_seeds_layer.data = seed_layer_data()
        all_seeds_layer.size = np.full(len(all_seeds_layer.data), all_seeds_layer.current_size)
        refresh()
        return n

    _layer_before_draw = [None]

    def _on_draw(kind, mode):
        list_when_used.now(area_layers[kind])
        if viewer.layers.selection.active not in area_layers.values():
            _layer_before_draw[0] = viewer.layers.selection.active
        viewer.layers.selection.active = area_layers[kind]
        area_layers[kind].mode = "add_rectangle" if mode == "rectangle" else "add_polygon"
        _show_area_buttons(kind)

    def _show_area_buttons(kind, event=None):
        """Box/Poly pressed while drawing that shape and while there are areas of it"""
        layer = area_layers[kind]
        modes = set(layer.shape_type) if len(layer.data) else set()
        if layer.mode in ("add_rectangle", "add_polygon"):
            modes.add(layer.mode[4:])
        seed_filter_control.show_used(kind, modes)

    def _on_clear_areas(kind):
        area_layers[kind].data = []

    def _make_area_changed(layer):
        def _on_area_changed():
            # Debounced data event: while a shape is still being drawn (_is_creating) the filter waits;
            # once it is finished, back to pan/zoom and the layer that was active before drawing.
            if getattr(layer, "_is_creating", False):
                return
            if layer.mode in ("add_rectangle", "add_polygon"):
                layer.mode = "pan_zoom"
                if _layer_before_draw[0] is not None:
                    viewer.layers.selection.active = _layer_before_draw[0]
            seed_filter_control.apply()
        return _debounce(_on_area_changed, delay_ms=200)

    # Many trajectories go to one Vectors layer (one segment per pair of consecutive output positions,
    # thinned to at most MAX_SEGMENTS in all): a Shapes path per particle, as shift+click draws, is a
    # Python object each and crashed napari natively at 10000 trajectories.
    # MAX_SEGMENTS_3D: 395,000 segments over the 3D seafloor crashed GNOME Shell (Wayland), 314,000 did not
    MANY_PATHS, MAX_SEGMENTS, MAX_SEGMENTS_3D = 500, 2_000_000, 150_000
    many_paths_layer = list_when_used(viewer, keep_screen_width(viewer, napari.layers.Vectors(
        np.empty((0, 2, 2)), name="filtered trajectories", edge_color=PATH_2D_RGBA,
        vector_style="line",
    ), 1.0), below=("selected path", "particles"))

    paths_index = [None]  # (rows, output times, kept segments) of the trajectories shown
    paths_info = {}  # n, n_all, step (output times between points, map), step_3d (3D when coarser), for the canvas

    def _steps_text(n):
        """n output times as a duration, e.g. "3 h"; "3 output times" without times"""
        if len(time_values) < 2:
            return f"{n} output times"
        minutes = n * float(np.median(np.diff(time_values[:1000])) / np.timedelta64(1, "m"))
        if minutes >= 2 * 24 * 60 and minutes % (24 * 60) == 0:
            return f"{minutes / (24 * 60):g} days"
        return f"{minutes / 60:g} h" if minutes >= 60 else f"{minutes:g} min"

    def _show_paths_info():
        if not paths_info:
            set_canvas_status(viewer, "trajectories", "")
            return
        text = f"Trajectories: {paths_info['n']:,} of {paths_info['n_all']:,} shown"
        step, step_3d = paths_info["step"], paths_info.get("step_3d")
        if step > 1:
            text += f", simplified: points every {_steps_text(step)}"
            if step_3d:
                text += f" ({_steps_text(step_3d)} in 3D)"
        elif step_3d:
            text += f", simplified in 3D: points every {_steps_text(step_3d)}"
        set_canvas_status(viewer, "trajectories", text)

    def _path_segments(rows, cols):
        """(segments (n, 2, 2) row/col start and offset between the output times cols, which of rows x cols[:-1]
        they are)"""
        idx = np.ix_(rows, cols)
        R, C = frames.row_disp[idx], frames.col_disp[idx]
        p0 = np.stack([R[:, :-1], C[:, :-1]], axis=-1)
        d = np.stack([R[:, 1:], C[:, 1:]], axis=-1) - p0
        ok = np.isfinite(p0).all(axis=-1) & np.isfinite(d).all(axis=-1)
        return np.stack([p0[ok], d[ok]], axis=1), ok

    def _on_show_paths(n_max):
        rows = np.nonzero(frames.row_mask if frames.row_mask is not None else all_has_seed)[0]
        n_all = len(rows)
        if n_all == 0:
            return "no particles to show"
        if n_all > n_max:  # the lowest ranked: the particles drawn while playing are taken the same way
            rows = np.sort(rows[np.argsort(update_frame.play_rank()[rows], kind="stable")[:n_max]])
        log(f"start/target filter: showing {len(rows)} of {n_all} trajectories")
        if len(rows) <= MANY_PATHS:  # selected paths: only their particles drawn already
            paths_index[0] = None
            update_frame.draw_only(None)
            many_paths_layer.data = np.empty((0, 2, 2))
            pw = seed_cache.get("pw")
            set_selected(rows, mode="group", label_of={int(r): f"w{pw[r]}" for r in rows} if pw is not None else {})
            paths_info.update(n=len(rows), n_all=n_all, step=1, step_3d=None)
            _show_paths_info()
            return f"{len(rows)} trajectories of {n_all} particles"
        set_selected(None)
        update_frame.draw_only(rows)
        n_time = frames.row_disp.shape[1]
        paths_index[0] = None
        n_finite = int((n_time - all_first_idx[rows]).sum())
        step = max(1, -(-n_finite // MAX_SEGMENTS))
        cols = np.arange(0, n_time, step)
        segments, ok = _path_segments(rows, cols)
        paths_index[0] = (rows, cols, ok)  # for their depths in 3D
        paths_info.update(n=len(rows), n_all=n_all, step=step, step_3d=None)
        many_paths_layer.data = segments
        log(f"start/target filter: {int(ok.sum())} trajectory segments (every {step}. output time)")
        return (f"{len(rows)} trajectories of {n_all} particles"
                + (f", every {step}. output time" if step > 1 else ""))

    def _on_hide_paths():
        paths_index[0] = None
        paths_info.clear()
        _show_paths_info()
        update_frame.draw_only(None)
        many_paths_layer.data = np.empty((0, 2, 2))
        set_selected(None)

    def _paths_depth(index=None):
        """(z start, z offset) of each trajectory segment shown (or of index: rows, cols, ok), m; (None, None)
        without depths"""
        index = index or paths_index[0]
        if index is None or not len(many_paths_layer.data) or not frames.load_if_fits("z"):
            return None, None
        rows, cols, ok = index
        if index is paths_index[0] and int(ok.sum()) != len(many_paths_layer.data):
            return None, None
        z = np.asarray(frames.extra["z"][np.ix_(rows, cols)], dtype=float)
        return z[:, :-1][ok], (z[:, 1:] - z[:, :-1])[ok]

    def _tint_map_paths():
        """the map's trajectories yellow, towards deep blue with depth when depth tint is on; after napari has
        updated the layer (hidden, e.g. in 3D, it does not: colours set then fail), so later and only when shown"""
        QTimer.singleShot(0, _tint_map_paths_now)

    def _tint_map_paths_now():
        if not many_paths_layer.visible:
            return
        n = len(many_paths_layer.data)
        if n == 0:
            return
        z0, dz = _paths_depth() if depth_tint["on"] else (None, None)
        if z0 is None:
            many_paths_layer.edge_color = np.tile(PATH_2D_RGBA, (n, 1))
            return
        if depth_tint["depth"] is None:
            depth_tint["depth"] = depth_tint_depth(frames.extra["z"])
        many_paths_layer.edge_color = depth_tinted(PATH_2D_RGBA, z0 + 0.5 * dz, depth_tint["depth"])

    def _paths_to_3d(event=None):  # the same trajectories in the 3D view, at the particles' depth
        _tint_map_paths()
        paths_info.pop("step_3d", None)
        _show_paths_info()
        if view_3d[0] is None:
            return
        segments = many_paths_layer.data
        z0, dz = _paths_depth()
        if len(segments) > MAX_SEGMENTS_3D and paths_index[0] is not None:
            # only then: all the trajectories, between fewer output times
            rows, cols, _ok = paths_index[0]
            every = -(-len(segments) // MAX_SEGMENTS_3D)
            while True:
                coarse = cols[::every]
                segments, ok = _path_segments(rows, coarse)
                if len(segments) <= MAX_SEGMENTS_3D or every >= len(cols) // 2:
                    break
                every += 1
            z0, dz = _paths_depth((rows, coarse, ok))
            step = int(coarse[1] - coarse[0]) if len(coarse) > 1 else 1
            log(f"3D: {len(segments)} trajectory segments (every {step}. output time, at most {MAX_SEGMENTS_3D})")
            if paths_info:
                paths_info["step_3d"] = step
                _show_paths_info()
        view_3d[0].set_paths(segments, many_paths_layer.edge_width, z0, dz)
        _selected_to_3d()
    many_paths_layer.events.data.connect(_paths_to_3d)
    many_paths_layer.events.visible.connect(lambda event: many_paths_layer.visible and _tint_map_paths())

    def _selected_to_3d(event=None):  # the selected paths too, at depth (the map's flat ones hidden in 3D)
        if view_3d[0] is None or not hasattr(view_3d[0], "set_tracks"):
            return
        segments, z0, dz = [], [], []
        rows = set_selected.path_rows()
        if len(rows) == len(path_layer.data):
            for row, path in zip(rows, path_layer.data):
                finite = np.isfinite(frames.lon[row, :]) & np.isfinite(frames.lat[row, :])
                z = (np.asarray(frames.extra["z"][row, :], dtype=float)[finite] if "z" in frames.extra
                     else np.zeros(int(finite.sum())))
                path = np.asarray(path, dtype=float)[:, -2:]
                if len(z) != len(path) or len(path) < 2:
                    continue
                segments.append(np.stack([path[:-1], np.diff(path, axis=0)], axis=1))
                z0.append(z[:-1])
                dz.append(np.diff(z))
        width = np.asarray(path_layer.edge_width, dtype=float)
        view_3d[0].set_tracks(np.concatenate(segments) if segments else np.empty((0, 2, 2)),
                              np.concatenate(z0) if z0 else np.empty(0), np.concatenate(dz) if dz else np.empty(0),
                              float(width.max()) if width.size else None)
    path_layer.events.data.connect(_selected_to_3d)
    path_layer.events.edge_width.connect(_selected_to_3d)

    seed_filter_control = SeedFilterControl(_on_seed_filter, _on_draw, _on_clear_areas,
                                            workers=args.start_workers, has_workers="pid_worker" in ds.variables)
    paths_btn = view_control.buttons["Trajectories"]

    def _set_paths(on):
        if on:
            view_control.busy("Trajectories", True)

            def _draw():  # once the spinner is drawn; not when switched off meanwhile
                try:
                    if paths_btn.isChecked():
                        view_control.status.setText(_on_show_paths(view_control.max_paths.value))
                finally:
                    view_control.busy("Trajectories", False)
            QTimer.singleShot(30, _draw)
        else:
            _on_hide_paths()
            view_control.status.setText("")
    view_control.bind("Trajectories", _set_paths, paths_btn.isChecked)
    _redraw_paths = _debounce(lambda: paths_btn.isChecked() and _set_paths(True), delay_ms=300)
    view_control.max_changed = _redraw_paths
    seed_filter_control.after_apply = _redraw_paths  # the paths follow the filter

    # particles: the map's layer in 2D, the 3D view's own in 3D (the map's hidden there); the button keeps
    # the choice across the switches
    switching = [False]

    def _particles_layer():
        return view_3d[0].points3d if viewer.dims.ndisplay == 3 and view_3d[0] is not None else points_layer
    view_control.bind("Particles", lambda on: setattr(_particles_layer(), "visible", on),
                      lambda: _particles_layer().visible,
                      lambda f: points_layer.events.visible.connect(
                          lambda event: None if switching[0] or viewer.dims.ndisplay == 3 else f()))
    particles_btn = view_control.buttons["Particles"]
    view_control.size_changed = lambda f: setattr(points_layer, "current_size",
                                                  float(np.clip(points_layer.current_size * f, 1, 60)))

    def _paths_width(f):
        keep_screen_width.scale(many_paths_layer, f)
        for layer in viewer.layers:  # and in the 3D view, where they are drawn again
            if layer.name == "trajectories 3D":
                layer.edge_width = float(np.clip(layer.edge_width * f, 1e-3, 1e6))
    view_control.width_changed = _paths_width
    view_control.max_particles.set_value(args.max_particles_playing or view_control.max_particles.hi)
    view_control.max_particles_changed = lambda v: setattr(args, "max_particles_playing", int(v))

    def _particles_back():  # after the 3D view's own switch back to the map
        points_layer.visible = particles_btn.isChecked()
        switching[0] = False

    def _flat_paths():  # the selected paths: in 3D their copy at depth
        path_layer.visible = viewer.dims.ndisplay != 3 or view_3d[0] is None or not hasattr(view_3d[0], "set_tracks")

    def _particles_after_switch(event=None):  # back on the map: its particles as the button says
        _flat_paths()
        if viewer.dims.ndisplay != 3:
            switching[0] = True
            QTimer.singleShot(200, _particles_back)
    viewer.dims.events.ndisplay.connect(_particles_after_switch)
    switched_3d.append(_flat_paths)  # again once switched: the first 3D view is built after the switch
    # one Filter panel: the variable filters above the start / passing one
    filter_panel = QWidget()
    _filter_layout = QVBoxLayout(filter_panel)
    _filter_layout.addWidget(filter_by_control)
    _filter_layout.addWidget(seed_filter_control)
    bind_dock("Filter", add_dock(filter_panel, name="Filter", area="left", visible=False))
    for _layer in area_layers.values():
        _changed = _make_area_changed(_layer)
        _layer.events.data.connect(lambda event=None, f=_changed: f())
    for _kind, _layer in area_layers.items():
        _layer.events.data.connect(lambda event=None, k=_kind: _show_area_buttons(k))
        _layer.events.mode.connect(lambda event=None, k=_kind: _show_area_buttons(k))
        _show_area_buttons(_kind)

    # ds.sizes["trajectory"], not len(pid_lookup): LazyPidLookup doesn't
    # (and shouldn't) support len() -- it has no reason to know the total
    # particle count without scanning every row, which is exactly the
    # eager cost it exists to avoid. The trajectory dimension already
    # gives the same number for free.
    # "selected cell" is built early (inside make_concentration_layers,
    # well before the particle/path/vector layers below it in this
    # function), and napari stacks later-added layers in front of
    # earlier ones -- so without this it would render BEHIND the
    # trajectory/particle layers instead of on top of them (requested
    # explicitly). Moved here, at the very end, so it ends up on top
    # regardless of what else got added in between (e.g. the STEAM
    # reference layer).
    if "selected cell" in viewer.layers:
        _cell_idx = list(viewer.layers).index(viewer.layers["selected cell"])
        viewer.layers.move(_cell_idx, len(viewer.layers))

    # napari's console (>_ button): the loaded data, besides `viewer`
    viewer.update_console({"ds": ds, "args": args, "selected_rows": get_selected_rows,
                           "current_rows": get_current_rows})
    qt_viewer = viewer.window._qt_viewer  # the View panel's Console button: napari's own toggle
    view_control.bind("Console", lambda on: on != qt_viewer.dockConsole.isVisible() and qt_viewer.toggle_console_visibility(),
                      qt_viewer.dockConsole.isVisible, qt_viewer.dockConsole.visibilityChanged.connect)
    log("Opening the window...", show=True)
    log(f"{ds.sizes['trajectory']} particles, {frames.n_time} timesteps. Entering napari.run()...")
    # After the event loop has started: napari restores its saved window geometry on show, and
    # some window managers ignore a maximize before the window is mapped.
    def _fills_screen(main_window):
        screen = main_window.screen()
        if screen is None:
            return True
        available, geometry = screen.availableGeometry(), main_window.geometry()
        return geometry.width() >= 0.9 * available.width() and geometry.height() >= 0.9 * available.height()

    def _maximize():
        main_window = viewer.window._qt_window
        if not _fills_screen(main_window):
            # Qt's maximized flag can be set while the compositor ignored it (Wayland, before
            # the window was mapped): clear it first, or showMaximized() does nothing
            main_window.showNormal()
            main_window.showMaximized()

        def _check():
            screen = main_window.screen()
            available = screen.availableGeometry() if screen is not None else None
            if not _fills_screen(main_window) and available is not None:
                # window managers that ignore the request: fill the screen instead
                main_window.setGeometry(available)
            log(f"window: maximized={main_window.isMaximized()}, geometry={main_window.geometry().getRect()}, "
                f"screen={screen.name() if screen else None} {available.getRect() if available else None}, "
                f"platform={QApplication.platformName()}")

        QTimer.singleShot(500, _check)

    QTimer.singleShot(500, _maximize)

    started_view = []  # (center, zoom) alibi set, to tell if the user has moved since

    def _start_view():
        """the particles' extent (over the whole run) in the middle, about a fifth of the map's area; again
        after the window's last resize (maximizing, panels), unless the view was moved meanwhile"""
        cam = _camera(viewer)
        if started_view and (tuple(np.round(cam.center[-2:], 6)), round(float(cam.zoom), 9)) != started_view[0]:
            return
        if frames.disp_extent is None:
            return
        r_min, r_max, c_min, c_max = frames.disp_extent
        canvas = viewer.window._qt_viewer.canvas.native
        height, width = max(canvas.height(), 1), max(canvas.width(), 1)
        extent_r, extent_c = max(r_max - r_min, 1e-6), max(c_max - c_min, 1e-6)
        zoom = min(np.sqrt(height * width / (5.0 * extent_r * extent_c)),
                   0.9 * min(height / extent_r, width / extent_c))
        c0, z0 = np.array(cam.center[-2:], dtype=float), float(cam.zoom)
        c1, z1 = np.array([0.5 * (r_min + r_max), 0.5 * (c_min + c_max)]), float(zoom)
        started_view[:] = [(tuple(np.round(c1, 6)), round(z1, 9))]
        t0 = time.time()

        def _glide():  # there in START_ZOOM_S, eased in and out, the zoom by equal factors
            f = min((time.time() - t0) / START_ZOOM_S, 1.0)
            e = f * f * (3 - 2 * f)
            cam.center, cam.zoom = (tuple(c1), z1) if f >= 1 else (tuple(c0 + e * (c1 - c0)), z0 * (z1 / z0) ** e)
            if f < 1:
                QTimer.singleShot(15, _glide)
        _glide()
    QTimer.singleShot(1200, _start_view)  # once the window is maximized and the panels are in place
    QTimer.singleShot(2500, _start_view)  # and after a late resize (slow window managers)
    # napari's layer controls and layer list start hidden (Window menu); after the window has
    # restored its saved layout
    QTimer.singleShot(600, lambda: (viewer.window._qt_viewer.dockLayerControls.setVisible(False),
                                    viewer.window._qt_viewer.dockLayerList.setVisible(False)))
    # our panels as they start, whatever napari's saved window state closed in the last session
    QTimer.singleShot(600, lambda: [dock.setVisible(True) for dock in our_docks
                                    if dock.property("alibi_shown_at_start") and not dock.isFloating()])
    QTimer.singleShot(1000, _fit_docks)
    QTimer.singleShot(1200, view_control.sync)
    # after the start-up layout (maximize, docks) settles, so the first view stays centred
    QTimer.singleShot(1500, lambda: keep_view_on_resize(viewer))
    QTimer.singleShot(1500, lambda: smooth_zoom(viewer, projection or Projection(None)))

    def _ready():  # good news in the terminal too, not only the warnings
        times = f"{str(frames.time[0])[:16].replace('T', ' ')} .. {str(frames.time[-1])[:16].replace('T', ' ')}"
        what = ", ".join(p for p in (viewer_io.compound_name(ds), f"{frames.lon.shape[0]:,} particles",
                                     f"{frames.n_time} output times {times}") if p)
        log(f"alibi ready in {time.time() - _STARTED:.0f} s: {what}", show=True)
        log(_gl_renderer(viewer), show=True)
    QTimer.singleShot(1600, _ready)  # once the window is up and laid out
    if args.three_d is not None:  # --3d: start in it, from the start view (set again at 2.5 s)
        QTimer.singleShot(2600, lambda: _set_3d(True))
    if args.sprite and "opendrift_class" not in ds.attrs:
        log("sprites: only for OpenDrift output")
    elif args.sprite:
        # created now, with the other layers (a layer added later from a timer found no current GL
        # context); it draws once the window is laid out
        try:
            sprite_markers(viewer, points_layer)
        except Exception:
            import traceback
            log(f"sprites failed:\n{traceback.format_exc()}")
    if not args.debug:
        # one line per error in the terminal (napari prints the traceback with every local variable's
        # value, the whole viewer's included), the traceback in the log; after napari's own hook
        def _excepthook(kind, value, tb):
            import traceback
            log("Error:\n" + "".join(traceback.format_exception(kind, value, tb)))
            print(f"alibi error: {kind.__name__}: {value} (traceback in {log_path})", file=sys.stderr, flush=True)
            try:
                from napari.utils.notifications import show_error
                show_error(f"{kind.__name__}: {value}")
            except Exception:
                pass
        QTimer.singleShot(0, lambda: setattr(sys, "excepthook", _excepthook))
    napari.run()


if __name__ == "__main__":
    main()
