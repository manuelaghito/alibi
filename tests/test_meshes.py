"""Mesh helpers of the 3D view and the map's seafloor: open edges, depth lines, a coarse mesh beyond a fine one."""
import numpy as np
from matplotlib.tri import Triangulation

import viewer_io


def grid(n, step, angle=0.0, offset=0.0):
    """(x, y, faces) of an n x n grid of points step apart, turned by angle"""
    i, j = np.meshgrid(np.arange(n) * step, np.arange(n) * step, indexing="ij")
    x = np.cos(angle) * i - np.sin(angle) * j + offset
    y = np.sin(angle) * i + np.cos(angle) * j + offset
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    return x.ravel(), y.ravel(), np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])


def test_open_edges():
    assert viewer_io.open_edges(np.empty((0, 3), dtype=np.int32)).shape == (0, 2)  # no faces (the demo's land)
    square = np.array([[0, 1, 2], [0, 2, 3]])
    assert viewer_io.open_edges(square).tolist() == [[0, 1], [0, 3], [1, 2], [2, 3]]  # not the diagonal 0-2


def test_depth_lines_at_their_depths():
    row, col, faces = grid(200, 1.0)
    depth = np.clip((col - 30) * 4.0, 0, None)  # land (0 m) on the left, 4 m deeper per column to 676 m
    segments, colors, levels = viewer_io.depth_lines(row, col, depth, faces, deep=600.0, gamma=0.4)
    assert levels == [10, 20, 50, 100, 200, 300, 500]
    assert len(segments) == len(colors) > 0
    ends = np.concatenate([segments[:, 0], segments[:, 0] + segments[:, 1]])
    expected = 30 + np.array(levels) / 4.0  # each level's column
    assert np.abs(ends[:, 1][:, None] - expected[None, :]).min(axis=1).max() < 1e-6  # on a level's column
    assert ends[:, 0].min() == 0 and ends[:, 0].max() == 199  # each across the whole grid
    assert viewer_io.depth_lines(row, col, np.zeros_like(depth), faces, deep=600.0)[2] == []  # all land


def test_coarse_mesh_beyond_leaves_no_gap():
    fx, fy, f_faces = grid(40, 1.0, angle=0.6, offset=20.0)  # a turned fine grid (Norkyst's)
    cx, cy, c_faces = grid(70, 1.3)  # a coarser one around it (ETOPO1's)
    beyond = viewer_io.faces_beyond(np.column_stack([fx, fy]), np.column_stack([cx, cy]), c_faces, 0.5)
    assert 0 < len(beyond) < len(c_faces)  # left out where the fine grid covers them
    fine = Triangulation(fx, fy, f_faces).get_trifinder()
    coarse = Triangulation(cx, cy, beyond).get_trifinder()
    x, y = np.random.default_rng(0).uniform(5, 85, (2, 100_000))
    covered = (fine(x, y) >= 0) | (coarse(x, y) >= 0)
    # the depth lines' cells: at most a sliver at the fine grid's edge is in neither
    assert (~covered).mean() < 1e-3
