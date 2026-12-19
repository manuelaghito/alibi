"""The transect: its band is the points within half its width of the line (flat at the ends, round outside a
bend), every particle in it counts in a cell with its whole mass, and the cells' water volume adds up to the
band's area times the depth, so concentration times volume gives the mass back."""
import numpy as np
import pytest
import shapely

import viewer_io

HALF = 500.0
LINES = {
    "straight": [(0.0, 0.0), (10_000.0, 0.0)],
    "bend": [(0.0, 0.0), (8_000.0, 0.0), (8_000.0, 6_000.0)],
    "sharp bend": [(0.0, 0.0), (6_000.0, 0.0), (1_000.0, 1_500.0)],
}


def geometry(name):
    xy = np.array(LINES[name])
    return xy, np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]


def band(xy):
    return shapely.LineString(xy).buffer(HALF, cap_style="flat", join_style="round", quad_segs=64)


def particles(xy, n=20_000, seed=1):
    """positions around the line, depth (some above the surface and below the section) and mass"""
    rng = np.random.default_rng(seed)
    lo, hi = xy.min(axis=0) - 2 * HALF, xy.max(axis=0) + 2 * HALF
    px, py = (rng.uniform(lo[k], hi[k], n) for k in (0, 1))
    return px, py, rng.uniform(-5.0, 120.0, n), rng.uniform(0.1, 3.0, n)


def inside(xy, cum, px, py):
    along, across = viewer_io.transect_along(xy, cum, px, py)
    return np.isfinite(along) & (across <= HALF), along


@pytest.mark.parametrize("name", sorted(LINES))
def test_band_is_the_buffer_of_the_line(name):
    xy, cum = geometry(name)
    px, py, _, _ = particles(xy)
    shape = band(xy)
    points = shapely.points(px, py)
    clear = shapely.distance(shape.boundary, points) > 1.0  # not on the edge, where rounding decides
    expected = shapely.contains(shape, points)
    got, along = inside(xy, cum, px, py)
    np.testing.assert_array_equal(got[clear], expected[clear])
    assert np.all((along[got] >= 0) & (along[got] <= cum[-1]))


@pytest.mark.parametrize("name", sorted(LINES))
def test_section_keeps_mass(name):
    xy, cum = geometry(name)
    px, py, depth, mass = particles(xy)
    x_edges = np.linspace(0.0, cum[-1], 41)
    z_edges = np.linspace(0.0, 100.0, 11)
    got, along = inside(xy, cum, px, py)
    section = viewer_io.transect_mass(along[got], depth[got], mass[got], x_edges, z_edges)
    np.testing.assert_allclose(section.sum(), mass[got].sum(), rtol=1e-12)
    np.testing.assert_allclose(section.sum(), mass[shapely.contains(band(xy), shapely.points(px, py))].sum(),
                               rtol=2e-3)  # points on the edge aside

    # flat seafloor at the section's depth: volume = band area x depth, and concentration x volume = mass
    p_x, p_y, p_along, p_area = viewer_io.transect_band_grid(xy, cum, HALF)
    volume = viewer_io.transect_volume(x_edges, z_edges, p_along, np.full(len(p_along), 100.0), p_area)
    np.testing.assert_allclose(volume.sum(), band(xy).area * 100.0, rtol=0.02)
    np.testing.assert_allclose(volume.sum(axis=1), volume.sum() / 10, rtol=1e-12)  # each layer its share
    assert np.all(volume > 0)
    conc = section / volume
    np.testing.assert_allclose((conc * volume).sum(), mass[got].sum(), rtol=1e-12)


def test_volume_above_the_seafloor_only():
    xy, cum = geometry("straight")
    _, _, p_along, p_area = viewer_io.transect_band_grid(xy, cum, HALF)
    floor = np.where(p_along < cum[-1] / 2, 40.0, 0.0)  # 40 m deep, then land
    volume = viewer_io.transect_volume(np.array([0.0, cum[-1] / 2, cum[-1]]), np.array([0.0, 20.0, 100.0]),
                                       p_along, floor, p_area)
    # the first half: 20 m of each layer (the second only down to the seafloor at 40 m); the second: land
    np.testing.assert_allclose(volume[:, 0], 20.0 * p_area[p_along < cum[-1] / 2].sum())
    assert np.all(volume[:, 1] == 0)
