"""The concentration cache: one file per set of options that change the maps, found again with the same
options, and not used once the input is newer."""
import os

import numpy as np
import pytest

import viewer_io

# as alibi.py's cache_params
PARAMS = {
    "mode": "weekly", "zlevels": [-50.0], "surface_only": True, "bounds": (58.0, 60.0, 9.0, 11.0),
    "edge_crop_cells": 0, "grid": "auto", "cell_assign": "kdtree",
    "cache_format": viewer_io.MESH_CACHE_FORMAT_VERSION, "res_km": None, "grid_file": None, "weights": None,
    "subset": (None, None, None, 1), "auto_grid": 2,
}
CHANGED = {
    "mode": "daily", "zlevels": [-20.0], "surface_only": False, "bounds": None, "edge_crop_cells": 2,
    "grid": "latlon", "cell_assign": "native-index", "cache_format": "old", "res_km": 5.0,
    "grid_file": "grid.nc", "weights": ("w.npy", 1.0), "subset": ("2024-01-01", None, 3, 10), "auto_grid": 1,
}


@pytest.fixture
def run_file(tmp_path):
    path = tmp_path / "runs" / "run.nc"
    path.parent.mkdir()
    path.write_bytes(b"")
    return path


def test_same_options_same_file(run_file):
    reordered = dict(reversed(list(PARAMS.items())))
    assert viewer_io.concentration_cache_path(run_file, "mesh", reordered) == \
        viewer_io.concentration_cache_path(run_file, "mesh", PARAMS)
    assert os.path.dirname(viewer_io.concentration_cache_path(run_file, "mesh", PARAMS)) == str(run_file.parent)


@pytest.mark.parametrize("key", sorted(CHANGED))
def test_each_option_its_own_file(run_file, key):
    assert viewer_io.concentration_cache_path(run_file, "mesh", dict(PARAMS, **{key: CHANGED[key]})) != \
        viewer_io.concentration_cache_path(run_file, "mesh", PARAMS)


def test_new_option_its_own_file(run_file):
    assert viewer_io.concentration_cache_path(run_file, "mesh", dict(PARAMS, particle_filter="z>-10")) != \
        viewer_io.concentration_cache_path(run_file, "mesh", PARAMS)


def test_kind_its_own_file(run_file):
    assert viewer_io.concentration_cache_path(run_file, "mass", PARAMS) != \
        viewer_io.concentration_cache_path(run_file, "mesh", PARAMS)


def test_saved_then_found(run_file):
    path = viewer_io.concentration_cache_path(run_file, "mesh", PARAMS)
    viewer_io.save_concentration_cache(path, total_mass_stack=np.arange(6.0).reshape(2, 3))
    assert set(os.listdir(run_file.parent)) == {"run.nc", os.path.basename(path)}  # no temporary file left
    cached = viewer_io.load_concentration_cache(path, run_file)
    np.testing.assert_array_equal(cached["total_mass_stack"], np.arange(6.0).reshape(2, 3))


def test_stale_when_input_newer(run_file):
    path = viewer_io.concentration_cache_path(run_file, "mesh", PARAMS)
    viewer_io.save_concentration_cache(path, total_mass_stack=np.zeros(3))
    later = os.path.getmtime(path) + 10
    os.utime(run_file, (later, later))
    assert viewer_io.load_concentration_cache(path, run_file) is None


def test_unreadable_cache_ignored(run_file):
    path = viewer_io.concentration_cache_path(run_file, "mesh", PARAMS)
    with open(path, "wb") as f:
        f.write(b"not an npz")
    assert viewer_io.load_concentration_cache(path, run_file) is None


def test_read_only_run_folder(run_file):
    other = run_file.parent / "other.nc"
    other.write_bytes(b"")
    os.chmod(run_file.parent, 0o555)
    try:
        if os.access(run_file.parent, os.W_OK):
            pytest.skip("running as root: the folder stays writable")
        path = viewer_io.concentration_cache_path(run_file, "mesh", PARAMS)
        assert path.startswith(viewer_io.GRID_CACHE_DIR)
        assert path != viewer_io.concentration_cache_path(other, "mesh", PARAMS)  # keyed by the input too
    finally:
        os.chmod(run_file.parent, 0o755)


def test_local_cache_and_clear(run_file, monkeypatch):
    next_to_run = viewer_io.concentration_cache_path(run_file, "mesh", PARAMS)
    viewer_io.save_concentration_cache(next_to_run, total_mass_stack=np.zeros(3))
    monkeypatch.setattr(viewer_io, "CONC_CACHE_PLACE", "local")
    assert viewer_io.concentration_cache_path(run_file, "mesh", PARAMS) == next_to_run  # one there is used
    local = viewer_io.concentration_cache_path(run_file, "mesh", dict(PARAMS, mode="daily"))
    assert local.startswith(viewer_io.GRID_CACHE_DIR)
    viewer_io.save_concentration_cache(local, total_mass_stack=np.zeros(3))
    assert viewer_io.clear_concentration_cache(run_file) == 2
    assert not os.path.exists(next_to_run) and not os.path.exists(local)



def test_land_test_from_disk(monkeypatch):
    # the land mask loads once per set of points (a grid's cells): later from GRID_CACHE_DIR, no stall in the viewer
    lon, lat = np.array([14.2, 18.0]), np.array([37.5, 36.0])  # Sicily, the Ionian Sea
    np.testing.assert_array_equal(viewer_io.land_at(lon, lat), [True, False])

    def no_mask():
        raise AssertionError("the land mask loaded again")
    monkeypatch.setattr(viewer_io, "roaring_landmask", no_mask)
    np.testing.assert_array_equal(viewer_io.land_at(lon, lat), [True, False])
