"""The concentration maps built in a child process (the viewer's panel) are the ones built here, with the same
progress, checks and partial maps, and an abort stops the child and leaves no half-written stacks."""
import glob
import os
import sys

import numpy as np
import pytest

import viewer_io
from conftest import synthetic_run

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="forks on Linux only")
SPECIES = ["LMM", "Sediment reversible"]


def inputs():
    ds = synthetic_run()
    return (*(ds[v].values for v in ("lon", "lat", "z", "mass", "specie")), ds["time"].values, SPECIES)


def test_same_maps_as_in_this_process(tmp_path):
    args = inputs()
    here_stats = {}
    here = viewer_io.build_concentration_mesh_stack(*args, period="daily", grid="auto",
                                                    out_path=str(tmp_path / "here.npz"), stats=here_stats)
    calls = {"progress": 0, "check": [], "batch": []}

    def progress(frac, text):
        calls["progress"] += 1

    stats = {}
    viewer_io._GEO_CACHE.clear()
    there = viewer_io.build_concentration_mesh_stack_in_process(
        *args, period="daily", grid="auto", out_path=str(tmp_path / "there.npz"), stats=stats,
        progress=progress, check=lambda *a: calls["check"].append(a), first_time=args[5][40],
        on_batch=lambda out, so_far, visited, ready: calls["batch"].append((np.array(out[4]), ready.copy())))
    for a, b in zip(here, there):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert isinstance(there[2], np.memmap) and there[2].filename == str(tmp_path / "there.water.npy")
    assert stats.pop("timing") and here_stats.pop("timing")
    assert stats == here_stats and stats and calls["progress"] and calls["check"]
    stack, ready = calls["batch"][0]  # the period shown first, filled before the others
    assert ready.sum() == 1
    np.testing.assert_array_equal(stack[ready], np.asarray(there[4])[ready])
    assert viewer_io._GEO_CACHE  # the child's grid, for the export


def test_abort_stops_the_child(tmp_path):
    def progress(frac, text):
        raise viewer_io.Aborted()

    with pytest.raises(viewer_io.Aborted):
        viewer_io.build_concentration_mesh_stack_in_process(
            *inputs(), period="daily", grid="auto", out_path=str(tmp_path / "c.npz"), progress=progress)
    assert not glob.glob(str(tmp_path / "*.tmp"))
    with pytest.raises(ChildProcessError):
        os.waitpid(-1, os.WNOHANG)  # no child left


def test_error_in_the_child(tmp_path):
    lon, lat, z, mass, specie, times, species = inputs()
    with pytest.raises(RuntimeError, match="concentration process failed"):
        viewer_io.build_concentration_mesh_stack_in_process(
            lon, lat, z, mass[:, :3], specie, times, species, period="daily", grid="auto",
            out_path=str(tmp_path / "c.npz"))


def test_child_killed(tmp_path, monkeypatch):
    import signal
    monkeypatch.setattr(viewer_io, "build_concentration_mesh_stack",
                        lambda *a, **k: os.kill(os.getpid(), signal.SIGKILL))  # as the system's out-of-memory killer
    with pytest.raises(RuntimeError, match="killed by SIGKILL, most likely by the system for lack of memory"):
        viewer_io.build_concentration_mesh_stack_in_process(*inputs(), period="daily", grid="auto",
                                                            out_path=str(tmp_path / "c.npz"))
