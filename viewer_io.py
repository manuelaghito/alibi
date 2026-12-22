#!/usr/bin/env python3
"""Data-layer helpers for alibi.py.

No napari/Qt imports here on purpose -- keeps this module testable headlessly
(this was written in a sandbox with no display) and reusable from a plain
notebook.

Terminology: a skip rebalance run's default "compact" concatenated.nc reuses
trajectory array slots between chunks (opendrift_utils._concat_rebalance_chunks:
"Trajectory slots are reused between chunks") -- one row is NOT one particle
for the whole run. "Stitched" output (concatenate_outputs(..., stitch=True),
or skip_2023.py's -concat_mode stitched) and classic non-rebalanced output
both guarantee one row = one real particle for the whole file; this viewer
requires that guarantee and refuses compact-mode input (see detect_layout).
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

import alibi_config

# Site paths/URLs below are alibi_config settings; "" = not here.
_CONFIG_NAMES = {
    "NORKYST_GRID": ("grids", "norkyst"), "TOPAZ5_LOCAL_GRID": ("grids", "topaz5"),
    "HAVTRYKK_DEPTH_FILE": ("grids", "havtrykk_depth"),
    "SKIP_NORKYST_INTERPOLATOR_PICKLE": ("grids", "norkyst_interpolator_pickle"),
    "NORKYST_HIS_DIR": ("data", "norkyst_his_dir"), "STEAM_FILE": ("data", "steam_file"),
    "NORKYST_DAILY_DIR": ("data", "norkyst_daily_dir"), "TOPAZ5_DAILY_DIR": ("data", "topaz5_daily_dir"),
    "SKIP_DIR": ("data", "skip_dir"), "NORKYST_THREDDS_URL": ("thredds", "norkyst"),
    "TOPAZ5_URL": ("thredds", "topaz5"), "TOPAZ4_URL": ("thredds", "topaz4"),
    "THREDDS_RETRY_WAITS_S": ("thredds", "retry_waits_s"), "GRID_CACHE_DIR": ("cache", "dir"),
    "CONC_CACHE_PLACE": ("cache", "concentration"),
}


def _cfg(name):
    section, key = _CONFIG_NAMES[name]
    return alibi_config.settings()[section][key]


def apply_config(path=None):
    """Re-read the settings (path: a config file, else alibi_config's usual lookup) into the
    module's site paths/URLs; returns the file they came from (None: the defaults)"""
    global CORES
    alibi_config.load(path)
    for name in _CONFIG_NAMES:
        globals()[name] = _cfg(name)
    CORES = _cores()
    return alibi_config.source()

REQUIRED_PID_VARS = ("pid_worker", "pid_chunk", "pid_seq")

TIMESERIES_VARS = ("lon", "lat", "z", "mass", "specie", "status")

# Variables rendered as a step plot (discrete/categorical), not a line --
# everything else discovered by discover_timeseries_vars is continuous.
STEP_VARS = ("specie", "status", "moving")

# Concentration weight per particle: the first of these the file has, else
# config_seed:total_release spread over the particles, else 1 per particle
WEIGHT_VARS = ("mass", "mass_oil", "super")  # super: LADIM individuals per particle


def particle_weight(ds: xr.Dataset) -> tuple:
    """(variable, factor, units): a particle's weight is ds[variable] * factor,
    or just factor when variable is None"""
    for var in WEIGHT_VARS:
        if var in ds.variables:
            return var, float(ds.attrs.get("odv_every", 1)), ds[var].attrs.get("units", "")
    total = ds.attrs.get("config_seed:total_release")
    if total is not None and float(total) > 0:
        units = "Bq" if "radionuclide" in str(ds.attrs.get("opendrift_module", "")) else ""
        return None, float(total) / ds.sizes["trajectory"], units
    return None, float(ds.attrs.get("odv_every", 1)), "particles"


def weight_name(ds: xr.Dataset) -> str:
    """What a particle's weight is, for labels: mass, activity (Bq), individuals (LADIM super) or
    particles (no weight)"""
    var, _, units = particle_weight(ds)
    if var in ("mass", "mass_oil"):
        return "mass"
    return {"Bq": "activity", "individuals": "individuals", "particles": "particles"}.get(units, "amount")


_SPECIES_CACHE = {}


def compound_name(ds: xr.Dataset) -> str:
    """the chemical of a ChemicalDrift run (its config chemical:compound), else an empty string"""
    return str(ds.attrs.get("config_chemical:compound") or "")


def species_names(ds: xr.Dataset) -> list:
    """Species names indexed by `specie`: the file's own name_species, else
    rebuilt by creating the model (opendrift_module/opendrift_class
    attributes) with the file's config, else 'specie N'. A name starting
    with 'sed' counts as sediment. One 'all' entry when there is no specie."""
    if "name_species" in ds.variables:
        return [str(s) for s in ds["name_species"].values]
    if "specie" not in ds.variables:
        return ["all"]
    if id(ds) in _SPECIES_CACHE:
        return _SPECIES_CACHE[id(ds)]
    names = None
    try:
        import importlib
        cls = getattr(importlib.import_module(ds.attrs["opendrift_module"]), ds.attrs["opendrift_class"])
        o = cls(loglevel=50)
        for key, value in ds.attrs.items():
            key = key[len("config_"):]
            if key not in o._config:
                continue
            value = value.item() if isinstance(value, np.generic) else value
            if o._config[key]["type"] == "bool":
                value = str(value) in ("True", "1")
            try:
                o.set_config(key, value)
            except Exception:
                pass
        o.init_species()
        names = [str(n) for n in o.name_species]
    except Exception as e:
        print(f"species_names: no name_species in the file and could not rebuild them with OpenDrift ({e}); "
              "species are unnamed, so all count as water (no sediment split)", flush=True)
    n = int(np.nanmax(ds["specie"].values)) + 1
    if not names or len(names) < n:
        names = [f"specie {i}" for i in range(n)]
    _SPECIES_CACHE[id(ds)] = names
    return names


def opendrift_files(path) -> list:
    """The files behind path: a file, a folder of .nc files, or a glob pattern"""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.nc"))
    elif any(c in str(path) for c in "*?["):
        files = sorted(path.parent.glob(path.name))
    else:
        return [path]
    seen = set()  # a symlink to a file already listed (e.g. concatenated_stitched.nc) would load it twice
    return [f for f in files if not (f.resolve() in seen or seen.add(f.resolve()))]


def open_trajectory_files(files: list) -> xr.Dataset:
    """One dataset from several OpenDrift files, in name order: chunks of one run (each file
    carrying on the particles of the one before) joined in time, else separate runs joined as
    separate particles, renumbered, on the union of their output times. Lazy (dask)."""
    if len(files) == 1:
        return open_trajectory_dataset(files[0])
    dss = [open_trajectory_dataset(f, chunks={}) for f in files]
    if _continued_runs(dss):
        for i in range(1, len(dss)):
            dss[i] = dss[i].sel(time=dss[i].time > dss[i - 1].time.values[-1])
        print(f"{len(files)} files: chunks of one run, joined in time", flush=True)
        ds = xr.concat(dss, dim="time", data_vars="minimal", coords="minimal", compat="override",
                       join="outer", combine_attrs="override")
    else:
        offset = 0
        for d in dss:
            validate_stitched_or_raise(d)  # per file: remembered for each, slow on the joined set
        for i, d in enumerate(dss):
            dss[i] = d.assign_coords(trajectory=np.arange(offset, offset + d.sizes["trajectory"]))
            offset += d.sizes["trajectory"]
        print(f"{len(files)} files: separate runs, {offset} particles", flush=True)
        with warnings.catch_warnings():  # dask, on the union of different output times: harmless
            warnings.filterwarnings("ignore", "Increasing number of chunks")
            ds = xr.concat(dss, dim="trajectory", data_vars="minimal", coords="minimal", compat="override",
                           join="outer", combine_attrs="override")
        ds.attrs["odv_layout"] = "stitched_or_classic"
    return ds.transpose("trajectory", "time", ...)


def _continued_runs(dss) -> bool:
    """True when each file starts where the one before ended, with the same particles: the
    positions of the rows alive at the joint differ by under 0.2 deg"""
    for a, b in zip(dss, dss[1:]):
        if b.time.values[0] < a.time.values[-1] or not np.array_equal(
                a.trajectory.values, b.trajectory.values[:a.sizes["trajectory"]]):
            return False
        n = a.sizes["trajectory"]
        lon_a, lat_a = (a[v][:, -1].values for v in ("lon", "lat"))
        lon_b, lat_b = (b[v][:n, 0].values for v in ("lon", "lat"))
        alive = np.isfinite(lon_a) & np.isfinite(lon_b)
        if alive.sum() < 0.5 * np.isfinite(lon_a).sum() or not alive.any():
            return False
        if np.median(np.hypot(lon_a - lon_b, lat_a - lat_b)[alive]) > 0.2:
            return False
    return True


def open_trajectory_dataset(path: Path, **kw) -> xr.Dataset:
    """Open a concatenated*.nc trajectory file, with a clear error if it's not one. Not cached by
    xarray: what is loaded is kept in PerFrameParticles, and a variable let go is then freed"""
    ds = xr.open_dataset(path, **{"cache": False, **kw})
    missing = [v for v in ("lon", "lat", "time") if v not in ds.variables]
    if missing:
        raise SystemExit(
            f"{path}: missing required variable(s) {missing} -- "
            "is this an OpenDrift trajectory output file?"
        )
    if "trajectory" not in ds.dims or "time" not in ds.dims:
        raise SystemExit(f"{path}: expected dims (trajectory, time), got {dict(ds.sizes)}")
    return ds


def load_memory_hint(n_bytes, *, step_hours, output_hours, every):
    """None, or when loading n_bytes takes more than half the free memory (but fits) the --output-step
    that would halve it or more"""
    free = memory_available_bytes()
    if not free or n_bytes <= 0.5 * free:
        return None
    steps = [s for s in (1, 2, 3, 6, 12, 24, 48) if s >= 2 * step_hours - 1e-9
             and abs(s / output_hours - round(s / output_hours)) < 1e-6]
    hint = (f"--output-step {steps[0]:g} would take {n_bytes * step_hours / steps[0] / 1e9:.1f} GB" if steps
            else "a shorter --start/--end window would take less")
    return (f"Loading the particles takes about {n_bytes / 1e9:.1f} GB of the {free / 1e9:.1f} GB free memory: "
            f"{hint} (--every {2 * every} too, with half the particles)")


def load_memory_advice(n_bytes, *, step_hours, output_hours, every, what="the particles"):
    """None when loading n_bytes fits in 70 % of the free memory, else a
    message with --output-step/--every values that would fit. step_hours: the
    time step being loaded; output_hours: the file's own output step."""
    free = memory_available_bytes()
    if not free or n_bytes <= 0.7 * free:
        return None
    fits = [(s, e) for e in (every, 2 * every, 5 * every, 10 * every, 20 * every, 50 * every)
            for s in (1, 2, 3, 6, 12, 24, 48) if s >= step_hours
            and abs(s / output_hours - round(s / output_hours)) < 1e-6
            and n_bytes * step_hours / s * every / e <= 0.7 * free]
    hint = (f"e.g. --output-step {fits[0][0]:g} --every {fits[0][1]}, or a shorter --start/--end window"
            if fits else "a shorter --start/--end window")
    return (f"Loading {what} needs about {n_bytes / 1e9:.1f} GB, only {free / 1e9:.1f} GB "
            f"is free: load fewer output times or particles, {hint}")


def load_memory_choices(n_needed, n_wanted, *, step_hours, output_hours, every):
    """When loading takes more than half the free memory (n_wanted: with depth and the map positions) or does
    not fit (n_needed, the positions alone, over 70 %): (message, fits, [(output step h, every, GB wanted, GB
    needed, lean)]), the reductions to choose from, least first; lean: only the positions fit in half the free
    memory (depth and map positions then read or converted when shown); else None"""
    free = memory_available_bytes()
    if not free or n_wanted <= 0.5 * free:
        return None
    steps = [step_hours] + [s for s in (1, 2, 3, 6, 12, 24, 48) if s >= 2 * step_hours - 1e-9
                            and abs(s / output_hours - round(s / output_hours)) < 1e-6]
    choices = {(s, e) for s in steps[:6] for e in (every, 2 * every, 5 * every, 10 * every)} - {(step_hours, every)}
    factor = {c: step_hours / c[0] * every / c[1] for c in choices}
    sized = sorted(((s, e, n_wanted * factor[s, e] / 1e9, n_needed * factor[s, e] / 1e9) for s, e in choices),
                   key=lambda c: -c[2])
    kinds = (lambda c: c[1] == every, lambda c: c[0] == step_hours, lambda c: c[0] != step_hours and c[1] != every)
    # of each kind (fewer output times, fewer particles, both) the least reduction that fits in half the free memory
    small = [c for c in sized if c[2] * 1e9 <= 0.5 * free]
    picked = [next((c for c in small if kind(c)), None) for kind in kinds]
    picked = [(*c, False) for c in picked if c is not None]
    # and when the positions alone fit with less reduction: the least of those, fewer output times preferred
    lean = [c for c in sized if c[3] * 1e9 <= 0.5 * free and c[2] * 1e9 > 0.5 * free]
    lean = next((c for c in lean if kinds[0](c)), lean[0] if lean else None)
    if lean is not None and n_needed > 0.5 * free:
        picked.append((*lean, True))
    picked = sorted(set(picked), key=lambda c: -c[2])
    fits = n_needed <= 0.7 * free
    message = (f"Loading the particles takes about {n_wanted / 1e9:.1f} GB of the {free / 1e9:.1f} GB free memory"
               + ("" if fits else f"; at least {n_needed / 1e9:.1f} GB, which does not fit"))
    return message, fits, picked


def check_load_memory(n_bytes, **kw):
    """load_memory_advice, as a SystemExit"""
    advice = load_memory_advice(n_bytes, **kw)
    if advice:
        raise SystemExit(advice)


def subset_dataset(ds: xr.Dataset, *, start=None, end=None, step_hours=None, every: int = 1) -> xr.Dataset:
    """ds limited to [start, end] (end included), one output time per
    step_hours and 1 particle in `every` (each then weighs `every` times
    more, see particle_weight). Lazy: nothing is read here."""
    n_traj = ds.sizes["trajectory"]
    full = ds
    ds = ds.sel(time=slice(start, end))
    if ds.sizes["time"] == 0:
        raise SystemExit(f"no output times between {start} and {end}")
    stride = 1
    if step_hours:
        dt = float(np.median(np.diff(ds["time"].values)) / np.timedelta64(1, "s")) if ds.sizes["time"] > 1 else 0
        stride = round(step_hours * 3600 / dt) if dt else 1
        if stride < 1 or abs(stride * dt - step_hours * 3600) > 1:
            raise SystemExit(f"--output-step {step_hours} h is not a multiple of the output step ({dt / 3600:g} h)")
    t0 = int(np.searchsorted(full["time"].values, ds["time"].values[0]))
    ds = ds.isel(time=slice(None, None, stride), trajectory=slice(None, None, every))
    ds.attrs = dict(ds.attrs, odv_every=every, odv_n_trajectory_file=n_traj, odv_time_stride=stride,
                    odv_source=StridedSource(full, 0, every, t0, stride))  # not in full's attrs
    return ds


class StridedSource:
    """Where a subset_dataset's rows and output times are in the file: row r at r0 + r * r_step, output
    time t at t0 + t * t_step. read() takes a contiguous block of the file and thins it in memory: netCDF's
    own strided reads are many times slower (every chunk is decompressed either way)."""

    def __init__(self, ds, r0, r_step, t0, t_step):
        self.ds, self.r0, self.r_step, self.t0, self.t_step = ds, r0, r_step, t0, t_step

    def __repr__(self):
        return f"StridedSource(r0={self.r0}, r_step={self.r_step}, t0={self.t0}, t_step={self.t_step})"

    def shifted(self, rows: int):
        """the same, rows further down (trim_inactive_rows)"""
        return StridedSource(self.ds, self.r0 + rows * self.r_step, self.r_step, self.t0, self.t_step)


def read(ds: xr.Dataset, var: str, rows=slice(None), times=slice(None)) -> np.ndarray:
    """ds[var] for rows (a slice) and times (a slice or one index), read as contiguous blocks of the
    file (at most ~50 M values each) when ds is a thinned subset (StridedSource)"""
    if rows == slice(None) and times == slice(None) and ds[var].dims == ("trajectory", "time"):
        values = _read_parallel(ds, (var,), "dense")
        if values is not None:
            return values
    src = ds.attrs.get("odv_source")
    if not isinstance(src, StridedSource) or (src.r_step == 1 and src.t_step == 1):
        v = ds[var].isel(trajectory=rows)
        return (v.isel(time=times) if "time" in v.dims else v).values
    r_start, r_stop, _ = rows.indices(ds.sizes["trajectory"])
    r_stop = max(r_start, r_stop)
    v = src.ds[var]
    if "time" not in v.dims:
        return v.isel(trajectory=slice(src.r0 + r_start * src.r_step, src.r0 + r_stop * src.r_step)).values[::src.r_step]
    if isinstance(times, slice):
        t_start, t_stop, _ = times.indices(ds.sizes["time"])
        t_stop = max(t_start, t_stop)
        t_file = slice(src.t0 + t_start * src.t_step, src.t0 + t_stop * src.t_step)
        width = (t_stop - t_start) * src.t_step
    else:
        t_file, width = src.t0 + int(times) * src.t_step, 1
    step = max(1, 50_000_000 // max(width * src.r_step, 1))
    parts = []
    for i in range(r_start, r_stop, step):
        j = min(i + step, r_stop)
        block = v.isel(trajectory=slice(src.r0 + i * src.r_step, src.r0 + (j - 1) * src.r_step + 1), time=t_file).values
        parts.append(block[::src.r_step, ::src.t_step] if block.ndim == 2 else block[::src.r_step])
    if not parts:
        return np.empty((0, t_stop - t_start) if isinstance(times, slice) else (0,), dtype=v.dtype)
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def _cores():
    """cores the heavy steps (reading the particles, the concentration maps) may use: the config's
    [performance] cores, 0: half of this machine's, at most 8"""
    cores = alibi_config.settings()["performance"]["cores"]
    if cores:
        return max(1, int(cores))
    return max(1, min(8, len(os.sched_getaffinity(0)) // 2 if hasattr(os, "sched_getaffinity") else 1))


CORES = _cores()
PAR_READ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "par_read.py")


def _file_layout(ds: xr.Dataset, names) -> tuple | None:
    """(path, r0, r_step, t0, t_step): where ds's rows and output times are in its netCDF file, when the
    variables names are read straight from that one file; else None"""
    src = ds.attrs.get("odv_source")
    full, layout = ((src.ds, (src.r0, src.r_step, src.t0, src.t_step)) if isinstance(src, StridedSource)
                    else (ds, (0, 1, 0, 1)))
    path = full.encoding.get("source")
    if not path or not os.path.isfile(path) or any(full[n].dims != ("trajectory", "time") for n in names):
        return None
    try:
        import netCDF4
        # xarray's own lock: HDF5 is not thread-safe, and another thread may be reading the file through
        # xarray meanwhile (an unlocked open there crashed the viewer, a segmentation fault)
        from xarray.backends.netCDF4_ import NETCDF4_PYTHON_LOCK
        with NETCDF4_PYTHON_LOCK, netCDF4.Dataset(path) as nc:
            same = (nc.dimensions["trajectory"].size == full.sizes["trajectory"]
                    and nc.dimensions["time"].size == full.sizes["time"]
                    and all(n in nc.variables and nc[n].dimensions == ("trajectory", "time") for n in names))
            chunks = nc[names[0]].chunking()
    except Exception:
        return None
    return (str(path), *layout, chunks[0] if isinstance(chunks, list) else 1) if same else None


def _read_parallel(ds: xr.Dataset, names, mode: str, spans=None, on_progress=None):
    """names ((trajectory, time) variables) of every row and output time of ds, read by CORES processes
    (par_read.py; reading is decompression, one core each): mode dense, an array; pack, the values inside
    spans; compact (lon, lat), first, length and the packed lon and lat; active, whether each row has a
    position. None when it does not apply (small, not straight from one file) or a reader failed."""
    import subprocess
    n_rows, n_time = ds.sizes["trajectory"], ds.sizes["time"]
    if CORES < 2 or n_rows * n_time * len(names) < 5_000_000:
        return None
    layout = _file_layout(ds, names)
    if layout is None:
        return None
    path, r0, r_step, t0, t_step, chunk = layout
    if n_rows * r_step * n_time * t_step * len(names) < 20_000_000:  # values decompressed
        return None
    # contiguous row ranges, cut at the file's chunks
    cuts = [round((round((r0 + c * r_step) / chunk) * chunk - r0) / r_step) for c in np.linspace(0, n_rows, CORES + 1)]
    cuts = sorted({0, n_rows, *(c for c in cuts if 0 < c < n_rows)})
    ranges = list(zip(cuts[:-1], cuts[1:]))
    if mode == "dense":
        out = np.empty((n_rows, n_time), dtype=np.float32)
    elif mode == "active":
        out = np.empty(n_rows, dtype=np.uint8)
    elif mode == "pack":
        out = np.empty(spans.n_values, dtype=np.float32)
        ends = np.append(spans.offset, spans.n_values)
    parts = [None] * len(ranges)
    done = [0] * len(ranges)
    total = n_rows if mode == "compact" else out.nbytes

    def read_into(pipe, view, k=None):
        pos = 0
        while pos < len(view):
            n = pipe.readinto(view[pos:])
            if not n:
                return False
            pos += n
            if k is not None:
                done[k] += n
        return True

    def run(k):
        a, b = ranges[k]
        task = dict(path=path, r0=r0, r_step=r_step, t0=t0, t_step=t_step, n_time=n_time, rows=(a, b),
                    vars=list(names), mode=mode)
        proc = subprocess.Popen([sys.executable, PAR_READ, json.dumps(task)], stdout=subprocess.PIPE,
                                stdin=subprocess.PIPE if mode == "pack" else subprocess.DEVNULL, bufsize=0)
        try:
            import fcntl
            fcntl.fcntl(proc.stdout.fileno(), 1031, 1 << 20)  # F_SETPIPE_SZ: fewer, larger reads
        except Exception:
            pass
        ok = True
        if mode == "pack":
            proc.stdin.write(spans.first[a:b].tobytes() + spans.length[a:b].tobytes())
            proc.stdin.close()
        if mode == "dense":
            ok = read_into(proc.stdout, memoryview(out[a:b]).cast("B"), k)
        elif mode == "active":
            ok = read_into(proc.stdout, memoryview(out[a:b]), k)
        elif mode == "pack":
            ok = read_into(proc.stdout, memoryview(out[ends[a]:ends[b]]).cast("B"), k)
        else:
            blocks = []
            while ok and done[k] < b - a:
                head = np.empty(2, np.int64)
                ok = read_into(proc.stdout, memoryview(head).cast("B"))
                if ok:
                    rows, n_values = (int(x) for x in head)
                    arrays = [np.empty(rows, np.int32), np.empty(rows, np.int32),
                              np.empty(n_values, np.float32), np.empty(n_values, np.float32)]
                    ok = all(read_into(proc.stdout, memoryview(x).cast("B")) for x in arrays)
                    blocks.append(arrays)
                    done[k] += rows
            parts[k] = blocks
        ok = proc.wait() == 0 and ok
        parts[k] = parts[k] if ok else False

    threads = [threading.Thread(target=run, args=(k,), daemon=True) for k in range(len(ranges))]
    for th in threads:
        th.start()
    while any(th.is_alive() for th in threads):
        next(th for th in threads if th.is_alive()).join(0.5)
        if on_progress is not None and total:
            on_progress(min(1.0, sum(done) / total))
    if any(p is False for p in parts):
        print(f"parallel read of {names} failed, reading them in this process instead", flush=True)
        return None
    if mode != "compact":
        return out
    blocks = [b for p in parts for b in p]
    return tuple(np.concatenate([b[i] for b in blocks]) for i in range(4))


def _memo_key(ds: xr.Dataset, what: str):
    """a key for what about ds: its file (path, size, modification time) and where ds is in it; None when
    ds is not straight from one file"""
    src = ds.attrs.get("odv_source")
    full = src.ds if isinstance(src, StridedSource) else ds
    path = full.encoding.get("source")
    if not path or not os.path.isfile(path):
        return None
    st = os.stat(path)
    parts = [what, os.path.realpath(path), st.st_size, st.st_mtime_ns, repr(src) if isinstance(src, StridedSource)
             else None, ds.sizes["trajectory"], ds.sizes["time"]]
    for name in ("time", "trajectory"):
        if name in ds.coords:
            parts += [str(ds[name].values[0]), str(ds[name].values[-1])]
    return hashlib.sha1(json.dumps(parts).encode()).hexdigest()[:20]


def _memo(ds: xr.Dataset, what: str, compute):
    """compute() (a JSON value), kept per file and subset in GRID_CACHE_DIR: found again at the next
    start-up instead of re-reading the file for seconds"""
    key = _memo_key(ds, what)
    path = os.path.join(GRID_CACHE_DIR, "startup_memo.json")
    try:
        with open(path) as f:
            memo = json.load(f)
    except (OSError, ValueError):
        memo = {}
    if key is not None and key in memo:
        return memo[key]
    value = compute()
    if key is not None:
        memo = {k: v for k, v in list(memo.items())[-499:]}
        memo[key] = value
        try:
            os.makedirs(GRID_CACHE_DIR, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(memo, f)
            os.replace(tmp, path)
        except OSError:
            pass
    return value


def trim_inactive_rows(ds: xr.Dataset, block: int = 200_000) -> xr.Dataset:
    """ds limited to the rows from the first to the last particle with a position in its time
    window (one contiguous range, so it stays a fast read): in a stitched file rows are in order
    of first appearance, so the particles seeded after the window are all cut. Reads lon of the
    window in blocks of rows; first the window's first and last output time only, which settle it
    when the first row is there at the start and the last row at the end (nothing to cut).
    Remembered per file and window (_memo)."""
    span = _memo(ds, "active rows", lambda: _active_span(ds, block))
    if span is None:
        return ds
    first, last = span
    ds = ds.isel(trajectory=slice(first, last + 1))
    ds.attrs = dict(ds.attrs, odv_rows=(first, last + 1))
    if isinstance(ds.attrs.get("odv_source"), StridedSource):
        ds.attrs["odv_source"] = ds.attrs["odv_source"].shifted(first)
    return ds


def _active_span(ds: xr.Dataset, block: int):
    """[first, last] row with a position in ds's time window; None when that is all of them"""
    n = ds.sizes["trajectory"]
    edge = [np.flatnonzero(np.isfinite(read(ds, "lon", times=i % ds.sizes["time"]))) for i in (0, -1)]
    if edge[0].size and edge[0][0] == 0 and edge[1].size and edge[1][-1] == n - 1:
        return None
    first, last = None, None
    active = _read_parallel(ds, ("lon",), "active")
    if active is not None and active.any():
        first, last = int(np.argmax(active)), n - 1 - int(np.argmax(active[::-1]))
    for a in range(0, n, block) if active is None else ():
        active = np.flatnonzero(np.isfinite(read(ds, "lon", rows=slice(a, a + block))).any(axis=1))
        if active.size:
            first = a + int(active[0]) if first is None else first
            last = a + int(active[-1])
    if first is None:
        raise SystemExit("no particles in this time window")
    return [first, last]


def bbox_particle_mask(ds: xr.Dataset, bounds: tuple) -> np.ndarray:
    """Boolean (trajectory,) mask: True for particles that are EVER inside
    bounds (passes through, not "stays within").

    Deliberately does NOT subset or otherwise modify ds (an earlier
    version of this function did ds.isel(trajectory=keep) and returned
    that instead of a mask). That looked convenient -- shrinks
    frames.lon/lat and everything downstream to just the matching rows --
    but wrecked read performance for every OTHER variable read
    afterward: isel on a scattered (non-contiguous) set of trajectory
    indices leaves a lazy view whose .values call, for any variable
    (mass/z/specie, or even lon/lat a second time), has to perform a
    scattered disk read instead of a contiguous one. Confirmed on a real
    180k-particle run: scattered reads can take MINUTES where a
    contiguous read of the exact same data takes ~20s, because the
    file's chunked+compressed layout (8192-row trajectory blocks) means
    a scattered subset still touches nearly every chunk anyway, just
    with extra fancy-indexing overhead on top.

    Keeping ds untouched and applying this mask only where particles are
    actually selected for display (PerFrameParticles.frame's own finite
    check) avoids ever performing a scattered read -- every array read
    stays a single full, contiguous pass over the file, at the cost of
    reading (then ignoring) out-of-bounds particles' data too. A bounded,
    predictable cost instead of a potentially unbounded one. It also
    means every row index used elsewhere (LazyPidLookup, particle_
    timeseries, rank_particles_for_cell, ...) stays in ds's own native
    trajectory indexing throughout -- no separate "filtered" index space
    to keep in sync, and nothing to get wrong by mixing the two up.
    """
    lat_min, lat_max, lon_min, lon_max = bounds
    mask = np.zeros(ds.sizes["trajectory"], dtype=bool)
    step = max(1, 20_000_000 // max(ds.sizes["time"], 1))  # contiguous blocks of rows: never all at once
    for i in range(0, len(mask), step):
        lon, lat = read(ds, "lon", rows=slice(i, i + step)), read(ds, "lat", rows=slice(i, i + step))
        mask[i:i + step] = ((lat >= lat_min) & (lat <= lat_max) & (lon >= lon_min) & (lon <= lon_max)).any(axis=1)
    n_keep = int(mask.sum())
    print(
        f"--passing-bounds filter: {n_keep} / {ds.sizes['trajectory']} particles pass "
        f"through lat[{lat_min},{lat_max}] lon[{lon_min},{lon_max}]",
        flush=True,
    )
    if n_keep == 0:
        raise SystemExit("--passing-bounds filter matched 0 particles -- check lat/lon order "
                          "(lat_min lat_max lon_min lon_max) and that the box overlaps this run.")
    return mask


def seed_particle_mask(ds: xr.Dataset, lon: np.ndarray, lat: np.ndarray, workers=None,
                       bounds=None, cache: dict | None = None) -> np.ndarray | None:
    """Boolean (trajectory,) mask: True for particles seeded by one of `workers` (pid_worker) and/or
    whose seed (first finite) position is inside bounds (lat_min, lat_max, lon_min, lon_max). None if
    neither is given. pid_worker is read in time blocks (contiguous, see bbox_particle_mask), keeping
    each row's value at its seed time. Pass the same `cache` dict to reuse seed positions/workers
    across calls (the GUI filter)."""
    if not workers and bounds is None:
        return None
    c = cache if cache is not None else {}
    if "seeded" not in c:
        c["seeded"], c["first"] = first_positions(lon, lat)
        rows = np.arange(len(c["first"]))
        c["slon"], c["slat"] = lon[rows, c["first"]], lat[rows, c["first"]]
    seeded, first = c["seeded"], c["first"]
    mask = seeded.copy()
    if bounds is not None:
        lat_min, lat_max, lon_min, lon_max = bounds
        mask &= (c["slat"] >= lat_min) & (c["slat"] <= lat_max) & (c["slon"] >= lon_min) & (c["slon"] <= lon_max)
    if workers:
        if "pid_worker" not in ds.variables:
            raise ValueError("this file has no pid_worker variable")
        if "pw" not in c:
            pw = np.full(len(first), -1)
            block = 64
            for t0 in range(0, lon.shape[1], block):
                sel = np.nonzero(seeded & (first >= t0) & (first < t0 + block))[0]
                if len(sel) == 0:
                    continue
                v = np.asarray(ds["pid_worker"].isel(time=slice(t0, t0 + block)).values)
                pw[sel] = v[sel, first[sel] - t0]
            c["pw"] = pw
        mask &= np.isin(c["pw"], list(workers))
    print(f"seed filter (workers={list(workers) if workers else 'any'}, bounds={bounds}): "
          f"{int(mask.sum())} / {int(seeded.sum())} seeded particles", flush=True)
    return mask


COMPACT_ROW_FRACTION_THRESHOLD = 0.01


def _sample_row_blocks(n_rows: int, n_blocks: int = 12, block: int = 8192) -> list:
    """slices of n_blocks blocks of rows spread over n_rows (every row when that is not many more)"""
    if n_rows <= 2 * n_blocks * block:
        return [slice(None)]
    starts = np.unique(np.linspace(0, n_rows - block, n_blocks).astype(int) // block * block)
    return [slice(int(a), int(a) + block) for a in starts]


def detect_layout(ds: xr.Dataset) -> str:
    """Return 'stitched_or_classic' or 'compact'.

    No pid_worker/pid_chunk/pid_seq at all -> this run was never tiled/
    rebalanced (those three vars only exist via skip_2023.py's
    EXPORT_VARS_REBALANCE), so "one row = one particle" holds trivially.

    Otherwise: sample ~20 well-spread timesteps and check, per trajectory
    row, how many distinct (pid_worker, pid_chunk, pid_seq) triples it
    resolves to across those samples (restricted to timesteps where that row
    is finite/seeded). A row that is briefly particle A, then later particle
    B, is evidence of slot reuse -- impossible in stitched/classic output by
    construction, since every row keeps exactly one id for life.

    Flagging on ANY such row is too strict in practice: calibrated against
    two known real files from the same run, a genuinely compact file showed
    93% of rows with >1 id (max 13, matching its 13 rebalance chunks exactly
    -- slots are reused every chunk), while a genuinely stitched file showed
    0.0007% (1 row out of 145925) -- a rare pre-existing data glitch upstream
    (a particle's persistent id was apparently re-stamped at a few chunk
    restarts despite smoothly-continuous positions, i.e. a skip/stitching
    issue, not a viewer concern) rather than systematic slot reuse. The two
    cases are separated by a huge margin, so flag 'compact' only once more
    than COMPACT_ROW_FRACTION_THRESHOLD of sampled rows show multiple ids,
    tolerating rare glitches without missing real slot reuse.
    """
    if not set(REQUIRED_PID_VARS) <= set(ds.variables):
        return "stitched_or_classic"

    n_time = ds.sizes["time"]
    n_samples = min(20, n_time)
    sample_idx = np.unique(np.linspace(0, n_time - 1, num=n_samples, dtype=int))

    # rows of a dozen blocks spread over the file, each read as one slice (an index array is
    # read row by row, minutes)
    pw, pc, ps = (np.concatenate([ds[name].isel(trajectory=rows, time=sample_idx).values
                                  for rows in _sample_row_blocks(ds.sizes["trajectory"])])
                  for name in ("pid_worker", "pid_chunk", "pid_seq"))
    finite = np.isfinite(pw)

    # pack each (pw,pc,ps) triple into one float64-safe key: a row has more than one id when its
    # largest key is above its smallest
    key = np.where(finite, pw * 1e12 + pc * 1e6 + ps, np.nan)
    seeded = finite.any(axis=1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        several = np.nanmax(key, axis=1) > np.nanmin(key, axis=1)
    bad_fraction = np.mean(several & seeded)
    return "compact" if bad_fraction > COMPACT_ROW_FRACTION_THRESHOLD else "stitched_or_classic"


def validate_stitched_or_raise(ds: xr.Dataset) -> None:
    layout = ds.attrs.get("odv_layout") or _memo(ds, "layout", lambda: detect_layout(ds))
    if layout == "compact":
        raise SystemExit(
            "This file uses skip's default 'compact' rebalance layout, where "
            "trajectory array slots are reused between chunks (one row is NOT "
            "one particle for the whole run -- confirmed: at least one row "
            "resolves to more than one distinct (pid_worker,pid_chunk,pid_seq) "
            "identity over time). This viewer requires a 'stitched' or classic "
            "non-rebalanced file instead. Regenerate via:\n\n"
            "  from opendrift_utils import concatenate_outputs\n"
            "  concatenate_outputs(simpath, pool_size, "
            "output_filename='concatenated_stitched.nc', stitch=True)\n\n"
            "or rerun skip_2023.py with -concat_mode stitched."
        )


def per_particle_ids(ds: xr.Dataset) -> np.ndarray:
    """(trajectory,) array of (pid_worker,pid_chunk,pid_seq) triples, or None if absent.

    Same nanmin-over-time reduction already established in this repo
    (reconstruct_trajectory.py's _extract_ids_from_file, plot_ab_divergence.py) --
    a row's id is constant over time once seeded, so nanmin over the time axis
    picks the real id over the NaN fill for any row that is seeded at all.
    """
    if not set(REQUIRED_PID_VARS) <= set(ds.variables):
        return None
    pw = np.asarray(ds["pid_worker"].values, dtype=float)
    pc = np.asarray(ds["pid_chunk"].values, dtype=float)
    ps = np.asarray(ds["pid_seq"].values, dtype=float)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        pw0 = np.nanmin(pw, axis=1)
        pc0 = np.nanmin(pc, axis=1)
        ps0 = np.nanmin(ps, axis=1)
    return np.stack([pw0, pc0, ps0], axis=1)


def build_pid_lookup(ds: xr.Dataset) -> dict:
    """flat trajectory index -> (pid_worker, pid_chunk, pid_seq) int triple, for display.

    Eager: loads the full pid_worker/pid_chunk/pid_seq arrays for EVERY
    particle up front (confirmed cost: ~18s for a 180k-particle/2160-
    timestep run). Kept for callers that genuinely want the whole
    mapping at once; the interactive viewer itself uses LazyPidLookup
    instead, since in practice only a handful of rows (whichever get
    clicked) are ever looked up in one session.
    """
    ids = per_particle_ids(ds)
    if ids is None:
        return {}
    lookup = {}
    for i, (w, c, s) in enumerate(ids):
        if np.isfinite(w):
            lookup[i] = (int(w), int(c), int(s))
    return lookup


class LazyPidLookup:
    """Drop-in replacement for build_pid_lookup's eager dict -- same
    .get(row, default=None) interface, but computes (and caches) one
    row's (pid_worker, pid_chunk, pid_seq) triple on first lookup instead
    of loading the full arrays for every particle up front. A single-row
    isel + nanmin only touches the one (or few) storage chunks containing
    that row, not the whole file (confirmed: ~0.07-0.5s per row vs ~18s
    for all rows at once on a real 180k-particle run).
    """

    def __init__(self, ds: xr.Dataset):
        self._ds = ds
        self._has_pid = set(REQUIRED_PID_VARS) <= set(ds.variables)
        self._cache = {}

    def get(self, row, default=None):
        if row in self._cache:
            return self._cache[row]
        if not self._has_pid:
            return default
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            pw = np.nanmin(np.asarray(self._ds["pid_worker"].isel(trajectory=row).values, dtype=float))
            pc = np.nanmin(np.asarray(self._ds["pid_chunk"].isel(trajectory=row).values, dtype=float))
            ps = np.nanmin(np.asarray(self._ds["pid_seq"].isel(trajectory=row).values, dtype=float))
        triple = (int(pw), int(pc), int(ps)) if np.isfinite(pw) else default
        self._cache[row] = triple
        return triple


def build_tracks_data(ds: xr.Dataset) -> tuple:
    """Build napari Tracks-layer data + properties.

    data: (M, 4) = (track_id, time_hours, lat, lon) -- M = total finite
    (row, time) pairs across the whole file. track_id = flat trajectory row
    index (unique per real particle in a stitched/classic file).

    np.nonzero on the row-major (trajectory, time) finite mask returns
    (rows, cols) already sorted by (row, time) ascending -- exactly the order
    Tracks needs, and it handles a particle's internal NaN gaps (confirmed
    present in real data, not just leading/trailing) for free: a gap is just
    an absent (row, time) pair, no separate trimming pass required.
    """
    lon = ds["lon"].values
    lat = ds["lat"].values
    time_vals = ds["time"].values
    time_hours = (time_vals - time_vals[0]) / np.timedelta64(1, "h")

    finite = np.isfinite(lon) & np.isfinite(lat)
    rows, cols = np.nonzero(finite)

    track_id = rows.astype(np.float64)
    t = time_hours[cols]
    y = lat[rows, cols]
    x = lon[rows, cols]
    data = np.column_stack([track_id, t, y, x])

    properties = {"row": rows, "time_index": cols}
    for var in ("z", "mass", "specie", "status"):
        if var in ds.variables:
            properties[var] = ds[var].values[rows, cols]

    return data, properties


# napari's Tracks layer re-searches its whole point set on every current_step
# change (needed for its tail/fade rendering) -- cost scales with TOTAL
# points, not per-frame active count. Confirmed on a real 145,925-particle /
# 23.3M-point run: static pan/zoom was fine, but Play was "extremely slow" --
# consistent with an O(total) search re-running every frame during playback.
# PerFrameParticles sidesteps this: load each full (trajectory, time) array
# into memory ONCE, then build each frame's visible-particle set via a plain
# numpy slice (O(per-frame-active), microseconds) instead of going through
# napari's Tracks machinery or re-reading the file per frame.
class Spans:
    """Each particle's active output times, for Ragged: first (its first finite position), length (to its
    last), offset (where its values start in the packed arrays)"""

    def __init__(self, first, length, n_time):
        self.first = np.asarray(first, dtype=np.int32)
        self.length = np.asarray(length, dtype=np.int32)
        self.offset = np.concatenate([[0], np.cumsum(self.length, dtype=np.int64)[:-1]])
        self.n_time = int(n_time)
        self.n_values = int(self.length.sum(dtype=np.int64))
        self._at = (None, None)

    @property
    def seeded(self):
        return self.length > 0

    def mask(self, rows: slice) -> np.ndarray:
        """(rows, time) bool: inside each row's span"""
        t = np.arange(self.n_time)
        first, length = self.first[rows, None], self.length[rows, None]
        return (t >= first) & (t < first + length)

    def at(self, t: int):
        """(rows active at output time t, their index in the packed values); the last one kept (each
        frame asks for several variables at the same time)"""
        if self._at[0] != t:
            k = t - self.first
            rows = np.nonzero((k >= 0) & (k < self.length))[0]
            self._at = (t, (rows, self.offset[rows] + k[rows]))
        return self._at[1]

    def index(self, rows, cols):
        """the packed index of each (rows, cols) pair (arrays broadcast together), -1 outside the spans"""
        k = cols - self.first[rows]
        inside = (k >= 0) & (k < self.length[rows])
        return np.where(inside, self.offset[rows] + k, -1)


class Ragged:
    """A (particle, output time) array keeping only each particle's span of active output times (Spans):
    a run with continuous release keeps a small part of its rows' output times. Indexed as the full
    array ([:, t], [row, :], [rows, t], np.ix_, slices of rows or output times), giving NaN outside the
    spans; values: the packed values"""
    ndim = 2

    def __init__(self, spans: Spans, values: np.ndarray):
        self.spans, self.values = spans, values
        self.shape = (len(spans.first), spans.n_time)
        self.size = self.shape[0] * self.shape[1]
        self.dtype = values.dtype

    @property
    def nbytes(self):
        return self.values.nbytes

    def _axis(self, key, n):
        """(index array, whether it was one int)"""
        if isinstance(key, slice):
            return np.arange(*key.indices(n)), False
        if isinstance(key, (int, np.integer)):
            return np.array([key if key >= 0 else key + n]), True
        key = np.asarray(key)
        if key.dtype == bool:
            return np.nonzero(key)[0], False
        return key.astype(np.int64), False

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key, slice(None))
        r_key, c_key = key
        if (isinstance(r_key, slice) and r_key == slice(None) and isinstance(c_key, (int, np.integer))):
            rows, idx = self.spans.at(int(c_key))  # a whole output time: each frame
            out = np.full(self.shape[0], np.nan, dtype=self.dtype)
            out[rows] = self.values[idx]
            return out
        if (isinstance(r_key, slice) and r_key.step in (None, 1) and isinstance(c_key, slice)
                and c_key.step in (None, 1)):
            return self._block(*r_key.indices(self.shape[0])[:2], *c_key.indices(self.shape[1])[:2])
        rows, r_one = self._axis(r_key, self.shape[0])
        cols, c_one = self._axis(c_key, self.shape[1])
        plain = (slice, int, np.integer)
        both_arrays = not isinstance(r_key, plain) and not isinstance(c_key, plain)
        # two arrays broadcast together (pairs, np.ix_), as numpy; else every row with every output time
        R, C = np.broadcast_arrays(rows, cols) if both_arrays else np.broadcast_arrays(rows[:, None], cols[None, :])
        out = np.full(R.shape, np.nan, dtype=self.dtype)
        flat_r, flat_c, flat_out = R.ravel(), C.ravel(), out.reshape(-1)
        step = 8_000_000
        for i in range(0, flat_r.size, step):
            idx = self.spans.index(flat_r[i:i + step], flat_c[i:i + step])
            inside = idx >= 0
            flat_out[i:i + step][inside] = self.values[idx[inside]]
        if not both_arrays:
            if r_one and c_one:
                return out[0, 0]
            if r_one:
                return out[0]
            if c_one:
                return out[:, 0]
        return out

    def _block(self, r0, r1, c0, c1):
        """[r0:r1, c0:c1], copying each particle's part inside it (the concentration maps' column blocks)"""
        r1, c1 = max(r0, r1), max(c0, c1)
        out = np.full((r1 - r0, c1 - c0), np.nan, dtype=self.dtype)
        first = self.spans.first[r0:r1].astype(np.int64)
        a = np.maximum(first, c0)
        b = np.minimum(first + self.spans.length[r0:r1], c1)
        has = np.nonzero(b > a)[0]
        counts = (b - a)[has]
        if len(has):
            within = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
            src = np.repeat(self.spans.offset[r0:r1][has] + a[has] - first[has], counts) + within
            out[np.repeat(has, counts), np.repeat(a[has] - c0, counts) + within] = self.values[src]
        return out

    def __array__(self, dtype=None, copy=None):
        out = self[:, :]
        return out if dtype is None else out.astype(dtype)

    def like(self, values):
        """the same spans, other values"""
        return Ragged(self.spans, values)


def nearest_on_ray(points, origin, direction, tolerance):
    """Index of the point (n, 3) within tolerance (scalar or (n,), same units) of the line through origin
    along direction, the nearest to origin along it when several are; None when none is"""
    v = np.asarray(direction, dtype=float)
    v = v / np.linalg.norm(v)
    d = np.asarray(points, dtype=float) - np.asarray(origin, dtype=float)
    t = d @ v
    near = np.flatnonzero(np.linalg.norm(d - t[:, None] * v, axis=1) <= tolerance)
    return int(near[np.argmin(t[near])]) if near.size else None


def transect_along(xy, cum, px, py):
    """distance along a transect (vertices xy, cumulative distance cum, m) and from it of points px, py;
    NaN beyond its two ends"""
    along = np.full(len(px), np.nan)
    across = np.full(len(px), np.inf)
    past = np.full(len(px), np.inf)
    last = len(xy) - 2
    for k in range(len(xy) - 1):
        a, d = xy[k], xy[k + 1] - xy[k]
        length = np.sqrt(d @ d)
        t = ((px - a[0]) * d[0] + (py - a[1]) * d[1]) / (d @ d)
        tc = np.clip(t, 0.0, 1.0)  # beyond an inner end: the distance to the bend (the band's round corner)
        dist = np.hypot(px - a[0] - tc * d[0], py - a[1] - tc * d[1])
        over = np.abs(t - tc) * length
        # in the corner outside a bend (as close to both segments) the segment it is less far past, at its
        # own distance past the bend: not all at the bend's distance along (a column in the plot)
        better = (((dist < across - 1e-3) | ((dist <= across + 1e-3) & (over < past)))
                  & (t >= 0 if k == 0 else True) & (t <= 1 if k == last else True))
        across[better], past[better] = dist[better], over[better]
        along[better] = cum[k] + t[better] * length
    return along, across


def transect_band_grid(xy, cum, half):
    """(x, y, distance along, area each) of points on a regular grid (at most ~40000) over the band within
    half of a transect, m"""
    lo, hi = xy.min(axis=0) - half, xy.max(axis=0) + half
    # at most ~1M grid points in the box around the band (a narrow band: ~0.1 GB, 1 s)
    step = max(np.sqrt(cum[-1] * 2 * half / 40_000), np.sqrt(np.prod(hi - lo) / 1e6), 50.0)
    px, py = (a.ravel() for a in np.meshgrid(np.arange(lo[0], hi[0], step) + step / 2,
                                              np.arange(lo[1], hi[1], step) + step / 2))
    along, across = transect_along(xy, cum, px, py)
    inside = np.isfinite(along) & (across <= half)
    return px[inside], py[inside], along[inside], np.full(int(inside.sum()), step * step)


def transect_mass(along, depth, weight, x_edges, z_edges):
    """weight (depth, distance) in a transect's cells of points at distance along and depth (m, positive
    down; deeper than the section: in its last layer)"""
    return np.histogram2d(np.clip(depth, 0, z_edges[-1] - 1e-3), along, bins=(z_edges, x_edges), weights=weight)[0]


def transect_volume(x_edges, z_edges, p_along, p_floor, p_area):
    """water volume (depth, distance) of a transect's cells: over the band's points (transect_band_grid) in
    each stretch, the part of the layer above each one's seafloor (none on land)"""
    ix = np.clip(np.searchsorted(x_edges, p_along, side="right") - 1, 0, len(x_edges) - 2)
    return np.array([np.bincount(ix, weights=p_area * np.clip(p_floor - z0, 0.0, z1 - z0), minlength=len(x_edges) - 1)
                     for z0, z1 in zip(z_edges[:-1], z_edges[1:])])


def flat_values(arr) -> np.ndarray:
    """every value of a (particle, output time) array, in one flat array: Ragged's packed ones (the
    others are NaN anyway), else all"""
    return arr.values if isinstance(arr, Ragged) else np.asarray(arr).reshape(-1)


def finite_extent(a, b) -> tuple | None:
    """(a min, a max, b min, b max) over the positions where both are finite (arrays of one shape, or
    Ragged), on CORES threads without copies; None if there are none"""
    from concurrent.futures import ThreadPoolExecutor
    a, b = flat_values(a).reshape(-1), flat_values(b).reshape(-1)
    step = 5_000_000

    def part(i):
        x, y = a[i:i + step], b[i:i + step]
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            return None
        return (np.min(x, where=ok, initial=np.inf), np.max(x, where=ok, initial=-np.inf),
                np.min(y, where=ok, initial=np.inf), np.max(y, where=ok, initial=-np.inf))

    with ThreadPoolExecutor(CORES) as pool:
        parts = [p for p in pool.map(part, range(0, len(a), step)) if p is not None]
    if not parts:
        return None
    return (float(min(p[0] for p in parts)), float(max(p[1] for p in parts)),
            float(min(p[2] for p in parts)), float(max(p[3] for p in parts)))


class FinitePositions:
    """every finite (lon, lat) position, read in parts: all of them at once (and projected, in float64) took
    15 GB on a run of 577 million positions"""

    def __init__(self, lon, lat, step=5_000_000):
        self.lon, self.lat, self.step = flat_values(lon).reshape(-1), flat_values(lat).reshape(-1), step

    def parts(self):
        """(lon, lat) of the finite positions, a part at a time"""
        for i in range(0, len(self.lon), self.step):
            part = self._part(i)
            if part is not None:
                yield part

    def _part(self, i):
        x, y = self.lon[i:i + self.step], self.lat[i:i + self.step]
        seen = np.isfinite(x) & np.isfinite(y)
        return (x[seen], y[seen]) if seen.any() else None

    def map(self, func):
        """func(lon, lat) of each part, on CORES threads, as they come"""
        from concurrent.futures import ThreadPoolExecutor

        def one(i):
            part = self._part(i)
            return None if part is None else func(*part)

        with ThreadPoolExecutor(CORES) as pool:
            yield from (r for r in pool.map(one, range(0, len(self.lon), self.step)) if r is not None)


def first_positions(lon, lat) -> tuple:
    """(seeded, first): which particles have a finite position, and the index of their first"""
    if isinstance(lon, Ragged):
        return lon.spans.seeded, lon.spans.first.astype(np.int64)
    seeded = np.zeros(lon.shape[0], dtype=bool)
    first = np.zeros(lon.shape[0], dtype=np.int64)
    step = max(1, 20_000_000 // max(lon.shape[1], 1))
    for i in range(0, lon.shape[0], step):
        finite = np.isfinite(lon[i:i + step]) & np.isfinite(lat[i:i + step])
        seeded[i:i + step], first[i:i + step] = finite.any(axis=1), np.argmax(finite, axis=1)
    return seeded, first


def row_min_max(arr) -> tuple:
    """(nanmin, nanmax) of each particle's values"""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN (slice|axis)")
        if not isinstance(arr, Ragged):
            return np.nanmin(arr, axis=1), np.nanmax(arr, axis=1)
        lo = np.full(arr.shape[0], np.nan, dtype=arr.dtype)
        hi = lo.copy()
        has = arr.spans.length > 0
        starts = arr.spans.offset[has]
        if len(starts):
            lo[has] = np.fmin.reduceat(arr.values, starts)
            hi[has] = np.fmax.reduceat(arr.values, starts)
        return lo, hi


def load_compact(ds: xr.Dataset, on_progress=None) -> tuple:
    """ds's lon and lat as Ragged, read a block of rows at a time (the full arrays never in memory)"""
    if "lon" in ds.attrs.get("odv_ragged", {}):  # held compact already (Parcels)
        return ds.attrs["odv_ragged"]["lon"], ds.attrs["odv_ragged"]["lat"]
    n_rows, n_time = ds.sizes["trajectory"], ds.sizes["time"]
    chunks = ds["lon"].encoding.get("chunksizes")
    chunk_rows = int(chunks[ds["lon"].dims.index("trajectory")]) if chunks else 4096
    step = max(chunk_rows, chunk_rows * (20_000_000 // max(chunk_rows * n_time, 1)))
    firsts, lengths, lons, lats = [], [], [], []
    par = _read_parallel(ds, ("lon", "lat"), "compact", on_progress=on_progress)
    if par is not None:
        firsts, lengths, lons, lats = ([x] for x in par)
    t = np.arange(n_time)
    for i in range(0, n_rows, step) if par is None else ():
        lon, lat = read(ds, "lon", rows=slice(i, i + step)), read(ds, "lat", rows=slice(i, i + step))
        finite = np.isfinite(lon) & np.isfinite(lat)
        has = finite.any(axis=1)
        first = np.where(has, np.argmax(finite, axis=1), 0)
        last = np.where(has, n_time - 1 - np.argmax(finite[:, ::-1], axis=1), -1)
        inside = (t >= first[:, None]) & (t <= last[:, None])
        firsts.append(first)
        lengths.append(last - first + 1)
        lons.append(lon[inside])
        lats.append(lat[inside])
        if on_progress is not None:
            on_progress(min(i + step, n_rows) / n_rows)
    spans = Spans(np.concatenate(firsts), np.concatenate(lengths), n_time)
    lon = Ragged(spans, np.concatenate(lons).astype(np.float32, copy=False))
    del lons
    lat = Ragged(spans, np.concatenate(lats).astype(np.float32, copy=False))
    return lon, lat


def pack_like(spans: Spans, read_rows) -> np.ndarray:
    """the values of a (particle, output time) variable inside spans, read_rows(slice) giving a block of
    its rows"""
    n_rows = len(spans.first)
    step = max(1, 20_000_000 // max(spans.n_time, 1))
    out = np.empty(spans.n_values, dtype=np.float32)
    for i in range(0, n_rows, step):
        rows = slice(i, min(i + step, n_rows))
        values = np.asarray(read_rows(rows))
        if values.ndim == 1:  # one value per particle
            values = np.broadcast_to(values[:, None], (len(values), spans.n_time))
        packed = values[spans.mask(rows)]
        o0 = spans.offset[rows.start]
        out[o0:o0 + len(packed)] = packed
    return out


def estimate_fill(ds: xr.Dataset, n_samples: int = 8) -> float:
    """about the share of (particle, output time) slots with a particle, from a few output times
    (remembered per file and subset, _memo)"""
    return _memo(ds, f"fill {n_samples}", lambda: _estimate_fill(ds, n_samples))


def _estimate_fill(ds: xr.Dataset, n_samples: int) -> float:
    n_time = ds.sizes["time"]
    ts = np.unique(np.linspace(0, n_time - 1, min(n_samples, n_time)).astype(int))
    blocks = _sample_row_blocks(ds.sizes["trajectory"])
    n_sampled = sum(len(range(*b.indices(ds.sizes["trajectory"]))) for b in blocks)
    active = [sum(np.count_nonzero(np.isfinite(read(ds, "lon", rows=b, times=int(t)))) for b in blocks) for t in ts]
    return float(np.mean(active)) / max(n_sampled, 1)


class PerFrameParticles:
    def __init__(self, ds: xr.Dataset, variables=None, eager_variables=("z", "mass", "specie"),
                 row_mask=None, weights=None, compact=False, on_progress=None):
        """variables: which extra per-(trajectory,time) arrays should be
        AVAILABLE for per-frame slicing (the inspector's variable picker and
        "color particles by variable" control), beyond lon/lat -- but only
        eager_variables (a subset of those, or None for "none") are
        actually loaded into memory up front. The rest stay as names only,
        materialized lazily via ensure_loaded() the first time something
        actually asks for one (see make_selection_state's set_color_by in
        alibi.py).

        mass/specie are in the eager set (not just convenient defaults)
        because --conc-period instantaneous's concentration binning reads
        frames.extra["mass"]/["specie"] unconditionally every frame (no
        "if in frames.extra" guard, unlike the optional z) -- making
        either of those lazy would crash that mode for anyone who never
        happens to pick them in "Color by" first. status has no such
        requirement anywhere in the per-frame path, so it's lazy now too.

        This split exists because loading every (trajectory, time) array a
        file happens to have is a real, visible cost at scale: each such
        array is n_particles * n_timesteps * 4 bytes, and a 90-day/1-hour-
        output/180k-particle run has ~12 of them (~1.6GB each, ~19GB
        total) -- confirmed slow to load in practice. Most runs only ever
        look at a handful of these interactively, so paying for all of
        them upfront was pure waste for the common case; eager_variables
        keeps today's default feel (z/mass/specie/status show up
        instantly) while deferring the rest.

        row_mask: optional (trajectory,) bool array (e.g. from
        bbox_particle_mask) restricting which rows frame() ever reports as
        active -- ANDed into its own finite check, not applied here via
        row-indexing ds itself. ds is read in full (every .values call
        below is a single contiguous pass over the whole file), on
        purpose: indexing ds down to a scattered subset of rows BEFORE
        reading would make every one of those reads scattered instead of
        contiguous (confirmed minutes-slower on a real run -- see
        bbox_particle_mask's own docstring). Paying to read (and then
        ignore) out-of-mask rows is a bounded, predictable cost; a
        scattered read is not.
        """
        # compact: each particle's active output times only (Ragged), for a run with continuous release
        self.lon, self.lat = (load_compact(ds, on_progress) if compact
                              else (read(ds, "lon"), read(ds, "lat")))
        self.time = ds["time"].values
        self._ds = ds
        # optional (trajectory,) factor on every particle's "mass" (e.g. river runoff per element)
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float32)
        self._available = (set(variables) if variables is not None else set()) | {"mass", "specie", "z"}
        eager = set(eager_variables or ()) & self._available
        self.extra = {var: self._values(var) for var in eager}
        self.n_time = self.lon.shape[1]
        self.row_mask = row_mask
        self.streamed = None  # load_or_stream's variable read from the file at each frame
        self._blocks = {}  # var: (t0, t1, values) of _at_time
        self._ahead = {}  # var: (t0, t1, thread, {"values"}) the next block, read in the background
        self._loading, self._load_lock = set(), threading.Lock()  # load_in_background
        self._last_t = {}  # var: the output time _at_time gave last (playing forwards or backwards)

    def ensure_loaded(self, var: str) -> bool:
        """Materialize `var` into self.extra now, if it's an available
        variable not already loaded. Idempotent -- cheap to call on every
        pick, not just the first. Returns whether `var` is now loaded
        (False if it was never a valid/available variable to begin with)."""
        if var in self.extra:
            return True
        if var in self._available:
            self.extra[var] = self._values(var)
            return True
        return False

    def load_or_stream(self, var: str) -> bool:
        """load_if_fits, else frame() reads var from the file at each output time (stream(None): no
        more). Whether var is available"""
        if var not in self._available:
            return False
        if not self.load_if_fits(var):
            self.streamed = var
        return True

    def value_range(self, var: str) -> tuple:
        """(nanmin, nanmax) of var over every particle and time; from the file in blocks of rows when
        it is not loaded"""
        if var in self.extra:
            blocks = [flat_values(self.extra[var])[None]]
        else:
            step = max(1, 20_000_000 // self.lon.shape[1])
            blocks = (self._values(var, rows=slice(i, i + step)) for i in range(0, self.lon.shape[0], step))
        lo, hi = np.inf, -np.inf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks
            for arr in blocks:
                if arr.ndim == 2 and arr.strides[1] == 0:  # one value per particle, broadcast over time
                    arr = arr[:, 0]
                lo, hi = np.nanmin([lo, np.nanmin(arr)]), np.nanmax([hi, np.nanmax(arr)])
        return float(lo), float(hi)

    def mass_by_specie(self, n_species: int, removed=(), progress=None) -> dict:
        """{"mass": the weight summed over the particles of each specie at each output time,
        (n_species, n_times)} (none with n_species 0) and each of `removed` (e.g. mass_degraded) summed
        over all particles, (n_times,); from the file in blocks of rows. progress(fraction) after each block"""
        n_rows, n_t = self.lon.shape
        weight_var, factor, _ = particle_weight(self._ds)
        factor = factor if weight_var == "mass" else 1.0  # removed mass of a thinned subset, as its mass
        out = {"mass": np.zeros((n_species, n_t))} if n_species else {}
        out.update({v: np.zeros(n_t) for v in removed})
        step = max(1, 20_000_000 // n_t)
        for i in range(0, n_rows, step):
            rows = slice(i, i + step)
            if n_species:
                mass, specie = self._values("mass", rows=rows), self._values("specie", rows=rows)
                ok = np.isfinite(mass) & (specie >= 0) & (specie < n_species)
                index = specie[ok].astype(np.int64) * n_t + np.broadcast_to(np.arange(n_t), mass.shape)[ok]
                out["mass"] += np.bincount(index, weights=mass[ok], minlength=n_species * n_t).reshape(n_species, n_t)
            for v in removed:
                out[v] += np.nansum(self._values(v, rows=rows), axis=0) * factor
            if progress is not None:
                progress(min(i + step, n_rows) / n_rows)
        return out

    def load_if_fits(self, var: str) -> bool:
        """ensure_loaded, only when var for every particle and time fits in 40 % of the free memory (room
        left for the rest of the viewer)"""
        if var in self.extra:
            return True
        free = memory_available_bytes()
        if free and 4 * self.n_slots > 0.4 * free:
            return False
        return self.ensure_loaded(var)

    def load_in_background(self, var: str) -> bool:
        """load_if_fits on a thread, one variable at a time, so the window stays responsive; whether var is
        loaded already"""
        if var in self.extra:
            return True
        free = memory_available_bytes()
        if var not in self._available or var in self._loading or (free and 4 * self.n_slots > 0.4 * free):
            return False
        self._loading.add(var)

        def work():
            try:
                with self._load_lock:
                    self.extra[var] = self._values(var)
            finally:
                self._loading.discard(var)
        threading.Thread(target=work, daemon=True).start()
        return False

    @property
    def n_slots(self) -> int:
        """the values one variable holds in memory: every particle and output time, or compact its spans"""
        return self.lon.spans.n_values if isinstance(self.lon, Ragged) else self.lon.size

    def values_at(self, var: str, t: int, rows, wait: bool = True) -> np.ndarray:
        """var at output time t for rows: from memory (loaded first when it fits), else that output time
        read from the file (a large run, where var for every particle and time does not fit); wait=False:
        from the file until load_in_background has it"""
        if not wait and not self.load_in_background(var):
            return self._at_time(var, t)[rows]
        if self.load_if_fits(var):
            return np.asarray(self.extra[var][rows, t])
        return self._at_time(var, t)[rows]

    def _at_time(self, var: str, t: int) -> np.ndarray:
        """var at output time t for every particle, read from the file a block of output times at a
        time and kept: the file's own time chunk (in a chunked, compressed file one output time costs
        as much as its whole chunk: 0.5-1 s on a 345600-particle run, then ~6 ms from the block)"""
        block = self._blocks.get(var)
        if block is None or not block[0] <= t < block[1]:
            t0, t1 = self._block_range(t)
            values = None
            ahead = self._ahead.pop(var, None)
            if ahead is not None and ahead[0] == t0:  # read in the background: waits for the rest
                ahead[2].join()
                values = ahead[3].get("values")
            if values is None:
                values = np.asarray(self._values(var, slice(t0, t1)))
            self._blocks[var] = block = (t0, t1, values)
        self._read_ahead(var, block, t)
        return block[2][:, t - block[0]]

    def _block_range(self, t: int) -> tuple:
        """(t0, t1) of the block of output times holding t: the file's time chunk, at most ~0.5 GB"""
        chunks = self._ds["lon"].encoding.get("chunksizes")
        step = int(chunks[self._ds["lon"].dims.index("time")]) if chunks else 64
        step = max(1, min(step, 500_000_000 // (4 * self.lon.shape[0])))
        t0 = t // step * step
        return t0, min(t0 + step, self.n_time)

    def _read_ahead(self, var: str, block: tuple, t: int):
        """the next block of var (the previous one when playing backwards) read on a thread, so playback
        does not stop at the block's end"""
        backwards = t < self._last_t.get(var, t)
        self._last_t[var] = t
        if backwards and block[0] == 0 or not backwards and block[1] >= self.n_time:
            return
        t0, t1 = self._block_range(block[0] - 1 if backwards else block[1])
        if var in self._ahead and self._ahead[var][0] == t0:
            return
        box = {}

        def read():
            try:
                box["values"] = np.asarray(self._values(var, slice(t0, t1)))
            except Exception as err:  # read again when needed, in the main thread
                box["error"] = err

        thread = threading.Thread(target=read, daemon=True)
        self._ahead[var] = (t0, t1, thread, box)
        thread.start()

    def release(self, var: str):
        """var's blocks of _at_time let go (memory)"""
        self._blocks.pop(var, None)
        self._ahead.pop(var, None)

    def row_values(self, var: str, rows) -> np.ndarray:
        """var for some rows only (sorted), from memory if loaded, else from the file: the shift-click
        ranking on a large file, where loading var for every row does not fit in memory"""
        if var in self.extra:
            return np.asarray(self.extra[var][np.asarray(rows)])
        ds = self._ds.isel(trajectory=np.asarray(rows))
        if var == "mass":
            weight_var, factor, _ = particle_weight(self._ds)
            if weight_var is None:
                return np.where(np.isfinite(self.lon[rows]), np.float32(factor), np.float32(np.nan))
            values = ds[weight_var].values
            values = values if factor == 1.0 else values * factor
            return values if self.weights is None else values * self.weights[rows, None]
        if var in ds.variables and ds[var].dims == ("trajectory",):
            return np.repeat(ds[var].values.astype(np.float32)[:, None], self.lon.shape[1], axis=1)
        if var in ds.variables:
            return ds[var].values
        return np.where(np.isfinite(self.lon[rows]), np.float32(0), np.float32(np.nan))

    def _values(self, var: str, t: int = None, rows: slice = slice(None)) -> np.ndarray:
        """ds[var], or for a file without it: mass = particle_weight, specie
        and z = 0 (NaN where the particle is not active); with t (an index or a slice) at those output
        times only, with rows for those rows only"""
        if isinstance(self.lon, Ragged) and t is None and rows == slice(None):
            return self._packed(var)
        ds = self._ds.isel(trajectory=rows) if rows != slice(None) else self._ds
        ds, lon = (ds, self.lon[rows]) if t is None else (ds.isel(time=t), self.lon[rows, t])
        weights = None if self.weights is None else self.weights[rows]
        one_time = t is not None and not isinstance(t, slice)
        if var == "mass":
            weight_var, factor, _ = particle_weight(self._ds)
            if weight_var is not None:
                values = read(self._ds, weight_var, rows, slice(None) if t is None else t)
                values = values if factor == 1.0 else values * factor
            else:
                values = np.where(np.isfinite(lon), np.float32(factor), np.float32(np.nan))
            if weights is None:
                return values
            return values * (weights if one_time else weights[:, None])
        if var in ds.variables and ds[var].dims == ("trajectory",):
            # one value per particle: a read-only (trajectory, time) view, no copy
            values = read(self._ds, var, rows).astype(np.float32)
            return values if one_time else np.broadcast_to(values[:, None], lon.shape)
        if var in ds.variables:
            return read(self._ds, var, rows, slice(None) if t is None else t)
        return np.where(np.isfinite(lon), np.float32(0), np.float32(np.nan))

    def _packed(self, var: str) -> Ragged:
        """_values of every particle and output time, compact: read a block of rows at a time"""
        spans = self.lon.spans

        def packed(name):
            if name in self._ds.attrs.get("odv_ragged", {}):
                return self._ds.attrs["odv_ragged"][name].values
            values = _read_parallel(self._ds, (name,), "pack", spans=spans)
            return values if values is not None else pack_like(spans, lambda r: read(self._ds, name, rows=r))

        if var == "mass":
            weight_var, factor, _ = particle_weight(self._ds)
            if weight_var is None:
                values = np.where(np.isfinite(self.lon.values), np.float32(factor), np.float32(np.nan))
            else:
                values = packed(weight_var)
                values = values if factor == 1.0 else values * np.float32(factor)
            if self.weights is not None:
                values = values * np.repeat(self.weights, spans.length)
            return self.lon.like(values.astype(np.float32, copy=False))
        if var in self._ds.variables and self._ds[var].dims == ("trajectory", "time"):
            return self.lon.like(packed(var))
        if var in self._ds.variables:
            return self.lon.like(pack_like(spans, lambda r: read(self._ds, var, rows=r)))
        return self.lon.like(np.where(np.isfinite(self.lon.values), np.float32(0), np.float32(np.nan)))

    def _frame_compact(self, t_index: int) -> dict:
        """frame() for compact positions: the particles active then looked up once, for every variable"""
        rows, idx = self.lon.spans.at(t_index)
        lon_t, lat_t = self.lon.values[idx], self.lat.values[idx]
        finite = np.isfinite(lon_t) & np.isfinite(lat_t)
        if self.row_mask is not None:
            finite &= self.row_mask[rows]
        rows, idx = rows[finite], idx[finite]
        out = {"rows": rows, "lat": lat_t[finite], "lon": lon_t[finite]}

        def at(arr):
            return arr.values[idx] if isinstance(arr, Ragged) and arr.spans is self.lon.spans else arr[rows, t_index]
        if hasattr(self, "row_disp"):
            out["row_disp"], out["col_disp"] = at(self.row_disp), at(self.col_disp)
        for var, arr in self.extra.items():
            out[var] = at(arr)
        if self.streamed is not None and self.streamed not in self.extra:
            out[self.streamed] = self._at_time(self.streamed, t_index)[rows]
        return out

    def frame(self, t_index: int) -> dict:
        """rows (global trajectory index) + lat/lon/extras for particles active at t_index."""
        if isinstance(self.lon, Ragged):
            return self._frame_compact(t_index)
        lon_t = self.lon[:, t_index]
        lat_t = self.lat[:, t_index]
        finite = np.isfinite(lon_t) & np.isfinite(lat_t)
        if self.row_mask is not None:
            finite &= self.row_mask
        rows = np.nonzero(finite)[0]
        out = {"rows": rows, "lat": lat_t[finite], "lon": lon_t[finite]}
        # row_disp/col_disp: precomputed display-projection coordinates
        # (same (n_particles, n_time) shape as lon/lat), attached directly
        # onto this instance by the caller (alibi.main(), via
        # to_display_xy(self.lon, self.lat, projection)) AFTER construction
        # -- not every caller sets these, so this class stays fully
        # projection-agnostic (no import of/reference to anything display-
        # related). Sliced the identical way lon/lat are above, so a
        # per-frame caller never needs to re-run the (comparatively
        # expensive, for a projected CRS) forward transform itself.
        if hasattr(self, "row_disp"):
            out["row_disp"] = self.row_disp[rows, t_index]
            out["col_disp"] = self.col_disp[rows, t_index]
        for var, arr in self.extra.items():
            out[var] = arr[rows, t_index]
        if self.streamed is not None and self.streamed not in self.extra:
            out[self.streamed] = self._at_time(self.streamed, t_index)[rows]
        return out


def discover_timeseries_vars(ds: xr.Dataset) -> list:
    """Variable names with dims exactly (trajectory, time) -- i.e. genuinely
    one value per particle per timestep, plottable the same way lon/lat/z/
    mass/etc already are. Excludes scalars (nspecies, num_lmm, ...) and
    variables with other dims (transfer_rates: specie_0 x specie_1).
    Numeric variables with one value per particle (dims (trajectory,), e.g.
    LADIM's farmid) are listed too, after those, held constant over time."""
    return [
        name for name, var in ds.variables.items()
        if set(var.dims) == {"trajectory", "time"}
    ] + [
        name for name, var in ds.variables.items()
        if var.dims == ("trajectory",) and name != "trajectory" and var.dtype.kind in "iuf"
    ]


def particle_timeseries(ds: xr.Dataset, row: int, variables=None) -> dict:
    """Full time-vs-variable arrays for one particle (one trajectory row), NaNs dropped.

    Stitched/classic format guarantees exactly one row per real particle, so
    this is a direct isel -- no searching or joining across files needed.
    variables defaults to TIMESERIES_VARS; pass discover_timeseries_vars(ds)
    (or any subset) to fetch a different/larger set, e.g. for a user-driven
    variable picker.
    """
    variables = variables if variables is not None else TIMESERIES_VARS
    lon = ds["lon"].isel(trajectory=row).values
    finite = np.isfinite(lon)
    out = {"time": ds["time"].values[finite]}
    for var in variables:
        if var in ds.variables and ds[var].dims == ("trajectory",):
            out[var] = np.full(int(finite.sum()), ds[var].values[row], dtype=np.float32)
        elif var in ds.variables:
            out[var] = ds[var].isel(trajectory=row).values[finite]
    return out


def particle_timeseries_mixed(ds: xr.Dataset, frames, row: int, variables) -> dict:
    """particle_timeseries, but lon/lat and the variables frames already holds come from memory:
    only the others are read from the file (a row read decompresses many chunks, slow over NFS)"""
    lon = frames.lon[row, :]
    finite = np.isfinite(lon) & np.isfinite(frames.lat[row, :])
    out = {"time": frames.time[finite], "lon": lon[finite], "lat": frames.lat[row, :][finite]}
    for var in variables:
        if var in out:
            continue
        if var in frames.extra:
            out[var] = np.asarray(frames.extra[var][row, :])[finite]
        elif var in ds.variables and ds[var].dims == ("trajectory",):
            out[var] = np.full(int(finite.sum()), ds[var].values[row], dtype=np.float32)
        elif var in ds.variables:
            out[var] = ds[var].isel(trajectory=row).values[finite]
    return out


def particle_timeseries_from_frames(frames, row: int) -> dict:
    """Same shape/convention as particle_timeseries (time + per-variable
    arrays for one particle, NaNs dropped), but built entirely from
    PerFrameParticles' already-in-memory arrays (frames.lon/frames.lat/
    frames.extra[...]) instead of a fresh per-variable disk read.

    Deliberately only includes whichever variables happen to already be
    loaded in frames.extra (not every variable discover_timeseries_vars
    found) -- for building MANY particles' timeseries at once (the
    cell-ranking group overlay), where calling particle_timeseries once
    per particle would mean one fresh single-row disk read PER VARIABLE
    PER PARTICLE (confirmed cost: up to ~240 separate reads for a 20-
    particle group across ~12 variables, enough on its own to trip the
    OS's "not responding" watchdog). Reading nothing here is free --
    everything's already in memory -- at the cost of only showing
    whichever variables happen to be loaded (z/mass/specie by default,
    plus anything picked via "Color by" so far).

    For a SINGLE particle (e.g. drilling into one ranked entry), prefer
    particle_timeseries(ds, row, variables=available_vars) instead -- one
    row's worth of per-variable reads is cheap on its own, and that gets
    every available variable, not just the already-loaded subset.
    """
    lon = frames.lon[row, :]
    lat = frames.lat[row, :]
    finite = np.isfinite(lon) & np.isfinite(lat)
    out = {"time": frames.time[finite], "lon": lon[finite], "lat": lat[finite]}
    for var, arr in frames.extra.items():
        out[var] = arr[row, :][finite]
    return out


# Same value as skip_readers.NORKYST_GRID, duplicated as a plain constant
# rather than imported: skip_readers.py unconditionally imports the full
# opendrift package at module level (for reader_ROMS_native etc.), which
# pulls in heavy deps (e.g. copernicusmarine) this viewer's own lightweight
# env deliberately doesn't install -- importing skip_readers just for one
# path string would defeat the point of keeping this project's deps separate
# from skip's. If this path ever changes, update both places.
NORKYST_GRID = _cfg("NORKYST_GRID")


# met.no's Norkyst v3 aggregate: the same 2747 x 1148 rho grid, with lat/lon/h but no mask_rho
# (land: where the surface temperature is masked, identical to mask_rho) and no u/v points.
NORKYST_THREDDS_URL = _cfg("NORKYST_THREDDS_URL")
GRID_CACHE_DIR = _cfg("GRID_CACHE_DIR")
_GRID_DOWNLOAD_LOCK = threading.Lock()


MESSAGE = print  # progress messages (the viewer sends them to its log)
_REUSED = set()  # cached grid paths already announced
THREDDS_RETRY_WAITS_S = _cfg("THREDDS_RETRY_WAITS_S")  # before each try; a sleeping server often answers the 2nd or 3rd


def offline(err) -> bool:
    """whether err says this machine is offline (no name lookup), not that a server did not answer"""
    import socket
    import urllib.error
    reason = err.reason if isinstance(err, urllib.error.URLError) else err
    return isinstance(reason, socket.gaierror)


def _cached_download(name, url, build, timeout_s=300):
    """Path of GRID_CACHE_DIR/name, written first by build(url) -> xr.Dataset when not there.
    A THREDDS server can need waking up: each try first pings the dataset's .das (small), then
    reads. SystemExit with what to do instead when every try fails."""
    import urllib.request
    path = os.path.join(GRID_CACHE_DIR, name)
    with _GRID_DOWNLOAD_LOCK:
        if os.path.exists(path):
            if path not in _REUSED:
                _REUSED.add(path)
                MESSAGE(f"{name}: using the copy downloaded before, {path}")
            return path
        MESSAGE(f"Downloading {name} from {url} (once, to {GRID_CACHE_DIR})")
        os.makedirs(GRID_CACHE_DIR, exist_ok=True)
        error = None
        for attempt, wait in enumerate(THREDDS_RETRY_WAITS_S, 1):
            if wait:
                MESSAGE(f"  {name}: THREDDS did not answer ({error}); try {attempt} of "
                        f"{len(THREDDS_RETRY_WAITS_S)} in {wait} s")
                time.sleep(wait)
            try:
                with urllib.request.urlopen(url + ".das", timeout=30) as response:
                    response.read()
                grid = _run_with_timeout(lambda: build(url), timeout_s)
            except Exception as err:
                error = f"{type(err).__name__}: {err}"[:200]
                if offline(err):  # no use waiting for the next try
                    break
                continue
            grid.to_netcdf(path + ".tmp", encoding={v: {"zlib": True} for v in grid.data_vars})
            os.replace(path + ".tmp", path)
            MESSAGE(f"  {name}: saved to {path}")
            return path
    raise SystemExit(f"{name}: no local grid file and THREDDS ({url}) did not answer after "
                     f"{attempt} {'try' if attempt == 1 else 'tries'} ({error}). Try again later, or set the local grid "
                     "file in the config ([grids], see config/example.toml), or use another grid/land "
                     "(--grid auto, --land gshhg).")


def _norkyst_grid_from_thredds(url):
    import netCDF4
    with netCDF4.Dataset(url) as d:
        lat = np.asarray(d["lat"][:], dtype=np.float64)
        lon = np.asarray(d["lon"][:], dtype=np.float64)
        h = np.asarray(d["h"][:], dtype=np.float64)
        sea = ~np.ma.getmaskarray(d["temperature"][0, 0])
        x = np.asarray(d["X"][:], dtype=np.float64)
        y = np.asarray(d["Y"][:], dtype=np.float64)
    x, y = x - x[0], y - y[0]  # the local grid file's convention: 0 at the first rho point
    mask = sea.astype(np.float64)
    # ROMS angle: from east to the xi axis
    dlon = np.diff(lon, axis=1) * np.cos(np.radians(0.5 * (lat[:, 1:] + lat[:, :-1])))
    angle = np.arctan2(np.diff(lat, axis=1), dlon)
    angle = np.concatenate([angle, angle[:, -1:]], axis=1)
    rho, u, v = ("eta_rho", "xi_rho"), ("eta_u", "xi_u"), ("eta_v", "xi_v")
    return xr.Dataset({
        "lat_rho": (rho, lat), "lon_rho": (rho, lon), "mask_rho": (rho, mask), "h": (rho, h), "angle": (rho, angle),
        "lat_u": (u, 0.5 * (lat[:, 1:] + lat[:, :-1])), "lon_u": (u, 0.5 * (lon[:, 1:] + lon[:, :-1])),
        "mask_u": (u, mask[:, 1:] * mask[:, :-1]),
        "lat_v": (v, 0.5 * (lat[1:] + lat[:-1])), "lon_v": (v, 0.5 * (lon[1:] + lon[:-1])),
        "mask_v": (v, mask[1:] * mask[:-1]),
    }, coords={  # projected metres: _norkyst_pixel_area takes the cell size from these
        "xi_rho": ("xi_rho", x), "eta_rho": ("eta_rho", y),
        "xi_u": ("xi_u", 0.5 * (x[1:] + x[:-1])), "eta_u": ("eta_u", y),
        "xi_v": ("xi_v", x), "eta_v": ("eta_v", 0.5 * (y[1:] + y[:-1])),
    }, attrs={"source": url, "comment": "mask_rho: where the surface temperature is defined; u/v points "
                                        "and angle derived from the rho points"})


# Norkyst v3's polar-stereographic projection (as skip's conc_map_havtrykk.NORKYST_PROJ4)
NORKYST_PROJ4 = "+proj=stere +ellps=WGS84 +lat_0=90.0 +lat_ts=60.0 +x_0=3369600 +y_0=1844800 +lon_0=70"
# TOPAZ5's, from its 'stereographic' grid_mapping; its x/y are in units of 100 km
TOPAZ5_PROJ4 = "+proj=stere +lon_0=-45 +lat_0=90 +k=1 +R=6378273 +no_defs"


NORKYST_GRID_VARS = ("lat_rho", "lon_rho", "mask_rho", "h", "angle", "lat_u", "lon_u", "mask_u",
                     "lat_v", "lon_v", "mask_v")  # what the viewer reads from the grid


def _local_grid_copy(source: str, name: str, variables=None) -> str:
    """A copy of grid file `source` (only `variables` when given) in GRID_CACHE_DIR, made once and again when
    the source changes: on a slow shared disk reading a grid took tens of seconds at every start. The source
    itself when the copy can't be written."""
    st = os.stat(source)
    key = hashlib.sha1(f"{os.path.realpath(source)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:12]
    path = os.path.join(GRID_CACHE_DIR, f"{name}_{key}.nc")
    with _GRID_DOWNLOAD_LOCK:
        if os.path.exists(path):
            return path
        try:
            os.makedirs(GRID_CACHE_DIR, exist_ok=True)
            MESSAGE(f"Copying the grid {source} to {path} (once)")
            with xr.open_dataset(source) as grid:
                sub = (grid if variables is None else grid[[v for v in variables if v in grid.variables]]).load()
            sub.encoding = {}  # e.g. not an unlimited dimension of a variable left out
            tmp = path + f".tmp{os.getpid()}"
            sub.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 1} for v in sub.data_vars})
            os.replace(tmp, path)
            return path
        except OSError as err:
            MESSAGE(f"{name}: no local copy ({err}), reading {source}")
            return source


def _norkyst_grid_path() -> str:
    """NORKYST_GRID (through a local copy of the variables the viewer uses), or when it isn't there a copy
    of the grid from met.no's THREDDS"""
    if NORKYST_GRID and os.path.exists(NORKYST_GRID):
        return _local_grid_copy(NORKYST_GRID, "norkyst_grid", NORKYST_GRID_VARS)
    return _cached_download("norkyst_v3_grid_thredds_v2.nc", NORKYST_THREDDS_URL, _norkyst_grid_from_thredds)


# Same path convention as skip_2023.py's own `datafolder + "/SCRUB_W_OPEN_..."`
# -- duplicated as a plain constant for the same reason as NORKYST_GRID above
# (skip_2023.py itself isn't importable without pulling in opendrift's full
# dependency set).
STEAM_FILE = _cfg("STEAM_FILE")


def load_steam_emission_raster(bounds, t_start, t_end, path=None):
    """Sum of STEAM's own SCRUB_W_OPEN emission field over [t_start, t_end),
    cropped to `bounds` -- a reference layer showing the actual emission
    SOURCE data (not the simulated/binned RESULT). Defaults to the raw
    0.1deg global file (1800x3600, daily, 2023 only), but `path` also
    accepts a regridded/land-corrected output from skip/steam_regrid.py --
    same (time, latitude, longitude) SCRUB_W_OPEN variable convention,
    just a finer grid over a smaller region, so this function needs no
    changes to read one.

    Indexed with .isel() on plain INTEGER slices for every axis (lat/lon/
    time all converted to index ranges first, via cheap label-only lookups
    on the small 1D coordinate arrays -- no data read yet), not .sel()
    with a label-based time slice -- confirmed directly against this file
    (~9.5GB, 365 daily global 0.1deg float32 frames, NOT chunked) that the
    two are NOT equivalent in cost despite selecting the identical region:
    .sel()'s time-label slicing took ~22s (apparently decomposing into one
    per-timestep netCDF4 access internally, ~0.25s x ~90 days), while a
    single combined .isel() integer-slice across all three axes at once
    took ~0.2s for the same data. Never call this with bounds=None (the
    whole point of cropping) -- there is deliberately no "global" fallback.

    Returns (values, lat, lon): values is (ny, nx) float32, summed over
    time, with exact-zero cells set to NaN (so they render transparent,
    not as a solid "zero" color, consistent with how land/no-data areas
    look everywhere else in this viewer); lat/lon are the native 1D
    coordinate arrays for the cropped region, in their own file order
    (lat descending, lon ascending) -- the caller derives its own
    translate/scale from lat[0]/lon[0]/lat[1]-lat[0]/lon[1]-lon[0] rather
    than assuming either array's direction.
    """
    lat_min, lat_max, lon_min, lon_max = bounds
    path = path or STEAM_FILE
    if not path:
        raise FileNotFoundError("no STEAM file: give --steam-file or set data.steam_file in the config")
    with xr.open_dataset(path) as ds:
        da = ds["SCRUB_W_OPEN"]
        lat_idx = np.nonzero((da.latitude.values >= lat_min) & (da.latitude.values <= lat_max))[0]
        lon_idx = np.nonzero((da.longitude.values >= lon_min) & (da.longitude.values <= lon_max))[0]
        t_idx = np.nonzero((da.time.values >= np.datetime64(t_start)) & (da.time.values < np.datetime64(t_end)))[0]
        if len(lat_idx) == 0 or len(lon_idx) == 0:
            raise SystemExit(f"load_steam_emission_raster: bounds {bounds} do not overlap STEAM's grid")
        if len(t_idx) == 0:
            raise SystemExit(f"load_steam_emission_raster: [{t_start}, {t_end}) selects no STEAM timesteps")
        sub = da.isel(
            latitude=slice(lat_idx.min(), lat_idx.max() + 1),
            longitude=slice(lon_idx.min(), lon_idx.max() + 1),
            time=slice(t_idx.min(), t_idx.max() + 1),
        )
        values = sub.sum(dim="time").values.astype(np.float32)
        lat = sub["latitude"].values.astype(np.float64)
        lon = sub["longitude"].values.astype(np.float64)
    values[values == 0] = np.nan
    return values, lat, lon


_NATIVE_GRID: list = [None]  # Norkyst's lon_rho, lat_rho, mask_rho, h


def _native_grid() -> tuple:
    """Norkyst's lon_rho, lat_rho, mask_rho, h, read once: the 3D view's detail button crops them again
    and again"""
    if _NATIVE_GRID[0] is None:
        with xr.open_dataset(_norkyst_grid_path()) as grid_ds:
            _NATIVE_GRID[0] = (grid_ds["lon_rho"].values, grid_ds["lat_rho"].values,
                               grid_ds["mask_rho"].values, grid_ds["h"].values)
    return _NATIVE_GRID[0]


def _crop_native_grid(bounds: tuple = None, margin_deg: float = 0.0, edge_crop_cells: int = 0) -> tuple:
    """Load Norkyst's native rho-grid (lon/lat/mask/bathymetry) and crop to
    an index-space sub-rectangle covering `bounds` (+ margin_deg), shared by
    build_land_mesh and build_concentration_mesh_geometry so both triangulate
    the exact same cells -- a mesh needs contiguous (i,j) connectivity, so
    this crops by index range (smallest rectangle of rows/cols overlapping
    bounds), not by scattered per-point distance.

    edge_crop_cells: treat this many cells along ALL FOUR sides of the
    FULL native grid's true boundary as land (mask_native=0), before any
    `bounds`-based sub-rectangle crop -- same fix, same rationale as skip's
    conc_map_havtrykk.py --edge-crop-cells: particles pile up by orders of
    magnitude right at Norkyst's real domain edge (confirmed on a real
    90-day run), most likely because OpenDrift's own coastline/ocean-
    snapping logic traps them there once land_binary_mask becomes
    unavailable just past it -- not a real physical accumulation. Applied
    on the FULL grid (not the bounds-cropped one), so it always refers to
    Norkyst's true edge regardless of what sub-region a caller asks for,
    matching skip's own version. Only affects build_concentration_mesh_*
    callers -- build_land_mesh deliberately does NOT pass this through,
    since the actual coastline there is real and shouldn't be hidden.

    Returns (lat_sub, lon_sub, mask_sub, h_sub, i0, i1, j0, j1, edge_cropped_sub)
    -- i0:i1, j0:j1 is the crop applied to the full native grid, in case a
    caller needs to index yet another native-grid array consistently.
    edge_cropped_sub ((same shape as mask_sub,) bool): True where this cell
    was forced to "land" purely by edge_crop_cells, not by Norkyst's own
    real mask_rho -- lets a caller treat these as neither real land nor
    real sea (e.g. --show-total-mass-land should show nothing there, not
    count them as "leaked" mass; see alibi.py).
    """
    lon_native, lat_native, mask_native, h_native = _native_grid()
    mask_native = mask_native.copy()  # 1=water, 0=land

    edge_cropped_native = np.zeros(mask_native.shape, dtype=bool)
    if edge_crop_cells > 0:
        was_water = mask_native > 0.5
        mask_native[:edge_crop_cells, :] = 0
        mask_native[-edge_crop_cells:, :] = 0
        mask_native[:, :edge_crop_cells] = 0
        mask_native[:, -edge_crop_cells:] = 0
        edge_cropped_native = was_water & (mask_native < 0.5)

    if bounds is not None:
        lat_min, lat_max, lon_min, lon_max = bounds
        lat_min -= margin_deg
        lat_max += margin_deg
        lon_min -= margin_deg
        lon_max += margin_deg
        keep = (
            (lat_native >= lat_min) & (lat_native <= lat_max)
            & (lon_native >= lon_min) & (lon_native <= lon_max)
        )
        if not keep.any():
            raise SystemExit(
                f"_crop_native_grid: bounds {bounds} do not overlap the Norkyst grid "
                f"(lat[{lat_native.min():.2f},{lat_native.max():.2f}] "
                f"lon[{lon_native.min():.2f},{lon_native.max():.2f}])"
            )
        rows = np.nonzero(keep.any(axis=1))[0]
        cols = np.nonzero(keep.any(axis=0))[0]
        # +/-1 cell so the mesh extends slightly past the exact bounds,
        # same spirit as the old raster version's edge padding -- avoids a
        # visible gap right at the viewport edge.
        i0, i1 = max(rows.min() - 1, 0), min(rows.max() + 2, lat_native.shape[0])
        j0, j1 = max(cols.min() - 1, 0), min(cols.max() + 2, lat_native.shape[1])
    else:
        i0, i1 = 0, lat_native.shape[0]
        j0, j1 = 0, lat_native.shape[1]

    lat_sub = lat_native[i0:i1, j0:j1]
    lon_sub = lon_native[i0:i1, j0:j1]
    mask_sub = mask_native[i0:i1, j0:j1]
    h_sub = h_native[i0:i1, j0:j1]
    edge_cropped_sub = edge_cropped_native[i0:i1, j0:j1]
    return lat_sub, lon_sub, mask_sub, h_sub, i0, i1, j0, j1, edge_cropped_sub


def _quad_mesh_geometry(lat_sub: np.ndarray, lon_sub: np.ndarray) -> tuple:
    """Psi-corner-derived, flat-shaded (per-cell unshared-vertex) quad mesh
    geometry for one native-grid sub-rectangle -- shared by build_land_mesh
    (value=land/water) and build_concentration_mesh_geometry
    (value=concentration), so both use IDENTICAL cell footprints and there is
    no risk of the two meshes drifting apart under separate maintenance.

    Returns (vertices, faces, n_quads, interior_shape): vertices is
    (4*n_quads, 2) float64 (lat, lon) in plain degrees; faces is (2*n_quads, 3)
    int32 triangle vertex indices (2 triangles per quad); interior_shape is
    the (ny-2, nx-2) shape of the interior cells this produced a quad for
    (see body for why the outermost ring is dropped) -- callers index their
    own per-cell arrays (e.g. mask_sub[1:-1, 1:-1]) with this same shape to
    build per-quad values aligned with these vertices/faces.
    """
    # mask_rho[i,j] (or any other rho-point field) describes the cell
    # CENTERED at rho-point (i,j); its true boundary sits at the midpoints
    # to its neighbours (ROMS "psi"/corner points), not at the neighbouring
    # rho-points themselves -- spanning directly from rho-point (i,j) to
    # rho-point (i+1,j+1) instead offsets the quad by about half a cell from
    # the cell it's meant to represent (same family of bug as the STEAM grid
    # half-cell registration issue found earlier in this project). This grid
    # file has mask_psi but not lon_psi/lat_psi directly, so derive true
    # corner positions via bilinear averaging of the 4 surrounding rho-points
    # (standard ROMS Arakawa C-grid staggering), then build each INTERIOR
    # cell's quad from its own 4 corners -- cell (i,j)'s corners are
    # psi[i-1,j-1], psi[i-1,j], psi[i,j-1], psi[i,j]. Edge cells (i or j at
    # the subgrid boundary) don't have all 4 corners derivable without
    # extrapolating past the grid edge, so they're dropped -- a <=1-cell
    # (~800m) ring lost at whatever boundary was already padded by +/-1
    # index cell by the caller's crop.
    lon_psi = 0.25 * (lon_sub[:-1, :-1] + lon_sub[1:, :-1] + lon_sub[:-1, 1:] + lon_sub[1:, 1:])
    lat_psi = 0.25 * (lat_sub[:-1, :-1] + lat_sub[1:, :-1] + lat_sub[:-1, 1:] + lat_sub[1:, 1:])
    # shape (ny-1, nx-1); psi[a,b] is the corner between rho rows a,a+1 and cols b,b+1

    ny, nx = lat_sub.shape
    interior_shape = (ny - 2, nx - 2)

    # Each quad gets its OWN 4 vertices rather than sharing them with
    # adjacent quads. A napari/VisPy Surface layer smoothly interpolates a
    # triangle's color between its vertices' per-vertex values by default --
    # sharing vertices between a land cell and a water cell produces a
    # visible grey gradient right at the coastline instead of a sharp edge
    # (confirmed by a user). With no shared vertices, there's nothing to
    # blend between: every vertex of a given quad carries that SAME quad's
    # own value, so each cell renders as one flat, uniform color regardless
    # of the renderer's shading mode.
    lat00, lat01 = lat_psi[:-1, :-1], lat_psi[:-1, 1:]
    lat10, lat11 = lat_psi[1:, :-1], lat_psi[1:, 1:]
    lon00, lon01 = lon_psi[:-1, :-1], lon_psi[:-1, 1:]
    lon10, lon11 = lon_psi[1:, :-1], lon_psi[1:, 1:]

    n_quads = interior_shape[0] * interior_shape[1]
    vertices = np.empty((4 * n_quads, 2), dtype=np.float64)
    vertices[0::4] = np.column_stack([lat00.ravel(), lon00.ravel()])
    vertices[1::4] = np.column_stack([lat01.ravel(), lon01.ravel()])
    vertices[2::4] = np.column_stack([lat10.ravel(), lon10.ravel()])
    vertices[3::4] = np.column_stack([lat11.ravel(), lon11.ravel()])

    base = np.arange(n_quads) * 4
    v00, v01, v10, v11 = base, base + 1, base + 2, base + 3
    faces = np.concatenate([
        np.column_stack([v00, v01, v10]),
        np.column_stack([v01, v11, v10]),
    ]).astype(np.int32)

    return vertices, faces, n_quads, interior_shape


def _land_quads_only(vertices: np.ndarray, quad_is_land: np.ndarray) -> tuple:
    """Keep only the land quads of a _quad_mesh_geometry mesh, so sea is
    fully transparent because it has no geometry at all (nothing to blend,
    and no dependence on how the renderer treats alpha). quad_is_land is
    (n_quads,) bool. Returns (vertices, faces, values), values all 1.0.
    """
    land_vertices = vertices.reshape(-1, 4, 2)[quad_is_land].reshape(-1, 2)
    base = np.arange(int(np.count_nonzero(quad_is_land))) * 4
    v00, v01, v10, v11 = base, base + 1, base + 2, base + 3
    faces = np.concatenate([
        np.column_stack([v00, v01, v10]),
        np.column_stack([v01, v11, v10]),
    ]).astype(np.int32)
    return land_vertices, faces, np.ones(len(land_vertices), dtype=np.float32)


def build_land_mesh(bounds: tuple = None, *, margin_deg: float = 0.0) -> tuple:
    """Triangulate Norkyst's native curvilinear grid for a napari Surface layer.

    Norkyst's ROMS grid is curvilinear (lon_rho/lat_rho are full 2D arrays,
    not a separable lon/lat rectangle) -- a napari Image layer only supports
    a single affine (scale/translate) mapping from array index to world
    position, which cannot represent a grid that curves differently in
    different places; no resolution choice fixes that, only resampling onto
    a regular grid can work around it, at the cost of precision (an earlier
    version of this function did exactly that, and lost real detail relative
    to Norkyst's native ~800m cells).

    A napari Surface layer instead renders an arbitrary triangle mesh in one
    GPU draw call (same rendering class as Image, not the one-object-per-
    shape Shapes layer, which would be too slow at this cell count) -- so
    the native grid can be used directly, exactly, at full resolution: every
    ROMS cell's 4 real corners (from lon_rho/lat_rho) become 2 triangles, no
    resampling at all.

    bounds: optional (lat_min, lat_max, lon_min, lon_max) to crop to an
    index-space sub-rectangle covering that area (+ margin_deg) instead of
    the whole ~1148x2747 native grid -- a mesh needs contiguous (i,j)
    connectivity to triangulate, so this crops by index range (the smallest
    rectangle of rows/columns whose cells overlap bounds), not by scattered
    per-point distance the way the old raster version filtered source
    points.

    Returns (vertices, faces, values): vertices is (N,2) float64 (lat, lon)
    in plain degrees (COORD_SCALE/the -lat flip are display-layer concerns,
    applied by the caller, same convention as everywhere else in this
    module); faces is (M,3) int32 triangle vertex indices; values is (N,)
    float32 per-vertex, all 1.0. Only LAND cells are in the mesh (sea is
    fully transparent, see _land_quads_only). N = 4x the number of land
    cells among the (ny-2)x(nx-2) interior grid cells (the outermost ring
    of cells is dropped -- see _quad_mesh_geometry) -- each cell gets its
    own unshared vertices so it renders as one flat color.
    """
    lat_sub, lon_sub, mask_sub, _h_sub, i0, i1, j0, j1, _edge_sub = _crop_native_grid(bounds, margin_deg)
    vertices, _faces, n_quads, interior_shape = _quad_mesh_geometry(lat_sub, lon_sub)

    mask_interior = mask_sub[1:-1, 1:-1]  # cells with all 4 corners available, shape interior_shape
    land = (mask_interior < 0.5) & ~_norkyst_missing_sea()[i0:i1, j0:j1][1:-1, 1:-1]
    return _land_quads_only(vertices, land.ravel())


MISSING_SEA_CELLS = 10000  # a land area of a model grid this large that GSHHG has as sea is not modelled
_NORKYST_MISSING_SEA: list = [None]


def _norkyst_missing_sea():
    """Norkyst's native grid cells that are land only because Norkyst leaves the sea out (the Gulf of
    Bothnia), see missing_sea"""
    if _NORKYST_MISSING_SEA[0] is None:
        with xr.open_dataset(_norkyst_grid_path()) as grid_ds:
            lat, lon, mask = (grid_ds[v].values for v in ("lat_rho", "lon_rho", "mask_rho"))
        _NORKYST_MISSING_SEA[0] = missing_sea(lat, lon, mask < 0.5)
    return _NORKYST_MISSING_SEA[0]


def missing_sea(lat, lon, land):
    """a model grid's land cells that are land only because the model leaves that sea out (Norkyst's Gulf
    of Bothnia): connected areas of more than MISSING_SEA_CELLS cells that GSHHG has as sea; cached in
    GRID_CACHE_DIR"""
    lat, lon, land = (np.asarray(a) for a in (lat, lon, land))
    digest = hashlib.sha1(np.packbits(land).tobytes())
    for a in (lat, lon):
        digest.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    digest.update(json.dumps([land.shape, MISSING_SEA_CELLS]).encode())
    path = os.path.join(os.path.expanduser(GRID_CACHE_DIR), f"missing_sea_{digest.hexdigest()[:12]}.npz")
    if os.path.exists(path):
        with np.load(path) as cached:
            return np.unpackbits(cached["bits"])[:land.size].reshape(land.shape).astype(bool)
    from scipy import ndimage
    from roaring_landmask import RoaringLandmask
    gshhg = RoaringLandmask.new_with_provider(_landmask_provider("gshhg"))
    sea = ~gshhg.contains_many(lon.ravel().astype(float), lat.ravel().astype(float)).reshape(lat.shape)
    labels, _ = ndimage.label(land & sea)
    sizes = np.bincount(labels.ravel())
    big = np.flatnonzero(sizes > MISSING_SEA_CELLS)
    missing = np.isin(labels, big[big > 0])
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, bits=np.packbits(missing))
    except OSError as err:
        MESSAGE(f"missing sea not cached ({err})")
    return missing


def _land_mesh_from_corners(lon_corner, lat_corner, land) -> tuple:
    """build_land_mesh's (vertices, faces, values) for a grid given by its
    corner lon/lat (ny+1, nx+1) and a (ny, nx) land mask"""
    corners = [(slice(None, -1), slice(None, -1)), (slice(None, -1), slice(1, None)),
               (slice(1, None), slice(None, -1)), (slice(1, None), slice(1, None))]
    vertices = np.empty((4 * land.size, 2))
    for k, c in enumerate(corners):
        vertices[k::4] = np.column_stack([lat_corner[c].ravel(), lon_corner[c].ravel()])
    return _land_quads_only(vertices, land.ravel())


def build_model_land_mesh(source: str, bounds: tuple = None, *, margin_deg: float = 0.0) -> tuple:
    """Land cells of the ocean model behind `source` (see model_grid), as build_land_mesh"""
    import model_grid
    with _NETCDF_LOCK:  # netCDF/HDF5 is not thread-safe: other threads read files too
        g = model_grid.load_model_grid(source, bounds, margin_deg=max(margin_deg, 0.2))
    land = ~g["sea"]
    return _land_mesh_from_corners(g["lon_corner"], g["lat_corner"], land & ~missing_sea(g["lat"], g["lon"], land))


COASTLINE = "gshhg"  # roaring_landmask's data for land: "gshhg" or "osm" (alibi --coastline)
COASTLINE_NAMES = {"gshhg": "GSHHG", "osm": "OSM"}
COASTLINE_DETAIL_M = {"gshhg": 100.0, "osm": 10.0}  # nominal detail of each coastline
_COASTLINE_POLYGONS: dict = {}  # coastline -> (polygons, STRtree)
_LANDMASKS: dict = {}  # coastline -> RoaringLandmask


def _landmask_provider(coastline=None):
    from roaring_landmask import LandmaskProvider
    return {"gshhg": LandmaskProvider.Gshhg, "osm": LandmaskProvider.Osm}[coastline or COASTLINE]


def _coastline_polygons(coastline):
    """(polygons, STRtree) of roaring_landmask's coastline (made once)"""
    import shapely
    from roaring_landmask import Shapes
    if coastline not in _COASTLINE_POLYGONS:
        parts = shapely.get_parts(shapely.from_wkb(Shapes.wkb(_landmask_provider(coastline))))
        _COASTLINE_POLYGONS[coastline] = (parts, shapely.STRtree(parts))
    return _COASTLINE_POLYGONS[coastline]


def roaring_landmask():
    """roaring_landmask's land test for COASTLINE (made once)"""
    if COASTLINE not in _LANDMASKS:
        from roaring_landmask import RoaringLandmask
        _LANDMASKS[COASTLINE] = RoaringLandmask.new_with_provider(_landmask_provider())
    return _LANDMASKS[COASTLINE]



def land_at(lon, lat):
    """roaring_landmask's land test at these points, kept in GRID_CACHE_DIR: loading the land mask takes
    seconds and holds Python's GIL meanwhile (the viewer's window stalls)"""
    lon, lat = np.asarray(lon, dtype=float).ravel(), np.asarray(lat, dtype=float).ravel()
    key = hashlib.sha1(lon.tobytes() + lat.tobytes() + str(COASTLINE).encode()).hexdigest()[:16]
    path = os.path.join(GRID_CACHE_DIR, f"land_at_{key}.npy")
    try:
        return np.load(path)
    except (OSError, ValueError):
        pass
    land = np.asarray(roaring_landmask().contains_many(lon, lat), dtype=bool)
    try:
        os.makedirs(GRID_CACHE_DIR, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            np.save(f, land)
        os.replace(tmp, path)
    except OSError:
        pass
    return land


def _gshhg_vector_land_mesh(lat_min, lat_max, lon_min, lon_max):
    """COASTLINE's land polygons (roaring_landmask's own, the ones its land test uses) clipped to the
    box and triangulated, as build_land_mesh; None when shapely can't triangulate (< 2.1)"""
    try:
        import shapely
        from roaring_landmask import Shapes  # noqa: F401 (there: _coastline_polygons)
    except ImportError as err:
        MESSAGE(f"{COASTLINE_NAMES[COASTLINE]} land drawn as a raster: {err}")
        return None
    if not hasattr(shapely, "constrained_delaunay_triangles"):
        MESSAGE(f"{COASTLINE_NAMES[COASTLINE]} land drawn as a raster (~600 cells across): shapely {shapely.__version__} cannot "
                "triangulate the coastline polygons, that needs shapely >= 2.1")
        return None
    parts, tree = _coastline_polygons(COASTLINE)
    clipped = shapely.clip_by_rect(parts[tree.query(shapely.box(lon_min, lat_min, lon_max, lat_max))],
                                   lon_min, lat_min, lon_max, lat_max)
    clipped = shapely.get_parts(clipped[~shapely.is_empty(clipped)])
    clipped = clipped[shapely.get_type_id(clipped) == 3]  # polygons (clipping can leave lines)
    if len(clipped) == 0:
        return np.empty((0, 2)), np.empty((0, 3), dtype=np.int32), np.empty(0, dtype=np.float32)
    # the box edges are long straight lines: densified, so they follow the display projection
    clipped = shapely.segmentize(clipped, 0.05)
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(shapely.multipolygons(clipped)))
    lonlat = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3].reshape(-1, 2)
    faces = np.arange(len(lonlat), dtype=np.int32).reshape(-1, 3)
    MESSAGE(f"{COASTLINE_NAMES[COASTLINE]} land: {len(clipped)} coastline polygons, {len(faces)} triangles")
    return lonlat[:, ::-1].copy(), faces, np.ones(len(lonlat), dtype=np.float32)


COARSE_LAND_TOLERANCE_DEG = 0.03  # the coarse land's coastline simplified to ~3 km


COARSE_LAND_CIRCLE_FROM_DEG = 45.0  # coarse land this far around or more: a circle, not a lon/lat box


def detailed_grid_rings(kinds, model_source=None, bounds=None, margin_deg=0.0) -> list:
    """(lat, lon) outlines of the grids of the detailed land kinds ("norkyst", "topaz5", "model": the grid
    of model_source cropped as build_model_land_mesh; others: none)"""
    rings = []
    for kind in kinds:
        if kind == "model":
            import model_grid
            with _NETCDF_LOCK:
                g = model_grid.load_model_grid(model_source, bounds, margin_deg=max(margin_deg, 0.2))
            rings.append(_grid_perimeter(g["lat_corner"], g["lon_corner"]))
        elif kind == "norkyst":
            with xr.open_dataset(_norkyst_grid_path()) as grid_ds:
                rings.append(_grid_perimeter(grid_ds["lat_rho"].values, grid_ds["lon_rho"].values))
        elif kind == "topaz5":
            lat_r, lon_r, _ = _load_topaz_grid()
            rings.append(_grid_perimeter(lat_r, lon_r))
    return rings


COVERED_INSET_M = 20e3  # the coarse land reaches this far into the detailed grids, past the cells' steps


def _detailed_area(hole: tuple, covered, step_deg: float = 0.1):
    """the part of the lon/lat box hole (lat0, lat1, lon0, lon1) that the detailed land draws: all of it,
    or with covered ((lat, lon) grid outlines, northern grids) the cells of step_deg in it whose centre
    one of them covers, COVERED_INSET_M in from their edge (tested in a north polar stereographic
    projection, where they do not wrap)"""
    import shapely
    box = shapely.box(hole[2], hole[0], hole[3], hole[1])
    if covered is None:
        return box
    if not len(covered):
        return shapely.Polygon()
    from pyproj import Transformer
    to_xy = Transformer.from_crs("EPSG:4326", "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=0 +datum=WGS84",
                                 always_xy=True)
    grids = shapely.union_all([shapely.Polygon(np.column_stack(to_xy.transform(lon, lat))).buffer(0)
                               for lat, lon in covered]).buffer(-COVERED_INSET_M)
    lats = np.arange(hole[0], hole[1], step_deg) + step_deg / 2
    lons = np.arange(hole[2], hole[3], step_deg) + step_deg / 2
    lon2d, lat2d = np.meshgrid(lons, lats)
    inside = shapely.contains_xy(grids, *to_xy.transform(lon2d, lat2d))
    # the uncovered cells, a box per run of them along each row
    runs = []
    for i, row in enumerate(~inside):
        edges = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
        for j0, j1 in zip(edges[::2], edges[1::2]):
            runs.append(shapely.box(lons[j0] - step_deg / 2, lats[i] - step_deg / 2,
                                    lons[j1 - 1] + step_deg / 2, lats[i] + step_deg / 2))
    return shapely.difference(box, shapely.union_all(runs)) if runs else box


def build_coarse_land_mesh(bounds: tuple, *, margin_deg: float = 0.0, around_deg: float = 10.0, covered=None):
    """GSHHG land simplified to ~3 km in a lon/lat box around_deg beyond bounds east and west, half that
    north and south (wider than tall, as screens), with a hole
    where the detailed land is (bounds + margin_deg, only where the grids `covered` reach, see
    _detailed_area): as build_land_mesh, cached in GRID_CACHE_DIR; None
    without shapely >= 2.1. From COARSE_LAND_CIRCLE_FROM_DEG on, a circle of around_deg around bounds'
    centre instead (a box that large is stretched far towards the poles)."""
    if around_deg >= COARSE_LAND_CIRCLE_FROM_DEG:
        return _coarse_land_circle(bounds, margin_deg=margin_deg, around_deg=around_deg, covered=covered)
    try:
        import shapely
    except ImportError:
        return None
    if not hasattr(shapely, "constrained_delaunay_triangles"):
        return None
    lat_min, lat_max, lon_min, lon_max = bounds
    hole = (lat_min - margin_deg, lat_max + margin_deg, lon_min - margin_deg, lon_max + margin_deg)
    around_deg = max(float(around_deg), 0.0)
    params = ["box, half as tall", *[round(v, 3) for v in (*bounds, *hole, around_deg, COARSE_LAND_TOLERANCE_DEG)],
              _rings_key(covered)]
    key = hashlib.sha1(json.dumps(params).encode()).hexdigest()[:12]
    path = os.path.join(os.path.expanduser(GRID_CACHE_DIR), "coarse_land", f"gshhg_{key}.npz")
    if os.path.exists(path):
        with np.load(path) as cached:
            return cached["vertices"], cached["faces"], cached["values"]
    lat0, lat1 = max(lat_min - around_deg / 2, -90.0), min(lat_max + around_deg / 2, 90.0)
    lon0, lon1 = lon_min - around_deg, lon_max + around_deg
    if lon1 - lon0 >= 360.0:
        lon0, lon1 = -180.0, 180.0
    # across the date line: the parts on the other side, shifted by 360
    boxes = [shapely.box(max(lon0, -180.0), lat0, min(lon1, 180.0), lat1)]
    if lon0 < -180.0:
        boxes.append(shapely.box(lon0 + 360.0, lat0, 180.0, lat1))
    if lon1 > 180.0:
        boxes.append(shapely.box(-180.0, lat0, lon1 - 360.0, lat1))
    area = shapely.union_all(boxes)
    parts, tree = _coastline_polygons("gshhg")
    land = shapely.intersection(parts[tree.query(area)], area)
    land = shapely.simplify(land[~shapely.is_empty(land)], COARSE_LAND_TOLERANCE_DEG, preserve_topology=True)
    land = shapely.difference(land, _detailed_area(hole, covered))
    land = shapely.get_parts(shapely.make_valid(land[~shapely.is_empty(land)]))
    land = land[(shapely.get_type_id(land) == 3) & (shapely.area(land) > COARSE_LAND_TOLERANCE_DEG ** 2)]
    vertices, faces = np.empty((0, 2)), np.empty((0, 3), dtype=np.int32)
    if len(land):
        # edges at most 0.5 degrees: the box's parallels curve as they should in the map's projection
        triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(
            shapely.multipolygons(shapely.segmentize(land, 0.5))))
        lon, lat = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3].reshape(-1, 2).T
        vertices = np.column_stack([lat, lon])
        faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    values = np.ones(len(vertices), dtype=np.float32)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, vertices=vertices, faces=faces, values=values)
    except OSError as err:
        MESSAGE(f"coarse land not cached ({err})")
    return vertices, faces, values


def _rings_key(covered) -> str:
    """a short hash of grid outlines, for a cache key ("" for none)"""
    if covered is None:
        return ""
    flat = np.concatenate([np.round(np.asarray(r, dtype=float), 3).ravel() for ring in covered for r in ring]
                          + [[COVERED_INSET_M]])
    return hashlib.sha1(flat.tobytes()).hexdigest()[:12]


def _coarse_land_circle(bounds: tuple, *, margin_deg: float = 0.0, around_deg: float = 90.0, covered=None):
    """GSHHG land simplified to ~3 km within around_deg (great-circle distance) of bounds' centre, cut in a
    circle in an equal-area projection centred there, with a hole where the detailed land is (bounds +
    margin_deg): as build_land_mesh, cached in GRID_CACHE_DIR; None without shapely >= 2.1"""
    try:
        import shapely
    except ImportError:
        return None
    if not hasattr(shapely, "constrained_delaunay_triangles"):
        return None
    from pyproj import Transformer
    lat_min, lat_max, lon_min, lon_max = bounds
    hole = (lat_min - margin_deg, lat_max + margin_deg, lon_min - margin_deg, lon_max + margin_deg)
    lat_c, lon_c = 0.5 * (lat_min + lat_max), 0.5 * (lon_min + lon_max)
    around_deg = min(float(around_deg), 170.0)
    params = [round(v, 3) for v in (*hole, lat_c, lon_c, around_deg, COARSE_LAND_TOLERANCE_DEG)] + [_rings_key(covered)]
    key = hashlib.sha1(json.dumps(params).encode()).hexdigest()[:12]
    path = os.path.join(os.path.expanduser(GRID_CACHE_DIR), "coarse_land", f"gshhg_{key}.npz")
    if os.path.exists(path):
        with np.load(path) as cached:
            return cached["vertices"], cached["faces"], cached["values"]
    # the circle's lon/lat bounding box (all longitudes when it reaches a pole)
    lat0, lat1 = max(lat_c - around_deg, -90.0), min(lat_c + around_deg, 90.0)
    if around_deg >= 90.0 - abs(lat_c):
        lon0, lon1 = -180.0, 180.0
    else:
        half = np.degrees(np.arcsin(np.sin(np.radians(around_deg)) / np.cos(np.radians(lat_c))))
        lon0, lon1 = lon_c - half, lon_c + half
    boxes = [shapely.box(max(lon0, -180.0), lat0, min(lon1, 180.0), lat1)]
    if lon0 < -180.0:
        boxes.append(shapely.box(lon0 + 360.0, lat0, 180.0, lat1))
    if lon1 > 180.0:
        boxes.append(shapely.box(-180.0, lat0, lon1 - 360.0, lat1))
    parts, tree = _coastline_polygons("gshhg")
    land = shapely.intersection(parts[tree.query(shapely.union_all(boxes))], shapely.union_all(boxes))
    land = shapely.simplify(land[~shapely.is_empty(land)], COARSE_LAND_TOLERANCE_DEG, preserve_topology=True)
    # off: the detailed land's box, and the far side around the antipode (the projection's singular point)
    off = [_detailed_area(hole, covered)]
    far = min(180.0 - around_deg - 5.0, 10.0)
    if far > 0:
        lat_a, lon_a = -lat_c, lon_c + 180.0 if lon_c <= 0 else lon_c - 180.0
        width = 180.0 if abs(lat_a) + far >= 90.0 else min(far / np.cos(np.radians(abs(lat_a) + far)), 180.0)
        for shift in (-360.0, 0.0, 360.0):
            off.append(shapely.box(lon_a - width + shift, lat_a - far, lon_a + width + shift, lat_a + far))
    land = shapely.difference(land, shapely.union_all(off))
    land = shapely.get_parts(land[~shapely.is_empty(land)])
    land = land[(shapely.get_type_id(land) == 3) & (shapely.area(land) > COARSE_LAND_TOLERANCE_DEG ** 2)]
    vertices, faces = np.empty((0, 2)), np.empty((0, 3), dtype=np.int32)
    if len(land):
        proj = f"+proj=laea +lat_0={lat_c} +lon_0={lon_c} +R=6371007 +units=m +no_defs"
        to_xy = Transformer.from_crs("EPSG:4326", proj, always_xy=True)
        land = shapely.transform(shapely.segmentize(land, 0.5), lambda c: np.column_stack(to_xy.transform(c[:, 0], c[:, 1])))
        disk = shapely.Point(0.0, 0.0).buffer(2 * 6371007 * np.sin(np.radians(around_deg) / 2), quad_segs=90)
        land = shapely.get_parts(shapely.intersection(shapely.make_valid(land), disk))
        land = land[(shapely.get_type_id(land) == 3) & ~shapely.is_empty(land)]
        if len(land):
            triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(shapely.multipolygons(land)))
            xy = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3].reshape(-1, 2)
            lon, lat = to_xy.transform(xy[:, 0], xy[:, 1], direction="INVERSE")
            vertices = np.column_stack([lat, lon])
            faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    values = np.ones(len(vertices), dtype=np.float32)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, vertices=vertices, faces=faces, values=values)
    except OSError as err:
        MESSAGE(f"coarse land not cached ({err})")
    return vertices, faces, values


def build_globe_land_mesh(max_edge_deg: float = 1.0):
    """the whole world's GSHHG land simplified as the coarse land (~3 km), for the globe: (lon, lat, faces),
    no triangle side longer than max_edge_deg (a long one cuts under the sphere's surface); cached in
    GRID_CACHE_DIR; None without shapely >= 2.1"""
    try:
        import shapely
    except ImportError:
        return None
    if not hasattr(shapely, "constrained_delaunay_triangles"):
        return None
    path = os.path.join(os.path.expanduser(GRID_CACHE_DIR), "coarse_land",
                        f"gshhg_globe_{COARSE_LAND_TOLERANCE_DEG:g}_{max_edge_deg:g}_ccw.npz")
    if os.path.exists(path):
        with np.load(path) as cached:
            return cached["lon"], cached["lat"], cached["faces"]
    parts, _ = _coastline_polygons("gshhg")
    land = shapely.simplify(parts, COARSE_LAND_TOLERANCE_DEG, preserve_topology=True)
    land = shapely.get_parts(shapely.make_valid(land[~shapely.is_empty(land)]))
    land = land[(shapely.get_type_id(land) == 3) & (shapely.area(land) > COARSE_LAND_TOLERANCE_DEG ** 2)]
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(
        shapely.multipolygons(shapely.segmentize(land, max_edge_deg))))
    tri = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3]  # (n, 3 corners, lon/lat)
    while True:  # each triangle with a long side cut in two at the middle of its longest side
        sides = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)  # side k: corner k to k + 1
        k = sides.argmax(axis=1)
        long = sides[np.arange(len(tri)), k] > max_edge_deg
        if not long.any():
            break
        t, k = tri[long], k[long]
        i = np.arange(len(t))
        a, b, c = t[i, k], t[i, (k + 1) % 3], t[i, (k + 2) % 3]
        mid = (a + b) / 2
        tri = np.concatenate([tri[~long], np.stack([a, mid, c], axis=1), np.stack([mid, b, c], axis=1)])
    cw = ((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
          < (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0]))
    tri[cw] = tri[cw, ::-1]  # counter-clockwise seen from outside (east x north = up), as globe_mesh's
    points, faces = np.unique(np.round(tri.reshape(-1, 2), 6), axis=0, return_inverse=True)  # shared corners
    lon, lat, faces = points[:, 0], points[:, 1], faces.reshape(-1, 3).astype(np.int32)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, lon=lon, lat=lat, faces=faces)
    except OSError as err:
        MESSAGE(f"globe land not cached ({err})")
    return lon, lat, faces


def build_gshhg_land_mesh(bounds: tuple, *, margin_deg: float = 0.0) -> tuple:
    """Land from roaring_landmask (COASTLINE: GSHHG or OSM), as build_land_mesh: its exact
    polygons, or (shapely < 2.1) an equal-area raster of ~600 cells across bounds"""
    lat_min, lat_max, lon_min, lon_max = bounds
    padded = (lat_min - margin_deg, lat_max + margin_deg, lon_min - margin_deg, lon_max + margin_deg)
    # triangulating the polygons takes a while (~15 s for Norway's coast): kept in GRID_CACHE_DIR per box
    box = (max(padded[0], -90.0), min(padded[1], 90.0), padded[2], padded[3])
    key = hashlib.sha1(json.dumps([COASTLINE, [round(x, 6) for x in box]]).encode()).hexdigest()[:16]
    path = os.path.join(GRID_CACHE_DIR, f"{COASTLINE}_land_mesh_{key}.npz")
    try:
        with np.load(path) as cached:
            return cached["vertices"], cached["faces"], cached["values"]
    except (OSError, KeyError, ValueError):
        pass
    mesh = _gshhg_vector_land_mesh(*box)
    if mesh is not None:
        try:
            os.makedirs(GRID_CACHE_DIR, exist_ok=True)
            tmp = path + f".{os.getpid()}.tmp.npz"
            np.savez(tmp, vertices=mesh[0], faces=mesh[1], values=mesh[2])
            os.replace(tmp, path)
        except OSError:
            pass
        return mesh
    x, y, x_edges, y_edges, _, sea, transformer = _auto_grid_arrays(padded, None, cells_across=600)
    lon_corner, lat_corner = transformer.transform(*np.meshgrid(x_edges, y_edges), direction="INVERSE")
    return _land_mesh_from_corners(lon_corner, lat_corner, ~sea)


def build_bathymetry_mesh(bounds: tuple = None, *, margin_deg: float = 0.0) -> tuple:
    """Same triangulation as build_land_mesh (identical crop/mesh geometry,
    so the two are directly comparable/overlayable), but with each cell's
    own bathymetry (`h`, positive down, meters) as the per-vertex value
    instead of a binary land/water flag -- for an optional seafloor-depth
    backdrop layer (--show-bathymetry).

    Land cells are set to NaN here, not passed through as h's own raw
    value -- this grid's `h` is a flat hmin-floor placeholder (10.0m) on
    every masked/land cell (confirmed directly against this grid file,
    see skip/AGENTS.md's ROMS depth-masking notes), not a real depth, and
    would otherwise render as a misleadingly uniform "shallow water" color
    over actual land instead of the land mesh's own gray.

    Returns (vertices, faces, values): vertices/faces identical in shape/
    meaning to build_land_mesh's own; values is (N,) float32 per-vertex
    depth in meters, NaN over land (napari's colormap renders NaN as
    fully transparent, so land shows through to whatever's drawn under
    this layer -- intended to be stacked together with build_land_mesh).
    """
    lat_sub, lon_sub, mask_sub, h_sub, _i0, _i1, _j0, _j1, _edge_sub = _crop_native_grid(bounds, margin_deg)
    vertices, faces, n_quads, interior_shape = _quad_mesh_geometry(lat_sub, lon_sub)

    mask_interior = mask_sub[1:-1, 1:-1]
    h_interior = h_sub[1:-1, 1:-1]
    quad_value = np.where(mask_interior < 0.5, np.nan, h_interior).astype(np.float32)
    values = np.repeat(quad_value.ravel(), 4)

    return vertices, faces, values


# ETOPO1 (1 arc-minute) from NOAA's ERDDAP servers, read with a stride: land heights for the 3D view
ETOPO_ERDDAP_URLS = ("https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc",
                     "https://upwell.pfeg.noaa.gov/erddap/griddap/etopo180.nc")
ETOPO_TIMEOUT_S = 20
ETOPO_BLOCK_ARCMIN = 600  # cached in 10 degree blocks: a run nearby needs no download


def _fetch_first(urls, timeout):
    """The body of the first of urls to answer (all asked at once): one server often hangs"""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def read(url):
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.read()
    pool = ThreadPoolExecutor(len(urls))
    futures = {pool.submit(read, url): url for url in urls}
    errors = []
    try:
        for future in as_completed(futures):
            try:
                return future.result()
            except OSError as err:
                errors.append(f"{futures[future].split('/')[2]}: {err}")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    raise OSError("; ".join(errors))


def _etopo_heights(lat0, lat1, lon0, lon1, stride):
    """ETOPO1 altitude (lat, lon, values; lat ascending) every stride arc-minutes over the box, from
    blocks of ETOPO_BLOCK_ARCMIN downloaded once into GRID_CACHE_DIR"""
    from concurrent.futures import ThreadPoolExecutor
    block = stride * max(1, ETOPO_BLOCK_ARCMIN // stride)
    lat_starts = range(-5400 + (int(np.floor(lat0 * 60)) + 5400) // block * block,
                       min(int(np.floor(lat1 * 60)), 5399) + 1, block)
    lon_starts = range(-10800 + (int(np.floor(lon0 * 60)) + 10800) // block * block,
                       min(int(np.floor(lon1 * 60)), 10799) + 1, block)
    os.makedirs(GRID_CACHE_DIR, exist_ok=True)

    def path_of(a, b):
        return os.path.join(GRID_CACHE_DIR, f"etopo1_s{stride}_{a}_{b}.nc")

    def get(ab):
        a, b = ab
        query = (f"?altitude%5B({a / 60:.6f}):{stride}:({(a + block - stride) / 60:.6f})%5D"
                 f"%5B({b / 60:.6f}):{stride}:({(b + block - stride) / 60:.6f})%5D")
        data = _fetch_first([url + query for url in ETOPO_ERDDAP_URLS], ETOPO_TIMEOUT_S)
        tmp = f"{path_of(a, b)}.{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        xr.open_dataset(tmp).close()  # not cached unless it opens
        os.replace(tmp, path_of(a, b))

    missing = [(a, b) for a in lat_starts for b in lon_starts if not os.path.isfile(path_of(a, b))]
    if missing:
        print(f"3D: downloading land heights (ETOPO1, {len(missing)} block(s) of {block / 60:g} degrees), once, "
              f"to {GRID_CACHE_DIR} ...", flush=True)
        t0 = time.time()
        try:
            with ThreadPoolExecutor(min(8, len(missing))) as pool:
                list(pool.map(get, missing))
        except OSError as err:
            raise OSError(f"ETOPO1 not reachable (NOAA ERDDAP): {err}") from err
        print(f"3D: downloaded in {time.time() - t0:.0f} s", flush=True)
    rows = []
    for a in lat_starts:
        cols = []
        for b in lon_starts:
            with xr.open_dataset(path_of(a, b)) as ds:
                cols.append((ds["latitude"].values, ds["longitude"].values, ds["altitude"].values))
        lat = cols[0][0]
        rows.append((lat, np.concatenate([c[1] for c in cols]), np.concatenate([c[2] for c in cols], axis=1)))
    lat = np.concatenate([r[0] for r in rows])
    lon, values = rows[0][1], np.concatenate([r[2] for r in rows], axis=0)
    i, j = np.argsort(lat), np.argsort(lon)
    lat, lon, values = lat[i], lon[j], values[i][:, j]
    keep_i = (lat >= lat0 - 1e-6) & (lat <= lat1 + 1e-6)
    keep_j = (lon >= lon0 - 1e-6) & (lon <= lon1 + 1e-6)
    return lat[keep_i], lon[keep_j], values[keep_i][:, keep_j]


def seafloor_beyond_norkyst(ds) -> str:
    """Where the run's seafloor depth came from beyond Norkyst, per the reader OpenDrift recorded for it
    (reader_sea_floor_depth_below_sea_level): 'topaz5', else 'etopo1' (not a model's: the real seafloor)"""
    s = str(ds.attrs.get("reader_sea_floor_depth_below_sea_level", "")).lower()
    return "topaz5" if "topaz5" in s or ("nersc-hycom" in s and "6.25 km" in s) else "etopo1"


_TOPAZ_DEPTH_CACHE = [None]


def _topaz5_seafloor_at(lon, lat) -> np.ndarray:
    """TOPAZ5's model_depth at points, linear on its grid as OpenDrift reads it (0 on its land, NaN off it)"""
    from scipy.interpolate import RegularGridInterpolator
    if _TOPAZ_DEPTH_CACHE[0] is None:
        with xr.open_dataset(topaz5_grid_path()) as d:  # x, y in 100 km on TOPAZ5_PROJ4
            _TOPAZ_DEPTH_CACHE[0] = RegularGridInterpolator(
                (d["y"].values * 1e5, d["x"].values * 1e5),
                np.nan_to_num(d["model_depth"].values.astype(np.float64)), bounds_error=False)
    import pyproj
    x, y = pyproj.Proj(TOPAZ5_PROJ4)(lon, lat)
    return _TOPAZ_DEPTH_CACHE[0](np.column_stack([y, x]))


def seafloor_depth_at(lon, lat, beyond: str = "etopo1") -> np.ndarray:
    """Seafloor depth (m, positive down, 0 on land) at points: Norkyst's (nearest rho point) where they are
    inside its grid, else beyond's (seafloor_beyond_norkyst: TOPAZ5's or ETOPO1), ETOPO1 also off TOPAZ5's
    grid; NaN where none is available"""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.spatial import cKDTree
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    bounds = (float(lat.min()), float(lat.max()), float(lon.min()), float(lon.max()))
    depth = np.full(lon.shape, np.nan)
    coslat = np.cos(np.radians(np.mean(lat)))
    try:
        crop = _crop_native_grid(bounds, 0.05)
        lat_g, lon_g, mask_g, h_g = (np.asarray(a) for a in crop[:4])
        tree = cKDTree(np.column_stack([lon_g.ravel() * coslat, lat_g.ravel()]))
        dist, idx = tree.query(np.column_stack([lon * coslat, lat]))
        # ~2 km: off the grid beyond that; ETOPO1 also in the sea Norkyst leaves out
        inside = (dist < 0.02) & ~_norkyst_missing_sea()[crop[4]:crop[5], crop[6]:crop[7]].ravel()[idx]
        depth[inside] = np.where(mask_g.ravel()[idx] > 0.5, h_g.ravel()[idx], 0.0)[inside]
    except (Exception, SystemExit) as err:  # SystemExit: off the Norkyst grid
        print(f"seafloor: no Norkyst depth ({err})", flush=True)
    todo = np.isnan(depth)
    if todo.any() and beyond == "topaz5":
        try:
            depth[todo] = _topaz5_seafloor_at(lon[todo], lat[todo])
        except Exception as err:
            print(f"seafloor: no TOPAZ5 depth ({err})", flush=True)
        todo = np.isnan(depth)
    if todo.any():
        try:
            e_lat, e_lon, height = _etopo_heights(bounds[0] - 0.05, bounds[1] + 0.05, bounds[2] - 0.05,
                                                  bounds[3] + 0.05, 1)
            heights = RegularGridInterpolator((e_lat, e_lon), height, bounds_error=False)(
                np.column_stack([lat[todo], lon[todo]]))
            depth[todo] = np.maximum(-heights, 0.0)
        except Exception as err:
            print(f"seafloor: no ETOPO1 depth ({err})", flush=True)
    return depth


def build_land_relief(bounds: tuple, *, margin_deg: float = 0.0, step_deg: float = 0.05, sea_grid=None,
                      outer_grid=None, coast=None, cache_as=None):
    """Coarse land heights for the 3D view, from ETOPO1 every step_deg (downloaded once, kept in
    GRID_CACHE_DIR): (lon, lat, height, faces, outer_sea), height in m (sea 0), faces only where
    there is land. With sea_grid, build_seafloor_surface's (lon, lat, depth, faces): within that
    grid the land is its land (depth 0), raised to the ETOPO heights, so the coastline is the
    model's. With outer_grid, a model grid around it (lat, lon, depth, NaN on land; TOPAZ): the same
    beyond sea_grid, and outer_sea its seafloor there as (lon, lat, depth, faces). ETOPO's own land
    only outside both. With coast (a roaring_landmask: GSHHG or OSM), beyond sea_grid the land is ETOPO's
    triangles wholly on that coast's land instead (not outer_grid's), their corners next to its sea at 1 m:
    the fine coastline drawn flat at sea level stays in front. Within sea_grid it stays the grid's, as its
    seafloor (ETOPO's corners missed the fjords between them: the relief covered them). cache_as (the coast's name), without sea_grid and outer_grid:
    kept in GRID_CACHE_DIR."""
    if cache_as is not None and sea_grid is None and outer_grid is None:
        key = hashlib.sha1(json.dumps([[round(float(v), 4) for v in bounds], margin_deg, step_deg,
                                       str(cache_as)]).encode()).hexdigest()[:12]
        path = os.path.join(os.path.expanduser(GRID_CACHE_DIR), "relief", f"relief_{key}.npz")
        if os.path.exists(path):
            with np.load(path) as cached:
                return cached["lon"], cached["lat"], cached["height"], cached["faces"], None
        lon, lat, height, faces, _ = build_land_relief(bounds, margin_deg=margin_deg, step_deg=step_deg,
                                                       coast=coast)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez(path, lon=lon, lat=lat, height=height, faces=faces)
        except OSError as err:
            MESSAGE(f"land relief not cached ({err})")
        return lon, lat, height, faces, None
    lat0, lat1, lon0, lon1 = bounds
    lat0, lon0 = np.floor(lat0 - margin_deg), np.floor(lon0 - margin_deg)
    lat1, lon1 = np.ceil(lat1 + margin_deg), np.ceil(lon1 + margin_deg)
    e_lat, e_lon, altitude = _etopo_heights(lat0, lat1, lon0, lon1, max(1, round(step_deg * 60)))
    height = np.clip(altitude.astype(np.float32), 0, None)
    lat, lon = np.meshgrid(e_lat, e_lon, indexing="ij")
    if coast is not None:
        contains = getattr(coast, "contains_many_par", coast.contains_many)
        on_land = np.asarray(contains(lon.ravel().astype(np.float64), lat.ravel().astype(np.float64)),
                             dtype=bool).reshape(height.shape)
        sea_next = np.zeros_like(on_land)
        sea_next[1:] |= ~on_land[:-1]
        sea_next[:-1] |= ~on_land[1:]
        sea_next[:, 1:] |= ~on_land[:, :-1]
        sea_next[:, :-1] |= ~on_land[:, 1:]
        height = np.where(on_land, np.where(sea_next, 1.0, np.maximum(height, 1.0)), 0.0).astype(np.float32)
    land = height > 0
    idx = np.arange(height.size).reshape(height.shape)
    quad_land = ((land[:-1, :-1] & land[:-1, 1:] & land[1:, :-1] & land[1:, 1:]) if coast is not None
                 else land[:-1, :-1] | land[:-1, 1:] | land[1:, :-1] | land[1:, 1:])
    a, b = idx[:-1, :-1][quad_land], idx[:-1, 1:][quad_land]
    c, d = idx[1:, :-1][quad_land], idx[1:, 1:][quad_land]
    faces = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int32)
    lon, lat, height = lon.ravel(), lat.ravel(), height.ravel()
    if sea_grid is None:
        return lon, lat, height, faces, None
    from scipy.interpolate import RegularGridInterpolator
    from scipy.spatial import cKDTree
    etopo = RegularGridInterpolator((e_lat, e_lon), np.clip(altitude.astype(np.float32), 0, None),
                                    bounds_error=False, fill_value=0.0)
    k = np.cos(np.radians(0.5 * (lat0 + lat1)))

    def covered_by(g_lon, g_lat):
        """is a point closer than 1.5 grid steps to the grid's nearest point"""
        tree = cKDTree(np.column_stack([g_lon * k, g_lat]))
        sample = np.column_stack([g_lon * k, g_lat])[:: max(1, len(g_lon) // 2000)]
        spacing = float(np.median(tree.query(sample, k=2)[0][:, 1]))
        return lambda x, y: tree.query(np.column_stack([x * k, y]), distance_upper_bound=1.5 * spacing,
                                       workers=-1)[0] < np.inf

    def raised(g_lon, g_lat, g_land):
        return np.where(g_land, np.maximum(etopo(np.column_stack([g_lat, g_lon])), 1.0), 0.0).astype(np.float32)

    g_lon, g_lat, g_depth, g_faces = sea_grid[:4]
    g_land = g_depth == 0
    # with build_seafloor_surface's land_faces: only faces wholly on land, the flat land draws the coast
    g_keep = sea_grid[4] if len(sea_grid) > 4 else g_land[g_faces].any(axis=1)
    parts = [(g_lon, g_lat, raised(g_lon, g_lat, g_land), g_faces[g_keep])]
    in_norkyst = covered_by(g_lon, g_lat)
    if len(sea_grid) > 5:  # with_index: the outline of the cells' corners, where its seafloor ends
        import shapely
        i = sea_grid[5][1]
        shape = (len(np.unique(i)), np.size(i) // len(np.unique(i)))
        c_lon, c_lat = (0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])
                        for a in (g_lon.reshape(shape), g_lat.reshape(shape)))
        ring = [np.concatenate([a[0, :], a[1:, -1], a[-1, -2::-1], a[-2:0:-1, 0]]) for a in (c_lon, c_lat)]
        outline = shapely.Polygon(np.column_stack(ring)).buffer(0)
        shapely.prepare(outline)

        def norkyst_faces(x, y, f):
            """faces wholly within the Norkyst mesh: only these give way (vertices near it left slivers
            uncovered along its edge)"""
            return shapely.contains(outline, shapely.polygons(np.stack([x[f], y[f]], axis=-1)))
    else:
        def norkyst_faces(x, y, f):
            return in_norkyst(x, y)[f].all(axis=1)
    covers = []
    outer_sea = None
    if outer_grid is not None:
        o_lat, o_lon, o_depth = outer_grid
        keep = (o_lat >= lat0) & (o_lat <= lat1) & (o_lon >= lon0) & (o_lon <= lon1)
        if keep.any():
            rows, cols = np.nonzero(keep.any(axis=1))[0], np.nonzero(keep.any(axis=0))[0]
            sl = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
            o_lat, o_lon, o_depth = o_lat[sl], o_lon[sl], o_depth[sl]
            idx = np.arange(o_lat.size).reshape(o_lat.shape)
            a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
            c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
            o_faces = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
            o_lat, o_lon, o_land = o_lat.ravel(), o_lon.ravel(), np.isnan(o_depth).ravel()
            o_faces = o_faces[~norkyst_faces(o_lon, o_lat, o_faces)]
            outer_sea = (o_lon, o_lat, np.nan_to_num(o_depth.ravel()).astype(np.float32),
                         o_faces[(~o_land)[o_faces].any(axis=1)].astype(np.int32))
            if coast is None:
                parts.append((o_lon, o_lat, raised(o_lon, o_lat, o_land), o_faces[o_land[o_faces].any(axis=1)]))
                covers.append(covered_by(o_lon, o_lat))
    # ETOPO triangles within the Norkyst mesh or all within TOPAZ's cover go
    drop = norkyst_faces(lon, lat, faces)
    for cover in covers:
        drop |= cover(lon, lat)[faces].all(axis=1)
    parts.append((lon, lat, height, faces[~drop]))
    offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]),
            np.concatenate([p[3] + o for p, o in zip(parts, offsets)]).astype(np.int32), outer_sea)


def build_etopo_seafloor(bounds: tuple, *, margin_deg: float = 0.0, max_vertices: int = 1_000_000,
                         everywhere: bool = False):
    """ETOPO1's seafloor for the 3D view where no model grid has one, every 1 arc-minute or more (at most
    about max_vertices): (lon, lat, depth, faces) as build_seafloor_surface, depth in m (positive down) at
    sea and 0 on land, faces where a corner is at sea (everywhere: also on land, e.g. under lakes other
    land has holes for)"""
    lat0, lat1 = np.floor(bounds[0] - margin_deg), np.ceil(bounds[1] + margin_deg)
    lon0, lon1 = np.floor(bounds[2] - margin_deg), np.ceil(bounds[3] + margin_deg)
    stride = max(1, int(np.ceil(np.sqrt((lat1 - lat0) * (lon1 - lon0) * 3600 / max_vertices))))
    e_lat, e_lon, altitude = _etopo_heights(lat0, lat1, lon0, lon1, stride)
    depth = np.clip(-altitude.astype(np.float32), 0, None)
    lat, lon = np.meshgrid(e_lat, e_lon, indexing="ij")
    sea = depth > 0
    idx = np.arange(depth.size).reshape(depth.shape)
    quad = sea[:-1, :-1] | sea[:-1, 1:] | sea[1:, :-1] | sea[1:, 1:] | everywhere
    a, b = idx[:-1, :-1][quad], idx[:-1, 1:][quad]
    c, d = idx[1:, :-1][quad], idx[1:, 1:][quad]
    faces = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int32)
    return lon.ravel(), lat.ravel(), depth.ravel(), faces


def build_seafloor_surface(bounds: tuple = None, *, margin_deg: float = 0.0, max_vertices: int = 1_000_000,
                           with_index: bool = False, with_land_faces: bool = False):
    """Norkyst's seafloor for the 3D view, on its rho points (every few, for at most about
    max_vertices): (lon, lat, depth, faces), depth h in m (positive down) at sea and 0 on land; with_index
    also (step, i, j), the stride and each point's row and column in the full grid; with_land_faces also
    a bool per face: every full-resolution cell under it is land (a fjord narrower than the stride is not)"""
    lat_sub, lon_sub, mask_sub, h_sub, i0, i1, j0, j1 = _crop_native_grid(bounds, margin_deg)[:8]
    mask_sub, h_sub = np.asarray(mask_sub), np.asarray(h_sub, dtype=np.float64)
    missing = _norkyst_missing_sea()[i0:i1, j0:j1]
    if missing.any():  # the sea Norkyst leaves out: ETOPO1's depth (Norkyst has 10 m there)
        from scipy.interpolate import RegularGridInterpolator
        m_lat, m_lon = np.asarray(lat_sub)[missing], np.asarray(lon_sub)[missing]
        e_lat, e_lon, altitude = _etopo_heights(np.floor(m_lat.min()), np.ceil(m_lat.max()),
                                                np.floor(m_lon.min()), np.ceil(m_lon.max()), 1)
        etopo = RegularGridInterpolator((e_lat, e_lon), altitude.astype(np.float64), bounds_error=False,
                                        fill_value=-10.0)
        mask_sub, h_sub = np.where(missing, 1.0, mask_sub), h_sub.copy()
        h_sub[missing] = np.maximum(-etopo(np.column_stack([m_lat, m_lon])), 1.0)
    step = max(1, int(np.ceil(np.sqrt(np.size(lat_sub) / max_vertices))))
    lat, lon = np.asarray(lat_sub)[::step, ::step], np.asarray(lon_sub)[::step, ::step]
    depth = np.where(mask_sub[::step, ::step] > 0.5, h_sub[::step, ::step], 0.0)
    idx = np.arange(lat.size).reshape(lat.shape)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int32)
    out = lon.ravel(), lat.ravel(), depth.ravel().astype(np.float32), faces
    if with_index:
        i, j = np.meshgrid(i0 + step * np.arange(lat.shape[0]), j0 + step * np.arange(lat.shape[1]), indexing="ij")
        out += ((step, i.ravel(), j.ravel()),)
    if with_land_faces:
        sea = np.asarray(mask_sub) > 0.5
        n_sea = np.pad(np.cumsum(np.cumsum(sea, axis=0, dtype=np.int64), axis=1), ((1, 0), (1, 0)))
        r, c = step * np.arange(lat.shape[0]), step * np.arange(lat.shape[1])
        r0, r1, c0, c1 = r[:-1, None], r[1:, None] + 1, c[None, :-1], c[None, 1:] + 1
        quad_land = (n_sea[r1, c1] - n_sea[r0, c1] - n_sea[r1, c0] + n_sea[r0, c0] == 0).ravel()
        out += (np.concatenate([quad_land, quad_land]),)
    return out


def open_edges(faces) -> np.ndarray:
    """a triangle mesh's edges of one face only, as sorted (a, b) rows in order: unique on one int64 per
    edge (np.unique over rows took ~0.5 s for a seafloor detail, this ~0.02 s)"""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1).astype(np.int64)
    n = int(edges.max(initial=0)) + 1
    key, count = np.unique(edges[:, 0] * n + edges[:, 1], return_counts=True)
    key = key[count == 1]
    return np.column_stack([key // n, key % n])


DEPTH_LINE_LEVELS = (10, 20, 50, 100, 200, 300, 500, 1000, 2000, 3000, 4000, 5000)  # m, the map's depth lines


def depth_lines(row, col, depth, faces, deep, gamma=1.0) -> tuple:
    """depth lines on a seafloor mesh (depth in m, positive down): (segments (n, 2, 2) as napari Vectors in
    (row, col), their colours, the depths drawn); dark where the colours (0 to deep m, with gamma) are light,
    light where they are dark"""
    from matplotlib.figure import Figure
    levels = [v for v in DEPTH_LINE_LEVELS if v < np.nanmax(depth)]
    if not levels:
        return np.empty((0, 2, 2)), np.empty((0, 4)), []
    contours = Figure().add_subplot().tricontour(col, row, faces, depth, levels=levels)
    segments, colors = [], []
    for level, path in zip(levels, contours.get_paths()):
        dark = min(level / deep, 1.0) ** gamma < 0.5
        for line in path.to_polygons(closed_only=False):
            if len(line) < 2:
                continue
            line = line[:, ::-1]  # (col, row) -> (row, col)
            segments.append(np.stack([line[:-1], np.diff(line, axis=0)], axis=1))
            colors.append(np.tile([0.1, 0.15, 0.25, 0.7] if dark else [0.85, 0.9, 0.95, 0.6], (len(line) - 1, 1)))
    if not segments:
        return np.empty((0, 2, 2)), np.empty((0, 4)), levels
    return np.concatenate(segments), np.concatenate(colors), levels


def faces_beyond(points, other_points, other_faces, distance) -> np.ndarray:
    """other_faces (of other_points) with a corner farther than distance from all points: the cells of a
    coarser mesh beyond a finer one's (its points at most 2 x distance apart)"""
    from scipy.spatial import cKDTree
    near, _ = cKDTree(points).query(other_points, distance_upper_bound=distance)
    return other_faces[(~np.isfinite(near))[other_faces].any(axis=1)]


def sea_depth_under_land(depth, index, keep=None) -> np.ndarray:
    """build_seafloor_surface's depth (with_index's index) with each land point but keep's (bool per point)
    at the nearest sea point's depth"""
    from scipy.ndimage import distance_transform_edt
    _step, i, _j = index
    ny = len(np.unique(i))
    grid = np.asarray(depth, dtype=np.float32).reshape(ny, -1)
    if not (grid > 0).any():
        return grid.ravel()
    nearest = grid[tuple(distance_transform_edt(grid <= 0, return_distances=False, return_indices=True))]
    fill = grid <= 0
    if keep is not None:
        fill &= ~np.asarray(keep).reshape(grid.shape)
    return np.where(fill, nearest, grid).ravel()


def seafloor_coast_mesh(lon, lat, depth, index, edge: float = 0.05) -> tuple:
    """build_seafloor_surface's mesh (with_index's index) on the cells' corners, where the land squares have
    theirs (the mean of 4 points, as _quad_mesh_geometry). A sea cell is 3 x 3 quads: flat at its own depth
    inside a border edge (a fraction of the cell) wide, the border sloping to the points on the cell's
    edges, which are at 0 next to land, else at the mean of the two cells (a corner: 0 when a cell around
    is land, else the mean of the 4). So the seafloor meets the land squares along their edges with a
    steep slope parallel to the coast, a channel a cell wide keeps its depth all along. A land cell is 2
    triangles at 0, on its own copies of its corners. The inner cells only, as the land mesh. Returns
    (lon, lat, depth, faces, (step, i, j)) as build_seafloor_surface, the points' i/j as fractions"""
    step, i, j = index
    ny = len(np.unique(i))
    shape = (ny, np.size(i) // ny)
    fields = [np.asarray(a, dtype=np.float64).reshape(shape) for a in (lon, lat, depth, i, j)]
    depth = fields[2]

    def corner(a):
        return 0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])

    land = depth == 0
    c_land = land[:-1, :-1] | land[1:, :-1] | land[:-1, 1:] | land[1:, 1:]
    corners = [np.where(c_land, 0.0, corner(f)) if n == 2 else corner(f) for n, f in enumerate(fields)]
    v = [c.ravel() for c in corners]
    c_idx = np.arange(c_land.size).reshape(c_land.shape)

    def add(values, keep):
        """new points (5 fields) where keep; their indices, -1 elsewhere"""
        idx = np.full(keep.shape, -1)
        idx[keep] = len(v[0]) + np.arange(int(keep.sum()))
        for n in range(5):
            v[n] = np.concatenate([v[n], values[n][keep]])
        return idx

    # each edge next to sea: 2 points, edge from its ends, at 0 next to land, else the mean of its two cells
    sides = []
    for a, b, ca, cb in ((np.s_[:-1, 1:-1], np.s_[1:, 1:-1], np.s_[:, :-1], np.s_[:, 1:]),
                         (np.s_[1:-1, :-1], np.s_[1:-1, 1:], np.s_[:-1, :], np.s_[1:, :])):
        keep = ~land[a] | ~land[b]
        d = np.where(land[a] | land[b], 0.0, 0.5 * (depth[a] + depth[b]))
        sides.append([add([d if n == 2 else c[ca] + t * (c[cb] - c[ca]) for n, c in enumerate(corners)], keep)
                      for t in (edge, 1.0 - edge)])
    (top_l, top_r), (left_t, left_b) = sides  # top: from the left end; left: from the top end
    inner = np.s_[1:-1, 1:-1]
    sea = ~land[inner]
    tl, tr, br, bl = c_idx[:-1, :-1], c_idx[:-1, 1:], c_idx[1:, 1:], c_idx[1:, :-1]
    plate = {}  # a sea cell's flat middle, bilinear between its corners
    for r, u in ((1, edge), (2, 1.0 - edge)):
        for c, w in ((1, edge), (2, 1.0 - edge)):
            values = [(1 - u) * ((1 - w) * f[:-1, :-1] + w * f[:-1, 1:]) + u * ((1 - w) * f[1:, :-1] + w * f[1:, 1:])
                      for f in corners]
            values[2] = depth[inner]
            plate[r, c] = add(values, sea)
    grid = [[tl, top_l[:-1, :], top_r[:-1, :], tr],
            [left_t[:, :-1], plate[1, 1], plate[1, 2], left_t[:, 1:]],
            [left_b[:, :-1], plate[2, 1], plate[2, 2], left_b[:, 1:]],
            [bl, top_l[1:, :], top_r[1:, :], br]]
    grid = [[g.ravel() for g in row] for row in grid]
    # the land cells on their own copies of their corners: sharing them, a coast slope's points would be
    # shaded half as the flat land's (a light line down the slope at each corner)
    on_land = np.zeros(c_land.shape, dtype=bool)
    for corner_of in (np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, 1:], np.s_[1:, :-1]):
        on_land[corner_of] |= ~sea
    own = add(corners, on_land)
    l_tl, l_tr, l_br, l_bl = (own[k].ravel() for k in (np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, 1:], np.s_[1:, :-1]))
    sea = sea.ravel()
    faces = [np.column_stack([l_tl, l_tr, l_br])[~sea], np.column_stack([l_tl, l_br, l_bl])[~sea]]
    for r in range(3):
        for c in range(3):
            a, b, d, e = grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]
            faces += [np.column_stack([a, b, d])[sea], np.column_stack([a, d, e])[sea]]
    return v[0], v[1], v[2].astype(np.float32), np.concatenate(faces).astype(np.int32), (step, v[3], v[4])


def detail_land_relief(lon, lat, depth, index) -> tuple:
    """The land of build_seafloor_surface's mesh (with_index's index) raised to ETOPO1's heights (every
    1 arc-minute), for the 3D view's seafloor detail: (lon, lat, height, faces), height in m, the land
    cells as seafloor_coast_mesh's (squares on the cells' corners), their corners next to its sea at 1 m"""
    from scipy.interpolate import RegularGridInterpolator
    _step, i, _j = index
    ny = len(np.unique(i))
    shape = (ny, np.size(i) // ny)
    corners = [0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])
               for a in (np.asarray(lon, dtype=np.float64).reshape(shape), np.asarray(lat, dtype=np.float64).reshape(shape))]
    c_lon, c_lat = corners
    land = np.asarray(depth).reshape(shape)[1:-1, 1:-1] == 0  # the inner cells, as seafloor_coast_mesh
    sea_next = np.zeros(c_lon.shape, dtype=bool)
    for corner_of in (np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, 1:], np.s_[1:, :-1]):
        sea_next[corner_of] |= ~land
    e_lat, e_lon, altitude = _etopo_heights(np.floor(c_lat.min()), np.ceil(c_lat.max()),
                                            np.floor(c_lon.min()), np.ceil(c_lon.max()), 1)
    etopo = RegularGridInterpolator((e_lat, e_lon), np.clip(altitude.astype(np.float32), 0, None),
                                    bounds_error=False, fill_value=0.0)
    height = np.where(sea_next, 1.0, np.maximum(etopo(np.column_stack([c_lat.ravel(), c_lon.ravel()])), 1.0)
                      .reshape(c_lon.shape))
    idx = np.arange(c_lon.size).reshape(c_lon.shape)
    tl, tr, br, bl = (idx[k][land] for k in (np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, 1:], np.s_[1:, :-1]))
    faces = np.concatenate([np.column_stack([tl, tr, br]), np.column_stack([tl, br, bl])]).astype(np.int32)
    return c_lon.ravel(), c_lat.ravel(), height.ravel().astype(np.float32), faces


# Same URL skip_readers.py's _topaz_reader uses for "topaz5". model_depth
# (standard_name sea_floor_depth_below_sea_level) is TOPAZ's own bathymetry
# field -- land = model_depth <= 0, the exact derivation
# skip_readers.py's TOPAZ branch activates via
# land_binary_mask_from_ocean_depth for the real OpenDrift run's fallback
# landmask outside Norkyst's coverage (e.g. Svalbard). This mirrors that
# here so the viewer's land backdrop matches what the simulation actually
# used.
TOPAZ5_URL = _cfg("TOPAZ5_URL")

# Static grid file written by skip/TOPAZ/download_topaz_thredds.py's local
# mirror (same convention as skip_readers.py's TOPAZ_LOCAL_DIR). Preferred
# over TOPAZ5_URL since the live THREDDS dataset has been seen 404ing.
TOPAZ5_LOCAL_GRID = _cfg("TOPAZ5_LOCAL_GRID")

_TOPAZ_GRID_CACHE: list = [None]  # [(lat2d, lon2d, depth2d)] or [None] -- fetched once per process


def _topaz5_grid_from_thredds(url):
    with xr.open_dataset(url) as d:
        return d[["x", "y", "latitude", "longitude", "model_depth"]].load()


def topaz5_grid_path(timeout_s: float = 300) -> str:
    """TOPAZ5_LOCAL_GRID (through a local copy), or when it isn't there a copy of the grid from TOPAZ5_URL"""
    if os.path.isfile(TOPAZ5_LOCAL_GRID):
        return _local_grid_copy(TOPAZ5_LOCAL_GRID, "topaz5_grid")
    return _cached_download("topaz5_grid_thredds.nc", TOPAZ5_URL, _topaz5_grid_from_thredds, timeout_s)


def _run_with_timeout(fn, timeout_s):
    """Runs fn() on a daemon thread, raising TimeoutError if it hasn't
    finished within timeout_s -- xr.open_dataset over OPeNDAP has no
    built-in timeout, so a remote server that accepts the TCP/TLS
    connection but never answers the data request (confirmed directly
    against thredds.met.no on a bad day: curl hangs past 25s past a
    successful TLS handshake) otherwise blocks forever, which previously
    froze the whole viewer before its window even appeared. A plain
    threading.Thread(daemon=True), not a ThreadPoolExecutor, specifically
    so the leaked, still-hanging fetch thread can't block process exit --
    concurrent.futures registers an atexit hook that joins its worker
    threads, which would defeat the point of timing out.
    """
    box = {}

    def _target():
        try:
            box["result"] = fn()
        except Exception as err:
            box["error"] = err

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise TimeoutError(f"timed out after {timeout_s}s")
    if "error" in box:
        raise box["error"]
    return box["result"]


def _load_topaz_grid(timeout_s: float = 60.0) -> tuple:
    """TOPAZ5's own 2D lat/lon/model_depth, read once per process (topaz5_grid_path: the local
    grid, or the copy downloaded from THREDDS; timeout_s bounds that download)."""
    if _TOPAZ_GRID_CACHE[0] is None:
        with xr.open_dataset(topaz5_grid_path(timeout_s)) as ds:
            _TOPAZ_GRID_CACHE[0] = (
                ds["latitude"].values.astype(np.float64),
                ds["longitude"].values.astype(np.float64),
                ds["model_depth"].values.astype(np.float64),
            )
    return _TOPAZ_GRID_CACHE[0]


def build_topaz_land_mesh(bounds: tuple = None, *, margin_deg: float = 0.0, outside_norkyst: bool = True) -> tuple:
    """_build_topaz_land_mesh, kept in GRID_CACHE_DIR per box (leaving out what is inside Norkyst takes ~1.5 s)"""
    box = None if bounds is None else [round(float(x), 6) for x in bounds]
    key = hashlib.sha1(json.dumps([box, margin_deg, outside_norkyst]).encode()).hexdigest()[:16]
    path = os.path.join(GRID_CACHE_DIR, f"topaz5_land_mesh_{key}.npz")
    try:
        with np.load(path) as cached:
            return cached["vertices"], cached["faces"], cached["values"]
    except (OSError, KeyError, ValueError):
        pass
    mesh = _build_topaz_land_mesh(bounds, margin_deg=margin_deg, outside_norkyst=outside_norkyst)
    try:
        os.makedirs(GRID_CACHE_DIR, exist_ok=True)
        tmp = path + f".{os.getpid()}.tmp.npz"
        np.savez(tmp, vertices=mesh[0], faces=mesh[1], values=mesh[2])
        os.replace(tmp, path)
    except OSError:
        pass
    return mesh


def _build_topaz_land_mesh(bounds: tuple = None, *, margin_deg: float = 0.0, outside_norkyst: bool = True) -> tuple:
    """Same construction as build_land_mesh, but for TOPAZ5's own
    curvilinear (polar-stereographic) grid instead of Norkyst's -- meant to
    be rendered as a SEPARATE Surface layer placed BELOW the Norkyst one
    (napari stacks later-added layers in front of earlier ones, so add this
    one first). TOPAZ land cells lying entirely inside Norkyst's footprint
    are left out, since Norkyst's sea cells are transparent and would no
    longer hide them. That mirrors the actual runtime priority OpenDrift
    uses (see skip_readers.py's -landmask norkyst + TOPAZ fallback):
    Norkyst's mask wins everywhere it covers; TOPAZ's cruder depth-threshold
    mask is only ever visible beyond Norkyst's real grid edge (~75.7N,
    e.g. Svalbard). A cell straddling that edge is kept, so there's no gap,
    and can overlap Norkyst's sea by up to one TOPAZ cell.

    TOPAZ has no mask_rho-style wet/dry flag -- land is derived the same
    way skip_readers.py's fallback does: isnan(model_depth), NOT
    model_depth <= 0. Confirmed directly against the real dataset that
    land cells are NaN, not a value <= 0 (every real depth is positive,
    5.8-5321m) -- depth <= 0 can never be True here (NaN <= 0 is False
    under IEEE754), so that would silently classify everything as water.

    outside_norkyst=False keeps all TOPAZ land (the backdrop of a topaz5
    concentration grid).

    Returns (vertices, faces, values), identical convention to
    build_land_mesh.
    """
    from matplotlib.path import Path as MplPath

    lat_full, lon_full, depth_full = _load_topaz_grid()

    if bounds is not None:
        lat_min, lat_max, lon_min, lon_max = bounds
        lat_min -= margin_deg
        lat_max += margin_deg
        lon_min -= margin_deg
        lon_max += margin_deg
        keep = (
            (lat_full >= lat_min) & (lat_full <= lat_max)
            & (lon_full >= lon_min) & (lon_full <= lon_max)
        )
        if not keep.any():
            raise SystemExit(
                f"build_topaz_land_mesh: bounds {bounds} do not overlap TOPAZ5's grid "
                f"(lat[{lat_full.min():.2f},{lat_full.max():.2f}] "
                f"lon[{lon_full.min():.2f},{lon_full.max():.2f}])"
            )
        rows = np.nonzero(keep.any(axis=1))[0]
        cols = np.nonzero(keep.any(axis=0))[0]
        i0, i1 = max(rows.min() - 1, 0), min(rows.max() + 2, lat_full.shape[0])
        j0, j1 = max(cols.min() - 1, 0), min(cols.max() + 2, lat_full.shape[1])
    else:
        i0, i1 = 0, lat_full.shape[0]
        j0, j1 = 0, lat_full.shape[1]

    lat_sub = lat_full[i0:i1, j0:j1]
    lon_sub = lon_full[i0:i1, j0:j1]
    depth_sub = depth_full[i0:i1, j0:j1]

    vertices, _faces, n_quads, interior_shape = _quad_mesh_geometry(lat_sub, lon_sub)
    quad_is_land = np.isnan(depth_sub[1:-1, 1:-1]).ravel()
    if not outside_norkyst:
        return _land_quads_only(vertices, quad_is_land)

    # Any corner outside Norkyst keeps the cell; lat/lon perimeter of the
    # full grid (not a --passing-bounds crop), its ~800m segments are short enough
    # for straight edges in degrees.
    lon_n, lat_n = _native_grid()[:2]
    perimeter = np.column_stack([
        np.concatenate([lon_n[0, :], lon_n[1:, -1], lon_n[-1, -2::-1], lon_n[-2:0:-1, 0]]),
        np.concatenate([lat_n[0, :], lat_n[1:, -1], lat_n[-1, -2::-1], lat_n[-2:0:-1, 0]]),
    ])
    corners_lonlat = vertices[np.repeat(quad_is_land, 4)][:, ::-1]
    # each corner once (neighbouring cells share them), and only those in the outline's box
    corners, which = np.unique(corners_lonlat, axis=0, return_inverse=True)
    in_box = np.all((corners >= perimeter.min(axis=0)) & (corners <= perimeter.max(axis=0)), axis=1)
    corner_inside = np.zeros(len(corners), dtype=bool)
    corner_inside[in_box] = MplPath(perimeter).contains_points(corners[in_box])
    inside = corner_inside[which.ravel()].reshape(-1, 4).all(axis=1)
    quad_is_land[np.nonzero(quad_is_land)[0][inside]] = False

    return _land_quads_only(vertices, quad_is_land)


def build_osm_land_contour(bounds: tuple, *, res_deg: float = 0.01, margin_deg: float = 0.0) -> list:
    """Coastline CONTOUR (outline only, not a filled mask) from
    OpenStreetMap data, via roaring-landmask's own OSM-backed provider --
    evaluate the OSM landmask on a regular
    lon/lat grid, then trace the 0.5 level (the land/water boundary) with
    matplotlib's contour machinery (Agg backend, no window/display --
    matplotlib is already a dependency here, so this avoids adding
    scikit-image just for marching-squares). A reference overlay meant to
    be toggled on/off (added `visible=False` by the caller) to compare
    against Norkyst's/TOPAZ's own coarser model grids, not rendered by
    default.

    bounds: required (lat_min, lat_max, lon_min, lon_max) -- unlike
    build_land_mesh/build_topaz_land_mesh there is no native grid to fall
    back to; a global 0.01deg evaluation grid would be needlessly huge.
    margin_deg: widen bounds by this many degrees on every side before
    evaluating -- same semantics/parameter name as build_land_mesh's and
    build_topaz_land_mesh's own margin_deg (see _crop_native_grid). Useful
    since the caller's bounds are typically the PARTICLES' own observed
    lifetime extent (see alibi.main()), which can be smaller
    than the real coastline a user wants visible nearby (confirmed: a run
    whose particles stayed near Iceland/south Svalbard showed no OSM
    coastline further west/north, even though real coastline is there --
    not missing OSM data, just outside the evaluated box).

    Returns a list of (N,2) float64 (lat, lon) arrays, one per disjoint
    contour segment -- feed directly to napari's add_shapes(...,
    shape_type="path") as one shape per array.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from roaring_landmask import RoaringLandmask, LandmaskProvider

    lat_min, lat_max, lon_min, lon_max = bounds
    lat_min -= margin_deg
    lat_max += margin_deg
    lon_min -= margin_deg
    lon_max += margin_deg
    nx = max(2, int(round((lon_max - lon_min) / res_deg)) + 1)
    ny = max(2, int(round((lat_max - lat_min) / res_deg)) + 1)
    lon = np.linspace(lon_min, lon_max, nx)
    lat = np.linspace(lat_min, lat_max, ny)
    lon2d, lat2d = np.meshgrid(lon, lat)

    osm_mask = RoaringLandmask.new_with_provider(LandmaskProvider.Osm)
    contains = getattr(osm_mask, "contains_many_par", osm_mask.contains_many)
    land = np.asarray(
        contains(lon2d.ravel(), lat2d.ravel()), dtype=np.float32
    ).reshape(lon2d.shape)

    fig, ax = plt.subplots()
    try:
        cs = ax.contour(lon2d, lat2d, land, levels=[0.5])
        segs = [seg[:, ::-1] for seg in cs.allsegs[0]]  # (lon,lat) -> (lat,lon)
    finally:
        plt.close(fig)
    return segs


TOPAZ4_URL = _cfg("TOPAZ4_URL")


def reader_source_list(ds: xr.Dataset) -> list:
    """The ordered list of reader source identifiers (file paths/URLs/
    'roms native'/'constant_reader') OpenDrift itself recorded on this
    output file's own 'readers' global attribute -- no separate log-
    parsing or skip_2023.py metadata change needed, this is OpenDrift's
    own stock serialization (confirmed directly against a real run's
    output: ds.attrs['readers'], plus a per-variable
    ds.attrs['reader_<cf_name>'] showing exactly which reader resolved
    each physical variable after priority/fallback). The raw attribute is
    literally str(an_ordered_dict.keys()) -- 'odict_keys([...])', not
    valid Python on its own -- so this extracts just the bracketed list
    portion and parses that. Returns [] if the attribute is missing
    (older runs, pre-dating this metadata).
    """
    raw = ds.attrs.get("readers")
    if not raw:
        return []
    import re as _re
    import ast as _ast
    m = _re.search(r"\[.*\]", raw)
    if not m:
        return []
    try:
        return _ast.literal_eval(m.group(0))
    except (ValueError, SyntaxError):
        return []


def _classify_reader_source(src: str) -> str:
    """Maps one reader source identifier (as it appears in
    reader_source_list) to a short display kind, for grouping/coloring.
    'other' is a catch-all for anything not recognized, not an error --
    new reader types just show up ungrouped rather than crashing."""
    s = src.lower()
    if src == "constant_reader":
        return "constant"
    if "roms native" in s or "norkyst" in s:
        return "norkyst"
    if "topaz5" in s:
        return "topaz5"
    if "topaz4" in s or "topaz-arc" in s:
        return "topaz4"
    if "/wind/" in s:
        return "wind"
    if "/spm/" in s:
        return "spm"
    if "doc.nc" in s:
        return "doc"
    return "other"


_READER_GRID_CACHE: dict = {}


def _rectangle_corners(lat_min, lat_max, lon_min, lon_max, n_per_edge: int = 50):
    """4-corner lat/lon rectangle boundary -- (lat_min,lon_min),
    (lat_min,lon_max), (lat_max,lon_max), (lat_max,lon_min).

    n_per_edge=1 would be just the 4 corners -- an exact representation
    of the box's edges ONLY under a plate-carree/plain-lat-lon display,
    where a straight line between two lat/lon points IS the real
    constant-latitude/longitude boundary. Under any other display
    projection (see alibi.py's Projection), a straight line
    connecting two corners in PROJECTED space does NOT trace that real
    boundary -- a constant-latitude edge becomes a curved arc (or, near a
    pole in an azimuthal projection, something far more distorted than a
    simple arc) once reprojected. Confirmed directly: wind/SPM reader-
    coverage rectangles rendered as a degenerate triangle under EPSG:3575
    with n_per_edge=1.

    Default 50 densifies each of the 4 edges with that many evenly-spaced
    points in lat/lon space BEFORE any display reprojection, so the
    polygon traces the true boundary regardless of which projection is
    active. Harmless under the default plate-carree projection too -- the
    extra points still land exactly on the same straight lines, just
    rendered as more (colinear, so invisible) vertices.
    """
    corner_lat = [lat_min, lat_min, lat_max, lat_max]
    corner_lon = [lon_min, lon_max, lon_max, lon_min]
    if n_per_edge <= 1:
        return corner_lat, corner_lon
    lats, lons = [], []
    t = np.linspace(0.0, 1.0, n_per_edge, endpoint=False)
    for i in range(4):
        lat0, lat1 = corner_lat[i], corner_lat[(i + 1) % 4]
        lon0, lon1 = corner_lon[i], corner_lon[(i + 1) % 4]
        lats.extend((lat0 + (lat1 - lat0) * t).tolist())
        lons.extend((lon0 + (lon1 - lon0) * t).tolist())
    return lats, lons


def _grid_perimeter(lat2d: np.ndarray, lon2d: np.ndarray, *, stride: int = 1):
    """Walks the border of a 2D curvilinear (lat, lon) grid -- top row
    left-to-right, right column top-to-bottom, bottom row right-to-left,
    left column bottom-to-top -- giving a proper closed polygon that
    follows the grid's REAL boundary shape.

    Required for a polar-stereographic grid like TOPAZ: confirmed
    directly that just connecting its 4 index-corners with straight
    lines is wrong near the pole (the 4 corners can land in wildly
    different longitude sectors -- e.g. -172 to +81 -- since meridians
    converge there, so a straight-line "quadrilateral" between them
    cuts across completely unrelated parts of the globe instead of
    tracing the grid's actual, much more complex true outline). Also
    more accurate than 4 corners for Norkyst's own regional curvilinear
    grid, just less critically so there.

    stride: subsample every Nth perimeter point (still closed/correct,
    just coarser) -- for a 1137x1185 grid like TOPAZ the full perimeter
    is already only ~4600 points, cheap for a napari Shapes polygon, so
    the default (1, no subsampling) is fine; exposed in case a much
    larger grid ever needs it.
    """
    top = slice(0, None, stride)
    lat = list(lat2d[0, top]) + list(lat2d[1:, -1][top]) \
        + list(lat2d[-1, :-1][::-1][top]) + list(lat2d[1:-1, 0][::-1][top])
    lon = list(lon2d[0, top]) + list(lon2d[1:, -1][top]) \
        + list(lon2d[-1, :-1][::-1][top]) + list(lon2d[1:-1, 0][::-1][top])
    return [float(v) for v in lat], [float(v) for v in lon]


def reader_coverage_polygon(kind: str, src: str):
    """(lat, lon) polygon vertices (closed by the caller's Shapes layer)
    outlining one reader's real spatial coverage -- cached per (kind,
    src) since this means a remote fetch (TOPAZ) or a grid file read
    (Norkyst) at most once per process, not once per call.

    Norkyst/TOPAZ: the true grid perimeter (see _grid_perimeter) --
    genuinely not a simple rectangle (regional-rotated for Norkyst,
    polar-stereographic for TOPAZ). Wind/SPM/DOC: these are plain
    regular lat/lon grids (confirmed directly: 1D lat/lon dims, not
    curvilinear), so a simple rectangular bounding box is exact, not an
    approximation.
    'constant'/'other': return None -- a constant reader covers
    everywhere (nothing meaningful to outline); an unrecognized source
    is skipped rather than guessed at.
    """
    key = (kind, src)
    if key in _READER_GRID_CACHE:
        return _READER_GRID_CACHE[key]

    result = None
    if kind == "norkyst":
        with xr.open_dataset(_norkyst_grid_path()) as grid_ds:
            lon_r = grid_ds["lon_rho"].values
            lat_r = grid_ds["lat_rho"].values
        result = _grid_perimeter(lat_r, lon_r)
    elif kind in ("topaz4", "topaz5"):
        if kind == "topaz5" and _TOPAZ_GRID_CACHE[0] is not None:
            # Reuse the land-mesh fetch (_load_topaz_grid) instead of a
            # second xr.open_dataset against the same URL/server.
            lat_r, lon_r, _ = _TOPAZ_GRID_CACHE[0]
        else:
            url = TOPAZ4_URL if kind == "topaz4" else TOPAZ5_URL

            def _fetch():
                with xr.open_dataset(url) as ds:
                    return ds["latitude"].values, ds["longitude"].values
            # Same remote-THREDDS-hang risk as _load_topaz_grid (confirmed
            # directly: thredds.met.no can accept the TLS handshake and
            # then never answer) -- this call previously had no timeout at
            # all, so reader-coverage outlines could hang the viewer a
            # SECOND time even after the land-mesh fetch above already
            # timed out and moved on.
            lat_r, lon_r = _run_with_timeout(_fetch, 15.0)
        result = _grid_perimeter(lat_r, lon_r)
    elif kind in ("wind", "spm", "doc"):
        # skip_2023.py records these as paths RELATIVE to wherever it was
        # actually run from (confirmed: './WIND/...', './SPM/...' --
        # skip_2023.py is always launched from the skip folder)
        # -- resolving that same relative path against the VIEWER's own
        # cwd (alibi's folder) silently points at a nonexistent file
        # (confirmed directly). Resolve against SKIP_DIR instead; leave
        # absolute paths (DOC.nc's own path is already absolute) and URLs
        # untouched.
        path = src
        if not os.path.isabs(src) and "://" not in src and SKIP_DIR:
            path = os.path.join(SKIP_DIR, src)
        with xr.open_dataset(path) as ds:
            latname = "latitude" if "latitude" in ds.coords else "lat"
            lonname = "longitude" if "longitude" in ds.coords else "lon"
            lat_min, lat_max = float(ds[latname].min()), float(ds[latname].max())
            lon_min, lon_max = float(ds[lonname].min()), float(ds[lonname].max())
        result = _rectangle_corners(lat_min, lat_max, lon_min, lon_max)

    _READER_GRID_CACHE[key] = result
    return result


def reader_coverage_shapes(ds: xr.Dataset, on_progress=None) -> tuple:
    """For every distinct reader this run actually used (from
    reader_source_list(ds)), its (kind, src, (lat, lon)) coverage
    polygon. Best-effort per reader (a remote TOPAZ outage or a moved
    wind/SPM file path shouldn't take down the rest of this diagnostic
    overlay) -- but unlike an earlier version of this function, failures
    are RETURNED, not silently dropped (confirmed on a real run: a
    relative-path resolution bug made wind/spm silently vanish with
    nothing in the log to explain why, costing real debugging time to
    track down). Deduplicated by kind (e.g. if both -ocean and -mld used
    the same TOPAZ5 reader, only one outline is returned for it).

    on_progress(kind, src), if given, is called right before each
    reader's fetch starts -- this whole loop has no other feedback
    otherwise (confirmed directly: norkyst's own grid read ~11s + a
    15s TOPAZ timeout + a slow NFS wind-file read ~27s can add up to
    close to a minute with NOTHING printed in between, which looks
    identical to a real hang from the caller's log alone).

    Returns (ok, failed): ok is a list of (kind, src, polygon) tuples
    (ready to render); failed is a list of (kind, src, exception)
    tuples, for the caller to log.
    """
    ok, failed = [], []
    seen = set()
    for src in reader_source_list(ds):
        kind = _classify_reader_source(src)
        if kind in ("constant", "other") or kind in seen:
            continue
        if on_progress is not None:
            on_progress(kind, src)
        try:
            poly = reader_coverage_polygon(kind, src)
        except Exception as err:
            failed.append((kind, src, err))
            continue
        if poly is None:
            continue
        seen.add(kind)
        ok.append((kind, src, poly))
    return ok, failed


SKIP_DIR = _cfg("SKIP_DIR")


def _import_skip_rebalance():
    """Lazy import of skip's skip_rebalance.py (make_tiles) -- same
    sys.path pattern as _import_conc_map_havtrykk. skip_rebalance.py has
    no opendrift dependency (numpy/xarray/stdlib only), so this stays
    lightweight."""
    import sys
    if not SKIP_DIR:
        raise ImportError("data.skip_dir is not set in the config (needed for skip's code)")
    if SKIP_DIR not in sys.path:
        sys.path.insert(0, SKIP_DIR)
    import skip_rebalance
    return skip_rebalance


def _parse_run_meta(run_dir):
    """run_meta.txt -> dict of raw string values, or None if missing."""
    path = os.path.join(run_dir, "run_meta.txt")
    if not os.path.exists(path):
        return None
    meta = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            meta[k] = v
    return meta


def hysteresis_lines_for_run(input_path, step: int = 4):
    """skip runs with -norkyst_hysteresis: the TOPAZ-Norkyst switching bands, from that run's
    run_meta.txt next to input_path, as lines at so many Norkyst cells from the nearest grid edge
    (as skip_readers' _edge_cells measures it: N eta=-1, W xi=0, E xi=-1, S eta=0), each line
    only where its edge is the nearest. Returns {kind: [(lat, lon), ...]} for "out" (where
    elements go to TOPAZ: OUT_MIN and OUT_MAX), "in" (back to Norkyst: IN_MIN and IN_MAX),
    "wide out"/"wide in" (-norkyst_hysteresis_adaptive's wide bands), "far" and "adaptive far"
    (the way back after the switch limit), "coast" (within CELLS of Norkyst land: always
    Norkyst); None when the run had no hysteresis."""
    meta = _parse_run_meta(os.path.dirname(os.path.abspath(str(input_path))))
    if meta is None or meta.get("norkyst_hysteresis", "none") == "none":
        return None
    crop = float(meta.get("norkyst_edge_crop_cells", 0))

    def band(text):
        values = [float(v) for v in text.split(":")]
        return ((crop, crop) + tuple(values))[-4:]

    def per_edge(key, default):
        bands = dict(default)
        for item in meta.get(key, "none").split():
            if item != "none":
                bands[item[0]] = band(item[2:])
        return bands

    usual = per_edge("norkyst_hysteresis_edges", {e: band(meta["norkyst_hysteresis"]) for e in "NWES"})
    adaptive = meta.get("norkyst_hysteresis_adaptive", "none")
    wide = per_edge("norkyst_hysteresis_wide_edges", usual) if adaptive != "none" else None
    switches = meta.get("norkyst_hysteresis_max_switches", "none")
    with xr.open_dataset(_norkyst_grid_path()) as grid:
        lat, lon, sea = grid["lat_rho"].values, grid["lon_rho"].values, grid["mask_rho"].values > 0
    ny, nx = lat.shape

    def line(edge, v):
        """(lat, lon) of the cells v from edge, between the diagonals where that edge is nearest"""
        if edge in "NS":
            y = v if edge == "S" else ny - 1 - v
            x = np.arange(np.ceil(v), np.floor(nx - 1 - v) + 1, step)
            y = np.full(len(x), y)
        else:
            x = v if edge == "W" else nx - 1 - v
            y = np.arange(np.ceil(v), np.floor(ny - 1 - v) + 1, step)
            x = np.full(len(y), x)
        i0 = np.clip(np.floor(y).astype(int), 0, ny - 2)
        j0 = np.clip(np.floor(x).astype(int), 0, nx - 2)
        fy, fx = (y - i0)[:, None], (x - j0)[:, None]
        out = []
        for a in (lat, lon):
            out.append(((a[i0, j0] * (1 - fx[:, 0]) + a[i0, j0 + 1] * fx[:, 0]) * (1 - fy[:, 0])
                        + (a[i0 + 1, j0] * (1 - fx[:, 0]) + a[i0 + 1, j0 + 1] * fx[:, 0]) * fy[:, 0]))
        return tuple(out)

    def lines(bands, idx):
        return [line(e, v) for e, b in bands.items() for v in sorted({b[i] for i in idx})]

    result = {"out": lines(usual, (0, 1)), "in": lines(usual, (2, 3))}
    if wide is not None:
        result["wide out"] = lines(wide, (0, 1))
        result["wide in"] = lines(wide, (2, 3))
    if switches != "none":
        result["far"] = [line(e, float(switches.split(":")[1])) for e in "NWES"]
    if adaptive != "none":
        result["adaptive far"] = [line(e, float(adaptive.split(":")[1])) for e in "NWES"]
    coast_cells = float(meta.get("norkyst_coast_cells", 0))
    if coast_cells > 0:
        import contourpy
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(sea)
        gen = contourpy.contour_generator(z=dist, line_type="Separate")
        result["coast"] = []
        for seg in gen.lines(coast_cells):
            if len(seg) >= 8:  # not the tiny rings around single islets
                x, y = seg[:, 0], seg[:, 1]
                i0, j0 = np.clip(np.floor(y).astype(int), 0, ny - 2), np.clip(np.floor(x).astype(int), 0, nx - 2)
                fy, fx = y - i0, x - j0
                result["coast"].append(tuple(
                    (a[i0, j0] * (1 - fx) + a[i0, j0 + 1] * fx) * (1 - fy)
                    + (a[i0 + 1, j0] * (1 - fx) + a[i0 + 1, j0 + 1] * fx) * fy for a in (lat, lon)))
    return result


def tile_shapes_for_run(input_path):
    """For a rebalanced run, (worker_ids, polygons, approximate) outlining
    skip's own spatial tile partition (skip_rebalance.make_tiles), read
    from that run's own run_meta.txt (tiles=NLATxNLON, bounds=...) sitting
    next to input_path. One axis-aligned rectangle per worker; worker id =
    ilat*nlon+ilon, matching Output/.../workers/W{id}/ (make_tiles' own
    row-major convention -- confirmed against progress.py's own worker
    table, which lists W0=[0,0], W1=[0,1], ... in the same order).

    Returns None if this run wasn't tiled at all (classic run, or
    run_meta.txt missing/incomplete).

    Exact for plain runs (the static grid) and for steam_tiles runs, whose
    frozen partition is read from the run's steam_tiles.log. With
    adaptive_tiles (disabled in skip_2023.py), or a steam_tiles run without
    that log, boundaries can differ from what is drawn -- `approximate=True`
    flags that case so the caller can say so.
    """
    run_dir = os.path.dirname(os.path.abspath(str(input_path)))
    meta = _parse_run_meta(run_dir)
    if meta is None or meta.get("mode") != "rebalance":
        return None
    tiles_str = meta.get("tiles")
    bounds_str = meta.get("bounds")
    if not tiles_str or not bounds_str or "x" not in tiles_str:
        return None
    try:
        nlat, nlon = (int(v) for v in tiles_str.split("x"))
        lat_min, lat_max, lon_min, lon_max = (float(v) for v in bounds_str.split(","))
    except ValueError:
        return None

    # steam_tiles runs: the frozen partition skip wrote to steam_tiles.log ("partition:"
    # lines "W{id} ... lat=[a,b] lon=[c,d]"), exact for the whole run
    steam_log = os.path.join(run_dir, "steam_tiles.log")
    if meta.get("steam_tiles") == "1" and os.path.isfile(steam_log):
        rx = re.compile(r"^\s+W(\d+) .*lat=\[([-\d.]+),([-\d.]+)\] lon=\[([-\d.]+),([-\d.]+)\]")
        worker_ids, polygons = [], []
        with open(steam_log) as f:
            for line in f:
                m = rx.match(line)
                if m:
                    worker_ids.append(int(m[1]))
                    polygons.append(_rectangle_corners(*(float(m[k]) for k in (2, 3, 4, 5))))
        if worker_ids:
            return worker_ids, polygons, meta.get("adaptive_tiles") == "1"

    sr = _import_skip_rebalance()
    tiles = sr.make_tiles(lat_min, lat_max, lon_min, lon_max, nlat, nlon)

    worker_ids, polygons = [], []
    for ilat, ilon, lat0, lat1, lon0, lon1 in tiles:
        worker_ids.append(ilat * nlon + ilon)
        polygons.append(_rectangle_corners(lat0, lat1, lon0, lon1))

    approximate = meta.get("adaptive_tiles") == "1" or meta.get("steam_tiles") == "1"
    return worker_ids, polygons, approximate


def domain_outline_for_run(input_path):
    """(plat, plon) rectangle outlining the run's configured -bounds
    (lat_min, lat_max, lon_min, lon_max from that run's own run_meta.txt),
    regardless of tiling mode -- written unconditionally for every mode
    (rebalance, tiles_norb, lon_band), unlike tile_shapes_for_run which is
    rebalance-only. This is the domain the user actually asked skip to
    simulate (e.g. the full Havtrykk box), independent of land_bounds
    (the particles' own observed lifetime extent, used elsewhere for the
    land/OSM backdrop) -- deliberately NOT cropped/margined the same way,
    since the whole point is showing the configured domain boundary even
    where no particle happened to reach.

    Returns None if run_meta.txt is missing/incomplete.
    """
    run_dir = os.path.dirname(os.path.abspath(str(input_path)))
    meta = _parse_run_meta(run_dir)
    if meta is None:
        return None
    bounds_str = meta.get("bounds")
    if not bounds_str:
        return None
    try:
        lat_min, lat_max, lon_min, lon_max = (float(v) for v in bounds_str.split(","))
    except ValueError:
        return None
    return _rectangle_corners(lat_min, lat_max, lon_min, lon_max)


HAVTRYKK_DEPTH_FILE = _cfg("HAVTRYKK_DEPTH_FILE")


def build_havtrykk_domain_contour(stride: int = 1) -> list:
    """Coastline-style CONTOUR of skip's real Havtrykk domain shape --
    area_categories > 1 (NTCS categories 2-5: inner waters / sea
    territory / continental shelf) on the havtrykk depth file's own
    (y, x) grid, traced the same way build_osm_land_contour traces OSM
    coastline (matplotlib Agg contour at the 0.5 level between sea/not-
    sea). skip_2023.py's own -region Havtrykk bounds (what
    domain_outline_for_run shows as a plain rectangle) are just a
    bounding box + 1 degree margin AROUND this real, non-rectangular
    shape (see skip_2023.py's own comment there, and
    plot_domain_extents.py's required_sea_domain/havtrykk_categories) --
    this traces the actual region instead, independent of which run or
    -region was used (a fixed reference shape from the havtrykk depth
    file itself, not anything recorded per-run).

    stride: subsample the native 1 km (3151, 1721) grid by this factor
    before contouring. 1 (full resolution) takes ~0.6 s and gives ~45k
    points in ~460 segments; 5 was visibly coarse when zoomed in.

    Returns a list of (N,2) float64 (lat, lon) arrays, one per disjoint
    contour segment -- same convention/consumer as build_osm_land_contour.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with xr.open_dataset(HAVTRYKK_DEPTH_FILE) as ds:
        cat = ds["area_categories"].values[::stride, ::stride]
        clat = ds["center_lat"].values[::stride, ::stride]
        clon = ds["center_lon"].values[::stride, ::stride]

    sea = (cat > 1).astype(np.float32)

    fig, ax = plt.subplots()
    try:
        cs = ax.contour(clon, clat, sea, levels=[0.5])
        segs = [seg[:, ::-1] for seg in cs.allsegs[0]]  # (lon,lat) -> (lat,lon)
    finally:
        plt.close(fig)
    return segs


def build_havtrykk_domain_mesh(stride: int = 5) -> tuple:
    """Havtrykk's real domain shape (area_categories>1 "required sea") as
    a napari Surface mesh for a transparent FILLED overlay -- same
    quad-mesh technique as build_land_mesh/build_topaz_land_mesh
    (_quad_mesh_geometry), alternative to build_havtrykk_domain_contour's
    outline-only trace for when a filled region reads more clearly than a
    many-segment contour line (the real shape has ~267 disjoint pieces at
    default stride, mostly coastal slivers/islands).

    Unlike build_land_mesh (which keeps every quad and colors land vs
    water differently), quads OUTSIDE the required-sea region are dropped
    entirely here, not just colored 0 -- each quad owns its own 4
    unshared vertices (see _quad_mesh_geometry), so excluding a quad's
    4-vertex block and renumbering the remaining ones is simple, and the
    result is that nothing is drawn at all outside the real shape (true
    transparency via a uniform opacity on the caller's single-color
    layer), instead of an opaque/dim rectangle covering the whole grid
    with a value-0 "hole".

    stride: 5 (5 km quads) by default; a full ~4.5M-face mesh would be too slow/heavy
    to build and render for an off-by-default reference layer.

    Returns (vertices, faces): vertices (N,2) float64 (lat,lon) degrees,
    faces (M,3) int32 -- only required-sea quads, no per-vertex values
    needed since every included quad means the same thing (caller picks
    one solid color/opacity for the whole layer).
    """
    with xr.open_dataset(HAVTRYKK_DEPTH_FILE) as ds:
        cat = ds["area_categories"].values[::stride, ::stride]
        clat = ds["center_lat"].values[::stride, ::stride].astype(np.float64)
        clon = ds["center_lon"].values[::stride, ::stride].astype(np.float64)

    vertices, faces, n_quads, interior_shape = _quad_mesh_geometry(clat, clon)
    cat_interior = cat[1:-1, 1:-1]  # see _quad_mesh_geometry: outermost ring dropped
    keep = (cat_interior > 1).ravel()

    kept_vertices = vertices.reshape(n_quads, 4, 2)[keep].reshape(-1, 2)
    n_kept = int(keep.sum())
    base = np.arange(n_kept) * 4
    v00, v01, v10, v11 = base, base + 1, base + 2, base + 3
    kept_faces = np.concatenate([
        np.column_stack([v00, v01, v10]),
        np.column_stack([v01, v11, v10]),
    ]).astype(np.int32)
    return kept_vertices, kept_faces


def _import_conc_map_havtrykk():
    """Lazy import of skip's conc_map_havtrykk.py (grid_concentration,
    GRID_LOADERS, period_edges) -- skip isn't a package, so SKIP_DIR is
    added to sys.path here directly (rather than requiring the caller to
    set PYTHONPATH/sys.path themselves and risk forgetting it -- confirmed
    this exact failure mode: a user's PYTHONPATH covered the opendrift fork
    but not skip, raising ModuleNotFoundError at concentration-mode
    startup). Deferred to call time, not module import time, so this
    module stays independently importable/testable even without this path
    set up yet. conc_map_havtrykk.py itself has no opendrift dependency
    (just numpy/pandas/xarray/pyproj), so this stays lightweight for this
    viewer's own separate, smaller dependency set.
    """
    import sys
    if not SKIP_DIR:
        raise ImportError("data.skip_dir is not set in the config (needed for skip's code)")
    if SKIP_DIR not in sys.path:
        sys.path.insert(0, SKIP_DIR)
    import conc_map_havtrykk
    if not getattr(conc_map_havtrykk, "_odv_topaz_fallback", False):
        # its topaz5 grid file, or else ours (topaz5_grid_path), looked up when the grid is loaded
        load = conc_map_havtrykk.GRID_LOADERS["topaz5"]

        def load_topaz5(*a, **kw):
            if not os.path.isfile(conc_map_havtrykk.TOPAZ5_GRID_FILE):
                conc_map_havtrykk.TOPAZ5_GRID_FILE = topaz5_grid_path()
            return load(*a, **kw)

        conc_map_havtrykk.GRID_LOADERS["topaz5"] = load_topaz5
        conc_map_havtrykk._odv_topaz_fallback = True
    return conc_map_havtrykk


def build_latlon_resampler(x, y, transformer, *, res_deg=0.01, max_gap_deg=0.03, sea_mask=None):
    """Precompute a nearest-neighbor mapping from a regular grid in some
    PROJECTED x/y space (e.g. conc_map_havtrykk.py's EPSG:3575 or Norkyst
    polar-stereographic output) onto a regular lat/lon raster, via
    inverse-transforming cell centers -- reusable across many value arrays
    sharing that same source grid (e.g. every timestep of a concentration
    stack) without rebuilding the KD-tree each time.

    Still used for grid="havtrykk" (no native curvilinear mesh of its own)
    and as the underlying approach for grid="norkyst" before
    build_concentration_mesh_geometry/build_concentration_mesh_stack existed
    -- for grid="norkyst" specifically, prefer those instead: they bin
    particles directly onto Norkyst's native grid cells and render via a
    Surface mesh (same construction as build_land_mesh), avoiding this
    function's lat/lon-raster resampling step entirely instead of treating
    it as an "acceptable approximation" for an already spatially-binned
    quantity.

    sea_mask: optional (ny,nx) bool array (same shape as the source grid) --
    if given, only sea cells are used as source points for the nearest-
    neighbor lookup, so query points near the coast snap to real sea data
    instead of occasionally picking up a masked-out land cell's NaN.
    """
    from scipy.spatial import cKDTree

    xx, yy = np.meshgrid(x, y)
    lon_c, lat_c = transformer.transform(xx.ravel(), yy.ravel(), direction="INVERSE")
    keep = sea_mask.ravel() if sea_mask is not None else None
    src_lat = lat_c[keep] if keep is not None else lat_c
    src_lon = lon_c[keep] if keep is not None else lon_c
    if len(src_lat) == 0:
        raise SystemExit("build_latlon_resampler: no source points (empty sea_mask?)")

    lat_min, lat_max = float(lat_c.min()), float(lat_c.max())
    lon_min, lon_max = float(lon_c.min()), float(lon_c.max())
    lat_grid = np.arange(lat_min, lat_max + res_deg, res_deg)
    lon_grid = np.arange(lon_min, lon_max + res_deg, res_deg)
    lat_mesh, lon_mesh = np.meshgrid(lat_grid, lon_grid, indexing="ij")
    query_pts = np.column_stack([lat_mesh.ravel(), lon_mesh.ravel()])
    tree = cKDTree(np.column_stack([src_lat, src_lon]))
    dist, idx = tree.query(query_pts)
    return {
        "idx": idx, "valid": dist <= max_gap_deg, "shape": lat_mesh.shape, "keep": keep,
        "lat0": float(lat_grid[0]), "lon0": float(lon_grid[0]), "res": res_deg,
    }


def apply_latlon_resampler(mapping: dict, values_2d: np.ndarray) -> np.ndarray:
    """Apply a mapping from build_latlon_resampler to one (ny,nx) value
    array sharing that mapping's source grid -- cheap (no new KD-tree
    query), suitable for per-frame/per-timestep reuse."""
    vals = values_2d.ravel()
    if mapping["keep"] is not None:
        vals = vals[mapping["keep"]]
    out = vals[mapping["idx"]]
    return np.where(mapping["valid"], out, np.nan).reshape(mapping["shape"])


def build_concentration_stack(
    lon, lat, z, mass, specie, times_1d, name_species, *, grid="norkyst", period="weekly",
    zlevels=None, surface_only=False, bounds=None, res_deg=0.01,
):
    """Precompute a full period-averaged (water, sediment) concentration
    stack, resampled onto a shared lat/lon raster. Returns
    (water_stack, sediment_stack, lat0, lon0, res, period_centers, t_edges)
    where each stack is (n_periods, ny, nx) float32, period_centers is a
    datetime64 array for labeling, t_edges (n_periods+1,) is the bin
    boundaries -- use np.searchsorted(t_edges, raw_timestamp) to map an
    arbitrary (e.g. finer-resolution) timestamp onto a period index.

    Takes arrays, not an xr.Dataset, matching conc_map_havtrykk.
    grid_concentration's own convention -- the caller (alibi.
    main()) sources these from viewer_io.PerFrameParticles (frames.lon/
    frames.extra[...]), which may already have them in memory, rather
    than this function re-reading straight from the dataset. Confirmed
    real cost of that redundant read on a real 180k-particle run,
    especially once --passing-bounds has left a scattered (non-contiguous)
    subset of trajectory rows: a scattered read from this file's chunked+
    compressed layout can end up touching nearly as many storage chunks
    as reading everything, so re-reading mass/z/specie here on top of
    what frames already loaded was pure waste, not a cheap convenience.

    surface_only: keep only the shallowest z-band (matches
    conc_map_havtrykk.py's --surface-only) instead of summing every band --
    z_edges is built ascending (deep to shallow), so the shallowest band is
    index -1, not 0. No effect if zlevels is None (already a single band).
    Water only: sediment species count at any depth.
    """
    cmh = _import_conc_map_havtrykk()

    (x, y, x_edges, y_edges, depth, sea_mask, z_edges, t_edges, conc, mass_grid,
     is_sediment, transformer) = cmh.grid_concentration(
        lon, lat, z, mass, specie, times_1d, name_species,
        grid=grid, period=period, bounds=bounds, zlevels=zlevels,
    )
    sediment_conc = conc[:, is_sediment]  # at any depth: sediment species sit at the seafloor
    if surface_only and zlevels:
        conc = conc[:, :, -1:, :, :]
    # conc: (n_t, nspecies, n_z, ny, nx). Water/sediment split matches
    # conc_map_havtrykk.py's own main() convention: water sums non-sediment
    # species per depth band then we also sum depth here (the viewer shows
    # one flat map, not a per-depth-band set); sediment sums sediment
    # species AND depth (a settled particle's z lands in whichever z-band
    # contains the local seafloor, not physically meaningful on its own).
    water = np.nansum(conc[:, ~is_sediment, :, :, :], axis=(1, 2))
    sediment = np.nansum(sediment_conc, axis=(1, 2))
    # np.nansum turns an all-NaN slice into 0.0, not NaN -- restore NaN
    # wherever EVERY contributing cell was NaN, so "no data" still renders
    # as no data instead of a false zero.
    water_all_nan = np.all(np.isnan(conc[:, ~is_sediment, :, :, :]), axis=(1, 2))
    sediment_all_nan = np.all(np.isnan(sediment_conc), axis=(1, 2))
    water[water_all_nan] = np.nan
    sediment[sediment_all_nan] = np.nan

    mapping = build_latlon_resampler(x, y, transformer, res_deg=res_deg, sea_mask=sea_mask)
    n_t = water.shape[0]
    water_stack = np.stack([apply_latlon_resampler(mapping, water[t]) for t in range(n_t)]).astype(np.float32)
    sediment_stack = np.stack([apply_latlon_resampler(mapping, sediment[t]) for t in range(n_t)]).astype(np.float32)

    # Total mass per cell (--show-total-mass), summed over EVERY specie and
    # EVERY depth band -- unlike water/sediment above, no is_sediment split
    # and no volume/pixel-sed-mass division (raw mass_grid, already
    # time-period-averaged by grid_concentration, not concentration).
    total_mass = np.nansum(mass_grid, axis=(1, 2))
    total_mass_all_nan = np.all(np.isnan(mass_grid), axis=(1, 2))
    total_mass[total_mass_all_nan] = np.nan
    total_mass_stack = np.stack(
        [apply_latlon_resampler(mapping, total_mass[t]) for t in range(n_t)]
    ).astype(np.float32)

    period_centers = (t_edges[:-1] + (t_edges[1:] - t_edges[:-1]) / 2).values
    return (water_stack, sediment_stack, total_mass_stack, mapping["lat0"], mapping["lon0"],
            mapping["res"], period_centers, t_edges.values)


def instantaneous_concentration_frame(
    lon_frame, lat_frame, mass_frame, specie_frame, name_species, *,
    z_frame=None, grid="norkyst", zlevels=None, surface_only=False,
    bounds=None, res_deg=0.01, _cache=[],
):
    """Fast single-frame concentration: bins the CURRENT frame's live
    particle positions directly (no period-averaging machinery -- a true
    single instant isn't an average over multiple snapshots the way
    daily/weekly bins are). Grid/resampler geometry is cached across calls
    (via the _cache mutable default -- deliberate, not a bug: same trick as
    memoizing on first call, keyed by (grid, bounds, res_deg)) since it's
    identical every frame; only the histogram itself re-runs per call,
    which is cheap (~microseconds for realistic particle counts).

    z_frame/zlevels/surface_only: optional depth filter, for consistency
    with build_concentration_stack's --zlevels/--surface-only (otherwise
    switching between daily/weekly and instantaneous mode would silently
    include different particles -- zlevels/surface_only applied there,
    nothing here). surface_only with zlevels=[-50] keeps only particles
    shallower than -50m, matching conc_map_havtrykk.py's own band
    semantics (z > z_edges[-2]).

    Returns (water_frame, sediment_frame, lat0, lon0, res) -- single (ny,nx)
    arrays, not a stack.
    """
    cmh = _import_conc_map_havtrykk()
    key = (grid, tuple(bounds) if bounds else None, res_deg)
    if _cache and _cache[0] == key:
        x_edges, y_edges, transformer, sea_mask, mapping = _cache[1]
    else:
        transformer = cmh.Transformer.from_crs("EPSG:4326", cmh.GRID_CRS_INPUT[grid], always_xy=True)
        x, y, x_edges, y_edges, depth, sea_mask = cmh.GRID_LOADERS[grid](bounds, transformer)
        mapping = build_latlon_resampler(x, y, transformer, res_deg=res_deg, sea_mask=sea_mask)
        _cache[:] = [key, (x_edges, y_edges, transformer, sea_mask, mapping)]

    name_species = [str(s) for s in name_species]
    is_sediment = np.array([n.lower().startswith("sed") for n in name_species])
    finite = np.isfinite(lon_frame) & np.isfinite(lat_frame) & np.isfinite(mass_frame) & (mass_frame > 0)
    if surface_only and zlevels and z_frame is not None:  # water only: sediment species at any depth
        sp_frame = np.clip(np.nan_to_num(specie_frame), 0, len(name_species) - 1).astype(int)
        finite &= (z_frame > sorted(zlevels)[-1]) | is_sediment[sp_frame]
    if not np.any(finite):
        empty = np.full(mapping["shape"], np.nan, dtype=np.float32)
        return empty, empty.copy(), mapping["lat0"], mapping["lon0"], mapping["res"]

    x_f, y_f = transformer.transform(lon_frame[finite], lat_frame[finite])
    specie_f = specie_frame[finite].astype(int)
    mass_f = mass_frame[finite]

    def _bin(mask):
        if not np.any(mask):
            return np.full((len(y_edges) - 1, len(x_edges) - 1), np.nan, dtype=np.float32)
        H, _, _ = np.histogram2d(y_f[mask], x_f[mask], bins=(y_edges, x_edges), weights=mass_f[mask])
        return H

    water_mass = np.zeros_like(_bin(np.zeros_like(specie_f, dtype=bool)))
    sediment_mass = np.zeros_like(water_mass)
    for sp in range(len(name_species)):
        sp_mask = specie_f == sp
        if not np.any(sp_mask):
            continue
        H = _bin(sp_mask)
        if is_sediment[sp]:
            sediment_mass += np.nan_to_num(H)
        else:
            water_mass += np.nan_to_num(H)

    water_mass = np.where(sea_mask, water_mass, np.nan)
    sediment_mass = np.where(sea_mask, sediment_mass, np.nan)
    water_frame = apply_latlon_resampler(mapping, water_mass)
    sediment_frame = apply_latlon_resampler(mapping, sediment_mass)
    return water_frame, sediment_frame, mapping["lat0"], mapping["lon0"], mapping["res"]


_PIXEL_AREA_CACHE = [None]


def _norkyst_pixel_area() -> float:
    """Exact per-cell area (m^2) of Norkyst's native ~800m polar-stereographic
    grid -- constant across every cell (regular in projected xi_rho/eta_rho),
    same value conc_map_havtrykk.grid_concentration computes as pixel_area
    for grid="norkyst"."""
    if _PIXEL_AREA_CACHE[0] is None:
        with xr.open_dataset(_norkyst_grid_path()) as grid_ds:
            xi = np.asarray(grid_ds["xi_rho"].values, dtype=float)
            eta = np.asarray(grid_ds["eta_rho"].values, dtype=float)
        _PIXEL_AREA_CACHE[0] = float(abs(np.diff(xi)[0]) * abs(np.diff(eta)[0]))
    return _PIXEL_AREA_CACHE[0]


# conc_map_havtrykk.py's period bins and sediment constants, copied so the
# period-averaged mesh path does not need skip
PERIOD_FREQ = {"hourly": "h", "2-hourly": "2h", "3-hourly": "3h", "6-hourly": "6h", "12-hourly": "12h", "daily": "D", "weekly": "W-MON", "monthly": "MS", "step": None}
SED_MIXING_DEPTH_M = 0.03
SED_DENSITY_KGM3 = 2600.0
SED_POROSITY = 0.6


def period_edges(times: np.ndarray, freq: str):
    """Half-open period bin edges covering [times.min(), times.max()] (as
    conc_map_havtrykk.period_edges); freq None: one bin per output time"""
    import pandas as pd
    times = np.asarray(times, dtype="datetime64[ns]")
    if freq is None:
        times = np.unique(times)
        step = times[-1] - times[-2] if len(times) > 1 else np.timedelta64(1, "h")
        return pd.DatetimeIndex(np.append(times, times[-1] + step))
    t0 = pd.Timestamp(times.min()).normalize()
    t1 = pd.Timestamp(times.max())
    edges = pd.date_range(t0, t1, freq=freq)
    if len(edges) == 0:
        return pd.DatetimeIndex([t0, t1])
    if edges[0] > t0:
        edges = edges.insert(0, t0)
    if edges[-1] < t1:
        edges = edges.append(pd.DatetimeIndex([t1]))
    return edges


def auto_grid_bounds(lon, lat, pad_frac=0.05) -> tuple:
    """(lat_min, lat_max, lon_min, lon_max) around every particle position, padded"""
    lat, lon = flat_values(lat), flat_values(lon)
    lat_min, lat_max = float(np.nanmin(lat)), float(np.nanmax(lat))
    lon_min, lon_max = float(np.nanmin(lon)), float(np.nanmax(lon))
    dlat = max(lat_max - lat_min, 0.01) * pad_frac
    dlon = max(lon_max - lon_min, 0.01) * pad_frac
    return lat_min - dlat, lat_max + dlat, lon_min - dlon, lon_max + dlon


# model grids the viewer crops to the particles (crop_bounds) unless their full-grid maps are cached already
CROP_GRIDS = ("norkyst", "topaz5", "havtrykk")


def crop_bounds(lon, lat) -> tuple:
    """auto_grid_bounds rounded out to 0.1 degree, so the same run gives the same bounds (and cache)"""
    lat_min, lat_max, lon_min, lon_max = auto_grid_bounds(lon, lat)
    down, up = (lambda v: float(np.floor(v * 10) / 10)), (lambda v: float(np.ceil(v * 10) / 10))
    return down(lat_min), up(lat_max), down(lon_min), up(lon_max)


class FullGridStack:
    """A (periods, cells) stack of a cropped grid read as on the same grid uncropped (full_geo): 0 in
    sea cells outside the crop (no particles there), NaN on land. Per period (stack[p]), for export."""

    def __init__(self, stack, geo, full_geo):
        from scipy.spatial import cKDTree
        _, self.to_full = cKDTree(full_geo["cell_xy"]).query(geo["cell_xy"])
        self.stack, self.ndim = stack, 2
        self.empty = np.where(np.asarray(full_geo["sea_mask"], dtype=bool), 0.0, np.nan).astype(np.float32)

    def __getitem__(self, p):
        out = self.empty.copy()
        out[self.to_full] = np.asarray(self.stack[p], dtype=np.float32)
        return out


AUTO_GRID_BYTES_PER_CELL = 200  # building an auto grid: centres, land test, mesh of its sea cells
AUTO_GRID_ASK_CELLS = 5_000_000  # the concentration panel asks before building a larger auto grid


EARTH_R = 6371007.0  # m, the sphere of the lat-lon grid
DEG_M = np.pi / 180 * EARTH_R  # the lat-lon grid's x/y (plate carree on that sphere) per degree


def _auto_grid_edges(bounds: tuple, res_m: float = None, cells_across: int = 250, latlon: bool = False):
    """(transformer, x_edges, y_edges) of _auto_grid_arrays"""
    from pyproj import Transformer
    lat_min, lat_max, lon_min, lon_max = bounds
    if latlon:  # x/y are lon/lat times DEG_M; cell edges at multiples of the cell size in degrees
        transformer = Transformer.from_crs("EPSG:4326", f"+proj=eqc +R={EARTH_R} +units=m", always_xy=True)
        if res_m is None:
            res_deg = max(lat_max - lat_min, lon_max - lon_min) / cells_across
            res_m = float(np.round(res_deg, -int(np.floor(np.log10(res_deg))))) * DEG_M
        res_deg = res_m / DEG_M
        edges = lambda lo, hi: np.arange(np.floor(lo / res_deg), np.ceil(hi / res_deg) + 1) * res_m
        return transformer, edges(lon_min, lon_max), edges(lat_min, lat_max)
    if lon_max - lon_min > 180:  # a global run: Equal Earth as the display's, the whole width
        proj = "+proj=eqearth +lon_0=0"
        lon_min, lon_max = -180.0, 180.0
    else:
        proj = f"+proj=laea +lat_0={(lat_min + lat_max) / 2} +lon_0={(lon_min + lon_max) / 2}"
    transformer = Transformer.from_crs("EPSG:4326", f"{proj} +units=m +ellps=WGS84", always_xy=True)
    t = np.linspace(0, 1, 50)
    edge_lon = np.concatenate([lon_min + t * (lon_max - lon_min), np.full(50, lon_max),
                               lon_max - t * (lon_max - lon_min), np.full(50, lon_min)])
    edge_lat = np.concatenate([np.full(50, lat_min), lat_min + t * (lat_max - lat_min),
                               np.full(50, lat_max), lat_max - t * (lat_max - lat_min)])
    ex, ey = transformer.transform(edge_lon, edge_lat)
    if res_m is None:
        res_m = max(ex.max() - ex.min(), ey.max() - ey.min()) / cells_across
        res_m = float(np.round(res_m, -int(np.floor(np.log10(res_m)))))  # one significant digit
    x_edges = np.arange(ex.min(), ex.max() + res_m, res_m)
    y_edges = np.arange(ey.min(), ey.max() + res_m, res_m)
    return transformer, x_edges, y_edges


def _auto_grid_arrays(bounds: tuple, res_m: float = None, visited=None, cells_across: int = 250,
                      latlon: bool = False):
    """Regular grid in a Lambert azimuthal equal-area projection centred on
    bounds, so every cell has the same area (latlon: cells of equal size in
    degrees, see _auto_grid_edges). res_m None: ~250 cells across
    the longer side. Land from roaring_landmask when installed; depth
    unknown (inf: a depth band's volume is its full thickness). visited (FinitePositions):
    the particles' positions; their cells count as sea, so particles
    in a coastal cell whose centre is on land are not lost."""
    transformer, x_edges, y_edges = _auto_grid_edges(bounds, res_m, cells_across, latlon)
    x = (x_edges[:-1] + x_edges[1:]) / 2
    y = (y_edges[:-1] + y_edges[1:]) / 2
    depth = np.full((len(y), len(x)), np.inf)
    sea_mask = np.ones((len(y), len(x)), dtype=bool)
    try:
        # cells with a corner off the projection's map (a global grid's corners), or across the dateline
        # (drawn as a sliver across the map), are left out
        ex, ey = np.meshgrid(x_edges, y_edges)
        elon, elat = transformer.transform(ex, ey, direction="INVERSE")
        on_map = np.isfinite(elat)
        on_map = on_map[:-1, :-1] & on_map[1:, :-1] & on_map[:-1, 1:] & on_map[1:, 1:]
        corners = np.stack([elon[:-1, :-1], elon[1:, :-1], elon[:-1, 1:], elon[1:, 1:]])
        with np.errstate(invalid="ignore"):
            on_map &= np.nanmax(corners, 0) - np.nanmin(corners, 0) < 180
        xx, yy = np.meshgrid(x, y)
        lon_c, lat_c = transformer.transform(xx[on_map], yy[on_map], direction="INVERSE")
        sea_mask = on_map.copy()
        sea_mask[on_map] = ~land_at(lon_c, lat_c)
        if visited is not None:
            for seen in visited.map(lambda lon, lat: np.histogram2d(
                    *transformer.transform(lon, lat)[::-1], bins=(y_edges, x_edges))[0] > 0):
                sea_mask |= seen & on_map
        if not sea_mask.any() and visited is not None:  # e.g. a lake missing from GSHHG
            print("auto grid: the land mask has no sea here, not using it", flush=True)
            sea_mask[:] = True
    except ImportError:
        print("auto grid: roaring_landmask not installed, no land mask", flush=True)
    return x, y, x_edges, y_edges, depth, sea_mask, transformer


def _build_model_grid_mesh_geometry(source: str, bounds: tuple = None, visited=None) -> dict:
    """build_concentration_mesh_geometry for grid="model": the cells of the
    ocean model behind `source` (model_grid.load_model_grid), sea cells plus
    any land cell a particle visits (sea_mask False there: no concentration,
    but its mass is kept). Cell areas differ, so pixel_area is per cell."""
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    import model_grid
    with _NETCDF_LOCK:  # netCDF/HDF5 is not thread-safe: other threads read files too
        g = model_grid.load_model_grid(source, bounds)
    lat_mid, lon_mid = float(np.nanmean(g["lat"])), float(np.nanmean(g["lon"]))
    transformer = Transformer.from_crs(
        "EPSG:4326", f"+proj=laea +lat_0={lat_mid} +lon_0={lon_mid} +units=m +ellps=WGS84", always_xy=True)
    cx, cy = transformer.transform(g["lon_corner"], g["lat_corner"])
    corners = [(slice(None, -1), slice(None, -1)), (slice(None, -1), slice(1, None)),
               (slice(1, None), slice(None, -1)), (slice(1, None), slice(1, None))]  # 00 01 10 11
    kx = [cx[c] for c in corners]
    ky = [cy[c] for c in corners]
    # shoelace over 00 -> 01 -> 11 -> 10
    ring = (0, 1, 3, 2)
    area = 0.5 * np.abs(sum(kx[ring[k]] * ky[ring[(k + 1) % 4]] - kx[ring[(k + 1) % 4]] * ky[ring[k]]
                            for k in range(4)))
    x_c, y_c = transformer.transform(g["lon"], g["lat"])
    keep = g["sea"].copy()
    if visited is not None:
        tree = cKDTree(np.column_stack([x_c.ravel(), y_c.ravel()]))
        for part in visited.parts():
            dist, idx = tree.query(np.column_stack(transformer.transform(*part)))
            keep.ravel()[np.unique(idx[dist <= 0.75 * np.sqrt(area.ravel()[idx])])] = True
    jj, ii = np.nonzero(keep)
    ncell = len(jj)
    lat_v = np.stack([g["lat_corner"][c][jj, ii] for c in corners], axis=1).ravel()
    lon_v = np.stack([g["lon_corner"][c][jj, ii] for c in corners], axis=1).ravel()
    base = np.arange(ncell, dtype=np.int32) * 4
    faces = np.empty((2 * ncell, 3), dtype=np.int32)
    faces[0::2] = np.column_stack([base, base + 1, base + 2])
    faces[1::2] = np.column_stack([base + 1, base + 3, base + 2])
    return {
        "vertices": np.column_stack([lat_v, lon_v]), "faces": faces, "n_quads": ncell,
        "center_lat": g["lat"][jj, ii], "center_lon": g["lon"][jj, ii],
        "h": g["depth"][jj, ii], "sea_mask": g["sea"][jj, ii],
        "cell_xy": np.column_stack([x_c[jj, ii], y_c[jj, ii]]), "transformer": transformer,
        "pixel_area": area[jj, ii], "edge_cropped": np.zeros(ncell, dtype=bool), "i0": 0, "j0": 0,
        # for export: the full grid, and where each cell sits in it
        "grid_shape": keep.shape, "grid_index": (jj, ii), "grid_lat": g["lat"], "grid_lon": g["lon"],
        "grid_lat_corner": g["lat_corner"], "grid_lon_corner": g["lon_corner"],
    }


def _regular_lookup(x_edges, y_edges, jj, ii):
    """(x_edges, y_edges, mesh cell of each grid cell, -1 for none) when the edges are evenly spaced, else None"""
    if not all(np.allclose(np.diff(e), e[1] - e[0]) for e in (x_edges, y_edges)):
        return None
    index = np.full((len(y_edges) - 1, len(x_edges) - 1), -1, dtype=np.int32)
    index[jj, ii] = np.arange(len(jj), dtype=np.int32)
    return np.asarray(x_edges, dtype=float), np.asarray(y_edges, dtype=float), index


def _regular_cells(lookup, x, y):
    """the mesh cell of each projected position on a regular grid (_regular_lookup), -1 outside its cells"""
    x_edges, y_edges, index = lookup
    with np.errstate(invalid="ignore"):
        ix = np.floor((x - x_edges[0]) / (x_edges[1] - x_edges[0]))
        iy = np.floor((y - y_edges[0]) / (y_edges[1] - y_edges[0]))
        inside = (ix >= 0) & (ix < index.shape[1]) & (iy >= 0) & (iy < index.shape[0])
    cells = np.full(len(x), -1, dtype=np.intp)
    cells[inside] = index[iy[inside].astype(np.intp), ix[inside].astype(np.intp)]
    return cells


def _build_regular_grid_mesh_geometry(grid: str, bounds: tuple = None, res_m: float = None,
                                      visited=None) -> dict:
    """build_concentration_mesh_geometry for a REGULAR projected grid
    (havtrykk / topaz5) -- same returned dict contract as the norkyst
    (curvilinear) version, so build_concentration_mesh_stack can bin onto
    either without caring which. Only SEA cells become mesh quads (land has
    no concentration and dropping it roughly halves the mesh), each quad's
    4 corners taken exactly from the grid's own x/y cell edges and inverse-
    transformed to lon/lat (so the Surface reprojects per-vertex like the
    norkyst/land mesh, instead of a non-reprojectable raster Image)."""
    if grid in ("auto", "latlon"):
        x, y, x_edges, y_edges, depth, sea_mask, transformer = _auto_grid_arrays(
            bounds, res_m, visited, latlon=grid == "latlon")
    else:
        cmh = _import_conc_map_havtrykk()
        transformer = cmh.Transformer.from_crs(
            "EPSG:4326", cmh.GRID_CRS_INPUT[grid], always_xy=True)
        x, y, x_edges, y_edges, depth, sea_mask = cmh.GRID_LOADERS[grid](bounds, transformer)

    jj, ii = np.nonzero(sea_mask)   # sea-cell row/col on the native grid
    ncell = len(jj)
    if ncell == 0:
        raise SystemExit(f"grid {grid!r}: no sea cells in bounds {bounds}")

    # 4 corners per cell from the exact cell edges, order (y0x0,y0x1,y1x0,y1x1)
    xe0, xe1 = x_edges[ii], x_edges[ii + 1]
    ye0, ye1 = y_edges[jj], y_edges[jj + 1]
    cx = np.empty((ncell, 4)); cy = np.empty((ncell, 4))
    cx[:, 0], cy[:, 0] = xe0, ye0
    cx[:, 1], cy[:, 1] = xe1, ye0
    cx[:, 2], cy[:, 2] = xe0, ye1
    cx[:, 3], cy[:, 3] = xe1, ye1
    lon_v, lat_v = transformer.transform(cx.ravel(), cy.ravel(), direction="INVERSE")
    vertices = np.column_stack([lat_v, lat_v * 0 + lon_v])  # (4*ncell, 2) = (lat, lon)

    base = np.arange(ncell, dtype=np.int32) * 4
    faces = np.empty((2 * ncell, 3), dtype=np.int32)
    faces[0::2] = np.column_stack([base, base + 1, base + 2])
    faces[1::2] = np.column_stack([base + 1, base + 3, base + 2])

    cell_x, cell_y = x[ii], y[jj]
    lon_c, lat_c = transformer.transform(cell_x, cell_y, direction="INVERSE")
    dx, dy = abs(np.diff(x_edges)[0]), abs(np.diff(y_edges)[0])
    pixel_area = float(dx * dy)
    if grid == "latlon":  # the true area of each cell, smaller towards the poles
        lat_e = np.deg2rad(y_edges / DEG_M)
        pixel_area = EARTH_R ** 2 * np.deg2rad(dx / DEG_M) * np.abs(np.sin(lat_e[jj + 1]) - np.sin(lat_e[jj]))
    return {
        "vertices": vertices, "faces": faces, "n_quads": ncell,
        "center_lat": lat_c, "center_lon": lon_c,
        "h": depth[jj, ii], "sea_mask": np.ones(ncell, dtype=bool),
        "cell_xy": np.column_stack([cell_x, cell_y]), "transformer": transformer,
        # cell area (m^2), constant for these regular grids but latlon (per cell) -- used by the
        # stack's water-column / sediment volume conversion.
        "pixel_area": pixel_area,
        "cell_side": float(max(dx, dy)),  # in x/y units: how far a particle in a cell can be from its centre
        # no edge_crop_cells concept here (land cells are dropped from the
        # mesh outright, not masked) -- all-False keeps the dict contract
        # consistent with the norkyst branch.
        "edge_cropped": np.zeros(ncell, dtype=bool),
        # Not a native curvilinear grid -- i0/j0 unused (native-index cell
        # assignment is norkyst-only), kept for dict-contract consistency.
        "i0": 0, "j0": 0,
        "regular": _regular_lookup(x_edges, y_edges, jj, ii),
        # for export: the full grid, and where each cell sits in it
        "grid_shape": sea_mask.shape, "grid_index": (jj, ii), "grid_x": x, "grid_y": y,
        "grid_x_edges": x_edges, "grid_y_edges": y_edges,
    }


def build_concentration_mesh_geometry(bounds: tuple = None, margin_deg: float = 0.0,
                                       edge_crop_cells: int = 0, grid: str = "norkyst",
                                       res_m: float = None, visited=None, source: str = None) -> dict:
    """Same psi-corner quad mesh as build_land_mesh (same crop, same shared
    _quad_mesh_geometry), generalized to also return each quad's center
    position and bathymetry -- lets concentration be binned directly onto
    Norkyst's own native grid cells and rendered via a Surface mesh in the
    same projection as the land layer, instead of resampled onto an
    approximate lat/lon raster (see build_latlon_resampler).

    Returns a dict: vertices/faces (as build_land_mesh), n_quads,
    center_lat/center_lon ((n_quads,) flat, degrees), h ((n_quads,) flat,
    bathymetry, positive down), sea_mask ((n_quads,) flat bool), cell_xy
    ((n_quads,2) float, Norkyst polar-stereographic projected meters -- the
    SAME CRS conc_map_havtrykk.py uses for grid="norkyst") and transformer
    (EPSG:4326 -> that CRS). cell_xy/transformer let a caller bin particles
    onto the nearest cell by projected-metric distance rather than raw
    degree distance, so longitude-degree compression at this grid's high
    latitudes doesn't bias which cell a particle snaps to.

    grid: "norkyst" (curvilinear, this function's body) or "havtrykk"/
    "topaz5" (regular projected grids, delegated to
    _build_regular_grid_mesh_geometry) -- same returned-dict contract either
    way, so the stack builder is grid-agnostic.
    """
    if grid == "model":
        return _build_model_grid_mesh_geometry(source, bounds, visited)
    if grid != "norkyst":
        return _build_regular_grid_mesh_geometry(grid, bounds, res_m, visited)
    lat_sub, lon_sub, mask_sub, h_sub, i0, i1, j0, j1, edge_sub = _crop_native_grid(
        bounds, margin_deg, edge_crop_cells=edge_crop_cells
    )
    vertices, faces, n_quads, interior_shape = _quad_mesh_geometry(lat_sub, lon_sub)

    center_lat = lat_sub[1:-1, 1:-1].ravel()
    center_lon = lon_sub[1:-1, 1:-1].ravel()
    h = h_sub[1:-1, 1:-1].ravel()
    sea_mask = (mask_sub[1:-1, 1:-1] > 0.5).ravel()
    edge_cropped = edge_sub[1:-1, 1:-1].ravel()

    from pyproj import Transformer
    transformer = Transformer.from_crs("EPSG:4326", NORKYST_PROJ4, always_xy=True)
    cx, cy = transformer.transform(center_lon, center_lat)
    cell_xy = np.column_stack([cx, cy])

    return {
        "vertices": vertices, "faces": faces, "n_quads": n_quads,
        "center_lat": center_lat, "center_lon": center_lon,
        "h": h, "sea_mask": sea_mask, "cell_xy": cell_xy, "transformer": transformer,
        # (rows, cols) shape before the .ravel() above -- lets a caller
        # recover true grid-index adjacency (divmod(flat_idx, cols)) for
        # e.g. a 3x3 neighbour lookup, instead of only nearest-by-distance.
        "interior_shape": interior_shape,
        # for export (as the other grids): every interior cell is a quad, row by row
        "grid_shape": interior_shape, "grid_index": np.unravel_index(np.arange(n_quads), interior_shape),
        # True where sea_mask's False is only due to edge_crop_cells, not
        # Norkyst's own real mask_rho -- lets --show-total-mass-land exclude
        # these (not real "leaked" land) instead of counting them as such.
        "edge_cropped": edge_cropped,
        # Crop offset into the FULL native grid -- local interior row/col 0
        # corresponds to full-grid row/col (i0+1)/(j0+1) (the quad corner
        # padding ring is dropped by the [1:-1,1:-1] slices above). Lets a
        # caller convert a FULL-grid native index (e.g. from
        # _fit_full_native_index_interpolator) into this geometry's own
        # local cell index.
        "i0": i0, "j0": j0,
    }


_FULL_NATIVE_INDEX_INTERP_CACHE: list = [None]  # [(interp_row, interp_col)] or [None]

# skip_readers.py's own shared, pickled (lon,lat) -> native-index
# interpolator (see its _SHARED_INTERPOLATOR_FILENAME/ensure_norkyst_
# interpolator_cached) -- same path convention/rationale as NORKYST_GRID
# above (plain constant, not an import of skip_readers, to keep this
# viewer's deps separate from skip's). When present, loading it directly
# (~1.5s) is both faster AND more exact than re-fitting our own copy from
# scratch (~40s) -- confirmed two independently-fit LinearNDInterpolators
# over the IDENTICAL input grid can still disagree by sub-meter margins
# right at exact cell boundaries (floating-point/triangulation
# nondeterminism between separate scipy/qhull runs), even though both are
# "correct" in spirit; loading the literal same object skip itself used
# eliminates that residual source of disagreement entirely.
SKIP_NORKYST_INTERPOLATOR_PICKLE = _cfg("SKIP_NORKYST_INTERPOLATOR_PICKLE")


def _fit_full_native_index_interpolator():
    """TWO LinearNDInterpolators mapping Norkyst's FULL native grid
    (lon,lat) -> native (row, col) index -- every one of its ~1148x2747
    points, not just whatever a --passing-bounds/--edge-crop-cells crop happens to
    leave in view. Replicates the SAME (lon,lat) -> native-grid-index
    mapping OpenDrift's own readers build internally (see opendrift's
    basereader/structured.py: spl_x/spl_y -- deliberately TWO separate
    interpolators, one per index axis, no map projection involved at all),
    and -- importantly -- the SAME POINT SET: skip's own Norkyst reader
    construction (skip_readers.py's _SHARED_INTERPOLATOR_FILENAME) builds
    and shares ONE interpolator across every worker/chunk/run, built from
    this exact full grid, since it depends only on the static grid, never
    on which worker or .his files are open. Fitting the viewer's own
    interpolator from only a CROPPED subset (an earlier version of this
    function did) uses a DIFFERENT Delaunay triangulation than that shared
    one, which can disagree by a few cm right at cell boundaries --
    confirmed as the cause of ~50 "land, leaked" false positives in a real
    run (2026-10-29 investigation). Fitting from the full grid instead
    targets that same single, well-defined ground truth.

    Row and col MUST be interpolated separately, not folded into one flat
    index (row*cols+col) -- a flat index is not a smooth scalar field over
    (lon,lat): it jumps by `cols` at every row wrap, and on a curvilinear/
    concave grid (e.g. two sides of a narrow fjord) two cells that are
    spatially close can have very different row/col, hence very different
    flat index. Linear interpolation (via the Delaunay triangulation
    LinearNDInterpolator builds) across such a discontinuity produces
    near-arbitrary intermediate values that round to essentially random
    cells -- confirmed empirically: an earlier single-flat-index version of
    this function flagged most of the Norkyst domain as "land" once
    plugged into --show-total-mass-land. Row and col individually don't
    have this problem: each varies smoothly/monotonically along one grid
    axis, same as OpenDrift's own split.

    Cached at module/process level (not per --passing-bounds call) since the full
    grid never changes -- the expensive Delaunay triangulation (same order
    of cost OpenDrift's own reader build pays once, confirmed ~1.5-3.5 min
    for this grid) only runs once per process, reused across every
    --passing-bounds/--edge-crop-cells combination. Returns native-grid row/col
    (0..1147 / 0..2746) -- a caller must subtract its own crop offset
    (geo["i0"]+1, geo["j0"]+1) to get a local cell index.
    """
    if _FULL_NATIVE_INDEX_INTERP_CACHE[0] is not None:
        return _FULL_NATIVE_INDEX_INTERP_CACHE[0]

    if os.path.isfile(SKIP_NORKYST_INTERPOLATOR_PICKLE):
        import pickle
        try:
            with open(SKIP_NORKYST_INTERPOLATOR_PICKLE, "rb") as fh:
                d = pickle.load(fh)
            # OpenDrift's own naming: spl_x -> column index, spl_y -> row
            # index (opendrift/readers/basereader/structured.py), matching
            # the x=col/y=row convention this module's reader.lonlat2xy
            # cross-checks already used throughout this investigation.
            interp_col, interp_row = d["spl_x"], d["spl_y"]
            _FULL_NATIVE_INDEX_INTERP_CACHE[0] = (interp_row, interp_col)
            return interp_row, interp_col
        except Exception:
            pass  # fall through to fitting our own copy below

    from scipy.interpolate import LinearNDInterpolator
    import copy
    with xr.open_dataset(_norkyst_grid_path()) as grid_ds:
        lon_native = grid_ds["lon_rho"].values
        lat_native = grid_ds["lat_rho"].values
    rows, cols = lon_native.shape
    row_idx, col_idx = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    interp_row = LinearNDInterpolator(
        (lon_native.ravel(), lat_native.ravel()), row_idx.ravel().astype(np.float64), fill_value=np.nan
    )
    interp_col = copy.deepcopy(interp_row)
    interp_col.values[:, 0] = col_idx.ravel().astype(np.float64)
    _FULL_NATIVE_INDEX_INTERP_CACHE[0] = (interp_row, interp_col)
    return interp_row, interp_col


_NATIVE_INDEX_PAIR_CACHE: list = [None, None]  # [(interp_row, interp_col), interpolator of both]


def _native_index_pair(interp_row, interp_col):
    """one LinearNDInterpolator giving (row, col) per point, on interp_row's own triangulation (the same
    barycentric weights, so the same values as the two apart, one simplex search instead of two); None
    when the two do not share a triangulation"""
    if _NATIVE_INDEX_PAIR_CACHE[0] != (id(interp_row), id(interp_col)):
        from scipy.interpolate import LinearNDInterpolator
        tri_r, tri_c = getattr(interp_row, "tri", None), getattr(interp_col, "tri", None)
        same = (tri_r is not None and tri_c is not None
                and (tri_r is tri_c or (np.array_equal(tri_r.points, tri_c.points)
                                        and np.array_equal(tri_r.simplices, tri_c.simplices))))
        both = None
        if same:
            both = LinearNDInterpolator(tri_r, np.column_stack([interp_row.values[:, 0], interp_col.values[:, 0]]),
                                        fill_value=interp_row.fill_value)
        _NATIVE_INDEX_PAIR_CACHE[:] = [(id(interp_row), id(interp_col)), both]
    return _NATIVE_INDEX_PAIR_CACHE[1]


_NORKYST_FULL_GRID_SHAPE_CACHE: list = [None]  # [(rows, cols)] or [None]


def _norkyst_full_grid_shape():
    if _NORKYST_FULL_GRID_SHAPE_CACHE[0] is None:
        with xr.open_dataset(_norkyst_grid_path()) as grid_ds:
            _NORKYST_FULL_GRID_SHAPE_CACHE[0] = grid_ds["lon_rho"].values.shape
    return _NORKYST_FULL_GRID_SHAPE_CACHE[0]


_TOPAZ_EDGE_FALLBACK_CACHE: list = [None]  # [(x0, dx, y0, dy, land_grid, transformer)] or [None]

# How close (in native-index cells) a point must be to Norkyst's TRUE
# domain edge (full 1148x2747 grid boundary, not a --passing-bounds crop edge) to
# trigger the TOPAZ5 fallback check below -- Norkyst's own mask near its
# real edge can be unreliable (sponge/boundary-condition cells, not real
# coastline), matching the same mechanism the skip stitching fix's own
# Norkyst+TOPAZ5 fallback (skip_2023.py's _build_boundary_land_test_fn)
# already accounts for. A few cells (~a few km) is enough to cover the
# genuinely-edge-affected band without touching real interior coastline.
NORKYST_EDGE_FALLBACK_MARGIN_CELLS = 10


def _topaz_edge_is_sea(lon, lat):
    """TOPAZ5's own land test (conc_map_havtrykk.load_topaz5_grid's regular
    polar-stereographic grid, model_depth NaN=land) -- used ONLY as a
    fallback for points Norkyst classifies as land AND that sit within
    NORKYST_EDGE_FALLBACK_MARGIN_CELLS of Norkyst's own true domain edge
    (e.g. near Denmark, where Norkyst's real ocean coverage ends and the
    live simulation would have deferred to TOPAZ5 -- ocean=["norkyst",
    "topaz5"] reader-priority fallback). Reads the TOPAZ5 static grid
    (topaz5_grid_path: the configured file or a THREDDS copy) -- deliberately NOT a live OpenDrift
    reader (keeps this viewer dependency-light, same rationale as every
    other *_GRID_FILE constant in this module).
    """
    cache = _TOPAZ_EDGE_FALLBACK_CACHE[0]
    if cache is None:
        from pyproj import Transformer
        try:
            with xr.open_dataset(topaz5_grid_path()) as g:
                x = g["x"].values.astype(float) * 1e5  # 100 km -> m
                y = g["y"].values.astype(float) * 1e5
                depth = g["model_depth"].values.astype(float)
        except (Exception, SystemExit) as err:
            MESSAGE(f"TOPAZ5 grid not available ({err}); particles on Norkyst land near its edge stay dropped")
            cache = _TOPAZ_EDGE_FALLBACK_CACHE[0] = False
        else:
            land_grid = ~(np.isfinite(depth) & (depth > 0))
            if x[0] > x[-1]:
                x, land_grid = x[::-1], land_grid[:, ::-1]
            if y[0] > y[-1]:
                y, land_grid = y[::-1], land_grid[::-1, :]
            transformer = Transformer.from_crs("EPSG:4326", TOPAZ5_PROJ4, always_xy=True)
            cache = (float(x[0]), float(x[1] - x[0]), float(y[0]), float(y[1] - y[0]), land_grid, transformer)
            _TOPAZ_EDGE_FALLBACK_CACHE[0] = cache
    if cache is False:
        return np.zeros(len(lon), dtype=bool)
    x0, dx, y0, dy, land_grid, transformer = cache
    tx, ty = transformer.transform(lon, lat)
    tix = np.round((np.asarray(tx) - x0) / dx).astype(int)
    tiy = np.round((np.asarray(ty) - y0) / dy).astype(int)
    in_bounds = (tiy >= 0) & (tiy < land_grid.shape[0]) & (tix >= 0) & (tix < land_grid.shape[1])
    is_sea = np.zeros(len(lon), dtype=bool)
    is_sea[in_bounds] = ~land_grid[tiy[in_bounds], tix[in_bounds]]
    return is_sea


_GEO_CACHE = []


class Aborted(Exception):
    """Raised by a progress/check callback to stop build_concentration_mesh_stack"""


def memory_available_bytes():
    """Memory the OS can still give (MemAvailable), None if unknown"""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        return None


PARTICLE_BLOCK_SLOTS = 10_000_000   # particle slots (trajectories x output times) per block
GRID_BLOCK_BYTES = 500_000_000      # mass/concentration arrays of the periods done together


def stack_block_sizes(n_traj, nspecies, n_z, n_quads):
    """(output times per particle block, periods per grid block) of build_concentration_mesh_stack"""
    max_cols = max(1, PARTICLE_BLOCK_SLOTS // max(int(n_traj), 1))
    max_periods = max(1, GRID_BLOCK_BYTES // max(int(nspecies) * int(n_z) * int(n_quads) * 12, 1))
    return max_cols, max_periods


def estimate_stack_bytes(n_steps, n_t, nspecies, n_z, n_quads, n_traj, on_disk=True):
    """(peak memory, disk) of build_concentration_mesh_stack: ~100 B per
    particle-step of one block (filtered copies, cell lookup), 12 B per cell
    for each species and depth band of the periods done together (float64
    mass + float32 concentration) plus ~48 B of temporaries; the three
    float32 output stacks go to disk, or to memory without on_disk"""
    max_cols, max_periods = stack_block_sizes(n_traj, nspecies, n_z, n_quads)
    particles = min(int(n_steps), max_cols * int(n_traj)) * 100
    grid = min(int(n_t), max_periods) * int(n_quads) * (int(nspecies) * int(n_z) * 12 + 48)
    outputs = int(n_t) * int(n_quads) * 12
    return particles + grid + (0 if on_disk else outputs), (outputs if on_disk else 0)


def stack_paths(cache_path):
    """The .npy files next to a mesh cache .npz holding its three stacks"""
    base = cache_path[:-4] if cache_path.endswith(".npz") else cache_path
    return {k: f"{base}.{k}.npy" for k in ("water", "sediment", "total")}


def product_paths(cache_path, products):
    """The .npy files next to a mesh cache .npz holding its product stacks"""
    base = cache_path[:-4] if cache_path.endswith(".npz") else cache_path
    return {name: f"{base}.{name}.npy" for name in products}


def available_grids(model_source=None):
    """Concentration grids that can be built here: auto always, model when the
    output records its model file (or --grid-file), the HI grids when their files are here"""
    grids = ["auto", "latlon"]
    if model_source:
        grids.append("model")
    grids.append("norkyst")  # NORKYST_GRID, or downloaded from THREDDS
    try:
        cmh = _import_conc_map_havtrykk()
        grids += [g for g in ("havtrykk", "topaz5") if g in cmh.GRID_LOADERS]
    except Exception:
        pass
    return grids


def stack_mesh_geometry(lon, lat, *, bounds=None, margin_deg=0.0, edge_crop_cells=0, grid="norkyst",
                        res_m=None, source=None):
    """(geometry, bounds) build_concentration_mesh_stack uses for these
    particles; kept for the next call with the same arguments (the
    concentration panel recomputing, or the stack after the viewer made the layers)"""
    visited = None
    if grid in ("auto", "latlon", "model"):
        if bounds is None:
            bounds = auto_grid_bounds(lon, lat)
        visited = FinitePositions(lon, lat)
    geo_key = (grid, tuple(bounds) if bounds is not None else None, margin_deg, edge_crop_cells, res_m, source,
               id(lon), lon.shape)
    if _GEO_CACHE and _GEO_CACHE[0][0] == geo_key:
        return _GEO_CACHE[0][1], bounds
    geo = build_concentration_mesh_geometry(bounds, margin_deg, edge_crop_cells=edge_crop_cells,
                                            grid=grid, res_m=res_m, visited=visited, source=source)
    _GEO_CACHE[:] = [(geo_key, geo)]
    return geo, bounds


_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def parse_value_filter(text):
    """Items of a value filter like "11907, 11910-11920, 119*, >=-20": a value, a range (ends
    included), a comparison (< <= > >= =), or a wildcard (* ?) matched against whole-number
    values. A value matching any item passes. ValueError on anything else."""
    import re
    items = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if re.fullmatch(_NUMBER, part):
            items.append(("==", float(part)))
            continue
        m = re.fullmatch(rf"({_NUMBER})\s*(?:-|\.\.)\s*({_NUMBER})", part)
        if m:
            lo, hi = sorted((float(m.group(1)), float(m.group(2))))
            items.append(("range", lo, hi))
            continue
        m = re.fullmatch(rf"(<=|>=|<|>|==|=)\s*({_NUMBER})", part)
        if m:
            items.append(({"=": "=="}.get(m.group(1), m.group(1)), float(m.group(2))))
            continue
        if re.fullmatch(r"[-+]?[\d*?\[\]]+", part) and any(c in part for c in "*?["):
            items.append(("glob", part))
            continue
        raise ValueError(f"not understood: {part!r} (use e.g. 11907, 11907-11910, >=-20, 119*)")
    if not items:
        raise ValueError("empty filter")
    return items


def value_filter_mask(values, items):
    """bool array: values matching any of parse_value_filter's items (NaN never matches)"""
    import fnmatch
    import operator
    values = np.asarray(values)
    keep = np.zeros(values.shape, dtype=bool)
    ops = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}
    with np.errstate(invalid="ignore"):
        for item in items:
            if item[0] == "range":
                keep |= (values >= item[1]) & (values <= item[2])
            elif item[0] == "glob":
                whole = np.isfinite(values) & (values == np.round(values))
                candidates = np.unique(values[whole])
                hits = [v for v in candidates if fnmatch.fnmatchcase(str(int(v)), item[1])]
                keep |= np.isin(values, hits)
            else:
                keep |= ops[item[0]](values, item[1])
    return keep


class FilteredColumns:
    """A (trajectory, time) array read in column blocks (arr[:, c0:c1]) with the particles that
    fail a filter set to NaN, without copying the whole array: row_mask (trajectory,) bool or
    None; var_filter [(values, items), ...] (all must match) or None, values (trajectory, time),
    items from parse_value_filter."""

    def __init__(self, arr, row_mask=None, var_filter=None):
        self.arr, self.row_mask, self.var_filter = arr, row_mask, var_filter
        self.shape, self.dtype = arr.shape, arr.dtype

    def __getitem__(self, key):
        block = np.asarray(self.arr[key], dtype=np.float32)
        keep = np.ones(block.shape, dtype=bool)
        if self.row_mask is not None:
            keep &= self.row_mask[key[0]][:, None]
        for values, items in self.var_filter or []:
            keep &= value_filter_mask(values[key], items)
        return np.where(keep, block, np.float32(np.nan))


CONC_PRODUCTS = {
    "water_column": ("ng/L", "water concentration, whole water column"),
    "sediment_area": ("μg/m2", "sediment species mass per seafloor area"),
    "water_3d": ("ng/L", "water concentration in depth layers"),
}
DEFAULT_Z_EDGES = (0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000, 6000)


def parse_product(name):
    """("top"/"bottom", N) for water_top<N>/water_bottom<N> (m), else (name,); SystemExit if unknown"""
    for kind in ("top", "bottom"):
        prefix = f"water_{kind}"
        if name.startswith(prefix) and name[len(prefix):].replace(".", "", 1).isdigit():
            return kind, float(name[len(prefix):])
    if name not in CONC_PRODUCTS:
        raise SystemExit(f"unknown product {name}: water_top<N>, water_bottom<N>, {', '.join(CONC_PRODUCTS)}")
    return (name,)


def product_units(name):
    """(units, long name) of a product"""
    spec = parse_product(name)
    if spec[0] == "top":
        return "ng/L", f"water concentration, top {spec[1]:g} m (whole column where shallower)"
    if spec[0] == "bottom":
        return "ng/L", f"water concentration, bottom {spec[1]:g} m (whole column where shallower)"
    return CONC_PRODUCTS[name]


def build_concentration_mesh_stack(
    lon, lat, z, mass, specie, times_1d, name_species, *, period="weekly", zlevels=None,
    surface_only=False, bounds=None, margin_deg=0.0, edge_crop_cells=0, grid="norkyst",
    cell_assign="kdtree", res_m=None, source=None, species_mask=None, depth_range=None,
    progress=None, check=None, out_path=None, stats=None, first_time=None, on_batch=None,
    t_edges=None, z_limits=None, products=None, z_edges_3d=DEFAULT_Z_EDGES, min_depth=None,
    products_out=None,
):
    """Mesh-based equivalent of build_concentration_stack: period-averaged
    (water, sediment) concentration binned DIRECTLY onto Norkyst's native
    grid cells (nearest-cell assignment in the grid's own projected metric,
    via build_concentration_mesh_geometry) instead of resampled onto a
    lat/lon raster -- exact, same cells as the land mesh. Only meaningful
    for grid="norkyst" (havtrykk has no native curvilinear grid of its own
    to render exactly, so it keeps using build_concentration_stack).

    Takes arrays, not an xr.Dataset -- see build_concentration_stack's own
    docstring for why (same redundant-read problem, same fix).

    cell_assign: "kdtree" (default, unchanged legacy behaviour -- reproject
    lon/lat into Norkyst's own metric CRS, nearest-cell by Euclidean
    distance) or "native-index" (fit row/col LinearNDInterpolators from
    Norkyst's full native grid, exactly matching how OpenDrift's own
    readers map (lon,lat) -> native grid index internally -- see
    _fit_full_native_index_interpolator). Only applies when grid=="norkyst"
    -- regular projected grids (havtrykk/topaz5, via
    _build_regular_grid_mesh_geometry) have no native curvilinear index of
    their own (no "interior_shape"/"i0"/"j0" in their geometry dict) and
    don't need one: kdtree-in-their-own-metric-CRS is already exact for an
    orthogonal grid, not an approximation the way it is for Norkyst's
    curvilinear one. cell_assign="native-index" with --extra-grids topaz5
    (or --grid topaz5/havtrykk) therefore silently uses kdtree for that
    grid regardless -- confirmed necessary: an earlier version applied
    native-index unconditionally and crashed with KeyError('interior_shape')
    the moment a non-norkyst grid was built.

    Returns (vertices, faces, water_stack, sediment_stack, total_mass_stack,
    sea_mask, edge_cropped, period_centers, t_edges): vertices/faces as
    build_land_mesh; water_stack/sediment_stack/total_mass_stack are
    (n_periods, n_quads) float32 -- one value per CELL, not per vertex
    (same per-cell convention as build_land_mesh's own `values` before its
    final np.repeat(..., 4); repeating is left to the caller so a
    frequently-updated per-frame caller isn't forced to redo it
    unnecessarily). sea_mask/edge_cropped are (n_quads,) bool.

    species_mask: optional (nspecies,) bool, species left out count nowhere.
    depth_range: optional (top, bottom) in m, positive down (bottom None:
    to the seafloor); replaces zlevels/surface_only. Water species are
    counted inside it, sediment species at any depth.

    Works through a few periods at a time, their particles in blocks of
    output times (stack_block_sizes), so memory stays bounded.
    out_path: write the three stacks to stack_paths(out_path) .npy files and
    return them memory-mapped, instead of in memory. stats: dict filled
    with water_max/sediment_max/total_max.
    first_time: do the period holding this time first. on_batch(out, stats, visited, ready):
    called after each batch of periods but the last, with out shaped as the return value
    (stack rows of periods not in ready are not filled in yet), stats as above so far,
    visited (n_quads,) bool cells with mass so far, ready (n_periods,) bool.
    t_edges: the period edges to use, instead of those of times_1d; z_limits: (z_top, z_deep)
    to use, instead of those of these particles (stats gets z_top, and z_deep when it is
    used). Both for building the periods of a longer run in parts (conc_stack.py).

    progress(fraction, text): called along the way; check(memory_bytes,
    disk_bytes, n_quads, n_periods): called once the grid is known, before
    the work starts, and for an auto grid with res_m also before building it
    (n_quads all its cells, n_periods 0). Either may raise Aborted to stop.

    products: extra period-mean fields, binned in the same pass into products_out {name: array}
    ((n_periods, n_quads), water_3d (n_periods, n_layers, n_quads)), the stacks above unchanged:
    water_top<N> / water_bottom<N> (water species in the top N m / the N m above the seafloor,
    the whole column where shallower), water_column, sediment_area (sediment species per seafloor
    area), water_3d (layers between the depths z_edges_3d, m, cut at the seafloor, a cut layer
    thinner than half its thickness merged into the one above; deeper particles left out). Particles below the grid's seafloor count at it. min_depth: the seafloor
    depth (m) used for these is at least this, so near-dry cells don't get a tiny volume.
    """
    import pandas as pd

    def _progress(frac, text):
        if progress is not None:
            progress(frac, text)

    _progress(0.0, "building the grid")
    from concurrent.futures import ThreadPoolExecutor
    from scipy.spatial import cKDTree

    timing = {}  # seconds per step, for the log
    lap = [time.perf_counter()]

    def _lap(name):
        now = time.perf_counter()
        timing[name] = timing.get(name, 0.0) + now - lap[0]
        lap[0] = now

    if check is not None and grid in ("auto", "latlon") and res_m:
        _, x_edges, y_edges = _auto_grid_edges(bounds if bounds is not None else auto_grid_bounds(lon, lat), res_m,
                                               latlon=grid == "latlon")
        n_cells = (len(x_edges) - 1) * (len(y_edges) - 1)
        _lap("grid extent")
        check(n_cells * AUTO_GRID_BYTES_PER_CELL, 0, n_cells, 0)  # 0 periods: the grid alone
        lap[0] = time.perf_counter()
    geo, bounds = stack_mesh_geometry(lon, lat, bounds=bounds, margin_deg=margin_deg,
                                      edge_crop_cells=edge_crop_cells, grid=grid, res_m=res_m, source=source)
    n_quads = geo["n_quads"]
    _lap("grid")
    _progress(0.0, f"grid of {n_quads:,} cells built")
    # norkyst's exact native pixel area; regular grids carry their own in geo.
    pixel_area = geo.get("pixel_area") if grid != "norkyst" else _norkyst_pixel_area()

    name_species = [str(s) for s in name_species]
    nspecies = len(name_species)
    is_sediment = np.array([n.lower().startswith("sed") for n in name_species])

    times_1d_pd = pd.to_datetime(np.asarray(times_1d))
    notes = {"snapped": 0, "snap_cm": (np.inf, -np.inf), "edge_dropped": 0}

    def _valid(c0, c1, rows=slice(None)):
        lon_b, lat_b, mass_b = lon[rows, c0:c1], lat[rows, c0:c1], mass[rows, c0:c1]
        valid = np.isfinite(lon_b) & np.isfinite(lat_b) & np.isfinite(mass_b) & (mass_b > 0)
        if bounds is not None:
            lat_min, lat_max, lon_min, lon_max = bounds
            valid &= (lat_b >= lat_min) & (lat_b <= lat_max) & (lon_b >= lon_min) & (lon_b <= lon_max)
        return lon_b, lat_b, mass_b, valid

    native = cell_assign == "native-index" and grid == "norkyst"
    tree = None if native else cKDTree(geo["cell_xy"])

    def _assign_block(c0, c1, rows=slice(None), workers=CORES):
        """Particle-steps of output times c0:c1 (of rows) that fall in a cell:
        (cell_idx, z, mass, specie, output time index)"""
        lon_b, lat_b, mass_b, valid = _valid(c0, c1, rows)
        z_b, sp_b = z[rows, c0:c1], specie[rows, c0:c1]
        if not products:  # only what the maps add up (the cell search is the cost): the species asked
            # for, water within the depth bands, sediment at any depth
            sp_i = np.where(np.isfinite(sp_b), sp_b, -1).astype(int)
            sp_c = np.clip(sp_i, 0, nspecies - 1)
            used = (sp_i >= 0) & (sp_i < nspecies)
            if species_mask is not None:
                used &= np.asarray(species_mask)[sp_c]
            valid &= used & (is_sediment[sp_c] | ((z_b > z_edges[0]) & (z_b <= z_edges[-1])))
            del sp_i, sp_c, used
        lon_f = lon_b[valid]
        lat_f = lat_b[valid]
        z_f = z_b[valid]
        mass_f = mass_b[valid]
        specie_f = sp_b[valid].astype(int)
        col_f = np.broadcast_to(np.arange(c0, c1), lon_b.shape)[valid]
        if lon_f.size == 0:
            return np.empty(0, dtype=np.intp), z_f, mass_f, specie_f, col_f
        if native:
            # Exact match to how OpenDrift's own readers resolve (lon,lat) ->
            # native grid index -- fit from the FULL native grid (same point
            # set skip's own shared interpolator uses), then offset into this
            # geometry's own local (cropped) cell index -- see
            # _fit_full_native_index_interpolator's docstring for why the full
            # grid, not just this crop's own cell centers.
            # Memory note (fixed 2026-10-29 after a real OOM kill on a full-
            # domain, no-bounds, 92-day/140M-event run): every array in this
            # branch is intentionally float32/int32/bool, not the numpy
            # defaults (float64/int64) -- at full-run scale (140M particle-
            # timesteps measured), each stray float64 temporary costs ~1.1GB,
            # and the original version of this branch held ~15-20 such
            # temporaries live at once (~18-20GB of pure overhead, on top of
            # the base particle arrays and the multi-GB interpolator). float32
            # is still wildly more precise than needed (cell-index-level
            # precision, not sub-mm), and int32 comfortably covers n_quads up
            # to ~2.1 billion (Norkyst's full grid is ~3.15M cells). Arrays are
            # also explicitly `del`-ed the moment they're no longer needed,
            # rather than left live till function return, so peak usage stays
            # close to the sum of arrays ACTUALLY needed at any one instant.
            rows, cols = geo["interior_shape"]
            i0, j0 = geo["i0"], geo["j0"]
            interp_row, interp_col = _fit_full_native_index_interpolator()
            # In spatial order: each point's simplex search starts from the previous point's
            # simplex, so this is ~40x faster than particle by particle (same result).
            order = np.argsort(np.floor(lat_f * 50.0) * 1e5 + np.floor(lon_f * 50.0))
            lon_s, lat_s = lon_f[order], lat_f[order]
            row_raw_full = np.empty(len(lon_f), dtype=np.float32)
            col_raw_full = np.empty(len(lon_f), dtype=np.float32)
            # row and col from one simplex search when both share a triangulation
            both = _native_index_pair(interp_row, interp_col)
            if both is not None:
                rc = both(lon_s, lat_s)
                row_raw_full[order], col_raw_full[order] = rc[:, 0], rc[:, 1]
                del rc
            else:
                row_raw_full[order] = interp_row(lon_s, lat_s)
                col_raw_full[order] = interp_col(lon_s, lat_s)
            del order, lon_s, lat_s
            row_raw = row_raw_full - np.float32(i0 + 1)
            col_raw = col_raw_full - np.float32(j0 + 1)
            row_i = np.round(row_raw)
            col_i = np.round(col_raw)
            in_mesh = (
                np.isfinite(row_raw) & np.isfinite(col_raw)
                & (row_i >= 0) & (row_i <= rows - 1)
                & (col_i >= 0) & (col_i <= cols - 1)
            )
            row_i, col_i, row_raw, col_raw, row_raw_full, col_raw_full = (
                row_i[in_mesh], col_i[in_mesh], row_raw[in_mesh], col_raw[in_mesh],
                row_raw_full[in_mesh], col_raw_full[in_mesh],
            )
            lon_f, lat_f, z_f, mass_f, specie_f, col_f = (
                lon_f[in_mesh], lat_f[in_mesh], z_f[in_mesh], mass_f[in_mesh],
                specie_f[in_mesh], col_f[in_mesh],
            )
            del in_mesh
            cell_idx = (row_i * cols + col_i).astype(np.int32)

            # float32-precision snap-to-sea (Cause 5, land-leaked-mass
            # investigation 2026-10-29): a particle's STORED (float32) lon/lat
            # can land within a few cm of an exact cell boundary purely from
            # float64->float32 rounding at write time -- OpenDrift's own
            # internal (float64) physics correctly keeps it on the sea side,
            # but the only value that ever reaches any output file is the
            # rounded one, so no land test (however exact) can recover the
            # true side on its own. Mitigate only within a tight, physically-
            # motivated tolerance (comfortably above the ~2.7-42cm float32 ULP
            # measured at these coordinates, utterly negligible vs the ~800m
            # cell size): if a point sits within SNAP_TOL_M of a cell boundary
            # AND rounds onto a LAND cell AND the cell on the OTHER side of
            # that same boundary is SEA, reassign it to that sea cell instead.
            # Deliberately NOT a blanket "nearest sea cell" snap -- only this
            # narrow, justified band, so genuinely-on-land particles (even a
            # few meters in) are left alone. Caveat: this is an inherent,
            # unavoidable ambiguity, not something a tighter rule could fix --
            # a point this close to a boundary with a land cell on one side and
            # sea on the other looks IDENTICAL whether the true cause is
            # float32 rounding or the particle is genuinely grazing the edge of
            # a real one-cell-wide skerry/spit (confirmed one real example this
            # session). Biasing toward sea here is a deliberate choice to
            # suppress spurious land-leak noise in concentration maps, at the
            # cost of occasionally folding a true skerry-edge touch into the
            # neighbouring sea cell instead.
            SNAP_TOL_M = np.float32(0.5)
            cell_size_m = np.float32(np.sqrt(pixel_area))
            dist_row_m = (np.float32(0.5) - np.abs(row_raw - row_i)) * cell_size_m
            dist_col_m = (np.float32(0.5) - np.abs(col_raw - col_i)) * cell_size_m
            row_closer = dist_row_m <= dist_col_m
            min_dist_m = np.where(row_closer, dist_row_m, dist_col_m)
            del dist_row_m, dist_col_m

            cand_row = np.where(row_closer, np.where(row_raw < row_i, row_i - 1, row_i + 1), row_i)
            cand_col = np.where(row_closer, col_i, np.where(col_raw < col_i, col_i - 1, col_i + 1))
            del row_closer

            near_boundary = min_dist_m < SNAP_TOL_M
            cand_in_bounds = (cand_row >= 0) & (cand_row <= rows - 1) & (cand_col >= 0) & (cand_col <= cols - 1)
            sea_mask_full = geo["sea_mask"]
            # Edge-cropped cells (--edge-crop-cells) are "land" only by choice,
            # to hide the domain-edge pile-up: leave their particles there (so
            # they stay hidden) instead of snapping them into the first real
            # sea cell.
            orig_is_land = ~sea_mask_full[cell_idx] & ~geo["edge_cropped"][cell_idx]
            cand_idx = (np.clip(cand_row, 0, rows - 1) * cols + np.clip(cand_col, 0, cols - 1)).astype(np.int32)
            del cand_row, cand_col
            cand_is_sea = sea_mask_full[cand_idx]
            snap = near_boundary & cand_in_bounds & orig_is_land & cand_is_sea
            del near_boundary, cand_in_bounds, orig_is_land, cand_is_sea
            if np.any(snap):
                cell_idx[snap] = cand_idx[snap]
                snap_cm = min_dist_m[snap] * 100.0
                notes["snapped"] += int(snap.sum())
                notes["snap_cm"] = (min(notes["snap_cm"][0], snap_cm.min()), max(notes["snap_cm"][1], snap_cm.max()))
            del cand_idx, snap, min_dist_m

            # TOPAZ5 edge fallback: Norkyst's own mask near its TRUE domain
            # edge (e.g. near Denmark) can be unreliable -- not real
            # coastline, just where Norkyst's own ocean coverage runs out
            # (the live simulation would have deferred to TOPAZ5 there, same
            # ocean=["norkyst","topaz5"] reader-priority fallback the skip
            # stitching fix's own land test already accounts for). Still-land
            # points (after the snap-to-sea pass above) within
            # NORKYST_EDGE_FALLBACK_MARGIN_CELLS of the FULL grid's own true
            # boundary get re-tested against TOPAZ5's own grid; if TOPAZ5 says
            # sea, drop them from this mesh entirely (same treatment as being
            # outside --passing-bounds) rather than attributing them to a Norkyst cell
            # whose own data is unreliable there.
            del row_raw, col_raw, row_raw_full, col_raw_full, row_i, col_i
            full_rows, full_cols = _norkyst_full_grid_shape()
            # row_i/col_i are LOCAL (cropped-mesh) indices; shift the THRESHOLD
            # by the crop offset instead of allocating a new full-grid-index
            # array (same answer as row_i+(i0+1) < MARGIN, zero extra memory).
            row_local = (cell_idx // cols).astype(np.float32)
            col_local = (cell_idx % cols).astype(np.float32)
            still_land = ~sea_mask_full[cell_idx]
            near_true_edge = (
                (row_local < NORKYST_EDGE_FALLBACK_MARGIN_CELLS - (i0 + 1))
                | (row_local > full_rows - 1 - NORKYST_EDGE_FALLBACK_MARGIN_CELLS - (i0 + 1))
                | (col_local < NORKYST_EDGE_FALLBACK_MARGIN_CELLS - (j0 + 1))
                | (col_local > full_cols - 1 - NORKYST_EDGE_FALLBACK_MARGIN_CELLS - (j0 + 1))
            )
            del row_local, col_local
            edge_check = still_land & near_true_edge
            del still_land, near_true_edge
            if np.any(edge_check):
                topaz_sea = np.zeros(len(cell_idx), dtype=bool)
                topaz_sea[edge_check] = _topaz_edge_is_sea(lon_f[edge_check], lat_f[edge_check])
                drop = edge_check & topaz_sea
                del edge_check, topaz_sea
                if np.any(drop):
                    notes["edge_dropped"] += int(drop.sum())
                    keep = ~drop
                    cell_idx = cell_idx[keep]
                    lon_f, lat_f, z_f, mass_f, specie_f, col_f = (
                        lon_f[keep], lat_f[keep], z_f[keep], mass_f[keep], specie_f[keep], col_f[keep],
                    )
        else:
            n = len(lon_f)
            step = max(1_000_000, n // 20 + 1)
            dist = np.empty(n)
            cell_idx = np.empty(n, dtype=np.intp)
            lookup = geo.get("regular")
            for i in range(0, n, step):
                x_c, y_c = geo["transformer"].transform(lon_f[i:i + step], lat_f[i:i + step])
                if lookup is None:
                    dist[i:i + step], cell_idx[i:i + step] = tree.query(np.column_stack([x_c, y_c]), workers=workers)
                    continue
                # a regular grid: the cell holding the particle; the KD-tree only off the mesh's cells (land)
                cells = _regular_cells(lookup, x_c, y_c)
                d = np.zeros(len(cells))
                off = np.nonzero(cells < 0)[0]
                if len(off):
                    d[off], cells[off] = tree.query(np.column_stack([x_c[off], y_c[off]]), workers=workers)
                dist[i:i + step], cell_idx[i:i + step] = d, cells
            # cKDTree.query always returns the NEAREST cell regardless of how far
            # away it actually is -- a particle genuinely outside the mesh (e.g.
            # near Svalbard, well past Norkyst's real domain edge) would otherwise
            # get silently misattributed to whatever edge cell happens to be
            # closest, inflating/distorting concentration there instead of just
            # being excluded. Same fix/constant already proven in
            # rank_particles_for_cell (shift-click cell ranking) -- a particle
            # truly inside an ~800m cell is at most half its diagonal (~565m) from
            # the center; gating at 0.75 cells keeps a small margin (rounding/
            # projection noise) without reopening the multi-cell-away gap.
            max_dist = (0.75 * geo["cell_side"] if "cell_side" in geo else
                        0.75 * np.sqrt(pixel_area if np.ndim(pixel_area) == 0 else pixel_area[cell_idx]))
            in_mesh = dist <= max_dist
            lon_f, lat_f, z_f, mass_f, specie_f, col_f, cell_idx = (
                lon_f[in_mesh], lat_f[in_mesh], z_f[in_mesh], mass_f[in_mesh],
                specie_f[in_mesh], col_f[in_mesh], cell_idx[in_mesh],
            )

        return cell_idx, z_f, mass_f, specie_f, col_f

    n_traj, n_cols = lon.shape
    if t_edges is None:
        t_edges = period_edges(times_1d_pd.values, PERIOD_FREQ[period])
    n_t = len(t_edges) - 1
    t_edges_ns = t_edges.values.astype("datetime64[ns]").astype(np.int64)
    times_ns = times_1d_pd.values.astype("datetime64[ns]").astype(np.int64)
    col_period = np.clip(np.searchsorted(t_edges_ns, times_ns, side="right") - 1, 0, n_t - 1)
    col_start = np.searchsorted(col_period, np.arange(n_t + 1), side="left")
    snap_counts, _ = np.histogram(times_ns, bins=t_edges_ns)
    snap_counts = np.maximum(snap_counts, 1)
    if depth_range is not None or zlevels is None:
        n_z = 1
    else:
        n_z = len(zlevels) + 1
    products = {name: parse_product(name) for name in (products or [])}
    edges_3d = np.asarray(z_edges_3d, dtype=np.float64)
    n_3d = len(edges_3d) - 1
    product_slots = sum(n_3d if spec[0] == "water_3d" else 1 for spec in products.values())
    n_z_block = n_z + -(-product_slots // nspecies)
    max_cols, max_periods = stack_block_sizes(n_traj, nspecies, n_z_block, n_quads)
    # each block's particles in parts of rows, on CORES threads (more parts than threads: the
    # released particles can sit in a few of them)
    n_parts = max(1, min(4 * CORES, n_traj))
    pool = ThreadPoolExecutor(CORES)

    def _count(c0, c1, rows):
        """particles present at each output time of c0:c1, and each row's first and last of them"""
        finite = np.isfinite(lon[rows, c0:c1])
        has = finite.any(axis=1)
        first = np.where(has, c0 + finite.argmax(axis=1), n_cols)
        last = np.where(has, c1 - 1 - finite[:, ::-1].argmax(axis=1), -1)
        return finite.sum(axis=0), first, last

    # particles present per output time (not yet released / deactivated ones cost nothing):
    # the work, for the memory estimate and an even progress; each particle's span of output times
    row_parts = [slice(n_traj * i // n_parts, n_traj * (i + 1) // n_parts) for i in range(n_parts)]
    row_first, row_last = np.full(n_traj, n_cols), np.full(n_traj, -1)
    col_steps = []
    for c0 in range(0, n_cols, max_cols):
        counts = list(pool.map(lambda rows: _count(c0, c0 + max_cols, rows), row_parts))
        col_steps.append(sum(c[0] for c in counts))
        row_first = np.minimum(row_first, np.concatenate([c[1] for c in counts]))
        row_last = np.maximum(row_last, np.concatenate([c[2] for c in counts]))
    col_steps = np.concatenate(col_steps) if col_steps else np.zeros(0, int)

    def _by_rows(func, c0, c1):
        """func(c0, c1, rows) on the threads, for the particles present in c0:c1 only (the empty
        slots of the others are not read)"""
        rows = np.nonzero((row_first < c1) & (row_last >= c0))[0]
        parts = [p for p in np.array_split(rows, n_parts) if len(p)] or [rows]
        return list(pool.map(lambda r: func(c0, c1, r), parts))

    work_done = np.concatenate([[0], np.cumsum(col_steps)]) / max(int(col_steps.sum()), 1)
    n_steps = int(col_steps.sum())
    _lap("particles per output time")

    if check is not None:
        mem, disk = estimate_stack_bytes(n_steps, n_t, nspecies, n_z_block, n_quads, n_traj,
                                         on_disk=out_path is not None)
        check(mem, disk, n_quads, n_t)
        lap[0] = time.perf_counter()

    # Top of the surface band: the highest particle (0 unless some are above it).
    # Taken over all particles in bounds, before the in-cell test.
    # Where the grid has no depth (auto grid), the deepest particle stands in for the seafloor.
    z_top, z_deep = 0.0, 0.0
    need_top = (depth_range is not None and depth_range[0] <= 0) or (depth_range is None and zlevels is not None)
    need_deep = not np.all(np.isfinite(geo["h"][geo["sea_mask"]]))
    if z_limits is not None:
        z_top, z_deep = z_limits
    elif need_top or need_deep:
        def _z_range(c0, c1, rows):
            _, _, _, valid = _valid(c0, c1, rows)
            z_b = z[rows, c0:c1][valid]
            z_b = z_b[np.isfinite(z_b)]
            return (float(z_b.max()), float(z_b.min())) if z_b.size else None

        for c0 in range(0, n_cols, max_cols):
            for z_range in filter(None, _by_rows(_z_range, c0, c0 + max_cols)):
                z_top = max(z_top, z_range[0]) if need_top else z_top
                z_deep = min(z_deep, z_range[1])
    _lap("depth range")
    _progress(0.2, "assigning particles to cells")
    if depth_range is not None:
        top, bottom = depth_range
        z_hi = z_top if top <= 0 else -float(top)
        z_lo = -1e5 if bottom is None else -float(bottom)
        z_edges = np.array([z_lo, z_hi])
        zlevels, surface_only = None, False
    elif zlevels is None:
        z_edges = np.array([-1e5, 0.0])
    else:
        z_edges = np.concatenate([[-1e5], np.asarray(sorted(zlevels) + [z_top])])

    pixel_sed_mass_kg = pixel_area * SED_MIXING_DEPTH_M * (1 - SED_POROSITY) * SED_DENSITY_KGM3
    h = geo["h"]
    sea_mask = geo["sea_mask"]
    volumes = []
    for zi in range(n_z):
        band_top, band_bot = z_edges[zi], z_edges[zi + 1]
        seafloor_z = np.where(np.isfinite(h), -np.clip(h, 0, None), min(z_deep, -1.0))
        col = band_bot - np.maximum(seafloor_z, band_top)
        col = np.where(col < 0.1, np.nan, col)
        volumes.append(np.where(sea_mask, col * pixel_area, np.nan))

    if products:
        # seafloor depth of each cell for the products, positive down
        h_eff = np.where(np.isfinite(h), np.clip(h, 0, None), max(-z_deep, 1.0))
        if min_depth is not None:
            h_eff = np.maximum(h_eff, min_depth)
        product_volume = {}
        for name, spec in products.items():
            if spec[0] in ("top", "bottom"):
                thick = np.minimum(spec[1], h_eff)
            elif spec[0] == "water_column":
                thick = h_eff
            elif spec[0] == "water_3d":
                thick = np.clip(np.minimum(edges_3d[1:, None], h_eff) - edges_3d[:-1, None], 0, None)
                # a layer the seafloor leaves less than half of goes into the one above
                k_bot = np.clip(np.searchsorted(edges_3d, h_eff, side="left") - 1, 0, n_3d - 1)
                cells = np.nonzero((k_bot > 0) & (thick[k_bot, np.arange(n_quads)]
                                                   < 0.5 * np.diff(edges_3d)[k_bot]))[0]
                thick[k_bot[cells] - 1, cells] += thick[k_bot[cells], cells]
                thick[k_bot[cells], cells] = 0.0
                last_layer = k_bot.copy()
                last_layer[cells] -= 1
            else:
                thick = None
            if thick is not None:
                product_volume[name] = np.where(sea_mask & (thick >= 0.1), thick * pixel_area, np.nan)
        for name, spec in products.items():
            shape = (n_t, n_3d, n_quads) if spec[0] == "water_3d" else (n_t, n_quads)
            products_out[name] = np.full(shape, np.nan, dtype=np.float32)

    names = ("water", "sediment", "total")
    if out_path is not None:
        from numpy.lib.format import open_memmap
        paths = stack_paths(out_path)
        outs = {k: open_memmap(paths[k] + ".tmp", mode="w+", dtype=np.float32, shape=(n_t, n_quads))
                for k in names}
    else:
        outs = {k: np.empty((n_t, n_quads), dtype=np.float32) for k in names}
    maxima = dict.fromkeys(names, 0.0)
    period_centers = (t_edges[:-1] + (t_edges[1:] - t_edges[:-1]) / 2).values

    # a few periods at a time, their output times in blocks of particles
    def _batches(lo, hi):
        p0 = lo
        while p0 < hi:
            p1 = p0 + 1
            while p1 < hi and p1 - p0 < max_periods and col_start[p1 + 1] - col_start[p0] <= max_cols:
                p1 += 1
            yield p0, p1
            p0 = p1

    if first_time is None or n_t < 2:
        batches = list(_batches(0, n_t))
    else:
        first_ns = np.datetime64(first_time, "ns").astype(np.int64)
        first = int(np.clip(np.searchsorted(t_edges_ns, first_ns, side="right") - 1, 0, n_t - 1))
        batches = [(first, first + 1), *_batches(0, first), *_batches(first + 1, n_t)]
    ready = np.zeros(n_t, dtype=bool)
    visited = np.zeros(n_quads, dtype=bool)
    done = 0.0
    _lap("other")
    for i_batch, (p0, p1) in enumerate(batches):
        mass_grid = np.zeros((p1 - p0, nspecies, n_z, n_quads), dtype=np.float64)
        product_mass = {name: np.zeros((p1 - p0, n_3d, n_quads) if spec[0] == "water_3d" else (p1 - p0, n_quads))
                        for name, spec in products.items()}
        for c0 in range(col_start[p0], col_start[p1], max_cols):
            c1 = min(c0 + max_cols, col_start[p1])
            _progress(0.2 + 0.75 * done, "adding up mass per cell")  # also where an abort stops it
            if native:  # in one part
                parts = [_assign_block(c0, c1, np.nonzero((row_first < c1) & (row_last >= c0))[0])]
            else:
                parts = _by_rows(lambda a, b, rows: _assign_block(a, b, rows, workers=1), c0, c1)
            cell_idx, z_f, mass_f, specie_f, col_f = (np.concatenate(a) for a in zip(*parts))
            del parts
            _lap("positions and cell search")
            if products:
                sp_f = np.clip(specie_f, 0, nspecies - 1)
                used = np.ones(len(sp_f), dtype=bool) if species_mask is None else np.asarray(species_mask)[sp_f]
                sed_f = is_sediment[sp_f] & used
                water_f = ~is_sediment[sp_f] & used & np.isfinite(z_f)
                floor_f = h_eff[cell_idx]
                depth_f = np.minimum(np.clip(-np.nan_to_num(z_f), 0, None), floor_f)  # at the seafloor if below it
                t_f = col_period[col_f] - p0
                for name, spec in products.items():
                    pm = product_mass[name]
                    if spec[0] == "water_3d":
                        layer = np.maximum(np.searchsorted(edges_3d, depth_f, side="left") - 1, 0)
                        m = water_f & (layer < n_3d)
                        layer = np.minimum(layer, last_layer[cell_idx])
                        index = (t_f[m] * n_3d + layer[m]) * n_quads + cell_idx[m]
                    else:
                        if spec[0] == "top":
                            m = water_f & (depth_f <= spec[1])
                        elif spec[0] == "bottom":
                            m = water_f & (depth_f >= floor_f - spec[1])
                        else:
                            m = sed_f if spec[0] == "sediment_area" else water_f
                        index = t_f[m] * n_quads + cell_idx[m]
                    pm += np.bincount(index, weights=mass_f[m], minlength=pm.size).reshape(pm.shape)
            if depth_range is not None:
                # sediment: any depth (settled particles sit at the seafloor)
                z_f = np.where(is_sediment[np.clip(specie_f, 0, nspecies - 1)], (z_lo + z_hi) / 2, z_f)
            t_idx = col_period[col_f] - p0
            for sp in range(nspecies):
                if species_mask is not None and not species_mask[sp]:
                    continue
                sp_mask0 = specie_f == sp
                if not np.any(sp_mask0):
                    continue
                for zi in range(n_z):
                    m = sp_mask0 & (z_f > z_edges[zi]) & (z_f <= z_edges[zi + 1])
                    if not np.any(m):
                        continue
                    mass_grid[:, sp, zi, :] += np.bincount(
                        t_idx[m] * n_quads + cell_idx[m], weights=mass_f[m], minlength=(p1 - p0) * n_quads,
                    ).reshape(p1 - p0, n_quads)
            _lap("adding up mass per cell")
            done += work_done[c1] - work_done[c0]
            _progress(0.2 + 0.75 * done, "adding up mass per cell")
        _progress(0.2 + 0.75 * done, "concentration of the periods")
        mass_grid /= snap_counts[p0:p1, None, None, None]
        for name, pm in product_mass.items():
            pm /= snap_counts[p0:p1].reshape(-1, *[1] * (pm.ndim - 1))
            per = product_volume.get(name)
            if per is None:  # sediment_area
                per = np.where(sea_mask, pixel_area, np.nan)
            products_out[name][p0:p1] = pm / per
        del product_mass

        conc = np.full(mass_grid.shape, np.nan, dtype=np.float32)
        for zi in range(n_z):
            for sp in range(nspecies):
                if is_sediment[sp]:
                    sed_conc = mass_grid[:, sp, zi, :] / pixel_sed_mass_kg
                    conc[:, sp, zi, :] = np.where(sea_mask, sed_conc, np.nan).astype(np.float32)
                else:
                    conc[:, sp, zi, :] = (mass_grid[:, sp, zi, :] / volumes[zi]).astype(np.float32)
        total_mass = np.nansum(mass_grid, axis=(1, 2)) / pixel_area
        del mass_grid
        # the surface band only for water: sediment species sit at the seafloor, at any depth
        water_conc = conc[:, ~is_sediment, -1:, :] if surface_only and zlevels else conc[:, ~is_sediment]
        sediment_conc = conc[:, is_sediment]
        water = np.nansum(water_conc, axis=(1, 2))
        sediment = np.nansum(sediment_conc, axis=(1, 2))
        water[np.all(np.isnan(water_conc), axis=(1, 2))] = np.nan
        sediment[np.all(np.isnan(sediment_conc), axis=(1, 2))] = np.nan
        del conc, water_conc, sediment_conc
        for k, values in zip(names, (water, sediment, total_mass)):
            outs[k][p0:p1] = values
            if np.isfinite(values).any():
                maxima[k] = max(maxima[k], float(np.nanmax(values)))
        ready[p0:p1] = True
        visited |= np.any(total_mass > 0, axis=0)
        if on_batch is not None and i_batch < len(batches) - 1:
            on_batch((geo["vertices"], geo["faces"], outs["water"], outs["sediment"], outs["total"],
                      sea_mask, geo["edge_cropped"], period_centers, t_edges.values),
                     {f"{k}_max": maxima[k] for k in names}, visited.copy(), ready.copy())
        _lap("concentration of the periods")
    pool.shutdown()

    if cell_assign != "native-index":
        print(f"  cell search ({cell_assign}) on {CORES} threads", flush=True)
    if notes["snapped"]:
        print(f"  native-index snap-to-sea: {notes['snapped']} particle-timestep(s) corrected "
              f"(float32-boundary precision), {notes['snap_cm'][0]:.1f}-{notes['snap_cm'][1]:.1f} cm "
              "from the cell boundary", flush=True)
    if notes["edge_dropped"]:
        print(f"  TOPAZ5 edge fallback: {notes['edge_dropped']} particle-timestep(s) near Norkyst's true "
              "domain edge dropped (TOPAZ5 says sea, Norkyst's own edge mask unreliable there)", flush=True)
    if out_path is not None:
        for k in names:
            outs[k].flush()
            del outs[k]
            os.replace(paths[k] + ".tmp", paths[k])
        outs = {k: np.load(paths[k], mmap_mode="r") for k in names}
    if stats is not None:
        stats.update({f"{k}_max": maxima[k] for k in names}, z_top=z_top)
        if need_deep:
            stats["z_deep"] = z_deep
        if grid in ("auto", "latlon"):  # chosen here when res_m is None; latlon: in its x/y (DEG_M per degree)
            stats["cell_size_m"] = geo["cell_side"]
        _lap("writing")
        stats["timing"] = timing
        stats["filled_slots"] = n_steps / max(n_traj * n_cols, 1)
    _progress(1.0, "done")
    return (geo["vertices"], geo["faces"], outs["water"], outs["sediment"], outs["total"],
            sea_mask, geo["edge_cropped"], period_centers, t_edges.values)


def _netcdf_locks():
    """the locks every netCDF/HDF5 read here takes (ours, then xarray's)"""
    from xarray.backends.netCDF4_ import NETCDF4_PYTHON_LOCK
    return [_NETCDF_LOCK, NETCDF4_PYTHON_LOCK]


def _stacks_by_file(out):
    """out (build_concentration_mesh_stack's) with its memory-mapped stacks as their file names, to send"""
    return tuple(("file", a.filename) if i in (2, 3, 4) and isinstance(a, np.memmap) else a for i, a in enumerate(out))


def _stacks_from_files(out):
    return tuple(np.load(a[1], mmap_mode="r") if isinstance(a, tuple) and a[:1] == ("file",) else a for a in out)


def _child_ended(status) -> RuntimeError:
    """the error for a concentration process that ended without a result, from its wait status"""
    import signal
    if os.WIFSIGNALED(status):
        sig = os.WTERMSIG(status)
        how = f"was killed by {signal.Signals(sig).name}" + (
            ", most likely by the system for lack of memory" if sig == signal.SIGKILL else "")
    else:
        how = f"exited with code {os.WEXITSTATUS(status)}"
    return RuntimeError(f"the concentration process ended without a result: it {how}")


class _PipeWriter:
    """a child's stdout: its lines printed by the parent"""
    def __init__(self, conn):
        self.conn = conn

    def write(self, text):
        self.conn.send(("print", text))
        return len(text)

    def flush(self):
        pass


def build_concentration_mesh_stack_in_process(*args, progress=None, check=None, on_batch=None, stats=None, **kw):
    """build_concentration_mesh_stack in a child process (forked: it has the particle arrays without a copy),
    so the GUI process stays responsive; the callbacks are called here, as they would be there, and an Aborted
    from progress or check stops the child at once. Off Linux: in this process"""
    if not sys.platform.startswith("linux"):
        return build_concentration_mesh_stack(*args, progress=progress, check=check, on_batch=on_batch,
                                              stats=stats, **kw)
    import multiprocessing
    import signal
    here, there = multiprocessing.Pipe()
    locks = _netcdf_locks()
    for lock in locks:  # no other thread in netCDF/HDF5 when forking: the child's copies of them are free
        lock.acquire()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # fork with threads: the locks above
            pid = os.fork()
    except BaseException:
        for lock in reversed(locks):
            lock.release()
        raise
    for lock in reversed(locks):
        lock.release()
    if pid == 0:  # the child: only numpy work and this pipe, never Qt
        code = 0
        try:
            here.close()
            sys.stdout = sys.stderr = _PipeWriter(there)  # their locks may be held by a thread not here

            def child_check(*a):
                there.send(("check", a))
                if not there.recv():
                    raise Aborted()

            child_stats = {}
            out = build_concentration_mesh_stack(
                *args, progress=lambda frac, text: there.send(("progress", frac, text)),
                check=None if check is None else child_check,
                on_batch=None if on_batch is None else lambda out, so_far, visited, ready: there.send(
                    ("batch", _stacks_by_file(out), dict(so_far), visited, ready)),
                stats=child_stats, **kw)
            there.send(("done", _stacks_by_file(out), child_stats, _GEO_CACHE[:]))
        except Aborted:
            there.send(("aborted",))
        except BaseException:
            import traceback
            there.send(("error", traceback.format_exc()))
            code = 1
        finally:
            os._exit(code)
    there.close()
    last, done = (0.0, "computing"), False
    try:
        while True:
            if not here.poll(0.25):
                if progress is not None:
                    progress(*last)  # Aborted when the user has aborted meanwhile
                ended, status = os.waitpid(pid, os.WNOHANG)
                if ended:
                    pid = None
                    raise _child_ended(status)
                continue
            try:
                msg = here.recv()
            except EOFError:
                status = os.waitpid(pid, 0)[1]
                pid = None
                raise _child_ended(status) from None
            if msg[0] == "progress":
                last = msg[1:]
                if progress is not None:
                    progress(*last)
            elif msg[0] == "print":
                print(msg[1], end="", flush=True)
            elif msg[0] == "check":
                try:
                    check(*msg[1])
                except Aborted:
                    here.send(False)
                    raise
                here.send(True)
            elif msg[0] == "batch":
                on_batch(_stacks_from_files(msg[1]), *msg[2:])
            elif msg[0] == "done":
                done = True
                if stats is not None:
                    stats.update(msg[2])
                _GEO_CACHE[:] = msg[3]  # the grid it built, for the export
                return _stacks_from_files(msg[1])
            elif msg[0] == "aborted":
                raise Aborted()
            else:
                raise RuntimeError(f"the concentration process failed:\n{msg[1]}")
    finally:
        here.close()
        if pid is not None:
            if not done:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            os.waitpid(pid, 0)
        if not done and kw.get("out_path"):  # its half-written stacks
            for path in stack_paths(kw["out_path"]).values():
                with contextlib.suppress(OSError):
                    os.remove(path + ".tmp")


def mesh_grid_shape(vertices):
    """(ny, nx) when the quads (4 vertices each, as _quad_mesh_geometry) fill a rectangular
    grid row by row, else None"""
    q = np.asarray(vertices).reshape(-1, 4, 2)
    n = len(q)

    def same(a, b):
        return np.all((a == b) | (np.isnan(a) & np.isnan(b)), axis=-1)

    breaks = np.nonzero(~same(q[1:, 0], q[:-1, 1]))[0] + 1
    nx = int(breaks[0]) if len(breaks) else n
    if n % nx or not np.array_equal(breaks, np.arange(nx, n, nx)):
        return None
    if n > nx and not np.all(same(q[nx:, 0], q[:-nx, 2])):
        return None
    return n // nx, nx


def export_concentration_netcdf(path, geo, stacks, t_edges, periods, attrs=None, progress=None, keep=None,
                                z_edges=None):
    """Write concentration stacks to a CF-1.8 NetCDF file, one time step per period in `periods`
    (with time bounds, cell_methods "time: mean").

    geo: the stack's geometry (stack_mesh_geometry). With its grid layout (grid_shape/grid_index)
    the maps are (time, y, x) on the grid's rows/columns, cells not in the mesh (land) missing,
    cropped to the rectangle around `keep` ((n_cells,) bool; offset in attributes y0/x0):
    a regular projected grid gets its x/y coordinates in m and a grid_mapping, a curvilinear one
    2D lat/lon; both get lat/lon and their cell corners as bounds. Without it: (time, cell).
    Land is missing (_FillValue) and in sea_mask (sea_binary_mask) 0; sea without mass is 0.
    stacks: {name: (stack (n_periods, n_cells), units, long name)}; with z_edges (depths, m, positive
    down) a stack may be (n_periods, n_layers, n_cells), written as (time, depth, ...)."""
    import netCDF4
    fill = netCDF4.default_fillvals["f4"]
    q = np.asarray(geo["vertices"], dtype=np.float64).reshape(-1, 4, 2)[:, [0, 1, 3, 2]]  # counter-clockwise
    n_cells = len(q)
    attrs = dict(attrs or {})
    gridded = "grid_shape" in geo
    if gridded:
        jj, ii = (np.asarray(a) for a in geo["grid_index"])
        sel = keep if keep is not None and keep.any() else np.ones(n_cells, dtype=bool)
        r0, r1, c0, c1 = jj[sel].min(), jj[sel].max() + 1, ii[sel].min(), ii[sel].max() + 1
        attrs.update(y0=int(r0), x0=int(c0), full_grid_shape=f"{geo['grid_shape'][0]} x {geo['grid_shape'][1]}")
        shape = (int(r1 - r0), int(c1 - c0))
        inside = (jj >= r0) & (jj < r1) & (ii >= c0) & (ii < c1)
        cells = np.nonzero(inside)[0]
        flat = (jj[cells] - r0) * shape[1] + (ii[cells] - c0)
        dims = ("y", "x")
    else:
        cells = np.nonzero(keep)[0] if keep is not None and keep.any() else np.arange(n_cells)
        shape, dims = (len(cells),), ("cell",)

    def on_grid(per_cell, extra=()):
        """(len(cells), *extra) values -> shape + extra, NaN where there is no cell"""
        if not gridded:
            return per_cell
        out = np.full((shape[0] * shape[1], *extra), np.nan)
        out[flat] = per_cell
        return out.reshape(*shape, *extra)

    regular = gridded and "grid_x" in geo
    if regular:
        x, y = geo["grid_x"][c0:c1], geo["grid_y"][r0:r1]
        xe, ye = geo["grid_x_edges"][c0:c1 + 1], geo["grid_y_edges"][r0:r1 + 1]
        transformer = geo["transformer"]
        xx, yy = np.meshgrid(x, y)
        lon, lat = transformer.transform(xx, yy, direction="INVERSE")
        cx = np.stack([np.meshgrid(xe[a:len(xe) - 1 + a], ye[b:len(ye) - 1 + b])[0] for b, a in
                       ((0, 0), (0, 1), (1, 1), (1, 0))], axis=-1)
        cy = np.stack([np.meshgrid(xe[a:len(xe) - 1 + a], ye[b:len(ye) - 1 + b])[1] for b, a in
                       ((0, 0), (0, 1), (1, 1), (1, 0))], axis=-1)
        lon_b, lat_b = transformer.transform(cx, cy, direction="INVERSE")
    elif gridded and "grid_lat" in geo:
        lat, lon = geo["grid_lat"][r0:r1, c0:c1], geo["grid_lon"][r0:r1, c0:c1]
        corner = lambda a, b, arr: arr[r0 + b:r1 + b, c0 + a:c1 + a]
        lat_b = np.stack([corner(a, b, geo["grid_lat_corner"]) for b, a in ((0, 0), (0, 1), (1, 1), (1, 0))], -1)
        lon_b = np.stack([corner(a, b, geo["grid_lon_corner"]) for b, a in ((0, 0), (0, 1), (1, 1), (1, 0))], -1)
    else:
        lat, lon = on_grid(q[cells, :, 0].mean(axis=1)), on_grid(q[cells, :, 1].mean(axis=1))
        lat_b, lon_b = on_grid(q[cells, :, 0], (4,)), on_grid(q[cells, :, 1], (4,))

    edges_s = np.asarray(t_edges).astype("datetime64[s]").astype(np.int64)
    periods = np.asarray(periods, dtype=int)
    tmp = str(path) + ".tmp"
    with netCDF4.Dataset(tmp, "w") as nc:
        nc.Conventions = "CF-1.8"
        for k, v in attrs.items():
            nc.setncattr(k, v if isinstance(v, (str, int, float)) else str(v))
        nc.createDimension("time", None)
        nc.createDimension("nv", 2)
        for d, size in zip(dims, shape):
            nc.createDimension(d, size)
        nc.createDimension("nv4", 4)
        if z_edges is not None:
            nc.createDimension("depth", len(z_edges) - 1)
            depth = nc.createVariable("depth", "f8", ("depth",))
            depth.setncatts({"standard_name": "depth", "units": "m", "positive": "down", "axis": "Z",
                             "long_name": "middle of the layer (cut at the seafloor)", "bounds": "depth_bnds"})
            depth[:] = (np.asarray(z_edges[:-1]) + np.asarray(z_edges[1:])) / 2
            nc.createVariable("depth_bnds", "f8", ("depth", "nv"))[:] = np.column_stack([z_edges[:-1], z_edges[1:]])
        time = nc.createVariable("time", "f8", ("time",))
        time.setncatts({"units": "seconds since 1970-01-01 00:00:00", "calendar": "standard",
                        "standard_name": "time", "long_name": "middle of the averaging period",
                        "axis": "T", "bounds": "time_bnds"})
        time_bnds = nc.createVariable("time_bnds", "f8", ("time", "nv"))
        time[:] = (edges_s[periods] + edges_s[periods + 1]) / 2
        time_bnds[:] = np.column_stack([edges_s[periods], edges_s[periods + 1]])
        if regular:
            crs = getattr(transformer, "target_crs", None)
            mapping = nc.createVariable("crs", "i4")
            if crs is not None:
                mapping.setncatts({k: v for k, v in crs.to_cf().items() if v is not None})
            for name, values, bounds, std in (("x", x, xe, "projection_x_coordinate"),
                                              ("y", y, ye, "projection_y_coordinate")):
                var = nc.createVariable(name, "f8", (name,))
                var.setncatts({"standard_name": std, "units": "m", "axis": name.upper(), "bounds": f"{name}_bnds"})
                var[:] = values
                nc.createVariable(f"{name}_bnds", "f8", (name, "nv"))[:] = np.column_stack([bounds[:-1], bounds[1:]])
        elif gridded:
            # grid index coordinates, so viewers that want 1D axes have them
            for name, start in (("y", r0), ("x", c0)):
                var = nc.createVariable(name, "i4", (name,))
                var.long_name = f"{name} index of the cell in the full model grid"
                var[:] = np.arange(start, start + shape[0 if name == "y" else 1])
        for name, values, bnds, std, units in (("lat", lat, lat_b, "latitude", "degrees_north"),
                                               ("lon", lon, lon_b, "longitude", "degrees_east")):
            var = nc.createVariable(name, "f8", dims, zlib=True, complevel=4, fill_value=False)
            var.setncatts({"standard_name": std, "units": units, "bounds": f"{name}_bnds"})
            var[:] = values
            nc.createVariable(f"{name}_bnds", "f4", (*dims, "nv4"), zlib=True, complevel=4,
                              fill_value=False)[:] = bnds
        sea = on_grid(np.asarray(geo["sea_mask"], dtype=float)[cells])
        mask = nc.createVariable("sea_mask", "i1", dims, zlib=True, complevel=4)
        mask.setncatts({"standard_name": "sea_binary_mask", "long_name": "1 sea, 0 land",
                        "flag_values": np.array([0, 1], dtype=np.int8), "flag_meanings": "land sea",
                        "coordinates": "lat lon"})
        if regular:
            mask.grid_mapping = "crs"
        mask[:] = np.nan_to_num(sea, nan=0.0).astype(np.int8)
        out = {}
        for name, (stack, units, long_name) in stacks.items():
            layered = np.ndim(stack) == 3
            var = nc.createVariable(name, "f4", ("time", *(("depth",) if layered else ()), *dims), zlib=True,
                                    complevel=4, chunksizes=(1, *((1,) if layered else ()), *shape),
                                    fill_value=fill)
            var.setncatts({"units": units, "long_name": long_name, "coordinates": "lat lon",
                           "cell_methods": "time: mean"})
            if regular:
                var.grid_mapping = "crs"
            out[name] = var
        for i, p in enumerate(periods):
            for name, (stack, _, _) in stacks.items():
                values = np.asarray(stack[p], dtype=np.float32)
                if values.ndim == 2:
                    for k in range(len(values)):
                        out[name][i, k] = np.ma.masked_invalid(on_grid(values[k, cells]))
                else:
                    out[name][i] = np.ma.masked_invalid(on_grid(values[cells]))
            if progress is not None:
                progress((i + 1) / len(periods), f"writing period {i + 1} of {len(periods)}")
    os.replace(tmp, path)
    return shape


def export_concentration_csv(path, vertices, values, header):
    """One row per cell with any non-zero value: lat, lon of the cell centre, then the columns
    of values ({name: (n_cells,) array}); header: comment lines before the column names"""
    q = np.asarray(vertices, dtype=np.float64).reshape(-1, 4, 2)
    cols = {name: np.asarray(v, dtype=np.float64) for name, v in values.items()}
    keep = np.zeros(len(q), dtype=bool)
    for v in cols.values():
        keep |= np.nan_to_num(v) != 0
    table = np.column_stack([q[keep, :, 0].mean(axis=1), q[keep, :, 1].mean(axis=1),
                             *(v[keep] for v in cols.values())])
    np.savetxt(path, table, delimiter=",", fmt="%.6g", comments="",
               header="\n".join([*("# " + h for h in header), ",".join(["lat", "lon", *cols])]))
    return int(keep.sum())


MESH_CACHE_FORMAT_VERSION = 4


# None: next to the run's files, as conc_stack.py and export_conc_stack.py write them; the viewer sets
# it from the config's cache.concentration ("auto", "local" or "output")
CONC_CACHE_PLACE = None
NETWORK_FILESYSTEMS = {"nfs", "nfs4", "cifs", "smb3", "smbfs", "gpfs", "lustre", "beegfs", "ceph",
                       "glusterfs", "fuse.sshfs", "fuse.s3fs", "9p"}


def _filesystem_type(path) -> str:
    """the type of the filesystem path is on (/proc/mounts, the longest matching mount point); "" unknown"""
    path = os.path.realpath(str(path))
    best, kind = "", ""
    try:
        with open("/proc/mounts") as fh:
            for line in fh:
                fields = line.split()
                if len(fields) < 3:
                    continue
                mount = fields[1].replace("\\040", " ")
                if (path == mount or path.startswith(mount.rstrip("/") + "/")) and len(mount) > len(best):
                    best, kind = mount, fields[2]
    except OSError:
        pass
    return kind


def _local_conc_cache(base_dir) -> bool:
    if CONC_CACHE_PLACE == "local":
        return True
    if CONC_CACHE_PLACE == "auto":
        return _filesystem_type(base_dir) in NETWORK_FILESYSTEMS
    return False


def concentration_cache_path(input_path, kind: str, params: dict) -> str:
    """Cache file path for a precomputed daily/weekly/monthly concentration
    stack (build_concentration_stack's raster path or
    build_concentration_mesh_stack's native-mesh path), stored next to the
    input NetCDF -- visible/cleanable alongside the run's own output,
    exactly as requested ("save on the same folder of the opendrift output
    file"). `kind` ("raster"/"mesh") plus a hash of every parameter that
    changes the computed result (mode/grid/zlevels/surface_only/bounds/
    res_deg/edge_crop_cells) is baked into the filename, so a different
    --conc-period or --zlevels on a later run gets its own cache file instead of
    silently reusing a stale one.
    """
    base_dir = os.path.dirname(os.path.abspath(str(input_path)))
    key = hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:12]
    name = f".conc_cache_{kind}_{key}.npz"
    if not os.access(base_dir, os.W_OK):
        # someone else's output: a per-user cache folder, keyed by the file too
        params = dict(params, input=os.path.abspath(str(input_path)))
        os.makedirs(GRID_CACHE_DIR, exist_ok=True)
        key = hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:12]
        return os.path.join(GRID_CACHE_DIR, f".conc_cache_{kind}_{key}.npz")
    if _local_conc_cache(base_dir) and not os.path.exists(os.path.join(base_dir, name)):
        # on a network disk (CONC_CACHE_PLACE): written locally, one folder per run folder; a cache
        # already next to the run (e.g. from conc_stack.py) is used where it is
        local_dir = _local_conc_cache_dir(base_dir)
        os.makedirs(local_dir, exist_ok=True)
        return os.path.join(local_dir, name)
    return os.path.join(base_dir, name)


def _local_conc_cache_dir(base_dir) -> str:
    folder = hashlib.sha1(os.path.realpath(base_dir).encode()).hexdigest()[:12]
    return os.path.join(GRID_CACHE_DIR, "concentration", f"{os.path.basename(base_dir)[:200]}_{folder}")


def clear_concentration_cache(input_path) -> int:
    """Deletes every `.conc_cache_*.npz` file next to input_path (both
    "raster" and "mesh" kinds, and every --conc-period/--zlevels/... hash
    variant -- concentration_cache_path's docstring explains the hash),
    forcing the next run to recompute from scratch. Returns the count
    removed, so the caller can log something useful even when there was
    nothing to clear."""
    base_dir = os.path.dirname(os.path.abspath(str(input_path)))
    removed = 0
    for folder in (base_dir, _local_conc_cache_dir(base_dir)):
        for path in glob.glob(os.path.join(folder, ".conc_cache_*.np[yz]")):
            os.remove(path)
            removed += 1
    return removed


def load_concentration_cache(cache_path: str, input_path) -> dict | None:
    """Returns the cached arrays as a dict, or None if there's no cache or
    it's stale (input file modified more recently than the cache -- e.g. a
    resumed/re-concatenated run)."""
    if not os.path.exists(cache_path):
        return None
    if os.path.exists(str(input_path)) and os.path.getmtime(str(input_path)) > os.path.getmtime(cache_path):
        return None
    try:
        with np.load(cache_path) as npz:
            cached = {k: npz[k] for k in npz.files}
        if cached.get("stacks_on_disk"):
            # stacks written by build_concentration_mesh_stack(out_path=...), read lazily
            for k, path in stack_paths(cache_path).items():
                cached[{"total": "total_mass_stack"}.get(k, f"{k}_stack")] = np.load(path, mmap_mode="r")
        return cached
    except Exception:
        return None


def cache_time_window(cached: dict, start=None, end=None) -> dict | None:
    """A whole-file period cache (stacks_on_disk, e.g. from conc_stack.py) cut to the periods
    overlapping [start, end] (end day included): stacks stay memory-mapped. None when no period
    overlaps."""
    t_edges = np.asarray(cached["t_edges"]).astype("datetime64[ns]")
    lo = np.datetime64(start, "ns") if start else t_edges[0]
    hi = np.datetime64(end, "ns") + np.timedelta64(1, "D") if end and len(str(end)) <= 10 else (
        np.datetime64(end, "ns") if end else t_edges[-1])
    keep = np.flatnonzero((t_edges[:-1] < hi) & (t_edges[1:] > lo))
    if not keep.size:
        return None
    i0, i1 = int(keep[0]), int(keep[-1]) + 1
    out = dict(cached)
    for k in ("water_stack", "sediment_stack", "total_mass_stack", "period_centers"):
        out[k] = cached[k][i0:i1]
    out["t_edges"] = cached["t_edges"][i0:i1 + 1]
    return out


def save_concentration_cache(cache_path: str, **arrays) -> None:
    """Writes arrays to cache_path via a temp file + atomic rename, so a
    viewer killed mid-save (e.g. Ctrl+C) can't leave a corrupt cache that
    load_concentration_cache would then fail to read next time.

    tmp_path must itself end in ".npz" -- np.savez_compressed silently
    appends ".npz" to any path that doesn't already have it, which would
    otherwise turn "<cache>.npz.tmp" into "<cache>.npz.tmp.npz" and make
    the following os.replace raise FileNotFoundError (confirmed directly).
    """
    tmp_path = cache_path + ".tmp.npz"
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, cache_path)


def instantaneous_concentration_mesh_frame(
    lon_frame, lat_frame, mass_frame, specie_frame, name_species, *,
    z_frame=None, zlevels=None, surface_only=False, bounds=None,
    margin_deg=0.0, edge_crop_cells=0, _cache=[],
):
    """Mesh-based equivalent of instantaneous_concentration_frame: bins the
    current frame's live particle positions directly onto Norkyst's native
    grid cells instead of a lat/lon raster. Geometry (vertices/faces/cell
    positions/KD-tree) is cached across calls, keyed by bounds -- identical
    every frame, only the per-frame histogram re-runs.

    Like instantaneous_concentration_frame, reports raw mass per cell (not
    a volumetric/sediment concentration) -- a true single instant isn't an
    average the period-stack's unit conversion was designed around; this
    mirrors that existing raster version's choice unchanged.

    Returns (water_values, sediment_values, vertices, faces) -- water/sediment
    are one value per CELL, not per vertex (caller repeats by 4, see
    build_concentration_mesh_stack); vertices/faces are returned alongside
    (not just n_quads) so the caller never needs a second, separate
    build_concentration_mesh_geometry call just to get the mesh to render
    into -- same convention as instantaneous_concentration_frame returning
    lat0/lon0/res derived from its own (also cached) geometry.
    """
    from scipy.spatial import cKDTree

    key = (tuple(bounds) if bounds else None, edge_crop_cells)
    if _cache and _cache[0] == key:
        geo, tree = _cache[1]
    else:
        geo = build_concentration_mesh_geometry(bounds, margin_deg, edge_crop_cells=edge_crop_cells)
        tree = cKDTree(geo["cell_xy"])
        _cache[:] = [key, (geo, tree)]

    n_quads = geo["n_quads"]
    name_species = [str(s) for s in name_species]
    is_sediment = np.array([n.lower().startswith("sed") for n in name_species])
    finite = np.isfinite(lon_frame) & np.isfinite(lat_frame) & np.isfinite(mass_frame) & (mass_frame > 0)
    if surface_only and zlevels and z_frame is not None:  # water only: sediment species at any depth
        sp_frame = np.clip(np.nan_to_num(specie_frame), 0, len(name_species) - 1).astype(int)
        finite &= (z_frame > sorted(zlevels)[-1]) | is_sediment[sp_frame]
    if not np.any(finite):
        empty = np.full(n_quads, np.nan, dtype=np.float32)
        return empty, empty.copy(), geo["vertices"], geo["faces"]

    x_f, y_f = geo["transformer"].transform(lon_frame[finite], lat_frame[finite])
    dist, cell_idx = tree.query(np.column_stack([x_f, y_f]))
    # Same out-of-mesh exclusion as build_concentration_mesh_stack -- see
    # that call site's comment for the full rationale/constant derivation.
    max_dist = 0.75 * np.sqrt(_norkyst_pixel_area())
    in_mesh = dist <= max_dist
    cell_idx = cell_idx[in_mesh]
    specie_f = specie_frame[finite][in_mesh].astype(int)
    mass_f = mass_frame[finite][in_mesh]

    water_mass = np.zeros(n_quads)
    sediment_mass = np.zeros(n_quads)
    for sp in range(len(name_species)):
        sp_mask = specie_f == sp
        if not np.any(sp_mask):
            continue
        H = np.bincount(cell_idx[sp_mask], weights=mass_f[sp_mask], minlength=n_quads)
        if is_sediment[sp]:
            sediment_mass += H
        else:
            water_mass += H

    water_mass = np.where(geo["sea_mask"], water_mass, np.nan)
    sediment_mass = np.where(geo["sea_mask"], sediment_mass, np.nan)
    return water_mass.astype(np.float32), sediment_mass.astype(np.float32), geo["vertices"], geo["faces"]


# ~0.1deg is several km at these (Norwegian-waters) latitudes -- comfortably
# larger than one native ~800m grid cell, small enough to throw out nearly
# all of a monthly window's (particle, time) pairs before the expensive
# transform+KD-tree step in rank_particles_for_cell.
CELL_PREFILTER_MARGIN_DEG = 0.1

_CELL_LOOKUP_CACHE = [None]

_PARTICLE_BBOX_CACHE = [None]


def _particle_lifetime_bbox(lon, lat):
    """Each particle's own (lat_min, lat_max, lon_min, lon_max) over its
    WHOLE lifetime (all timesteps, not just one click's window) -- cached
    by array identity (frames.lon/lat are the same arrays for the whole
    session) so this one-time O(n_particles x n_time) pass is paid once
    per session, not once per shift-click.

    Lets rank_particles_for_cell throw out almost every particle up front
    with one cheap comparison per row, BEFORE ever slicing out the
    click's time window -- a particle whose trajectory never comes within
    the margin of the clicked cell at ANY point in its life obviously
    can't be in that cell during this one window either. Without this,
    rank_particles_for_cell's own lat/lon pre-filter (CELL_PREFILTER_
    MARGIN_DEG) only narrows the transform+KD-tree step; the slicing and
    isfinite/comparison work building up to it still ran over every
    particle for every timestep in the window (confirmed cost: tens of
    seconds for a monthly window on a real 180k-particle run), which is
    what this actually fixes.
    """
    key = (id(lon), id(lat))
    if _PARTICLE_BBOX_CACHE[0] is not None and _PARTICLE_BBOX_CACHE[0][0] == key:
        return _PARTICLE_BBOX_CACHE[0][1]
    with warnings.catch_warnings():
        # All-NaN rows (a particle never seeded, or this row_mask-excluded)
        # are expected, not a bug -- nanmin/nanmax warn ("All-NaN slice
        # encountered") and return NaN, which then correctly fails every
        # later bounds comparison (NaN compares False either way), so
        # those rows are naturally excluded rather than needing a special
        # case here.
        warnings.filterwarnings("ignore", message="All-NaN (slice|axis)")
        lat_min, lat_max = row_min_max(lat)
        lon_min, lon_max = row_min_max(lon)
    result = (lat_min, lat_max, lon_min, lon_max)
    _PARTICLE_BBOX_CACHE[:] = [(key, result)]
    return result


def warm_particle_lifetime_bbox_cache(lon, lat):
    """Public entry point for pre-populating _particle_lifetime_bbox's
    cache from outside this module -- e.g. alibi.py running
    it on a background thread right after startup, so the one-time
    nanmin/nanmax pass is already done (or at least underway) by the time
    the user's first shift+click needs it, instead of that click itself
    paying the cost. Pure numpy (no Qt/GUI calls), safe to run off the
    main thread; the only shared state is _PARTICLE_BBOX_CACHE itself,
    and a redundant recompute (if a click's own call races ahead of this
    thread finishing) just wastes some work, not correctness -- the cache
    list is only ever replaced with a fully-built result, never read
    half-written.
    """
    _particle_lifetime_bbox(lon, lat)


# Grid the concentration was binned on, so a shift-clicked cell is looked up on
# the same cells (set_cell_grid); norkyst when never set
_CELL_GRID = {"grid": "norkyst"}


def set_cell_grid(grid, *, res_m=None, source=None, lon=None, lat=None, bounds=None):
    """grid/res_m/source/bounds as given to build_concentration_mesh_stack; lon/lat
    the same position arrays (auto/model grids are built from them)"""
    _CELL_GRID.clear()
    _CELL_GRID.update(grid=grid, res_m=res_m, source=source, lon=lon, lat=lat, bounds=bounds)
    _CELL_LOOKUP_CACHE[:] = [None]


def _mesh_lookup(bounds=None, margin_deg=0.0, edge_crop_cells=0):
    """Cached (geo, tree) for the click-a-concentration-cell feature below
    -- same pattern as instantaneous_concentration_mesh_frame's own cache,
    kept as a separate cache (not literally shared) since the two are used
    at different times, but built identically (same
    build_concentration_mesh_geometry call) so a cell index produced by one
    is directly meaningful to the other."""
    from scipy.spatial import cKDTree
    if _CELL_GRID.get("bounds") is not None:  # the bounds the maps were made on (e.g. a cropped norkyst)
        bounds = _CELL_GRID["bounds"]
    key = (tuple(bounds) if bounds else None, edge_crop_cells)
    if _CELL_LOOKUP_CACHE[0] and _CELL_LOOKUP_CACHE[0][0] == key:
        return _CELL_LOOKUP_CACHE[0][1]
    grid, visited = _CELL_GRID["grid"], None
    if grid in ("auto", "latlon", "model"):
        lon, lat = _CELL_GRID["lon"], _CELL_GRID["lat"]
        if bounds is None:
            bounds = auto_grid_bounds(lon, lat)
        visited = FinitePositions(lon, lat)
    geo = build_concentration_mesh_geometry(bounds, margin_deg, edge_crop_cells=edge_crop_cells, grid=grid,
                                            res_m=_CELL_GRID.get("res_m"), visited=visited,
                                            source=_CELL_GRID.get("source"))
    if "pixel_area" not in geo:
        geo["pixel_area"] = _norkyst_pixel_area()
    tree = cKDTree(geo["cell_xy"])
    _CELL_LOOKUP_CACHE[:] = [(key, (geo, tree))]
    return geo, tree


def cell_index_for_position(lon, lat, *, bounds=None, margin_deg=0.0, edge_crop_cells=0):
    """Nearest native-grid cell index to one clicked (lon, lat) position,
    via the same nearest-cell assignment (in the grid's own projected
    metric) used to bin particles for concentration. Lets a click be
    resolved to a cell from its geographic position directly, independent
    of which napari layer is currently 'active' (napari only ever
    dispatches mouse events to the active layer, which for this viewer is
    always the particles layer -- see alibi.py's
    on_point_click) -- no need to involve the concentration layer's own
    get_value() at all.

    Returns (cell_index, geo) -- geo is the (cached) dict from
    build_concentration_mesh_geometry, handed back so a caller can read
    e.g. geo["center_lat"][cell_index] without a second lookup.
    """
    geo, tree = _mesh_lookup(bounds, margin_deg, edge_crop_cells=edge_crop_cells)
    x, y = geo["transformer"].transform([lon], [lat])
    _, idx = tree.query(np.column_stack([x, y]))
    return int(idx[0]), geo


def rank_particles_for_cell(lon, lat, mass, times, cell_index, t_start, t_end, *, bounds=None,
                             margin_deg=0.0, edge_crop_cells=0, top_n=20,
                             specie=None, is_sediment_specie=None, want_sediment=None):
    """Rank particles (trajectory rows) by total mass contributed to one
    native-grid cell within the time window [t_start, t_end) -- the
    "who's responsible for this concentration" feature requested after
    adding the mesh-based concentration overlay. Same nearest-cell
    assignment as build_concentration_mesh_stack, but computed fresh from
    raw per-timestep mass for just this one cell/window rather than
    reusing that function's full period-averaged stack (which only keeps
    period TOTALS per cell, not which particle contributed how much).

    specie/is_sediment_specie/want_sediment: all three or none -- restricts
    ranking to only the timesteps where each particle's specie matches
    want_sediment (True: sediment-phase species per is_sediment_specie,
    e.g. "Sediment reversible"; False: every other, water-phase species).
    Confirmed a real bug without this: a particle's single `mass` value
    at any timestep is whatever phase it's CURRENTLY in (ChemicalDrift
    species are mutually exclusive per particle per step, not a water/
    sediment split within one step), but ranking used to sum mass across
    EVERY timestep in the window regardless of specie -- so a particle
    that spent most of the window settled (sediment-phase) still had
    that sediment-phase mass counted toward a ranking shown directly
    under a "water concentration" value, double-crediting it as if
    responsible for the water-column number when most of its tallied
    mass never contributed to that value's own by-specie sum (see
    build_concentration_mesh_stack's/instantaneous_concentration_frame's
    own is_sediment splitting, which this now mirrors). None (default)
    disables filtering entirely -- same as before this parameter existed.

    Takes arrays (lon, lat, mass, times -- the full (trajectory, time) /
    (time,) arrays, not a time-sliced subset), not an xr.Dataset -- same
    redundant/slow-read problem and same fix as build_concentration_
    mesh_stack: this used to read ds["lon"]/["lat"]/["mass"].values[:,
    t_sel] fresh on every shift-click, which -- running synchronously on
    the GUI thread, with no progress feedback -- was slow enough (tens of
    seconds for a monthly window on a real run) to trigger the OS's "not
    responding" dialog. The caller (on_point_click) now passes frames.lon/
    frames.lat/frames.extra["mass"] (already in memory for daily/weekly/
    monthly/instantaneous modes by the time a cell can even be clicked)
    instead.

    t_start/t_end: numpy datetime64-comparable bounds (e.g. one entry and
    the next from build_concentration_mesh_stack's own t_edges, for
    daily/weekly/monthly; or a single instant +/- a small epsilon for
    instantaneous mode).

    Returns a list of (row, share, hit_times) tuples sorted descending by
    share, length <= top_n; share is the particle's fraction of the mass
    summed over every particle and timestep in the cell, i.e. of the cell's
    window-mean concentration (in its phase) (empty if no particle/timestep
    lands in the cell). hit_times is each particle's OWN (independently
    computed) array of the exact timestamps (datetime64) within the
    window where THAT particle's position fell in this cell -- a particle
    can be active throughout the whole window without being in the cell
    at every one of those steps (it may enter/leave), and which steps
    those are differs per particle, not shared across the ranked set.
    """
    geo, tree = _mesh_lookup(bounds, margin_deg, edge_crop_cells=edge_crop_cells)
    t_sel = np.nonzero((times >= t_start) & (times < t_end))[0]
    if len(t_sel) == 0:
        return []

    cell_lat = geo["center_lat"][cell_index]
    cell_lon = geo["center_lon"][cell_index]

    # Whole-lifetime bounding-box prefilter, BEFORE slicing out this
    # click's time window: a particle whose trajectory never comes within
    # the margin of the clicked cell at ANY point can't be in it during
    # this window either, so there's no need to ever slice/isfinite/
    # compare its (lon, lat, mass) rows at all. This is what actually
    # fixes the slow-shift-click complaint -- the OLD per-cell lat/lon
    # pre-filter below only narrowed the transform+KD-tree step; the
    # slicing and comparisons building up to it still touched every
    # particle for every timestep in the window regardless (confirmed:
    # tens of seconds for a monthly window on a real 180k-particle run).
    # Candidate rows are typically a tiny fraction of all particles.
    lat_min, lat_max, lon_min, lon_max = _particle_lifetime_bbox(lon, lat)
    candidate_rows = np.nonzero(
        (lat_max > cell_lat - CELL_PREFILTER_MARGIN_DEG) & (lat_min < cell_lat + CELL_PREFILTER_MARGIN_DEG)
        & (lon_max > cell_lon - CELL_PREFILTER_MARGIN_DEG) & (lon_min < cell_lon + CELL_PREFILTER_MARGIN_DEG)
    )[0]
    if len(candidate_rows) == 0:
        return []

    # only the window's times (a compact Ragged run built every output time of each row first: minutes)
    window = np.ix_(candidate_rows, t_sel)
    lon_w, lat_w = lon[window], lat[window]
    mass_w = mass(candidate_rows)[:, t_sel] if callable(mass) else mass[window]
    finite = np.isfinite(lon_w) & np.isfinite(lat_w) & np.isfinite(mass_w) & (mass_w > 0)
    # Same per-timestep lat/lon pre-filter as before, now on top of the
    # (already much smaller) candidate set -- still worth keeping since a
    # candidate particle can spend most of the window elsewhere, far from
    # the cell, before/after the one moment it actually passes through.
    finite &= (
        (lat_w > cell_lat - CELL_PREFILTER_MARGIN_DEG) & (lat_w < cell_lat + CELL_PREFILTER_MARGIN_DEG)
        & (lon_w > cell_lon - CELL_PREFILTER_MARGIN_DEG) & (lon_w < cell_lon + CELL_PREFILTER_MARGIN_DEG)
    )
    # Per-timestep specie filter (see this function's own docstring) --
    # excludes timesteps where the particle's CURRENT specie doesn't
    # match want_sediment, so only mass that actually belongs to the
    # relevant (water- or sediment-phase) concentration sum ever reaches
    # the ranking below.
    if specie is not None and is_sediment_specie is not None and want_sediment is not None:
        specie_w = specie(candidate_rows)[:, t_sel] if callable(specie) else specie[window]
        specie_finite = np.isfinite(specie_w)
        specie_idx = np.where(specie_finite, specie_w, 0).astype(int)
        specie_match = is_sediment_specie[specie_idx] == want_sediment
        finite &= specie_finite & specie_match
    if not np.any(finite):
        return []

    rows_all, cols_all = np.nonzero(finite)
    x_f, y_f = geo["transformer"].transform(lon_w[finite], lat_w[finite])
    dist, cell_idx = tree.query(np.column_stack([x_f, y_f]))
    # dist (NOT discarded, unlike cell_index_for_position's own nearest-cell
    # query -- that one is resolving a deliberate click and SHOULD always
    # snap to whatever cell is nearest) also has to be checked here:
    # cKDTree.query always returns the nearest site REGARDLESS of how far
    # away it actually is, so a particle genuinely several cells away but
    # with no closer alternative (true only right at the edge of the mesh
    # -- a particle truly INSIDE the domain always has real neighbouring
    # cells competing on every side) gets silently "assigned" to a cell it
    # never actually occupied. Confirmed by a user: shift-clicking an EDGE
    # cell selected trajectories that don't pass through it, while interior
    # cells (surrounded by real cells on all sides, so never affected by
    # this) ranked correctly. A particle truly inside an ~800m cell is at
    # most half its diagonal (~565m) from the center; gating at 0.75 cells
    # keeps a small margin without reopening the multi-cell-away gap.
    area = geo["pixel_area"]
    max_dist = (0.75 * geo["cell_side"] if "cell_side" in geo else
                0.75 * np.sqrt(area if np.ndim(area) == 0 else area[cell_idx]))
    hit = (cell_idx == cell_index) & (dist <= max_dist)
    if not np.any(hit):
        return []

    hit_rows = rows_all[hit]
    hit_cols = cols_all[hit]
    hit_mass = mass_w[finite][hit]
    hit_times = times[t_sel[hit_cols]]
    # bincount, not a python dict loop, to stay fast even when the window
    # spans many timesteps (e.g. a monthly bin) across 100k+ particles.
    # Indices here are into candidate_rows, not the full particle axis --
    # mapped back via candidate_rows[...] right before returning.
    totals = np.bincount(hit_rows, weights=hit_mass, minlength=len(candidate_rows))
    nonzero_rows = np.nonzero(totals)[0]
    order = np.argsort(totals[nonzero_rows])[::-1][:top_n]
    ranked_rows = nonzero_rows[order]
    cell_total = totals.sum()
    by_row = np.argsort(hit_rows, kind="stable")
    starts = np.searchsorted(hit_rows[by_row], ranked_rows)
    ends = np.searchsorted(hit_rows[by_row], ranked_rows, side="right")
    return [
        (int(candidate_rows[r]), float(totals[r] / cell_total), hit_times[by_row[s:e]])
        for r, s, e in zip(ranked_rows, starts, ends)
    ]


# Same directory/filename convention as skip_readers.NORKYST_HIS_GLOBS'
# default (`<his_dir>/<year>/norkyst_800m_his.nc4_
# <YYYYMMDD>01-<next day YYYYMMDD>00`, one file per calendar day, hours
# 01:00 through the next day's 00:00), duplicated as a plain constant
# rather than importing skip_readers.py -- same lightweight-dependency
# reasoning as NORKYST_GRID above (skip_readers.py imports the full
# opendrift package at module level).
NORKYST_HIS_DIR = _cfg("NORKYST_HIS_DIR")
NORKYST_DAILY_DIR = _cfg("NORKYST_DAILY_DIR")
TOPAZ5_DAILY_DIR = _cfg("TOPAZ5_DAILY_DIR")
# skip runs: Norkyst velocities from the daily means (NORKYST_DAILY_DIR) instead of the his files.
# Which a skip run used where (hourly near Norway, daily elsewhere) is not in its output yet.
NORKYST_DAILY = False
# Norkyst on THREDDS (u_eastward/v_northward on z levels, same grid): the velocity source when set,
# e.g. the run's own reader (norkyst_url_from_readers)
NORKYST_VELOCITY_URL = None


def norkyst_url_from_readers(ds: xr.Dataset):
    """The OPeNDAP URL of a Norkyst reader the run used (its 'readers' attribute), else None"""
    import re
    for url in re.findall(r"https?://[^'\",\s\]]+", str(ds.attrs.get("readers", ""))):
        if "norkyst" in url.lower():
            return url
    return None


def norkyst_his_dir_from_readers(ds: xr.Dataset):
    """The folder of the Norkyst his files (<dir>/<year>/norkyst_800m_his.nc4_...) a run read, from
    the file paths or glob patterns in its 'readers' attribute, when they can be reached here (e.g.
    on HI's disks); else None"""
    import glob
    import re
    for path in re.findall(r"(/[^'\",\s\]]+)", str(ds.attrs.get("readers", ""))):
        if "norkyst_800m_his.nc4_" in os.path.basename(path) and glob.glob(path):
            return os.path.dirname(os.path.dirname(path))
    return None


def norkyst_velocity_available() -> bool:
    return bool(NORKYST_VELOCITY_URL) or bool(NORKYST_HIS_DIR)


_THREDDS_VELOCITY: dict = {}  # url -> (netCDF4.Dataset, times as datetime64[s], depths)


def _thredds_velocity_dataset():
    if NORKYST_VELOCITY_URL not in _THREDDS_VELOCITY:
        import netCDF4
        with _NETCDF_LOCK:
            d = netCDF4.Dataset(NORKYST_VELOCITY_URL)
            t = d.variables["time"]
            times = np.asarray(netCDF4.num2date(t[:], t.units, only_use_cftime_datetimes=False,
                                                only_use_python_datetimes=True), dtype="datetime64[s]")
            depths = np.asarray(d.variables["depth"][:], dtype=float)
        _THREDDS_VELOCITY[NORKYST_VELOCITY_URL] = (d, times, depths)
    return _THREDDS_VELOCITY[NORKYST_VELOCITY_URL]


def _thredds_time_index(times, t):
    """Index of the THREDDS record at t (within half an hour), else None"""
    t = np.datetime64(t, "s")
    k = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
    k = k - 1 if abs(times[k - 1] - t) <= abs(times[k] - t) else k
    return k if abs(times[k] - t) <= np.timedelta64(1800, "s") else None


def _z_interp(depths, profile, z):
    """profile (n_depth,) at depths (positive down) -> value at z (negative down): linear, the
    nearest valid level outside them; nan without any"""
    profile = np.ma.filled(np.ma.asarray(profile, dtype=float), np.nan)
    ok = np.isfinite(profile)
    return float(np.interp(-z, depths[ok], profile[ok])) if ok.any() else np.nan


def _thredds_velocity_points(jj, ii, z, t):
    """(u_east, v_north) at grid cells (jj, ii) and depths z, at time t: one block read per variable"""
    d, times, depths = _thredds_velocity_dataset()
    u_out, v_out = np.full(len(jj), np.nan), np.full(len(jj), np.nan)
    k = _thredds_time_index(times, t)
    if k is None or len(jj) == 0:
        return u_out, v_out
    j0, j1, i0, i1 = int(jj.min()), int(jj.max()) + 1, int(ii.min()), int(ii.max()) + 1
    with _NETCDF_LOCK:
        u = d.variables["u_eastward"][k, :, j0:j1, i0:i1]
        v = d.variables["v_northward"][k, :, j0:j1, i0:i1]
    for n in range(len(jj)):
        u_out[n] = _z_interp(depths, u[:, jj[n] - j0, ii[n] - i0], z[n])
        v_out[n] = _z_interp(depths, v[:, jj[n] - j0, ii[n] - i0], z[n])
    return u_out, v_out


def _norkyst_his_file_for_time(t):
    """Resolve the single Norkyst his-file covering timestamp `t`, per the
    naming convention above, AND the hour index of `t` within that file
    (0-based, 0 = that file's own first record at day 01:00) -- computed
    directly from the filename convention's own calendar arithmetic, not
    by reading/parsing the file's own `ocean_time` variable at all (one
    fewer netCDF4 read per call, and sidesteps any question of
    units/calendar-string decoding -- each file is always exactly 24
    evenly-spaced hourly records by this convention, so this is exact,
    not an approximation).

    Returns (path, hour_idx), or (None, None) if that file doesn't exist
    on disk (caller's responsibility to handle -- e.g. a date outside
    this deployment's locally-mirrored Norkyst archive)."""
    t = np.datetime64(t, "h")
    day = t.astype("datetime64[D]")
    if (t - day.astype("datetime64[h]")) == np.timedelta64(0, "h"):
        # Hour 00:00 belongs to the PREVIOUS day's file (its last of 24
        # records), not a same-named file starting at that day's 01:00.
        day = day - np.timedelta64(1, "D")
    nextday = day + np.timedelta64(1, "D")
    day_str = str(day).replace("-", "")
    nextday_str = str(nextday).replace("-", "")
    year = day_str[:4]
    fname = f"norkyst_800m_his.nc4_{day_str}01-{nextday_str}00"
    path = os.path.join(NORKYST_HIS_DIR, year, fname)
    if not NORKYST_HIS_DIR or not os.path.exists(path):
        return None, None
    file_start = day.astype("datetime64[h]") + np.timedelta64(1, "h")
    hour_idx = int((t - file_start) / np.timedelta64(1, "h"))
    return path, hour_idx


def _norkyst_daily_file_for_time(t):
    """(path, 0) of the Norkyst daily-mean file nearest to t (one record, at 12:00), or (None, None)"""
    day = np.datetime64(t, "D")
    path = os.path.join(NORKYST_DAILY_DIR, str(day)[:4], f"norkyst_800m_avg.nc4_{str(day).replace('-', '')}12")
    if not NORKYST_DAILY_DIR or not os.path.exists(path):
        return None, None
    return path, 0


def _norkyst_file_for_time(t, daily=None):
    """(path, time index) of the local Norkyst file for t: daily mean (daily, default NORKYST_DAILY) or his"""
    daily = NORKYST_DAILY if daily is None else daily
    return _norkyst_daily_file_for_time(t) if daily else _norkyst_his_file_for_time(t)


def _sdepth_point(H: float, zeta: float, hc: float, Cs_r: np.ndarray, Vtransform: int,
                   Vstretching: int = 1) -> np.ndarray:
    """z_rho (depth of every sigma/rho layer at ONE horizontal point,
    negative-down, 0 at the surface -- same convention as this viewer's
    own frames.extra["z"]) -- lightweight standalone port of
    opendrift.readers.roppy.depth.sdepth for a single point rather than a
    full grid (that function is ND, built for whole-domain/whole-block
    use; this viewer only ever needs a handful of points at a time, and
    importing opendrift just for this one formula would defeat the point
    of staying dependency-light -- see _import_conc_map_havtrykk's own
    docstring).

    Vstretching: CONFIRMED BUG, fixed -- this used to unconditionally
    assume the plain/unstretched S = -1 + (k+0.5)/N, with a comment
    claiming Norkyst doesn't use Vstretching=5. It does (confirmed
    directly: reader.Vstretching == 5.0 for the live Norkyst grid this
    viewer reads). Using the wrong (unstretched) S here silently picked
    the WRONG sigma layer for any z away from the surface -- e.g. at
    z=-6.8m this was picking layer 23 (true depth -7.06m) instead of the
    correct layer 18 (true depth -6.84m), a ~5-layer, real and
    consequential error, not a rounding difference. This is exactly why
    the neighbour-velocity arrows could show a flatly different
    direction than the same point's velocity computed via OpenDrift's
    own reader_ROMS_native.py (which gets Vstretching right via
    roppy.depth.sdepth, called with the dataset's own Vstretching
    attribute). See roppy.depth.stretch5 for the reference formula this
    ports.
    """
    N = len(Cs_r)
    K = np.arange(0.5, N)
    if Vstretching == 5:
        S1 = (K * K - 2 * K * N + K + N * N - N) / (N * N - N)
        S2 = (K * K - K * N) / (1 - N)
        S = -S1 - 0.01 * S2
    else:
        S = -1.0 + K / N
    if Vtransform == 1:  # Song and Haidvogel
        Zo = hc * (S - Cs_r) + Cs_r * H
        z_rho = Zo + zeta * (1 + Zo / H)
    elif Vtransform == 2:  # Shchepetkin
        Zo = (hc * S + Cs_r * H) / (1.0 + hc / H)
        z_rho = Zo + zeta * (1 + Zo / H)
    else:
        raise ValueError(f"Unknown Vtransform {Vtransform}")
    # sdepth's own z_rho is relative to mean sea level (zeta=0 datum);
    # shift so 0 = the actual instantaneous surface, matching the `z`
    # convention used everywhere else in this viewer (reader_ROMS_native
    # does this same shift, see its own "z_rho -= zeta" comment).
    return z_rho - zeta


# EXACT copy of reader_ROMS_native.Reader.__init__'s own self.zlevels --
# the real simulation regrids every sigma profile onto this SAME fixed,
# hardcoded z-grid before any horizontal interpolation happens (whether
# or not -roms_s2z_cache="domain" caches the regridding WEIGHTS for it --
# that flag doesn't change which z-levels are used, only how often the
# weights for THIS grid get recomputed). _velocity_at_point replicates
# that same two-step pipeline (sigma -> nearest ZLEVELS bracket -> exact
# target z) instead of picking one nearest sigma layer, so this viewer's
# neighbour/particle-velocity arrows match what OpenDrift's own reader
# actually used as closely as possible.
ZLEVELS = np.array([
    0, -.5, -1, -3, -5, -10, -25, -50, -75, -100, -150, -200,
    -250, -300, -400, -500, -600, -700, -800, -900, -1000, -1500,
    -2000, -2500, -3000, -3500, -4000, -4500, -5000, -5500, -6000,
    -6500, -7000, -7500, -8000])


def _sigma_to_z_point(F: np.ndarray, z_rho: np.ndarray, z_target: float) -> float:
    """Single-point port of opendrift.readers.roppy.depth.multi_zslice for
    ONE target depth: F and z_rho are both 1D (N sigma layers, z_rho
    increasing with index -- deepest first); returns F linearly
    interpolated to z_target, clipped at the ends (same clip(0,1) on the
    weight multi_zslice itself uses -- extrapolation beyond the actual
    water column is not attempted, just holds the nearest real layer)."""
    N = len(z_rho)
    c = int(np.sum(z_rho < z_target))
    c = min(max(c, 1), N - 1)
    denom = z_rho[c] - z_rho[c - 1]
    a = 0.0 if denom == 0 else (z_target - z_rho[c - 1]) / denom
    a = min(max(a, 0.0), 1.0)
    return (1 - a) * F[c - 1] + a * F[c]


def _zlevels_bracket(z_target: float) -> tuple:
    """Index pair (i_above, i_below) into ZLEVELS bracketing z_target --
    ZLEVELS is sorted shallow-to-deep (0 down to -8000), so "above"
    (shallower, less negative) has the SMALLER index. Clipped at the
    domain's own shallow/deep ends, same spirit as multi_zslice's own
    clipping -- matches zi1/zi2's role in reader_ROMS_native.py's own
    get_variables (variables['z'] = self.zlevels[zi1:zi2])."""
    i_below = int(np.searchsorted(-ZLEVELS, -z_target))
    i_below = min(max(i_below, 1), len(ZLEVELS) - 1)
    return i_below - 1, i_below


# Guards every individual netCDF4/HDF5 C-level call this velocity-fetch
# code does -- grid file open (xarray-backed), his-file open (raw
# netCDF4), and every scalar variable read -- across ALL threads, each
# held only for the duration of that ONE call (see
# _velocity_file_cache_local's own comment for why fine-grained, not one
# lock around a whole multi-point/multi-file fetch). Confirmed as a
# real, reproducible segfault without this: the velocity-arrow feature
# reads from the main/GUI thread (once per UI frame) while the particle-
# inspector's "current speed/direction" panel reads from a background
# thread (fetch_norkyst_velocity_timeseries's own async wiring in
# alibi.py) -- both can end up inside netCDF4/HDF5 C code
# at the same instant (caught directly in a crash log: both threads'
# tracebacks sitting inside this module's netCDF4 calls at the moment of
# a "Fatal Python error: Segmentation fault"). netCDF4/HDF5 releases the
# GIL during I/O (otherwise two Python threads could never truly overlap
# here at all), and the underlying C library is not safe for concurrent
# access from multiple threads without external serialization --
# xarray's own backends have their own internal locking for files THEY
# open, but that's a different locking domain from this module's raw
# netCDF4.Dataset calls, so it didn't protect against the cross-thread
# collision either.
_NETCDF_LOCK = threading.Lock()

_VELOCITY_GRID_CACHE = [None]


def _norkyst_velocity_grid() -> dict:
    """Cached full native-grid arrays (lon_rho/lat_rho/mask_rho/mask_u/
    mask_v/angle/h, plus lon_u/lat_u/lon_v/lat_v -- the ACTUAL staggered
    u/v point locations, half a cell off from rho, needed for
    get_norkyst_grid_window's diagnostic dots, not just rho-indexed
    lookups) plus a cKDTree over rho-cell projected positions, for fast
    nearest-cell lookup in fetch_norkyst_velocity_at_points. Built once (a
    few seconds, dominated by the ~3.15M-point cKDTree construction over
    the FULL grid, not cropped -- selected particles for this feature can
    be anywhere in the domain, unlike the concentration-cell lookups
    elsewhere in this file which crop to --passing-bounds first) and reused for
    the rest of the viewer session.
    """
    if _VELOCITY_GRID_CACHE[0] is not None:
        return _VELOCITY_GRID_CACHE[0]
    from scipy.spatial import cKDTree
    with _NETCDF_LOCK, xr.open_dataset(_norkyst_grid_path()) as g:
        lon_rho = np.asarray(g["lon_rho"].values)
        lat_rho = np.asarray(g["lat_rho"].values)
        mask_rho = np.asarray(g["mask_rho"].values)
        mask_u = np.asarray(g["mask_u"].values)
        mask_v = np.asarray(g["mask_v"].values)
        lon_u = np.asarray(g["lon_u"].values)
        lat_u = np.asarray(g["lat_u"].values)
        lon_v = np.asarray(g["lon_v"].values)
        lat_v = np.asarray(g["lat_v"].values)
        angle = np.asarray(g["angle"].values)
        h = np.asarray(g["h"].values)
    from pyproj import Transformer
    transformer = Transformer.from_crs("EPSG:4326", NORKYST_PROJ4, always_xy=True)
    x, y = transformer.transform(lon_rho.ravel(), lat_rho.ravel())
    tree = cKDTree(np.column_stack([x, y]))
    out = {
        "lon_rho": lon_rho, "lat_rho": lat_rho, "mask_rho": mask_rho,
        "mask_u": mask_u, "mask_v": mask_v,
        "lon_u": lon_u, "lat_u": lat_u, "lon_v": lon_v, "lat_v": lat_v,
        "angle": angle, "h": h,
        "transformer": transformer, "tree": tree, "shape": lon_rho.shape,
    }
    _VELOCITY_GRID_CACHE[0] = out
    return out


def get_norkyst_grid_window(lon0: float, lat0: float, radius: int = 1) -> dict | None:
    """Diagnostic helper (NOT used by the actual advection/velocity-arrow
    path): given a point, finds its nearest native ROMS rho cell (j0,i0)
    and returns every rho/u/v GRID POINT whose rho cell falls in the
    (2*radius+1)^2 window around it -- the same window
    _neighbor_cell_flat_indices uses for the neighbour-velocity-arrow
    feature -- for a "show me exactly which grid points exist here"
    overlay. u/v point lon/lat are their OWN staggered locations (NOT
    the rho-cell center), since the whole point of this is to show how
    far u/v actually sit from the rho cells people read as "the cell".

    Returns None if lon0/lat0 is outside the grid. Returns a dict with
    three sub-dicts (rho/u/v), each {'lon','lat','mask','j','i'} as
    flat 1D arrays (one entry per grid point in the window). u's i runs
    one further each side than rho's (u(j,i) sits between rho(j,i) and
    rho(j,i+1)); v's j runs one further each side, same reasoning.
    """
    grid = _norkyst_velocity_grid()
    x0, y0 = grid["transformer"].transform(lon0, lat0)
    _, flat_idx = grid["tree"].query([x0, y0])
    ny, nx = grid["shape"]
    j0, i0 = np.unravel_index(flat_idx, grid["shape"])
    j0, i0 = int(j0), int(i0)

    def _window(lon_arr, lat_arr, mask_arr, j_lo, j_hi, i_lo, i_hi):
        js, iss = np.meshgrid(np.arange(j_lo, j_hi + 1), np.arange(i_lo, i_hi + 1), indexing="ij")
        js = js.ravel()
        iss = iss.ravel()
        keep = (js >= 0) & (js < lon_arr.shape[0]) & (iss >= 0) & (iss < lon_arr.shape[1])
        js, iss = js[keep], iss[keep]
        return {
            "lon": lon_arr[js, iss], "lat": lat_arr[js, iss],
            "mask": mask_arr[js, iss], "j": js, "i": iss,
        }

    rho = _window(grid["lon_rho"], grid["lat_rho"], grid["mask_rho"],
                   j0 - radius, j0 + radius, i0 - radius, i0 + radius)
    u = _window(grid["lon_u"], grid["lat_u"], grid["mask_u"],
                j0 - radius, j0 + radius, i0 - radius - 1, i0 + radius)
    v = _window(grid["lon_v"], grid["lat_v"], grid["mask_v"],
                j0 - radius - 1, j0 + radius, i0 - radius, i0 + radius)
    return {"rho": rho, "u": u, "v": v, "j0": j0, "i0": i0}


# (path, netCDF4.Dataset) of the last-opened his-file, kept OPEN across
# calls (not reopened/closed every call like the original version) -- see
# fetch_norkyst_velocity_at_points' own docstring for why: this runs
# every UI frame now (while a single particle is selected), and
# reopening + re-parsing the file header on every call was real,
# measurable overhead a user reported as "slow and unresponsive." A user
# scrubbing/playing within one simulation's active day mostly keeps
# hitting the SAME file across many consecutive frames.
#
# Raw netCDF4, not xarray, deliberately -- confirmed directly (timed 5
# scalar .isel(...).values reads vs. 5 scalar netCDF4 variable[...]
# reads on the same file): xarray's per-call lazy-indexing wrapper
# overhead is ~57ms/call, netCDF4's direct variable indexing ~1.6ms/call
# -- a ~34x difference that matters a lot at "once per UI frame."
#
# threading.local(), not a plain module-level cache slot -- confirmed as
# a real, reproducible segfault otherwise: a SHARED cache lets one
# thread close a Dataset another thread is mid-read on (the main/GUI
# thread's per-frame arrow fetch and the inspector's background
# timeseries fetch run concurrently and routinely touch different
# files), and even a lock around open/close alone doesn't fully close
# that window -- a thread can still be handed a reference that gets
# closed out from under it by the time it actually reads from it. Each
# thread keeping its OWN handle (even to the same file, redundantly)
# sidesteps that class of race entirely: a thread only ever closes a
# handle IT opened, never one another thread might still be using.
# _NETCDF_LOCK (below) still guards the actual C-level open/read calls
# themselves (HDF5 isn't safe for literally concurrent entry from
# multiple threads even to logically-unrelated handles), but since each
# thread's own cache check-then-use needs no cross-thread coordination,
# that lock only ever needs to be held for ONE open or ONE scalar read
# at a time -- never for a whole multi-point/multi-file fetch, which
# would otherwise make the main thread's arrow fetch block for as long
# as a slow background timeseries fetch takes.
_velocity_file_cache_local = threading.local()


def _open_norkyst_his_cached(path: str):
    cached = getattr(_velocity_file_cache_local, "entry", None)
    if cached is not None and cached[0] == path:
        return cached[1]
    import netCDF4
    if cached is not None:
        with _NETCDF_LOCK:
            cached[1].close()
    with _NETCDF_LOCK:
        ds = netCDF4.Dataset(path)
    _velocity_file_cache_local.entry = (path, ds)
    return ds


def _velocity_at_point(grid, ds, t_idx, j, i, z_target):
    """One (open his-Dataset, time index, native-grid j/i, target depth)
    -> (u_east, v_north) m/s, or (nan, nan) -- the de-staggered, rotated
    single-point lookup shared by both fetch_norkyst_velocity_at_points
    (many spatial points, one timestamp) and
    fetch_norkyst_velocity_timeseries (one spatial point, many
    timestamps). See fetch_norkyst_velocity_at_points' own docstring for
    the full rationale (de-staggering/rotation convention, why every read
    here is scalar-indexed rather than a whole-array load).

    Vertical: CONFIRMED this used to pick a single nearest sigma layer --
    a real, sometimes large (even sign-flipping) discrepancy from what
    OpenDrift's own reader actually used, since the real reader instead
    regrids each sigma profile onto the fixed ZLEVELS grid and THEN
    linearly interpolates to the exact target z (see ZLEVELS/
    _sigma_to_z_point/_zlevels_bracket above). This now replicates that
    same two-step pipeline, at each of u's two de-stagger sides (and v's)
    independently, THEN destagger-averages at each of the two bracketing
    ZLEVELS, THEN does the final zlevels->target-z interpolation --
    exactly mirroring reader_ROMS_native.py's own order of operations
    (sigma->zlevels regrid happens before de-staggering there too, see
    _destagger_velocity_component's own multi_zslice call).
    """
    if grid["mask_rho"][j, i] == 0:
        return np.nan, np.nan
    ny, nx = grid["shape"]
    iz_above, iz_below = _zlevels_bracket(z_target)
    z_above, z_below = ZLEVELS[iz_above], ZLEVELS[iz_below]

    # Every ds.variables[...] read below is under _NETCDF_LOCK -- see that
    # lock's own module-level comment and _open_norkyst_his_cached's
    # docstring for why: HDF5 isn't safe for literally concurrent entry
    # from multiple threads, confirmed as a real, reproducible segfault
    # without this (the main/GUI thread's per-frame arrow fetch and the
    # inspector's background timeseries fetch can both land inside
    # netCDF4/HDF5 C code at the same instant). Held only for this one
    # point's handful of reads, not any longer -- see
    # _velocity_file_cache_local's own comment for why that matters (a
    # coarser lock would make the main thread's arrow fetch block for as
    # long as a slow background fetch takes).
    with _NETCDF_LOCK:
        Cs_r = np.asarray(ds.variables["Cs_r"][:])
        hc = float(np.asarray(ds.variables["hc"][:]))
        Vtransform = int(np.asarray(ds.variables["Vtransform"][:]))
        Vstretching = int(np.asarray(ds.variables["Vstretching"][:]))

        def zlevel_values(varname, jj, ii):
            """Full sigma profile at (jj,ii), regridded to [z_above, z_below]
            -- one read of the whole sigma column, not per-layer scalars."""
            zeta_pt = float(ds.variables["zeta"][t_idx, jj, ii])
            z_rho = _sdepth_point(grid["h"][jj, ii], zeta_pt, hc, Cs_r, Vtransform, Vstretching)
            profile = np.asarray(ds.variables[varname][t_idx, :, jj, ii])
            return (_sigma_to_z_point(profile, z_rho, z_above),
                    _sigma_to_z_point(profile, z_rho, z_below))

        # u(j,i-1)/u(j,i) = west/east faces of rho(j,i); average the valid
        # (water-side) one(s) -- see this module's own
        # rank_particles_for_cell docstring for the same de-staggering
        # convention, verified geometrically against this grid's own
        # lon_u/lon_rho arrays. Regrid-to-zlevels happens PER SIDE before
        # averaging, matching _destagger_velocity_component's own order.
        u_above_vals, u_below_vals = [], []
        if i - 1 >= 0 and grid["mask_u"][j, i-1] == 1:
            a, b = zlevel_values("u", j, i - 1)
            u_above_vals.append(a); u_below_vals.append(b)
        if i < nx - 1 and grid["mask_u"][j, i] == 1:
            a, b = zlevel_values("u", j, i)
            u_above_vals.append(a); u_below_vals.append(b)
        if not u_above_vals:
            return np.nan, np.nan

        v_above_vals, v_below_vals = [], []
        if j - 1 >= 0 and grid["mask_v"][j-1, i] == 1:
            a, b = zlevel_values("v", j - 1, i)
            v_above_vals.append(a); v_below_vals.append(b)
        if j < ny - 1 and grid["mask_v"][j, i] == 1:
            a, b = zlevel_values("v", j, i)
            v_above_vals.append(a); v_below_vals.append(b)
        if not v_above_vals:
            return np.nan, np.nan

    u_above, u_below = float(np.mean(u_above_vals)), float(np.mean(u_below_vals))
    v_above, v_below = float(np.mean(v_above_vals)), float(np.mean(v_below_vals))
    # Final zlevels -> exact target z, same weight convention as
    # roppy.depth.Linear1DInterpolator (and _sigma_to_z_point above).
    denom = z_below - z_above
    w_below = 0.0 if denom == 0 else min(max((z_target - z_above) / denom, 0.0), 1.0)
    u_grid = (1 - w_below) * u_above + w_below * u_below
    v_grid = (1 - w_below) * v_above + w_below * v_below

    rad = grid["angle"][j, i]
    u_east = u_grid * np.cos(rad) - v_grid * np.sin(rad)
    v_north = u_grid * np.sin(rad) + v_grid * np.cos(rad)
    return u_east, v_north


def fetch_norkyst_velocity_at_points(lon, lat, z, t, daily=None):
    """Fast, direct-from-Norkyst-source-file fetch of de-staggered,
    rotated (true east/north, m/s) ocean current velocity at a handful of
    (lon, lat, z) points, all at ONE timestamp -- the fallback data
    source for the "particle velocity arrows" feature (see
    alibi.py) when x_sea_water_velocity/y_sea_water_velocity
    aren't already present in the loaded output NetCDF (the preferred,
    exact source when available -- see skip_2023.py's
    EXPORT_VARS_REBALANCE).

    NOT a reproduction of exactly what OpenDrift's own reader fetched
    that step -- this is a deliberately simplified, NEAREST-sigma-layer
    lookup (no vertical z-interpolation/multi_zslice), meant for a
    responsive, per-frame visualization aid, not for recovering the
    precise value actually used for advection. If you need the exact
    value, save x_sea_water_velocity/y_sea_water_velocity in the run
    itself rather than relying on this.

    De-staggering/rotation convention: see _velocity_at_point above
    (duplicated from reader_ROMS_native.py's own fix, not imported, for
    the same opendrift-free dependency reason as _sdepth_point).

    Every per-point value is read via a fully-SCALAR-indexed netCDF4
    variable access (one integer per dimension, never an array) --
    confirmed this is what keeps each read a true single-element disk
    hyperslab, not a whole-domain load. This function used to call
    .values on the WHOLE zeta/u/v field at this timestep (hundreds of
    MB) on every call, every UI frame while a particle was selected --
    the actual root cause of a real "slow and unresponsive" report this
    fixed. Since the only caller (the velocity-arrow feature) now only
    ever selects ONE particle at a time, this isn't vectorized across
    points -- not worth the added complexity for what's almost always a
    single point.

    Returns (u_east, v_north), m/s, one value per input point -- NaN
    where the his-file/cell/sigma lookup fails for that point (e.g. a
    masked/land cell, or no locally-mirrored Norkyst file covering `t`).
    """
    lon = np.atleast_1d(np.asarray(lon, dtype=float))
    lat = np.atleast_1d(np.asarray(lat, dtype=float))
    z = np.atleast_1d(np.asarray(z, dtype=float))
    n = len(lon)
    u_out = np.full(n, np.nan)
    v_out = np.full(n, np.nan)

    grid = _norkyst_velocity_grid()
    x, y = grid["transformer"].transform(lon, lat)
    _, flat_idx = grid["tree"].query(np.column_stack([x, y]))
    jj, ii = np.unravel_index(flat_idx, grid["shape"])
    if NORKYST_VELOCITY_URL:
        return _thredds_velocity_points(jj, ii, z, t)

    his_path, t_idx = _norkyst_file_for_time(t, daily)
    if his_path is None:
        return u_out, v_out

    ds = _open_norkyst_his_cached(his_path)
    for k in range(n):
        u_out[k], v_out[k] = _velocity_at_point(grid, ds, t_idx, int(jj[k]), int(ii[k]), z[k])

    return u_out, v_out


def fetch_norkyst_velocity_timeseries(lon, lat, z, times):
    """Same de-staggered/rotated (true east/north, m/s) velocity as
    fetch_norkyst_velocity_at_points, but the opposite shape: ONE
    particle's full timeseries (one value per (lon[k], lat[k], z[k],
    times[k]) tuple, each potentially a DIFFERENT timestamp) rather than
    many spatial points at a single shared timestamp -- for the
    "particle inspector: current speed/direction" panel (see
    alibi.py), when x_sea_water_velocity/y_sea_water_velocity
    aren't already in the loaded output file.

    Meant to be run off the GUI thread (see alibi.py's own
    background-thread + poll-timer wiring for this) -- unlike the single-
    timestamp arrow lookup, a particle's full active lifetime can span
    many different Norkyst his-files (one per calendar day), each
    requiring its own file resolution/open, which can add up to a real,
    human-noticeable delay for a long-lived particle (e.g. a 92-day run
    at 6h output: up to ~92 file opens for one particle's full history).

    Deliberately does NOT use the shared _open_norkyst_his_cached single-
    slot cache (unlike fetch_norkyst_velocity_at_points) -- confirmed via
    a real crash log that repeatedly closing one file and immediately
    opening the next, many times in a row (one particle's full
    chronological history almost never revisits an earlier file, so the
    single-slot cache gave zero hit rate here anyway, just churn), is a
    real source of native crashes (HDF5's own open/close handling has
    known rough edges under exactly this kind of tight churn -- distinct
    from the earlier, already-fixed cross-thread collision: this crash's
    own traceback showed only ONE thread active inside netCDF4 code at
    the fault, not two). Instead, every file this call ends up touching
    is opened once and kept open for the WHOLE call (bounded by how many
    distinct days one particle's lifetime spans -- at most a few dozen
    even for a 92-day run, an acceptable number of simultaneously-open
    file descriptors), closed all at once in a finally block. Each
    individual open/read is still funneled through _NETCDF_LOCK (see its
    own module-level comment) for thread-safety against the arrow
    feature's own concurrent main-thread reads.

    Returns (u_east, v_north), m/s, same length/order as the inputs --
    NaN wherever the lookup fails for that timestep (masked/land cell,
    or no locally-mirrored file covering that particular timestamp).
    """
    lon = np.atleast_1d(np.asarray(lon, dtype=float))
    lat = np.atleast_1d(np.asarray(lat, dtype=float))
    z = np.atleast_1d(np.asarray(z, dtype=float))
    times = np.atleast_1d(np.asarray(times))
    n = len(lon)
    u_out = np.full(n, np.nan)
    v_out = np.full(n, np.nan)
    if n == 0:
        return u_out, v_out

    grid = _norkyst_velocity_grid()
    x, y = grid["transformer"].transform(lon, lat)
    _, flat_idx = grid["tree"].query(np.column_stack([x, y]))
    jj, ii = np.unravel_index(flat_idx, grid["shape"])
    if NORKYST_VELOCITY_URL:
        for k in range(n):
            u_out[k:k + 1], v_out[k:k + 1] = _thredds_velocity_points(jj[k:k + 1], ii[k:k + 1], z[k:k + 1], times[k])
        return u_out, v_out

    import netCDF4
    open_files = {}  # path -> netCDF4.Dataset, all kept open until the end
    try:
        for k in range(n):
            his_path, t_idx = _norkyst_file_for_time(times[k])
            if his_path is None:
                continue
            ds = open_files.get(his_path)
            if ds is None:
                with _NETCDF_LOCK:
                    ds = netCDF4.Dataset(his_path)
                open_files[his_path] = ds
            u_out[k], v_out[k] = _velocity_at_point(grid, ds, t_idx, int(jj[k]), int(ii[k]), z[k])
    finally:
        with _NETCDF_LOCK:
            for ds in open_files.values():
                ds.close()

    return u_out, v_out


_TOPAZ5_FILES: dict = {}  # path or url -> (netCDF4.Dataset, times as datetime64[s])


def _topaz5_velocity_source(t):
    """(netCDF4.Dataset, time index) of TOPAZ5 velocities at the record nearest to t: the daily file in
    TOPAZ5_DAILY_DIR, else thredds.topaz5; (None, None) when neither has it"""
    import netCDF4
    day = np.datetime64(t, "D")
    candidates = []
    if TOPAZ5_DAILY_DIR:
        candidates = [os.path.join(TOPAZ5_DAILY_DIR, f"topaz5_phy_{d}.nc") for d in (day, day - 1, day + 1)]
        candidates = [c for c in candidates if os.path.exists(c)]
    if not candidates and TOPAZ5_URL:
        candidates = [TOPAZ5_URL]
    best = (None, None, None)
    for source in candidates:
        if source not in _TOPAZ5_FILES:
            with _NETCDF_LOCK:
                d = netCDF4.Dataset(source)
                tv = d.variables["time"]
                times = np.asarray(netCDF4.num2date(tv[:], tv.units, only_use_cftime_datetimes=False,
                                                    only_use_python_datetimes=True), dtype="datetime64[s]")
            _TOPAZ5_FILES[source] = (d, times)
        d, times = _TOPAZ5_FILES[source]
        k = int(np.argmin(np.abs(times - np.datetime64(t, "s"))))
        gap = abs(times[k] - np.datetime64(t, "s"))
        if gap <= np.timedelta64(1, "D") and (best[2] is None or gap < best[2]):
            best = (d, k, gap)
    return best[:2]


def fetch_topaz5_neighbour_velocities(lon0, lat0, z, t, radius=1):
    """TOPAZ5 velocities (east/north, m/s) at the (2*radius+1)^2 TOPAZ cells around (lon0, lat0), at
    depth z and the daily record nearest to t: nearest cell, linear in depth, rotated from TOPAZ's grid
    axes as OpenDrift does. Returns (lon, lat, u_east, v_north) arrays, or None without data. Daily
    means without the tides skip adds (-topaz_tides)."""
    from pyproj import Transformer
    d, k = _topaz5_velocity_source(t)
    if d is None:
        return None
    with _NETCDF_LOCK:
        x = np.asarray(d.variables["x"][:], dtype=float) * 1e5
        y = np.asarray(d.variables["y"][:], dtype=float) * 1e5
        depths = np.asarray(d.variables["depth"][:], dtype=float)
    transformer = Transformer.from_crs("EPSG:4326", TOPAZ5_PROJ4, always_xy=True)
    x0, y0 = transformer.transform(lon0, lat0)
    ix, iy = int(np.argmin(np.abs(x - x0))), int(np.argmin(np.abs(y - y0)))
    i0, i1 = max(ix - radius, 0), min(ix + radius + 1, len(x))
    j0, j1 = max(iy - radius, 0), min(iy + radius + 1, len(y))
    with _NETCDF_LOCK:
        u = d.variables["vxo"][k, :, j0:j1, i0:i1]
        v = d.variables["vyo"][k, :, j0:j1, i0:i1]
    xx, yy = np.meshgrid(x[i0:i1], y[j0:j1])
    lon, lat = transformer.transform(xx.ravel(), yy.ravel(), direction="INVERSE")
    u_grid = np.array([_z_interp(depths, u[:, j, i], z) for j in range(j1 - j0) for i in range(i1 - i0)])
    v_grid = np.array([_z_interp(depths, v[:, j, i], z) for j in range(j1 - j0) for i in range(i1 - i0)])
    # the grid x axis turned from east: the direction a small step east takes in projected x/y
    xe, ye = transformer.transform(np.asarray(lon) + 0.01, np.asarray(lat))
    angle = np.arctan2(ye - yy.ravel(), xe - xx.ravel())
    u_east = u_grid * np.cos(angle) + v_grid * np.sin(angle)
    v_north = -u_grid * np.sin(angle) + v_grid * np.cos(angle)
    return np.asarray(lon), np.asarray(lat), u_east, v_north


def local_tmp_copy(path: Path, *, skip_copy: bool = False, tmp_dir: Path = None) -> Path:
    """Copy path to a local tmp dir once, so later interactive reads are local; the copy is
    deleted when the viewer exits. skip_copy=True: path itself."""
    import atexit
    path = Path(path)
    if skip_copy:
        return path
    if tmp_dir:
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    dest_dir = Path(tempfile.mkdtemp(prefix="odv_", dir=tmp_dir))
    atexit.register(shutil.rmtree, dest_dir, ignore_errors=True)
    dest = dest_dir / path.name
    size_mb = path.stat().st_size / 1e6
    print(f"Copying {path} -> {dest} ({size_mb:.0f} MB)...", flush=True)
    t0 = time.time()
    shutil.copy2(path, dest)
    print(f"  done in {time.time() - t0:.1f}s", flush=True)
    return dest
