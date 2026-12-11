"""Precompute the viewer's period concentration maps (the .conc_cache_mesh_*.npz cache next to the
input, with its .npy stacks) on a server, in parallel, reading the output file a block of output
times at a time. The viewer started on the same file with the same options then loads them.

  python conc_stack.py concatenated.nc --mode monthly --grid norkyst --edge-crop-cells 2 \
      --cell-assign native-index --workers 36 --config site.toml

Made for the whole file; the viewer also uses it with --start/--end (the periods of that window)
and --output-step/--every and the same --weights, not with --passing-bounds or a particle filter. Grids
norkyst/topaz5/havtrykk, and the default gshhg coastline.
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import xarray as xr
from numpy.lib.format import open_memmap

import viewer_io

PERIOD_MODES = ("hourly", "2-hourly", "3-hourly", "6-hourly", "12-hourly", "daily", "weekly", "monthly")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("input")
p.add_argument("--mode", choices=PERIOD_MODES, default="monthly")
p.add_argument("--grid", choices=("norkyst", "topaz5", "havtrykk"), default="norkyst")
p.add_argument("--zlevels", type=float, nargs="+", default=[-50.0])
p.add_argument("--surface-only", action=argparse.BooleanOptionalAction, default=True)
p.add_argument("--edge-crop-cells", type=int, default=0)
p.add_argument("--cell-assign", choices=("kdtree", "native-index"), default="kdtree")
p.add_argument("--conc-res-km", type=float, default=None)
p.add_argument("--grid-file", default=None)
p.add_argument("--products", nargs="+", default=None,
               help="also these fields, in the same pass (own cache): water_top<N> water_bottom<N> (m), "
                    "water_column, sediment_area (ug/m2), water_3d (layers at --z-edges)")
p.add_argument("--z-edges", type=float, nargs="+", default=list(viewer_io.DEFAULT_Z_EDGES),
               help="water_3d layer edges, m, positive down")
p.add_argument("--min-depth", type=float, default=None,
               help="products: use at least this seafloor depth (m) for the water volume")
p.add_argument("--weights", default=None,
               help="per-particle factor on the mass: .npy or text file, one value per trajectory (as alibi.py's)")
p.add_argument("--workers", type=int, default=8)
p.add_argument("--config", default=None)
args = p.parse_args()
viewer_io.apply_config(args.config)

# as alibi.py's cache_params, so the viewer finds the result
params = {
    "mode": args.mode, "zlevels": args.zlevels, "surface_only": args.surface_only, "bounds": None,
    "edge_crop_cells": args.edge_crop_cells, "grid": args.grid, "cell_assign": args.cell_assign,
    "cache_format": viewer_io.MESH_CACHE_FORMAT_VERSION, "res_km": args.conc_res_km,
    "grid_file": args.grid_file,
    "weights": (os.path.realpath(args.weights), os.stat(args.weights).st_mtime) if args.weights else None,
}
plain_cache_path = viewer_io.concentration_cache_path(args.input, "mesh", params)
if args.products:
    for name in args.products:
        viewer_io.parse_product(name)
    params.update(products=args.products, z_edges=args.z_edges, min_depth=args.min_depth)
cache_path = viewer_io.concentration_cache_path(args.input, "mesh", params)
res_m = args.conc_res_km * 1000 if args.conc_res_km else None


class Columns:
    """ds[var] as the viewer loads it (PerFrameParticles), for output times c_lo:c_hi, read in
    blocks of whole time chunks when sliced [:, a:b]"""

    def __init__(self, var, c_lo, c_hi, n_traj, t_chunk):
        self.var, self.c_lo, self.t_chunk = var, c_lo, t_chunk
        self.shape = (n_traj, c_hi - c_lo)
        self.window = (0, 0, None)

    def __getitem__(self, key):
        rows, cols = key
        a, b, _ = cols.indices(self.shape[1])
        a, b = a + self.c_lo, b + self.c_lo
        w0, w1, block = self.window
        if not (w0 <= a and b <= w1):
            w0 = a // self.t_chunk * self.t_chunk
            w1 = min(-(-b // self.t_chunk) * self.t_chunk, N_TIME)
            block = read(self.var, w0, w1)
            self.window = (w0, w1, block)
        return block[rows, a - w0:b - w0]


_DS = [None, None]
WEIGHTS = None
if args.weights:
    WEIGHTS = np.load(args.weights) if args.weights.endswith(".npy") else np.loadtxt(args.weights)


def dataset():
    if _DS[0] != os.getpid():
        _DS[:] = [os.getpid(), xr.open_dataset(args.input)]
    return _DS[1]


def read(var, w0, w1):
    ds = dataset()
    if var == "mass":
        weight_var, factor, _ = viewer_io.particle_weight(ds)
        values = ds[weight_var][:, w0:w1].values
        values = values if factor == 1.0 else values * factor
        return values if WEIGHTS is None else values * WEIGHTS[:, None]
    if ds[var].dims == ("trajectory",):
        return np.broadcast_to(ds[var].values.astype(np.float32)[:, None], (ds.sizes["trajectory"], w1 - w0))
    return ds[var][:, w0:w1].values


def build(task):
    p_lo, p_hi, z_limits = task
    c_lo, c_hi = int(col_start[p_lo]), int(col_start[p_hi])
    cols = {v: Columns(v, c_lo, c_hi, N_TRAJ, T_CHUNK) for v in ("lon", "lat", "z", "mass", "specie")}
    stats, products_out = {}, {}
    t0 = time.time()
    out = viewer_io.build_concentration_mesh_stack(
        cols["lon"], cols["lat"], cols["z"], cols["mass"], cols["specie"], times[c_lo:c_hi], names,
        period=args.mode, zlevels=args.zlevels, surface_only=args.surface_only,
        edge_crop_cells=args.edge_crop_cells, grid=args.grid, cell_assign=args.cell_assign, res_m=res_m,
        source=args.grid_file, stats=stats, t_edges=t_edges[p_lo:p_hi + 1], z_limits=z_limits,
        products=args.products, z_edges_3d=args.z_edges, min_depth=args.min_depth, products_out=products_out)
    for k, values in [*zip(("water", "sediment", "total"), out[2:5]), *products_out.items()]:
        stack = np.load(paths[k] + ".tmp", mmap_mode="r+")
        stack[p_lo:p_hi] = values
        stack.flush()
    return p_lo, p_hi, stats, time.time() - t0


if __name__ == "__main__":
    t_start = time.time()
    if args.grid in ("topaz5", "havtrykk"):
        viewer_io._import_conc_map_havtrykk()
    ds = dataset()
    if viewer_io.particle_weight(ds)[0] is None:
        raise SystemExit("no mass variable in the file")
    names = viewer_io.species_names(ds)
    times = ds["time"].values
    N_TRAJ, N_TIME = ds.sizes["trajectory"], ds.sizes["time"]
    if WEIGHTS is not None and WEIGHTS.shape != (N_TRAJ,):
        raise SystemExit(f"--weights: {WEIGHTS.shape} values, the file has {N_TRAJ} particles")
    T_CHUNK = (ds["lon"].encoding.get("chunksizes") or (None, 64))[1]
    t_edges = viewer_io.period_edges(times, viewer_io.PERIOD_FREQ[args.mode])
    n_t = len(t_edges) - 1
    t_edges_ns = t_edges.values.astype("datetime64[ns]").astype(np.int64)
    col_period = np.clip(np.searchsorted(t_edges_ns, times.astype("datetime64[ns]").astype(np.int64),
                                         side="right") - 1, 0, n_t - 1)
    col_start = np.searchsorted(col_period, np.arange(n_t + 1), side="left")
    _DS[:] = [None, None]
    ds.close()   # each process opens its own

    lon_all = Columns("lon", 0, N_TIME, N_TRAJ, T_CHUNK)
    geo, _ = viewer_io.stack_mesh_geometry(lon_all, lon_all, edge_crop_cells=args.edge_crop_cells,
                                           grid=args.grid, res_m=res_m, source=args.grid_file)
    if args.cell_assign == "native-index" and args.grid == "norkyst":
        viewer_io._fit_full_native_index_interpolator()   # once, shared by the workers
    paths = viewer_io.stack_paths(cache_path)
    for k in paths:
        open_memmap(paths[k] + ".tmp", mode="w+", dtype=np.float32, shape=(n_t, geo["n_quads"]))
    for name, path in viewer_io.product_paths(cache_path, args.products or []).items():
        layers = (len(args.z_edges) - 1,) if name == "water_3d" else ()
        open_memmap(path + ".tmp", mode="w+", dtype=np.float32, shape=(n_t, *layers, geo["n_quads"]))
        paths[name] = path
    print(f"{N_TRAJ} particles x {N_TIME} output times, {n_t} {args.mode} periods, {geo['n_quads']} cells, "
          f"{args.workers} workers -> {cache_path}", flush=True)

    # contiguous period ranges of about equal output times, a few per worker
    if n_t <= 3 * args.workers:
        cuts = np.arange(n_t + 1)
    else:
        cuts = np.searchsorted(col_start, np.linspace(0, N_TIME, 3 * args.workers + 1), side="left")
        cuts = np.unique(np.clip(np.concatenate([[0], cuts, [n_t]]), 0, n_t))
    tasks = [(int(a), int(b), None) for a, b in zip(cuts[:-1], cuts[1:])]

    results = {}
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, (p_lo, p_hi, stats, dt) in enumerate(pool.imap_unordered(build, tasks), 1):
            results[(p_lo, p_hi)] = stats
            print(f"  periods {p_lo}-{p_hi - 1} done in {dt:.0f} s ({i}/{len(tasks)}, "
                  f"{time.time() - t_start:.0f} s)", flush=True)
        # the surface band's top (and the seafloor where the grid has none) are those of all the
        # particles: redo the parts that saw others
        z_limits = (max(s["z_top"] for s in results.values()),
                    min(s.get("z_deep", 0.0) for s in results.values()))
        redo = [(a, b, z_limits) for (a, b), s in results.items()
                if s["z_top"] != z_limits[0] or s.get("z_deep", z_limits[1]) != z_limits[1]]
        if redo:
            print(f"redoing {len(redo)} parts with z_top={z_limits[0]}, z_deep={z_limits[1]}", flush=True)
            for p_lo, p_hi, stats, dt in pool.imap_unordered(build, redo):
                results[(p_lo, p_hi)] = stats

    for k in paths:
        os.replace(paths[k] + ".tmp", paths[k])
    maxima = {f"{k}_max": np.float64(max(s[f"{k}_max"] for s in results.values()))
              for k in ("water", "sediment", "total")}
    period_centers = (t_edges[:-1] + (t_edges[1:] - t_edges[:-1]) / 2).values
    for path in dict.fromkeys([cache_path, plain_cache_path]):
        if path != cache_path:  # the water/sediment/total stacks also where the viewer looks for them
            for k, plain in viewer_io.stack_paths(path).items():
                if os.path.exists(plain):
                    os.remove(plain)
                os.link(paths[k], plain)
        viewer_io.save_concentration_cache(
            path, vertices=geo["vertices"], faces=geo["faces"], sea_mask=geo["sea_mask"],
            edge_cropped=geo["edge_cropped"], period_centers=period_centers, t_edges=t_edges.values,
            stacks_on_disk=True, **maxima)
    print(f"done in {time.time() - t_start:.0f} s: {cache_path}", flush=True)
