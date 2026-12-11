"""Concentration at one output time (default the last) instead of a period mean, e.g. the sediment
accumulated at the end of a run, as CF NetCDF next to the input: sediment (μg/kg d.w.) and the
--products of conc_stack.py (default sediment_area, μg/m2). Reads only that output time, or with
--bed-window the days before it: a particle in the water at that time but on the bed some time in the
window counts as sediment where it was last on the bed (resuspended at the end, it would settle again).

  python conc_snapshot.py concatenated.nc --grid norkyst --edge-crop-cells 2 --cell-assign native-index \
      --config site.toml [--time 2024-01-01T00]
"""
import argparse
import os
import time

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

import viewer_io

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("input")
p.add_argument("--time", default=None, help="an output time of the file (default: the last)")
p.add_argument("--grid", choices=("norkyst", "topaz5", "havtrykk"), default="norkyst")
p.add_argument("--edge-crop-cells", type=int, default=0)
p.add_argument("--cell-assign", choices=("kdtree", "native-index"), default="kdtree")
p.add_argument("--conc-res-km", type=float, default=None)
p.add_argument("--grid-file", default=None)
p.add_argument("--config", default=None)
p.add_argument("--bed-window", type=float, default=None,
               help="days: count particles resuspended within this window at their last bed position")
p.add_argument("--block", type=int, default=65536, help="trajectories per read with --bed-window")
p.add_argument("--main", action=argparse.BooleanOptionalAction, default=True,
               help="also sediment (μg/kg d.w.)")
p.add_argument("--products", nargs="+", default=["sediment_area"], help="as conc_stack.py --products")
p.add_argument("--z-edges", type=float, nargs="+", default=list(viewer_io.DEFAULT_Z_EDGES))
p.add_argument("--min-depth", type=float, default=None)
p.add_argument("--weights", default=None,
               help="per-particle factor on the mass: .npy or text file, one value per trajectory (as alibi.py's)")
p.add_argument("--prefix", default="", help="before the output file names, e.g. tpah_ for weighted maps")
p.add_argument("-o", "--out-dir", default=None, help="default: next to the input")
args = p.parse_args()
viewer_io.apply_config(args.config)
for name in args.products:
    viewer_io.parse_product(name)
if args.grid in ("topaz5", "havtrykk"):
    viewer_io._import_conc_map_havtrykk()

t0 = time.time()
ds = xr.open_dataset(args.input)
times = ds["time"].values
k = len(times) - 1 if args.time is None else int(np.searchsorted(times, np.datetime64(args.time, "ns")))
if k >= len(times) or (args.time is not None and times[k] != np.datetime64(args.time, "ns")):
    raise SystemExit(f"{args.time} is not an output time of {args.input}")
when = pd.Timestamp(times[k])


def column(var):
    if ds[var].dims == ("trajectory",):
        return ds[var].values[:, None]
    return ds[var][:, k:k + 1].values


weight_var, factor, _ = viewer_io.particle_weight(ds)
mass = column(weight_var) * factor
if args.weights:
    weights = np.load(args.weights) if args.weights.endswith(".npy") else np.loadtxt(args.weights)
    if weights.shape != (len(mass),):
        raise SystemExit(f"--weights: {weights.shape} values, the file has {len(mass)} particles")
    mass = mass * weights[:, None]
lon, lat, z, specie = (column(v) for v in ("lon", "lat", "z", "specie"))
print(f"{when}: {np.count_nonzero(np.isfinite(lon))} particles read in {time.time() - t0:.0f} s", flush=True)
names = viewer_io.species_names(ds)
if args.bed_window:
    is_sediment = np.array([n.lower().startswith("sed") for n in names])
    k0 = int(np.searchsorted(times, times[k] - np.timedelta64(int(args.bed_window * 86400), "s")))
    moved, moved_mass = 0, 0.0
    for r0 in range(0, len(lon), args.block):
        r1 = min(r0 + args.block, len(lon))
        win = {v: ds[v][r0:r1, k0:k + 1].values if ds[v].dims != ("trajectory",) else
               np.repeat(ds[v].values[r0:r1, None], k + 1 - k0, axis=1) for v in ("lon", "lat", "z", "specie")}
        sp = win["specie"]
        on_bed = np.isfinite(sp) & is_sediment[np.clip(np.nan_to_num(sp), 0, len(names) - 1).astype(int)]
        # in the water now (still active), on the bed before: back to the last time on the bed
        pick = ~on_bed[:, -1] & on_bed.any(axis=1) & np.isfinite(mass[r0:r1, 0])
        last = on_bed.shape[1] - 1 - np.argmax(on_bed[:, ::-1], axis=1)
        rows = np.nonzero(pick)[0]
        for v, arr in (("lon", lon), ("lat", lat), ("z", z), ("specie", specie)):
            arr[r0 + rows, 0] = win[v][rows, last[rows]]
        moved += len(rows)
        moved_mass += float(mass[r0 + rows, 0].sum())
    print(f"--bed-window {args.bed_window:g} d (from {pd.Timestamp(times[k0])}): {moved} particles in the water "
          f"at {when} counted at their last bed position, {moved_mass:.4g} of their mass "
          f"({time.time() - t0:.0f} s)", flush=True)

res_m = args.conc_res_km * 1000 if args.conc_res_km else None
t_edges = np.array([times[k], times[k] + np.timedelta64(1, "s")], dtype="datetime64[ns]")
products = {}
out = viewer_io.build_concentration_mesh_stack(
    lon, lat, z, mass, specie, times[k:k + 1], names, period="hourly", zlevels=[-50.0],
    surface_only=True, edge_crop_cells=args.edge_crop_cells, grid=args.grid, cell_assign=args.cell_assign,
    res_m=res_m, source=args.grid_file, t_edges=pd.DatetimeIndex(t_edges),
    products=args.products, z_edges_3d=args.z_edges, min_depth=args.min_depth, products_out=products)
geo = viewer_io.build_concentration_mesh_geometry(None, 0.0, edge_crop_cells=args.edge_crop_cells, grid=args.grid,
                                                  res_m=res_m, source=args.grid_file)
out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.input))
attrs = {"source": args.input, "grid": args.grid, "time": str(when), "cell_assign": args.cell_assign,
         **({"bed_window_days": args.bed_window,
             "resuspended": "particles in the water at this time but on the bed within bed_window_days before "
                            "it are counted as sediment at their last bed position"} if args.bed_window else {}),
         "edge_crop_cells": args.edge_crop_cells,
         **({"weights": os.path.realpath(args.weights)} if args.weights else {}),
         "history": time.strftime("%Y-%m-%d %H:%M") + " conc_snapshot.py"}
fields = [("sediment", out[3], "μg/kg d.w.", "sediment concentration",
           {"depth": f"sediment species at any depth, in the top {viewer_io.SED_MIXING_DEPTH_M:g} m of sediment "
                     f"(porosity {viewer_io.SED_POROSITY:g}, density {viewer_io.SED_DENSITY_KGM3:g} kg/m3)"})]
fields = fields if args.main else []
fields += [(name, products[name], *viewer_io.product_units(name),
            {"depth_layers_m": str(args.z_edges)} if name == "water_3d" else {}) for name in args.products]
for name, stack, units, long_name, extra in fields:
    values = np.nan_to_num(np.asarray(stack[0])) > 0
    keep = values.any(axis=0) if values.ndim == 2 else values
    var = {"sediment": "sediment_concentration"}.get(name, name)
    bed = f"_bed{args.bed_window:g}d" if args.bed_window else ""
    path = os.path.join(out_dir, f"{args.prefix}concentration_{name}_{args.grid}_{when:%Y-%m-%dT%H%M}{bed}.nc")
    shape = viewer_io.export_concentration_netcdf(
        path, geo, {var: (stack, units, long_name)}, t_edges, [0],
        attrs={"title": f"{long_name} at {when}", **attrs, **extra}, keep=keep,
        z_edges=args.z_edges if name == "water_3d" else None)
    with netCDF4.Dataset(path, "a") as nc:  # one output time, not a period mean
        nc[var].cell_methods = "time: point"
        nc["time"].long_name = "output time"
        nc["time"][:] = (np.datetime64(when, "s") - np.datetime64(0, "s")).astype(np.int64)
    print(f"wrote {path}: {shape[0]} x {shape[1]} cells, max {np.nanmax(stack):.4g} {units}", flush=True)
print(f"done in {time.time() - t0:.0f} s")
