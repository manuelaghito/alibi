"""Write the period concentration maps conc_stack.py made (the .conc_cache_mesh_* next to the input) to
CF NetCDF on the grid, as the viewer's Export does: one file for the water and one for the sediment
concentration. Same options as the conc_stack.py run, so the same cache is found.

  python export_conc_stack.py concatenated.nc --mode monthly --grid topaz5 --edge-crop-cells 2 \
      --cell-assign native-index --config site.toml
"""
import argparse
import os
import time

import numpy as np

import viewer_io

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("input")
p.add_argument("--mode", default="monthly")
p.add_argument("--grid", choices=("norkyst", "topaz5", "havtrykk"), default="norkyst")
p.add_argument("--zlevels", type=float, nargs="+", default=[-50.0])
p.add_argument("--surface-only", action=argparse.BooleanOptionalAction, default=True)
p.add_argument("--edge-crop-cells", type=int, default=0)
p.add_argument("--cell-assign", choices=("kdtree", "native-index"), default="kdtree")
p.add_argument("--conc-res-km", type=float, default=None)
p.add_argument("--grid-file", default=None)
p.add_argument("--config", default=None)
p.add_argument("--months", type=int, default=1,
               help="with --mode monthly: mean of every N calendar months (3: quarters, 12: calendar years), "
                    "weighted by length")
p.add_argument("--start", default=None, help="only the periods from this date (e.g. 2023-01-01)")
p.add_argument("--end", default=None, help="only the periods up to this date (e.g. 2024-01-01)")
p.add_argument("--main", action=argparse.BooleanOptionalAction, default=True,
               help="also water (top 50 m, --zlevels) and sediment (μg/kg d.w.)")
p.add_argument("--products", nargs="+", default=None,
               help="as conc_stack.py --products: also write these fields")
p.add_argument("--z-edges", type=float, nargs="+", default=list(viewer_io.DEFAULT_Z_EDGES))
p.add_argument("--min-depth", type=float, default=None)
p.add_argument("--weights", default=None,
               help="per-particle factor on the mass: .npy or text file, one value per trajectory (as alibi.py's)")
p.add_argument("--prefix", default="", help="before the output file names, e.g. tpah_ for weighted maps")
p.add_argument("-o", "--out-dir", default=None, help="default: next to the input")
args = p.parse_args()
viewer_io.apply_config(args.config)

# as conc_stack.py's params
params = {
    "mode": args.mode, "zlevels": args.zlevels, "surface_only": args.surface_only, "bounds": None,
    "edge_crop_cells": args.edge_crop_cells, "grid": args.grid, "cell_assign": args.cell_assign,
    "cache_format": viewer_io.MESH_CACHE_FORMAT_VERSION, "res_km": args.conc_res_km,
    "grid_file": args.grid_file,
    "weights": (os.path.realpath(args.weights), os.stat(args.weights).st_mtime) if args.weights else None,
}
if args.products:
    params.update(products=args.products, z_edges=args.z_edges, min_depth=args.min_depth)
cache_path = viewer_io.concentration_cache_path(args.input, "mesh", params)
if not os.path.exists(cache_path):
    raise SystemExit(f"no cache {cache_path}: run conc_stack.py with these options first")
cached = np.load(cache_path)
stacks = {k: np.load(v, mmap_mode="r") for k, v in viewer_io.stack_paths(cache_path).items()}
stacks.update({k: np.load(v, mmap_mode="r") for k, v in viewer_io.product_paths(cache_path, args.products or []).items()})
geo = viewer_io.build_concentration_mesh_geometry(None, 0.0, edge_crop_cells=args.edge_crop_cells, grid=args.grid,
                                                  res_m=args.conc_res_km * 1000 if args.conc_res_km else None,
                                                  source=args.grid_file)
if geo["n_quads"] != stacks["water"].shape[-1]:
    raise SystemExit(f"the grid has {geo['n_quads']} cells, the cache {stacks['water'].shape[-1]}")
t_edges = cached["t_edges"]
if args.start or args.end:
    first_p = np.searchsorted(t_edges, np.datetime64(args.start, "ns"), side="left") if args.start else 0
    last_p = (np.searchsorted(t_edges, np.datetime64(args.end, "ns"), side="right") - 1
              if args.end else len(t_edges) - 1)
    if last_p <= first_p:
        raise SystemExit(f"no whole period between {args.start} and {args.end}")
    stacks = {k: v[first_p:last_p] for k, v in stacks.items()}
    t_edges = t_edges[first_p:last_p + 1]
mode = args.mode
if args.months > 1:
    if args.mode != "monthly":
        raise SystemExit("--months needs --mode monthly")
    import pandas as pd
    start = pd.DatetimeIndex(t_edges[:-1])
    group = (start.year * 12 + start.month - 1) // args.months
    first = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    weight = np.diff(t_edges).astype("timedelta64[s]").astype(float)

    def grouped(stack):
        """the duration-weighted mean of each group's months, NaN only where all are NaN"""
        out = np.empty((len(first), *stack.shape[1:]), np.float32)
        for g, (a, b) in enumerate(zip(first, np.r_[first[1:], len(group)])):
            values = np.asarray(stack[a:b], dtype=np.float64)
            w = np.where(np.isnan(values), 0.0, weight[a:b].reshape(-1, *[1] * (values.ndim - 1)))
            with np.errstate(invalid="ignore"):
                out[g] = np.nansum(values * w, axis=0) / w.sum(axis=0)
        return out
    stacks = {k: grouped(v) for k, v in stacks.items() if k != "total"}
    t_edges = np.r_[t_edges[first], t_edges[-1:]]
    mode = "yearly" if args.months == 12 else f"{args.months}-monthly"
periods = np.arange(len(t_edges) - 1)
depth = f"zlevels {args.zlevels}" + (", the surface band" if args.surface_only else "")
attrs = {"source": args.input, "grid": args.grid, "averaging": mode, "cell_assign": args.cell_assign,
         "edge_crop_cells": args.edge_crop_cells, "particles_loaded": "all",
         **({"weights": os.path.realpath(args.weights)} if args.weights else {}),
         "history": time.strftime("%Y-%m-%d %H:%M") + " export_conc_stack.py from " + os.path.basename(cache_path)}
out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.input))
suffix = f"_{str(t_edges[0])[:10]}_{str(t_edges[-1])[:10]}" if args.start or args.end else ""
outputs = [
    ("water", "ng/L", "water concentration", {"depth": depth}),
    ("sediment", "μg/kg d.w.", "sediment concentration",
     {"depth": f"sediment species at any depth, in the top {viewer_io.SED_MIXING_DEPTH_M:g} m of sediment "
               f"(porosity {viewer_io.SED_POROSITY:g}, density {viewer_io.SED_DENSITY_KGM3:g} kg/m3)"})]
if not args.main:
    outputs = []
if args.products:
    seafloor = "the grid's seafloor depth" + (f", at least {args.min_depth:g} m" if args.min_depth else "")
    outputs += [(name, *viewer_io.product_units(name),
                {"seafloor": seafloor, "particles_below_seafloor": "counted at the seafloor"}
                | ({"depth_layers_m": str(args.z_edges)} if name == "water_3d" else {}))
               for name in args.products]
for name, units, long_name, extra in outputs:
    stack = stacks[name]
    keep = np.zeros(stack.shape[-1], dtype=bool)
    for k in periods:
        values = np.nan_to_num(np.asarray(stack[k])) > 0
        keep |= values.any(axis=0) if values.ndim == 2 else values
    path = os.path.join(out_dir, f"{args.prefix}concentration_{name}_{args.grid}_{mode}{suffix}.nc")
    var = {"water": "water_concentration", "sediment": "sediment_concentration"}.get(name, name)
    shape = viewer_io.export_concentration_netcdf(
        path, geo, {var: (stack, units, long_name)}, t_edges, periods,
        attrs={"title": f"{mode} mean {long_name}", **attrs, **extra}, keep=keep,
        z_edges=args.z_edges if name == "water_3d" else None)
    print(f"wrote {path}: {len(periods)} periods, {shape[0]} x {shape[1]} cells")
