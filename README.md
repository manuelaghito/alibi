# alibi

*alibi* is Latin for "elsewhere", where drifting particles always end up; the viewer checks
each one's alibi, where it was at every output time.

Interactive napari viewer for particle-tracking output: OpenDrift (any model) and LADiM.
Plays back particle positions over time (play/rewind/zoom), shows a land
backdrop (Norkyst, with a TOPAZ fallback beyond Norkyst's own grid edge,
plus an optional OpenStreetMap coastline contour for comparison), an
optional water/sediment concentration overlay, and a click-a-particle side
panel plotting that particle's lon/lat/z/mass/specie/status vs time.

## Environment setup

```bash
git clone https://github.com/manuelaghito/alibi.git
cd alibi
conda create -n alibi python=3.11 -y
conda activate alibi
pip install napari matplotlib xarray netCDF4 pyproj pandas numpy scipy roaring-landmask
pip install "pyside6==6.7.3"
python alibi.py /path/to/opendrift_output.nc
```

Python 3.11 or newer. Optional: `shapely>=2.1` (land drawn as vector polygons instead of a
raster), `opendrift` (species names of ChemicalDrift runs that don't store them in the file),
`psutil` (memory check on systems without `/proc/meminfo`).

**Pin PySide6 to `6.7.3` explicitly** -- do not `pip install napari[pyside6]`
or otherwise let pip pick "latest". Confirmed directly on this project: a
fresh env that pulled PySide6 `6.12.0` caused a recurring native crash
(`Fatal Python error: none_dealloc: deallocating None: bug likely caused by
a refcount error in a C extension`, `Aborted (core dumped)`) under
ordinary use (both fast scrubbing and plain, slowly-paced `Play`) -- a
binding/ABI mismatch between that PySide6 release and napari
0.9.2/vispy 0.17.0's Qt canvas code, not a bug in this repo's own code.
Downgrading to `6.7.3` (a full clean reinstall of
`pyside6`/`pyside6-essentials`/`pyside6-addons`/`shiboken6` together, not a
partial upgrade-in-place) resolved it. If you ever need to change this
pin, do a full clean reinstall of all four packages at the SAME version
together, then sanity-check before running the viewer:

```bash
python -c "import PySide6.QtCore; print('QtCore OK', PySide6.QtCore.__version__)"
```

If that raises `qtpy.QtBindingsNotFoundError` or anything else, the Qt
binding itself is broken -- fix that first; it is not a viewer bug.

## Configuration

Site settings (local grid files, data folders, THREDDS URLs, cache folder) are read
from a TOML file: `--config FILE`, else `$ALIBI_CONFIG`, else
`~/.config/alibi/config.toml`. Without one, the built-in defaults need no
local data: the Norkyst v3 and TOPAZ5 grids are downloaded once from met.no's THREDDS
into `~/.cache/alibi/` (retried a few times if the server is asleep; the
viewer exits with advice if it never answers), and the STEAM layer and skip's
havtrykk/topaz5 grids are not available.
`config/example.toml` lists every setting with its default.

For a site config used by everyone, link it once per user:

```bash
mkdir -p ~/.config/alibi
ln -s /path/to/site.toml ~/.config/alibi/config.toml
```

## Input

Any OpenDrift output file works as it is (one row per particle).

Runs split in time chunks and concatenated (skip's rebalanced runs) must use the
"stitched" layout, one row per real particle for the whole run. The "compact" layout,
which reuses trajectory slots between chunks, is rejected with a clear error (see
`viewer_io.detect_layout`). skip writes `concatenated_stitched.nc` at the end of every
run; for older runs, regenerate it with:

```python
from opendrift_utils import concatenate_outputs
concatenate_outputs(simpath, pool_size, output_filename="concatenated_stitched.nc", stitch=True)
```

## LADiM input

Give a LADiM output file, a folder, or a quoted glob of files, and the run's ROMS grid
file with `--grid-file` (LADiM's X/Y are grid indices; default: the Norkyst v3 grid):

```bash
python alibi.py "/path/to/ladim_out_*.nc" --grid-file /path/to/roms_grid.nc
```

## Usage

```bash
python alibi.py /path/to/opendrift_output.nc
```

By default only the particles are shown, over the land the run used: GSHHG for
OpenDrift's auto landmask, else the model grid's land mask. Play/scrub with the time slider; click a particle for its variables vs
time; shift+click a concentration cell to rank the particles that passed through it.

Period-mean concentration maps, on the run's own model grid, water layer visible:

```bash
python alibi.py /path/to/opendrift_output.nc --conc-period weekly --show-water-concentration
```

A large run, loaded lighter: one month, one output every 6 h, 1 particle in 10:

```bash
python alibi.py run.nc --start 2023-06-01 --end 2023-06-30 --output-step 6 --every 10
```

`python alibi.py --help` lists every option. The main ones:

**Loading**

| Flag | Meaning |
|------|---------|
| `--start`, `--end` | Time window to load, e.g. `2023-06-01` or `2023-06-01T06` (end included) |
| `--output-step H` | Load one output time every H hours |
| `--every N` | Load 1 particle in N, each weighing N times more |
| `--grid-file` | Model grid file or URL for `--grid model` (when the output only records a reader name, or the file moved); LADiM: the run's ROMS grid |
| `--local-copy` | Copy the input to a local temporary folder first (input on a slow network disk) |
| `--config` | Settings file (see Configuration) |

**Concentration**

| Flag | Meaning |
|------|---------|
| `--conc-period` | `none` (default, particles only), `instantaneous` (recomputed every frame), or a period mean: `hourly` ... `12-hourly`, `daily`, `weekly`, `monthly` |
| `--grid` | Grid the concentration is binned on: `model` (the run's ocean model cells; default when the file/URL recorded in the output opens), `auto` (a regular equal-area grid over the particles, land from GSHHG/OSM; the fallback), `norkyst`, `topaz5` |
| `--conc-res-km` | Cell size of `--grid auto` (default: ~250 cells across) |
| `--zlevels`, `--no-surface-only` | Depth band boundaries (default `-50`); by default only the top band is shown |
| `--weights FILE` | Per-particle factor on the concentration (`.npy` or text, one value per trajectory) |
| `--conc-scale` | `log` (default, 4 decades below the max, empty cells transparent) or `linear`; also a checkbox in the Concentration panel |
| `--show-water-concentration`, `--show-sediment-concentration` | Add these layers to the layer list (computed anyway for the cell ranking) |
| `--extra-grids`, `--sync-colorscale` | Also bin on other grids, as extra layers; optionally on one shared colour scale |
| `--rank-window`, `--rank-top` | Shift+click ranking over the whole run (`all`) or the period shown (`period`); how many particles to list |
| `--clear-cache` | Delete the cached concentration maps next to the input and recompute |

**Map**

| Flag | Meaning |
|------|---------|
| `--land` | Land backdrop: `auto` (default), `gshhg`, `osm`, `model`, `norkyst`, `topaz5`; several = the first shown, the others as hidden layers |
| `--coastline` | `gshhg` (default) or `osm` coastline data, for the land backdrop and the auto grid |
| `--projection` | `auto` (default: equal-area centred on the particles), `latlon`, or any pyproj CRS, e.g. `EPSG:3575` |
| `--3d [EXAG]` | 3D view (napari's 2D/3D button): particles at their depth, with land relief (ETOPO1, downloaded once) and, within Norkyst v3 and TOPAZ5, the seafloor; depth exaggerated EXAG times (default auto, adjustable in the 3D panel) |
| `--show-osm`, `--show-reader-coverage` | OSM coastline contour; outline of each reader's coverage |
| `--show-bathymetry` | Seafloor depth (`--grid norkyst`) |

**Particles**

| Flag | Meaning |
|------|---------|
| `--passing-bounds LATMIN LATMAX LONMIN LONMAX` | Only particles that pass through this box at some time |
| `--start-bounds LATMIN LATMAX LONMIN LONMAX` | Only particles that start in this box |
| `--point-size`, `--border-width` | Particle dots (also adjustable in the layer controls) |
| `--max-particles-playing`, `--play-visible-only` | Thin the particles drawn while playing (default 50,000); or draw only those in view |
| `--log-file` | Debug/crash log (default `./alibi_logs/alibi_<timestamp>.log`) |

The **Filter** panel does the same live: a variable filter, a depth band, and
"start from" (yellow) and "passing through" (magenta) boxes or polygons drawn with
the mouse. "Show trajectories" draws the paths of the filtered particles.

## Extras for skip runs

Some options only apply to runs made with skip, a tiled ChemicalDrift driver. They read
skip's own files (`run_meta.txt`, `pid_worker`, and modules from `data.skip_dir` in the
config) and are off, or unavailable, unless those are there.

| Flag | Meaning |
|------|---------|
| `--grid havtrykk` | skip's havtrykk concentration grid (also in `--extra-grids`) |
| `--start-workers W [W ...]` | Only particles started by these workers (`pid_worker`); also in the Filter panel |
| `--show-tile-partition` | The workers' tiles, from `run_meta.txt`; marked approximate for adaptive/STEAM tiling |
| `--show-hysteresis` | The TOPAZ–Norkyst switching bands of runs with `-norkyst_hysteresis` |
| `--show-domain-outline` | The run's `-bounds` |
| `--show-havtrykk-contour`, `--show-havtrykk-mask` | The Havtrykk domain |
| `--show-steam`, `--steam-file` | STEAM ship emissions (`data.steam_file` in the config) |
| `--edge-crop-cells N`, `--cell-assign` | `--grid norkyst`: treat N cells along the grid edge as land; how particles are put in cells |
| `--show-total-mass`, `--show-total-mass-sea`, `--show-total-mass-land` | Mass per cell, all, on sea or on land cells |
| `--show-arakawa-grid`, `--neighbor-radius` | Norkyst rho/u/v points and the velocity arrows around the selected particle |

### Worker tile partition

Not built/added unless `--show-tile-partition` is passed -- **tile
partition (workers)**, one labeled rectangle (`W0`, `W1`, ...) per worker, showing
skip's own spatial tiling for rebalanced runs. Source: that run's own
`run_meta.txt` (`tiles=NLATxNLON`, `bounds=...`), not the trajectory data,
so it's visible even before any particle has reached a given tile. Not
shown for classic (non-rebalanced) runs -- there's only one worker.

This is the INITIAL/static grid (`skip_rebalance.make_tiles`), exact for
the common case. If the run used `-adaptive_tiles`/`-steam_tiles`, the
layer name is suffixed `[approximate: adaptive/steam tiling]` -- actual
per-worker rectangles can drift from this starting layout as the run
rebalances between chunks (`skip_rebalance.AdaptivePartition`), and this
layer doesn't track that per-chunk.

## Precomputing on a server

For long runs, the period concentration maps can be computed in parallel on a server
and then opened by the viewer started with the same options on the same file:

```bash
python conc_stack.py run.nc --mode monthly --grid norkyst --workers 36 --config site.toml
python export_conc_stack.py run.nc --mode monthly --grid norkyst --config site.toml   # to CF NetCDF
python conc_snapshot.py run.nc --grid norkyst --config site.toml   # at one output time, e.g. the sediment at the end
```

The viewer's Concentration panel exports the maps it shows the same way.

## Selected particle marker

Clicking a single particle (not the shift+click cell-ranking group view)
adds a red dot, "selected particle" (same style/size as the normal
single-selection highlight), at that particle's CURRENT instantaneous
position -- its own layer, separate
from the main "particles" layer, so it stays visible even if that layer
is toggled off in the layer list. Tracks the particle every frame
(including through Play/scrubbing); clears on deselect or when switching
to a group selection.

## Land layers

Chosen with `--land` (default `auto`, see above); the others listed there are built as
hidden layers to switch on in the layer list.

- **land (GSHHG)** / **land (OSM)**: roaring-landmask's coastline, the one OpenDrift's
  auto landmask uses (GSHHG) or OpenStreetMap's (finer).
- **land (model)**: the land mask of the run's ocean model grid (`--grid model`).
- **land (Norkyst)**, with **land (TOPAZ5 beyond Norkyst)** beyond Norkyst's grid: the Norkyst v3 and
  TOPAZ5 masks.
- **OSM coastline (contour)**, with `--show-osm`: OpenStreetMap's coastline as an outline,
  to compare with the filled land.

## Reader coverage outlines

Not built/added unless `--show-reader-coverage` is passed, one outline
per reader -- **reader coverage: norkyst/topaz4/topaz5/wind/spm/doc** --
showing the
real spatial extent of each forcing dataset *this specific run actually
used*. Unfilled outlines (not a solid overlay) so they don't obscure
particles/land underneath.

Source: OpenDrift's own `readers` global attribute on the output NetCDF
(`viewer_io.reader_source_list`) -- not a separate log file or run
directory lookup, so this works identically regardless of the run
directory's layout, and only ever shows readers the run actually had
configured (a `-wind none` run simply won't have a wind outline to show).
Norkyst/TOPAZ outlines trace the real grid perimeter, not a 4-corner box
-- required for TOPAZ specifically, since its polar-stereographic grid's
index-corners can land in wildly different longitudes near the pole
(confirmed: a naive 4-corner quadrilateral jumped between -172 and +81
degrees), which a straight-line box would render as nonsense.

## Concentration colorbar

A floating window, one bar per visible concentration layer, titled with its unit (for
ChemicalDrift: water ng/L, sediment μg/kg dry weight; otherwise the weight variable per
volume or area). The ticks show real values on either colour scale, and the bars follow
the layers' colormap, gamma and limits as they are changed. Shift+clicking a cell marks
its value on the bars and in the Cell ranking panel.

## Cell ranking

Shift+clicking a concentration cell ranks the particles by the mass (or other weight)
they brought to it, over the whole run or only the period shown (`--rank-window`;
Ctrl+Shift+click gives the other one). For models with a `specie` variable
(ChemicalDrift), a particle's mass is in one phase at a time, so the ranking counts only
the steps in the phase of the visible layer: sediment when the sediment layer is shown,
else water. The panel's header says which.

## Particle velocity arrows

A single selected particle gets a cyan arrow from its position along the current, as long
as its drift in 6 h, and the Particle inspector a current speed and direction panel over
its whole life (filled in the background). The velocities come from:

1. `x_sea_water_velocity`/`y_sea_water_velocity` in the output file, the values the run
   used, when they were saved;
2. else the Norkyst v3 files (the run's THREDDS reader, or `data.norkyst_his_dir` in the
   config), at the nearest sigma layer: an approximation.

Without either, there are no arrows.

## Concentration colour scale

Concentrations often span several orders of magnitude, so by default the layers are
coloured on a log10 scale spanning 4 factors of 10 below the max, with empty cells
transparent; `--conc-scale linear` or the Concentration panel's checkbox switches to a
linear scale. The colorbar shows real values either way. Colormap, gamma and limits are
adjustable per layer in napari's layer controls.

## Concentration map caching

Period concentration maps are computed once and cached as hidden `.conc_cache_*.npz`
files next to the input (in the cache folder when that folder is not writable), keyed
by every option that changes them, and recomputed when the input file is newer. The
next start with the same options loads them in seconds. `--clear-cache` deletes them.

## License

GPL-2.0, the same as OpenDrift. See `LICENSE`.
