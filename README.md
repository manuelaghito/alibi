<p align="center"><img src="docs/logo_santa.gif" width="360" alt="alibi: a researcher following a particle with a magnifying glass"></p>

# alibi

*alibi* is Latin for "elsewhere", where drifting particles always end up. Did the particle get
lost? Why isn't it where it was supposed to be? Too hot? Too salty? Whatever happened, alibi
helps you find out.

Interactive napari viewer for particle-tracking output: OpenDrift (any model), LADiM and Parcels.
It plays back the particles over time, over land from GSHHG, OpenStreetMap or the run's
own ocean model grid; shows any particle's variables over time with a click; computes
concentration maps on that grid or a regular one, and shows which particles made a
concentration hotspot with a Shift+click; filters particles by variable, depth and
area; and shows the particles at their depth in 3D.

## Quick start

Needs conda or mamba; if you have neither, install [Miniforge](https://conda-forge.org/miniforge/).

```bash
git clone https://github.com/manuelaghito/alibi.git
cd alibi
conda env create -f environment.yml
conda activate alibi
python alibi.py --demo                 # a small synthetic run: no data needed
python alibi.py /path/to/opendrift_output.nc
```

To update: `git pull && conda env update -f environment.yml`. If something then behaves oddly,
make the environment again: `conda env remove -n alibi`, then `conda env create -f environment.yml`.

Optional: `opendrift` (species names of older ChemicalDrift files), `psutil` (memory check without
`/proc/meminfo`), `pyarrow` and `zarr` (Parcels output). Without conda: `pip install -r requirements.txt`
(Python 3.12 or newer), see [Troubleshooting](#troubleshooting).

## Configuration

Site settings (local grid files, data folders, THREDDS URLs, cache folder) are read
from a TOML file: `--config FILE`, else `$ALIBI_CONFIG`, else
`~/.config/alibi/config.toml`. Without one, the built-in defaults need no
local data: only when a Norkyst v3 or TOPAZ5 grid is needed (`--grid` or `--land norkyst`/`topaz5`, or a run
forced by those models whose grid file is not at hand), it is downloaded once from met.no's THREDDS
into `~/.cache/alibi/` (retried a few times if the server is asleep; the
viewer exits with advice if it never answers), and the options for special setups
([docs/special_setups.md](docs/special_setups.md)) are not available.
`config/example.toml` lists every setting with its default.

For a site config used by everyone, link it once per user:

```bash
mkdir -p ~/.config/alibi
ln -s /path/to/site.toml ~/.config/alibi/config.toml
```

## Input

Any OpenDrift output file works as it is (one row per particle). Several files, as a
folder or a quoted glob (`"out/run_*.nc"`), open as one: chunks of one run (each file
carrying on the particles of the one before) are joined in time, separate runs are shown
together as separate particles.

## Parcels input

Parcels 4 output (`.parquet`) or Parcels 2-3 output (`.zarr`, or NetCDF), with the land
from GSHHG/OSM and concentration maps on a regular grid:

```bash
python alibi.py /path/to/output.parquet
```

## LADiM input

Give a LADiM output file, a folder, or a quoted glob of files, and the run's ROMS grid
file with `--grid-file` (LADiM's X/Y are grid indices; default: the Norkyst v3 grid):

```bash
python alibi.py "/path/to/ladim_out_*.nc" --grid-file /path/to/roms_grid.nc
```

## Usage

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

When loading would take more than half the free memory, alibi asks at start-up, in the terminal: go on as
it is, load fewer output times, fewer particles or both (with the memory each takes), only as few less as
fits the positions (depth and the map positions are then read or converted when shown, slower), or exit
(Up/Down and Enter, or the number). It prints the options chosen, for the next time.

A large run (over 1 GB of positions) whose particles fill less than half of its (particle, output time)
slots, e.g. a long run with continuous release, is kept compact: only each particle's own span of output
times, from its release to its end. A 549-day run with 1.1 M particles every 2 h then takes 7 GB of
positions instead of 57.

`python alibi.py --help` lists every option. The main ones:

**Loading**

| Flag | Meaning |
|------|---------|
| `--demo` | Open a small synthetic run ("ALIBI DEMO" written with particles in the Ionian Sea) instead of an input (written once to the cache folder by `make_demo.py`) |
| `--start`, `--end` | Time window to load, e.g. `2023-06-01` or `2023-06-01T06` (end included) |
| `--output-step H` | Load one output time every H hours |
| `--every N` | Load 1 particle in N, each weighing N times more |
| `--grid-file` | Model grid file or URL for `--grid model` (when the output only records a reader name, or the file moved); LADiM: the run's ROMS grid |
| `--local-copy`, `--tmp-dir` | Copy the input to a local temporary folder first (input on a slow network disk); where (default: the system's) |
| `--config` | Settings file (see Configuration) |

**Concentration**

| Flag | Meaning |
|------|---------|
| `--conc-period` | `none` (default, particles only), `instantaneous` (recomputed every frame), or a period mean: `hourly` ... `12-hourly`, `daily`, `weekly`, `monthly` |
| `--grid` | Grid the concentration is binned on: `model` (the run's ocean model cells; default when the file/URL recorded in the output opens), `equal-area` (also `auto`: a regular equal-area grid over the particles, land from GSHHG/OSM; the fallback), `latlon` (the same with cells of equal size in degrees, smaller in area towards the poles), `norkyst`, `topaz5` (cut to the particles' extent, unless maps on the whole grid are cached already; Export's "full grid" writes the whole grid) |
| `--conc-res-km` | Cell size of `--grid equal-area` (default: ~250 cells across) |
| `--conc-res-deg` | Cell size in degrees of the lat/lon raster the concentration overlay is resampled to (default 0.01) |
| `--conc-cell-deg` | Cell size of `--grid latlon` in degrees (default: ~250 cells across) |
| `--zlevels`, `--no-surface-only` | Depth band boundaries (default `-50`); by default only the top band is shown |
| `--weights FILE` | Per-particle factor on the concentration (`.npy` or text, one value per trajectory) |
| `--conc-scale` | `log` (default, 4 decades below the max, empty cells transparent) or `linear`; also the Concentration panel's "colours" choice |
| `--show-water-concentration`, `--show-sediment-concentration` | Add these layers to the layer list (computed anyway for the cell ranking) |
| `--extra-grids`, `--sync-colorscale` | Also bin on other grids, as extra layers; optionally on one shared colour scale |
| `--rank-window`, `--rank-top` | Shift+click ranking over the whole run (`all`) or the period shown (`period`); how many particles to list |
| `--clear-cache` | Delete the cached concentration maps of the input (next to it and in the cache folder) and recompute |

**Map**

| Flag | Meaning |
|------|---------|
| `--land` | Land backdrop: `auto` (default), `gshhg`, `osm`, `model`, `norkyst`, `topaz5`; several = the first shown, the others as hidden layers |
| `--coarse-land DEG` | Coarse GSHHG land beyond the detailed land: a lon/lat box DEG degrees beyond the particles east and west, DEG/2 north and south, from 45 a circle around them; 0: none (default: the config's `coarse_around_deg`, 10) |
| `--coastline` | `gshhg` (default) or `osm` coastline data, for the land backdrop and the equal-area grid |
| `--projection` | `auto` (default: equal-area centred on the particles), `latlon`, or any pyproj CRS, e.g. `EPSG:3575` |
| `--3d [EXAG]` | Start in the 3D view (the View panel's 2D button goes back to the map): particles and their trajectories at their depth, with land relief and the seafloor (ETOPO1, downloaded once; within Norkyst v3 and TOPAZ5 their own seafloor); depth exaggerated EXAG times (default 30, 10 with `--demo`; adjustable in the 3D panel); without it, built in the background at start and shown with the View panel's 3D button (or napari's 2D/3D button) |
| `--no-3d-prebuild` | Don't build the 3D view in the background at start; it is built at the first switch to 3D instead |
| `--see-through` | 3D: a faint copy of the particles over the seafloor, showing the particles the drawn seafloor hides (e.g. in narrow fjords, where it is shallower than the model's); heavier while playing |
| `--show-osm`, `--show-reader-coverage` | OSM coastline contour; outline of each reader's coverage |
| `--show-bathymetry` | Seafloor depth (`--grid norkyst`) |

**Particles**

| Flag | Meaning |
|------|---------|
| `--passing-bounds LATMIN LATMAX LONMIN LONMAX` | Only particles that pass through this box at some time |
| `--start-bounds LATMIN LATMAX LONMIN LONMAX` | Only particles that start in this box |
| `--point-size`, `--border-width` | Particle dots (also the View panel's · and ● buttons beside Particles) |
| `--max-particles-playing`, `--play-visible-only` | Thin the particles drawn while playing (default 50,000); or draw only those in view |
| `--verbose-log` | A line in the log for each frame and click too (large while playing) |
| `--debug` | Every log line in the terminal too, and errors with napari's full tracebacks (by default: progress notes and one line per error; all in the log) |
| `--log-file` | Debug/crash log (default `./alibi_logs/alibi_<timestamp>.log`) |

The **Filter** panel does the same live: filters on variables, a line each and all
to match (a depth band is z, e.g. `-20--10`), and Start and Target boxes or polygons drawn with
the mouse. The View panel's Trajectories button draws the paths of the filtered particles (─ and ━ beside it: thinner, thicker).
The **Color by** panel colours the particles by a variable; its "log" box puts a variable from 0 (age) on three
decades below its largest value, one never positive (z) on its magnitude, one of both signs (velocities) on a
log scale on each side of 0.

## Mouse and keys

| Action | Does |
|--------|------|
| Click a particle | Selects it: its path, and its variables over time in the Particle inspector |
| Click it again | The other particles dimmed; again: hidden; again: deselected |
| Click empty map | Deselects |
| Shift+click a concentration cell | Ranks the particles that brought mass to it (Cell ranking panel) and shows them together |
| Ctrl+Shift+click | The same, over the other time window (whole run / period shown) |
| Click in an inspector plot | Jumps to that time |
| Left / Right arrow | One output time back / forward; hold to play |
| View panel's 3D button, or napari's 2D/3D | Switches view; in 3D, drag pans as on the map, Shift+, Ctrl+ or right-drag turns and tilts, Up/Down tilt, the wheel zooms |
| View panel's 🌍 button | The particles on a globe at their depth, turned to face them: drag rotates, the wheel zooms; again: back to the map |
| View panel's Zen button, or F11 | Only the map, full screen; Space plays and pauses; Esc or F11 back |
| Ctrl+B, or the left panels' edge dragged far to the left | Hides the panels on the left; the ▶ tab on the map's left edge or Ctrl+B shows them again |
| Filter panel | Draw Start (where particles started) and Target (where they passed) boxes or polygons with the mouse |

napari's console (the `>_` button in the View panel or napari's) has, besides `viewer`: `ds`, the loaded dataset
(dims `trajectory, time`); `args`, the options; `selected_rows()` and `current_rows()`, the
rows in `ds` of the selected particles and of those drawn now. For example
`ds.isel(trajectory=selected_rows()).to_dataframe()`.

## Options for special setups

A few more options are for particular data sets and run setups; see
[docs/special_setups.md](docs/special_setups.md).

## Land layers

Chosen with `--land` (default `auto`, see above), or while running with the View panel's Land button (built the
first time it is picked); the others listed with `--land` are built as hidden layers to switch on in the layer
list (hidden at start: Window menu > layer list). For the equal-area and lat-lon concentration grids, the coastline
last shown (GSHHG or OSM) also decides which empty cells are sea. The 3D view shows only the land its relief was
made for.

- **land (GSHHG)** / **land (OSM)**: roaring-landmask's coastline, the one OpenDrift's
  auto landmask uses (GSHHG) or OpenStreetMap's (finer).
- **land (model)**: the land mask of the run's ocean model grid (`--grid model`).
- **land (Norkyst)**, with **land (TOPAZ5 beyond Norkyst)** beyond Norkyst's grid: the Norkyst v3 and
  TOPAZ5 masks.
- **OSM coastline (contour)**, with `--show-osm`: OpenStreetMap's coastline as an outline,
  to compare with the filled land.

These cover the particles' area plus 1 degree. Beyond it, **land (GSHHG, coarse)** shows GSHHG
simplified to ~3 km, in a latitude/longitude box 10 degrees beyond the particles' area east and west, 5 north and south
(`--coarse-land`, or `[land] coarse_around_deg` in the config; from 45 on, a circle that many degrees around the particles
instead, 90 a hemisphere, at most 170; 0 for none), so the map
does not end when zoomed out; it is drawn only, the land tests use the detailed land. Built in a few
seconds the first time for a region (~20 s for a hemisphere), then read from the cache folder.

## Reader coverage outlines

`--show-reader-coverage` outlines the area of each forcing reader the run used, from the
output's `readers` attribute.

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
else water. The panel's header says which. The cell is outlined on the map, labelled with that time window.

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
transparent; `--conc-scale linear` or the Concentration panel's "colours" choice switches to a
linear scale. The colorbar shows real values either way. Gamma and limits are adjustable
per layer in napari's layer controls. The colormap is one per kind of map (water, sediment,
total), the same on all its layers (every grid): picked in the Concentration panel for the
maps selected there, or in the layer controls of any of them.

The Concentration panel's water, sediment and total buttons choose the maps made at
Compute (several at once); the species checkboxes count only for the maps chosen.

## Concentration map caching

Period concentration maps are computed once and cached as hidden `.conc_cache_*.npz`
files next to the input, or in the cache folder when that folder is not writable or is on a
network filesystem (NFS, GPFS...: `[cache] concentration`, `auto` by default; a cache already
next to the input is still used), keyed
by every option that changes them, and recomputed when the input file is newer. The
next start with the same options loads them in seconds. `--clear-cache` deletes them.

## Troubleshooting

**Versions.** The environment file installs napari 0.10.0 with PySide6 6.12.1 on Python 3.12. Also
tested: napari 0.10.0 with PySide6 6.11.3, and napari 0.9.2 with PySide6 6.7.3, both on Python 3.11. Known not to work: PySide6 6.12 on Python 3.11 (crashes after some minutes with
`Fatal Python error: none_dealloc` or `bool_dealloc`), and napari 0.10 with PySide6 older than 6.8.3
(does not start). When something fails, please report your versions:
`python -c "import napari, PySide6; print(napari.__version__, PySide6.__version__)"`.

**pip on Linux.** PySide6 from pip needs `libxcb-cursor0` from the system, else alibi stops at start
with `Could not load the Qt platform plugin "xcb"`: `sudo apt install libxcb-cursor0`, or without sudo,
copy the library into PySide6's own folder:

```bash
apt download libxcb-cursor0 && dpkg -x libxcb-cursor0_*.deb xcbcursor
cp xcbcursor/usr/lib/x86_64-linux-gnu/libxcb-cursor.so.0* \
   "$(python -c "import PySide6, os; print(os.path.join(os.path.dirname(PySide6.__file__), 'Qt', 'lib'))")"/
```

**Ubuntu with GNOME on Wayland.** GNOME Shell can crash while alibi replaces large 3D meshes, which ends
the whole desktop session. Log in with "Ubuntu on Xorg" instead (the gear icon at the bottom right of the
login screen): there a crash does not end the session, and the 3D view draws more smoothly.

## Tests

Unit tests of the data side (concentration maps and their cache, built in a separate process too, `--every`,
the transect, the 3D click) on small synthetic runs, no data or network needed: `conda install -c conda-forge pytest`, then `python -m pytest` in the alibi folder.

## License

GPL-2.0, the same as OpenDrift. See `LICENSE`.

The Zen button's icon, `icons/zen.svg`, is "Yoga Meditate" from Streamline's
[Ultimate Color](https://www.streamlinehq.com) set, CC BY 4.0
(<https://creativecommons.org/licenses/by/4.0/>); its outline is drawn light in the viewer.
