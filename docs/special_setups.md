# Options for special setups

These options are for particular data sets and run setups. Without them, alibi works as
described in the [README](../README.md); the options below are off, or not available,
unless the files they read are there.

Some read files that a run setup writes next to its output: `run_meta.txt` (the run's
settings) and a per-particle `pid_worker` variable (runs split over several workers).
Others need local data set in the config file (`config/example.toml`): `data.skip_dir`
(the folder of the run scripts, for the havtrykk grid and the run's relative reader
paths), `grids.havtrykk_depth` and `data.steam_file`.

| Flag | Meaning |
|------|---------|
| `--grid havtrykk` | The havtrykk concentration grid (also in `--extra-grids`; needs `grids.havtrykk_depth`) |
| `--start-workers W [W ...]` | Runs split over workers (`pid_worker` in the output): only particles started by these workers; also in the Filter panel |
| `--show-tile-partition` | The workers' areas, from the run's `run_meta.txt` |
| `--show-hysteresis` | The TOPAZ–Norkyst switching bands recorded in `run_meta.txt` |
| `--show-domain-outline` | The run's domain, from `run_meta.txt` |
| `--show-havtrykk-contour`, `--show-havtrykk-mask` | The Havtrykk domain |
| `--show-steam`, `--steam-file` | STEAM ship emissions (`data.steam_file` in the config) |
| `--edge-crop-cells N`, `--cell-assign` | `--grid norkyst`: treat N cells along the grid edge as land; how particles are put in cells |
| `--show-total-mass`, `--show-total-mass-sea`, `--show-total-mass-land` | Mass per cell, all, on sea or on land cells |
| `--show-arakawa-grid`, `--neighbor-radius` | Norkyst rho/u/v points and the velocity arrows around the selected particle |

## Precomputing

For long runs, the period concentration maps can be computed beforehand, in parallel,
without the viewer; the viewer started with the same options on the same file then
opens them at once:

```bash
python conc_stack.py run.nc --mode monthly --grid norkyst --workers 36 --config site.toml
python export_conc_stack.py run.nc --mode monthly --grid norkyst --config site.toml   # to CF NetCDF
python conc_snapshot.py run.nc --grid norkyst --config site.toml   # at one output time, e.g. the sediment at the end
```

The viewer's Concentration panel exports the maps it shows the same way.

These scripts work on the Norkyst v3, TOPAZ5 and havtrykk grids.
