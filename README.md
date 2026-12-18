# Ice-thickness inversion of Swedish glaciers with IGM

Code and configuration of the ice-thickness inversions with the `time_relaxation` module of the Instructed Glacier
Model (IGM). For details on the study and experimental design, refer to the related publication (Wang et al., 2027,
in preparation). IGM and the input data are not included.

## Contents

| Path | Content |
|---|---|
| `experiment/relax_quad.yaml` | IGM experiment used by all runs: relaxation, ice flow and default parameters |
| `user/code/processes/smb_quad/` | target flux divergence, including the ELA constraint |
| `user/code/processes/score_thkobs/` | cost and other scores against the radar data, written to `_igm_score.json` |
| `user/code/inputs/prep_relaxation.py` | preparation of the input fields |
| `user/code/processes/user_common.py` | helpers for user processes inside `time_relaxation` |
| `user/conf/` | default parameters of the user modules |
| `sweep/run_sweep.py` | Optuna driver: each trial runs `igm_run` once per glacier of a study |
| `sweep/sweep_*.yaml` | experiment configurations: parameters, bounds and studies |
| `postprocess_thickness.py` | post-processing into the final thickness and bed maps (GeoTIFF) |

## Installation

IGM 3 with the `time_relaxation` module ([github.com/instructed-glacier-model/igm](https://github.com/instructed-glacier-model/igm))
is installed separately:

```
conda env create -f environment.yml
conda activate igm_relax
pip install -e /path/to/igm
```

Run all commands from the repository root: IGM loads the user modules from `user/` in the working directory.

## Input data

There is one NetCDF file per glacier, `<RGI6-ID>_input.nc`:

- the calibration glaciers go in `data/input_files/`;
- the Sarek region goes in `data/input_files_sarek/`;
- other locations are set with `data_dir` in the sweep configurations.

Each file needs `x`, `y`, `usurf`, `thk` (initial thickness), `mask` (glacier outline), `thkobs` and `topgobs`
(radar thickness and bed, NaN without data) and `spatial_ref` (CRS in the attribute `crs_wkt`).

## Experiments

| | Parameters from | Calibration | Runs on the Sarek calibration glaciers | Sarek region (126 glaciers) |
|---|---|---|---|---|
| EP1 | reference glaciers | `sweep_profile.yaml`: `reference` | `sweep_cross.yaml`: `sarek_with_reference` | `sweep_sarek_region.yaml`: `sarek_region_with_reference` |
| EP2 | reference + Sarek glaciers | `sweep_profile.yaml`: `all_glaciers` | the calibration | `sweep_sarek_region.yaml`: `sarek_region_with_all` |
| EP3 | Sarek glaciers | `sweep_profile.yaml`: `sarek` | the calibration | `sweep_sarek_region.yaml`: `sarek_region_with_sarek` |
| EP4 | each glacier itself (local, high resolution) | `sweep_quad.yaml`: one study per Sarek glacier (`RGI60-08.00090`, ...) | the calibration | |

The EP1 runs and the Sarek-region runs contain the best calibrated parameters, so they can be run without repeating
the calibration.

## Running

```
python sweep/run_sweep.py sweep/<config>.yaml --study <study>             # one study
python sweep/run_sweep.py sweep/<config>.yaml --study <study> --dry-run   # only print the igm_run commands
```

- `--profile rocm` sets the GPU options for AMD GPUs.
- Running a study again adds `n_trials` more trials to it.
- Each study writes to `sweeps_*/<study>/`:
  - one folder per trial and glacier, `<trial>/<RGI6-ID>/`, with `output.nc` and `_igm_score.json`;
  - `trials.csv` with all trials;
  - the Optuna database `optuna.db`.

A single run, with any parameter overridden on the command line:

```
igm_run +experiment=relax_quad inputs.local.filename=RGI60-08.00090_input.nc shared.tau0=0.3
```

For a quick check of the installation, add `assimilations.time_relaxation.time.end=2 processes.iceflow.unified.nbit_init=200`.

## Post-processing

```
python postprocess_thickness.py sweeps_profile/sarek/0120/RGI60-08.00090 [more run folders] --out products/
```

This writes `<RGI6-ID>_thickness.tif` and `<RGI6-ID>_bed.tif` for each run folder.

## Licence

MIT, see [LICENSE](LICENSE).

## Note

The code was written with the assistance of Claude (Anthropic).
