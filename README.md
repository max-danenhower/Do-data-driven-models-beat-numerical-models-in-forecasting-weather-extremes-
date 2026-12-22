# Do data-driven models beat numerical models in forecasting weather extremes?

Code to compare how well numerical and data-driven weather models forecast extremes of 2 m temperature and 10 m wind speed, scored against ERA5.

This repo is a fork of [LeonardoOlivetti's companion code](https://github.com/LeonardoOlivetti/Do-data-driven-models-beat-numerical-models-in-forecasting-weather-extremes-) to:

> Olivetti, L. and Messori, G.: Do data-driven models beat numerical models in forecasting weather extremes? A comparison of IFS HRES, Pangu-Weather, and GraphCast, Geosci. Model Dev., 17, 7915–7962, https://doi.org/10.5194/gmd-17-7915-2024, 2024.

Please cite that paper if you use this code. The method (regional RMSE of extremes, significance tests with errors clustered by grid point and time, scorecards) is theirs. The additions listed below are mine and are not part of their manuscript.

## What I added

- **Refactor so the code works with any models.** Periods, variables, regions and models are all set in [config.py](config.py). The figure and statistics functions take any number of models, and an optional `reference` baseline (or `None`, which compares each model with the mean of all models). Local zarr or NetCDF runs plug in through the same config entries as WeatherBench2 stores.
- **New evaluation periods with operational models.** 2022–2024 (and 2023–2024, 2024) runs of IFS HRES, AIFS and GraphCast from the Earthmover archive, plus ERA5. Fields are regridded to 1.5° with WeatherBench2's conservative regridder ([download_earthmover.py](download_earthmover.py)).
- **My own model runs.** GraphCast (2020, 2022) and FourCastNet3 (2023–2024), plus a 20-member FCN3 ensemble (2024), all run with earth2studio. [test_graphcast_2022.py](test_graphcast_2022.py) checks my GraphCast runs against the reference archives.
- **Ensemble analysis.** Means of member subsets ([make_fcn3_member_means.py](make_fcn3_member_means.py)) show how skill changes with ensemble size. Brier skill scores, fair BSS (Ferro 2014) and reliability diagrams for extreme-event probabilities ([Evaluation_ensemble_probability.py](Evaluation_ensemble_probability.py)).
- **Bias scorecards.** Shows whether models under- or over-forecast the intensity of extremes.
- **Ground-truth statistics.** Where and when the extremes occur in ERA5, how variable each region is, and how many separate events the extreme points come from ([Evaluation_ground_truth.py](Evaluation_ground_truth.py)).
- **Faster significance tests.** A numpy version of the cluster-robust t-test. [verify_significance.py](verify_significance.py) checks that it gives the same results as the original `linearmodels` PanelOLS.
- **Fixes.** The North Pacific box now uses the WeatherBench2 definition (145°E–130°W). The original box wrapped through 0° and covered the Atlantic, Europe and Asia instead. Results are also cached in `results/`, keyed by a hash of their inputs.

## Setup

```bash
conda env create -f environment.yml          # env "weatherbench" (analysis)
```

Downloading from Earthmover needs a separate Python 3.12 env with `arraylake>=1.9` and `weatherbench2`. Run `arraylake auth login` once.

## Usage

Choose the period with the `ESM_PERIOD` environment variable: `2020` (the paper's WeatherBench2 setup), `2022-2024`, `2023-2024` (the default) or `2024`. Choose the models in `ACTIVE_FORECASTS` in [config.py](config.py).

```bash
# 1. Get data into data/
python download_data.py                      # WeatherBench2 / local files, per config.py
python -u download_earthmover.py             # operational models + ERA5 (earthmover env)

# 2. Make figures (written to figs/)
python Evaluation_semi_operational_models.py                     # all figures
python Evaluation_semi_operational_models.py figure_scorecards   # one figure
python Evaluation_ground_truth.py
ESM_PERIOD=2024 python Evaluation_ensemble_probability.py
```

Or from Python:

```python
import Evaluation_semi_operational_models as ev
ev.figure_scorecards('01')                    # RMSE of 1 % extremes vs the reference model
ev.figure_scorecards('01', reference=None)    # vs the mean of all models
ev.figure_bias_scorecards('01')
ev.figure_best_model_table(leads=[3])
ev.figure_gridpoint_best('extremes')          # map of the best model at each grid point
```

## Files

| File | Purpose |
|---|---|
| `config.py` | Period, variables, regions and model sources |
| `download_data.py`, `download_earthmover.py`, `data.py` | Get, regrid and load the data |
| `functions.py` | RMSE, bias and significance tests, plus plotting |
| `Evaluation_semi_operational_models.py` | Scorecards, best-model tables, Q-Q plots, grid-point maps |
| `Evaluation_ground_truth.py` | ERA5 extreme statistics |
| `Evaluation_ensemble_probability.py` | FCN3 ensemble Brier score analysis |
| `Evaluation_reanalysis_models.py` | Original authors' script (not updated) |

## License

See [LICENSE](LICENSE).
