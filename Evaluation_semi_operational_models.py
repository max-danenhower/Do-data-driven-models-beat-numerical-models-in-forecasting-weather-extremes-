#%% Import functions

#exec(open(r'functions.py').read())
#%% Modules and open zarr

#from scipy.io import netcdf
import numpy as np
import pandas as pd
import sys
import xarray as xr
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import mixedlm
import linearmodels as lm
import zarr
import pickle
from functions import prep_all, RMSE_all, tile_depth_all,qqplot_all,qqplot_extreme, RMSE_point_global, plot_RMSE_line_lat, plot_RMSE_magnitude, plot_RMSE_point_global, p_val_cor, tile_comp_plot
from plotnine import *
import patchworklib as pw
import geopandas as gpd


# Define variables and time-range
'''

variables_s = ['2m_temperature','10m_wind_speed']

start = '2020-01-01 00:00:00'
end = '2020-12-16 12:00:00'


#%% ERA5
#ERA5=xr.open_zarr('gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr')
print('opening zarr')
ERA5 = xr.open_zarr(
    'gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr',
    storage_options={"token": "anon"},
    consolidated=True,
)
#Keep only midnight 

ERA5 = ERA5[variables_s].sel( time=slice(start,'2020-12-26 12:00:00'))

print('getting 00 and 12 time steps')
ERA5 = ERA5.where(np.logical_or(ERA5['time.hour'] == 00, ERA5['time.hour'] == 12), drop=True)

#print(ERA5)

print('reading temp and wind')
temp_2m = ERA5[variables_s[0]]
wind_speed = ERA5[variables_s[1]]

#Cosine weights
cos_weights=np.cos(np.deg2rad(ERA5.latitude))
cos_weights=np.tile(cos_weights/np.mean(cos_weights), len(ERA5.time)*len(ERA5.longitude))


#%% IFS HRES truth

HRES_read=xr.open_zarr(
    'gs://weatherbench2/datasets/hres/2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr', 
    storage_options={"token":"anon"},
    consolidated=True,
)

HRES_truth = HRES_read

HRES_truth = HRES_truth[variables_s].sel( time=slice(start,'2020-12-26 12:00:00'))

HRES_truth = HRES_truth.where(np.logical_or(HRES_truth['time.hour'] == 00, HRES_truth['time.hour'] == 12), drop=True)

HRES_truth = HRES_truth.isel(prediction_timedelta = 0)

HRES_truth_temp_2m = HRES_truth[variables_s[0]]
HRES_truth_wind_speed = HRES_truth[variables_s[1]]

#%% IFS HRES prediction

midnights=list(range(4,41,4))

#zarr open

HRES = HRES_read

HRES = HRES[variables_s].sel( time=slice(start,end))

#Keep only midnight 

HRES = HRES.isel(prediction_timedelta = midnights)
HRES = HRES.where(np.logical_or(HRES['time.hour'] == 00, HRES['time.hour'] == 12), drop=True)


HRES_wind_speed = HRES[variables_s[1]]
HRES_temp_2m = HRES[variables_s[0]]

#%% Pangu operational

midnights=list(range(3,41,4))

#zarr open
pangu_oper=xr.open_zarr(
    'gs://weatherbench2/datasets/pangu_hres_init/2020_0012_240x121_equiangular_with_poles_conservative.zarr',
    storage_options={"token":"anon"},
    consolidated=True,
)

# check zarr content
#print(pangu)

#ds.chunksizes

pangu_oper = pangu_oper[variables_s].sel( time=slice(start,end))

#Keep only midnight and noon

pangu_oper = pangu_oper.isel(prediction_timedelta = midnights) 
pangu_oper = pangu_oper.where(np.logical_or(pangu_oper['time.hour'] == 00, pangu_oper['time.hour'] == 12), drop=True)

pangu_wind_speed_oper = pangu_oper[variables_s[1]]
pangu_temp_2m_oper = pangu_oper[variables_s[0]]


#%% graphcast operational

midnights=list(range(3,41,4))

graphcast_oper=xr.open_zarr(
    'gs://weatherbench2/datasets/graphcast_hres_init/2020/date_range_2019-11-16_2021-02-01_12_hours-240x121_equiangular_with_poles_conservative.zarr', 
    storage_options={"token":"anon"},
    consolidated=True,
)

#print(graphcast_oper)

graphcast_oper = graphcast_oper[variables_s].sel( time=slice(start,end))

#Keep only midnight and noon

graphcast_oper = graphcast_oper.isel(prediction_timedelta = midnights) 
graphcast_oper = graphcast_oper.where(np.logical_or(graphcast_oper['time.hour'] == 00, graphcast_oper['time.hour'] == 12), drop=True)
graphcast_wind_speed_oper = graphcast_oper[variables_s[1]]
graphcast_temp_2m_oper = graphcast_oper[variables_s[0]]


temp_2m = xr.open_dataset('2020_data\\temp_2m.nc')
wind_speed = xr.open_dataset('2020_data\\wind_speed.nc')

HRES_temp_2m = xr.open_dataset('2020_data\\hres_temp_2m.nc')
HRES_wind_speed = xr.open_dataset('2020_data\\hres_wind_speed.nc')

HRES_truth_temp_2m = xr.open_dataset('2020_data\\hres_truth_temp_2m.nc')
HRES_truth_wind_speed = xr.open_dataset('2020_data\\hres_truth_wind_speed.nc')

pangu_temp_2m_oper = xr.open_dataset('2020_data\\pangu_temp_2m_oper.nc')
pangu_wind_speed_oper = xr.open_dataset('2020_data\\pangu_wind_speed_oper.nc')

graphcast_temp_2m_oper = xr.open_dataset('2020_data\\graphcast_temp_2m_oper.nc')
graphcast_wind_speed_oper = xr.open_dataset('2020_data\\graphcast_wind_speed_oper.nc')


my_graphcast = xr.open_zarr('graphcast_2020_1p5deg_final.zarr')

### match grids
my_graphcast = my_graphcast.assign_coords(latitude=graphcast_temp_2m_oper.latitude, longitude=graphcast_temp_2m_oper.longitude)


datasets = {
    'era5_temp_2m': temp_2m,
    'era5_wind_speed': wind_speed,
    'hres_temp_2m': HRES_temp_2m,
    'hres_wind_speed': HRES_wind_speed,
    'hres_truth_temp_2m': HRES_truth_temp_2m,
    'hres_truth_wind_speed': HRES_truth_wind_speed,
    'pangu_temp_2m': pangu_temp_2m_oper,
    'pangu_wind_speed': pangu_wind_speed_oper,
    'graphcast_temp_2m': graphcast_temp_2m_oper,
    'graphcast_wind_speed': graphcast_wind_speed_oper,
    'my_graphcast': my_graphcast,   # check BEFORE assign_coords
}

ref_name = 'era5_temp_2m'
ref = datasets[ref_name]

for name, ds in datasets.items():
    for coord in ['latitude', 'longitude']:
        a, b = ds[coord].values, ref[coord].values
        assert a.shape == b.shape, f"{name}.{coord} shape {a.shape} != {b.shape}"
        if not np.array_equal(a, b):
            print(f"{name}.{coord}: max abs diff = {np.abs(a - b).max():.3e}")
            raise AssertionError(f"{name}.{coord} not bit-identical to {ref_name}")

    # the check that matches your actual failure: raises if any label differs at all
    xr.align(ds[['latitude', 'longitude']], ref[['latitude', 'longitude']], join='exact')

print("All lat/lon grids bit-identical; no points will be dropped on alignment.")

my_graphcast_temp_2m_oper = my_graphcast['2m_temperature']
my_graphcast_wind_speed_oper = my_graphcast['10m_wind_speed']

diff = my_graphcast_temp_2m_oper.isel(time=0) - graphcast_temp_2m_oper.isel(time=0)
print('sanity check: my_graphcast_temp_2m_oper - graphcast_temp_2m_oper')
print(diff.latitude.shape, diff.longitude.shape)


#N.B. Remmember to use operational_comp=True throughout (comparison of semi-operational models and not reanalysis models ). Deafult is usually True but double check if something does not work or you get some unexpected results.
# More documentaion is available in the functions file

#dat_temp_1=prep_all(temp_2m, HRES_truth_temp_2m, HRES_temp_2m, pangu_temp_2m_oper, graphcast_temp_2m_oper,days_ahead=1)
dat_temp_3_2020_test=prep_all(temp_2m, HRES_truth_temp_2m, HRES_temp_2m, my_graphcast_temp_2m_oper, graphcast_temp_2m_oper, days_ahead=3)
#dat_temp_5=prep_all(temp_2m, HRES_truth_temp_2m, HRES_temp_2m, pangu_temp_2m_oper, graphcast_temp_2m_oper,days_ahead=5)
#dat_temp_7=prep_all(temp_2m, HRES_truth_temp_2m, HRES_temp_2m, pangu_temp_2m_oper, graphcast_temp_2m_oper,days_ahead=7)
#dat_temp_10=prep_all(temp_2m, HRES_truth_temp_2m, HRES_temp_2m, pangu_temp_2m_oper, graphcast_temp_2m_oper,days_ahead=10)

#dat_wind_1=prep_all(wind_speed, HRES_truth_wind_speed, HRES_wind_speed, pangu_wind_speed_oper, graphcast_wind_speed_oper,days_ahead=1)
dat_wind_3_2020_test=prep_all(wind_speed, HRES_truth_wind_speed, HRES_wind_speed, my_graphcast_wind_speed_oper, graphcast_wind_speed_oper, days_ahead=3)
#dat_wind_5=prep_all(wind_speed, HRES_truth_wind_speed, HRES_wind_speed, pangu_wind_speed_oper, graphcast_wind_speed_oper,days_ahead=5)
#dat_wind_7=prep_all(wind_speed, HRES_truth_wind_speed, HRES_wind_speed, pangu_wind_speed_oper, graphcast_wind_speed_oper,days_ahead=7)
#dat_wind_10=prep_all(wind_speed, HRES_truth_wind_speed, HRES_wind_speed, pangu_wind_speed_oper, graphcast_wind_speed_oper,days_ahead=10)
dat_vars = {
    name: value
    for name, value in globals().copy().items()
    if name.startswith("dat_")
}

# Save to disk
with open("dat_vars_2020_test.pkl", "wb") as f:
    pickle.dump(dat_vars, f)

print(f"Saved {len(dat_vars)} dat results.")



#%% RMSE computation
print('comp 01 temps')
#RMSE_temp_1_01_oper=RMSE_all(dat_temp_1, operational_comp=True, quant=0.01, greater=False)
RMSE_temp_3_01_oper_2020_test=RMSE_all(dat_temp_3_2020_test, operational_comp=True, quant=0.01, greater=False)
#RMSE_temp_5_01_oper=RMSE_all(dat_temp_5, operational_comp=True, quant=0.01, greater=False)
#RMSE_temp_7_01_oper=RMSE_all(dat_temp_7, operational_comp=True, quant=0.01, greater=False)
#RMSE_temp_10_01_oper=RMSE_all(dat_temp_10, operational_comp=True, quant=0.01, greater=False)

print('comp 05 temps')
#RMSE_temp_1_05_oper=RMSE_all(dat_temp_1, operational_comp=True, quant=0.05, greater=False)
RMSE_temp_3_05_oper_2020_test=RMSE_all(dat_temp_3_2020_test, operational_comp=True, quant=0.05, greater=False)
#RMSE_temp_5_05_oper=RMSE_all(dat_temp_5, operational_comp=True, quant=0.05, greater=False)
#RMSE_temp_7_05_oper=RMSE_all(dat_temp_7, operational_comp=True, quant=0.05, greater=False)
#RMSE_temp_10_05_oper=RMSE_all(dat_temp_10, operational_comp=True, quant=0.05, greater=False)
print('comp all temps')
#RMSE_temp_1_00_oper=RMSE_all(dat_temp_1, operational_comp=True, greater=True)
RMSE_temp_3_00_oper_2020_test=RMSE_all(dat_temp_3_2020_test, operational_comp=True, greater=True)
#RMSE_temp_5_00_oper=RMSE_all(dat_temp_5, operational_comp=True, greater=True)
#RMSE_temp_7_00_oper=RMSE_all(dat_temp_7, operational_comp=True, greater=True)
#RMSE_temp_10_00_oper=RMSE_all(dat_temp_10, operational_comp=True, greater=True)
print('comp 95 temps')
#RMSE_temp_1_95_oper=RMSE_all(dat_temp_1, operational_comp=True, quant=0.95, greater=True)
RMSE_temp_3_95_oper_2020_test=RMSE_all(dat_temp_3_2020_test, operational_comp=True, quant=0.95, greater=True)
#RMSE_temp_5_95_oper=RMSE_all(dat_temp_5, operational_comp=True, quant=0.95, greater=True)
#RMSE_temp_7_95_oper=RMSE_all(dat_temp_7, operational_comp=True, quant=0.95, greater=True)
#RMSE_temp_10_95_oper=RMSE_all(dat_temp_10, operational_comp=True, quant=0.95, greater=True)
print('comp 99 temps')
#RMSE_temp_1_99_oper=RMSE_all(dat_temp_1, operational_comp=True, quant=0.99, greater=True)
RMSE_temp_3_99_oper_2020_test=RMSE_all(dat_temp_3_2020_test, operational_comp=True, quant=0.99, greater=True)
#RMSE_temp_5_99_oper=RMSE_all(dat_temp_5, operational_comp=True, quant=0.99, greater=True)
#RMSE_temp_7_99_oper=RMSE_all(dat_temp_7, operational_comp=True, quant=0.99, greater=True)
#RMSE_temp_10_99_oper=RMSE_all(dat_temp_10, operational_comp=True, quant=0.99, greater=True)
print('comp all winds')
#RMSE_wind_1_00_oper=RMSE_all(dat_wind_1, operational_comp=True, greater=True)
RMSE_wind_3_00_oper_2020_test=RMSE_all(dat_wind_3_2020_test, operational_comp=True, greater=True)
#RMSE_wind_5_00_oper=RMSE_all(dat_wind_5, operational_comp=True, greater=True)
#RMSE_wind_7_00_oper=RMSE_all(dat_wind_7, operational_comp=True, greater=True)
#RMSE_wind_10_00_oper=RMSE_all(dat_wind_10, operational_comp=True, greater=True)
print('comp 95 winds')
#RMSE_wind_1_95_oper=RMSE_all(dat_wind_1, operational_comp=True, quant=0.95, greater=True)
RMSE_wind_3_95_oper_2020_test=RMSE_all(dat_wind_3_2020_test, operational_comp=True, quant=0.95, greater=True)
#RMSE_wind_5_95_oper=RMSE_all(dat_wind_5, operational_comp=True, quant=0.95, greater=True)
#RMSE_wind_7_95_oper=RMSE_all(dat_wind_7, operational_comp=True, quant=0.95, greater=True)
#RMSE_wind_10_95_oper=RMSE_all(dat_wind_10, operational_comp=True, quant=0.95, greater=True)
print('comp 99 winds')
#RMSE_wind_1_99_oper=RMSE_all(dat_wind_1, operational_comp=True, quant=0.99, greater=True)
RMSE_wind_3_99_oper_2020_test=RMSE_all(dat_wind_3_2020_test, operational_comp=True, quant=0.99, greater=True)
#RMSE_wind_5_99_oper=RMSE_all(dat_wind_5, operational_comp=True, quant=0.99, greater=True) 
#RMSE_wind_7_99_oper=RMSE_all(dat_wind_7, operational_comp=True, quant=0.99, greater=True)
#RMSE_wind_10_99_oper=RMSE_all(dat_wind_10, operational_comp=True, quant=0.99, greater=True)

# Collect all RMSE results
rmse_results = {
    name: value
    for name, value in globals().copy().items()
    if name.startswith("RMSE_")
}

# Save to disk
with open("rmse_results_2020_test.pkl", "wb") as f:
    pickle.dump(rmse_results, f)

print(f"Saved {len(rmse_results)} RMSE results.")
'''

with open("rmse_results.pkl", "rb") as f:
    rmse_results = pickle.load(f)

globals().update(rmse_results)

# dat pickle (~5 GB) is only needed for distribution_stats / blur_metrics, not for the scorecards
with open("dat_vars.pkl", "rb") as f:
    dat_vars = pickle.load(f)

globals().update(dat_vars)

'''
def compare_my_graphcast(suffix="_2020_test", regions=None, plot=True):
    """Compare my GraphCast (stored in the 'Pangu' column) vs WeatherBench GraphCast ('Graphcast' column), 3-day lead.
    Positive % diff = my GraphCast has higher RMSE than WeatherBench's."""
    import matplotlib.pyplot as plt

    names = sorted(n for n, v in globals().items()
                   if n.startswith("RMSE_") and n.endswith(suffix) and isinstance(v, pd.DataFrame))
    pct = {}
    raw = {}
    for name in names:
        df = globals()[name]
        mine = df['Pangu'].astype(float)
        wb = df['HRES'].astype(float)
        out = pd.DataFrame({
            'HRES': df['HRES'].astype(float),
            'My GC': mine,
            'WB GC': wb,
            'diff': mine - wb,
            '% diff': (mine - wb) / wb * 100,
        })
        if regions is not None:
            out = out.loc[regions]
        label = name.removeprefix("RMSE_").removesuffix(suffix)  # e.g. temp_3_99_oper
        pct[label] = out['% diff']
        raw[label] = out[['HRES', 'My GC', 'WB GC']]
        print(f"\n=== {label}  (units: {'K' if 'temp' in label else 'm/s'}) ===")
        print(out.round(3).to_string())

    pct = pd.DataFrame(pct)
    print("\n=== % diff summary (My GC vs WB GC), rows=region, cols=case ===")
    print(pct.round(1).to_string())

    if plot and not pct.empty:
        lim = max(1.0, np.nanmax(np.abs(pct.values)))
        fig, ax = plt.subplots(figsize=(1.4 * pct.shape[1] + 3, 0.45 * pct.shape[0] + 2))
        im = ax.imshow(pct.values, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
        ax.set_xticks(range(pct.shape[1]), pct.columns, rotation=45, ha='right')
        ax.set_yticks(range(pct.shape[0]), pct.index)
        for i in range(pct.shape[0]):
            for j in range(pct.shape[1]):
                ax.text(j, i, f"{pct.values[i, j]:.1f}", ha='center', va='center', fontsize=8)
        fig.colorbar(im, ax=ax, label='% RMSE diff: my GraphCast vs WeatherBench GraphCast')
        ax.set_title('3-day lead, 2020')
        fig.tight_layout()

        # Side-by-side raw RMSE: one panel per case, grouped bars per region
        n = len(raw)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        fig2, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.5 * nrows), squeeze=False)
        colors = {'HRES': '#BBBBBB', 'My GC': '#40B0A6', 'WB GC': '#E1BA6A'}
        width = 0.27
        for ax2, (label, df_raw) in zip(axes.flat, raw.items()):
            x = np.arange(len(df_raw))
            for k, col in enumerate(['HRES', 'My GC', 'WB GC']):
                ax2.bar(x + (k - 1) * width, df_raw[col].values, width, label=col, color=colors[col])
            ax2.set_xticks(x, df_raw.index, rotation=60, ha='right', fontsize=8)
            ax2.set_ylabel(f"RMSE ({'K' if 'temp' in label else 'm/s'})")
            ax2.set_title(label)
            ax2.grid(axis='y', alpha=0.3)
        for ax2 in list(axes.flat)[n:]:
            ax2.set_visible(False)
        axes.flat[0].legend()
        fig2.suptitle('RMSE: my GraphCast vs WeatherBench GraphCast (3-day lead, 2020)')
        fig2.tight_layout()

        #plt.show()

    return pct


# pct_diff_my_vs_wb = compare_my_graphcast()


REGIONS = ['Northern Hemisphere', 'Southern Hemisphere', 'Tropics', 'Extra-Tropics', 'Arctic', 'Antarctic',
           'Europe', 'North America', 'North Atlantic', 'North Pacific', 'East Asia', 'AusNZ', 'Global']


MODELS = {'ERA5': 0, 'My GC': 3, 'WB GC': 4}   # positions in each prep_all region tuple


def _field(x):
    """prep_all stores Datasets for some models and DataArrays for others; return a float DataArray."""
    if isinstance(x, xr.Dataset):
        x = x[list(x.data_vars)[0]]
    return x.astype('float64')


def _global_fields(dat_tot):
    """Load each model's Global field once (dat_tot[24] = Global region)."""
    return {m: _field(dat_tot[24][i]).load() for m, i in MODELS.items()}


def _region(da, dat_tot, r):
    """Cut region r out of a global field using that region's own lat/lon coords from prep_all."""
    reg = dat_tot[2 * r][0]
    return da.sel(latitude=reg.latitude.values, longitude=reg.longitude.values)


def _coslat(da):
    return np.cos(np.deg2rad(da.latitude))


def distribution_stats(dat_tot, var_label, ks=True):
    """Descriptive stats of the forecast fields for my GraphCast vs WeatherBench GraphCast, per region.
    dat_tot is a prep_all() output, e.g. dat_temp_3_2020_test.
    0 = ERA5, 3 = my GraphCast (AI_det_1 / 'Pangu' slot), 4 = WB GraphCast (AI_det_2).
    Mean and std are cos(lat)-weighted; min/max are plain; KS distance is unweighted."""
    fields = _global_fields(dat_tot)
    rows = []
    for r, region in enumerate(REGIONS):
        sub = {m: _region(da, dat_tot, r) for m, da in fields.items()}
        for model, da in sub.items():
            w = _coslat(da)
            mean = da.weighted(w).mean()
            std = np.sqrt(((da - mean) ** 2).weighted(w).mean())
            rows.append({'Region': region, 'Model': model,
                         'mean': float(mean), 'std': float(std),
                         'min': float(da.min()), 'max': float(da.max())})
        if ks:
            a = sub['My GC'].values.ravel()
            b = sub['WB GC'].values.ravel()
            # KS distance between the two GraphCast distributions (0 = identical, 1 = disjoint).
            # p-values are not reported: with millions of points, any tiny difference is "significant".
            rows.append({'Region': region, 'Model': 'KS D (My vs WB)',
                         'mean': stats.ks_2samp(a[~np.isnan(a)], b[~np.isnan(b)]).statistic})

    out = pd.DataFrame(rows).set_index(['Region', 'Model'])
    units = 'K' if 'temp' in var_label else 'm/s'
    print(f"\n=== Distribution stats: {var_label} ({units}), 3-day lead ===")
    with pd.option_context('display.max_rows', None):
        print(out.round(3).to_string(na_rep=''))
    return out


# dist_temp_3 = distribution_stats(dat_temp_3_2020_test, 'temp_3')
# dist_wind_3 = distribution_stats(dat_wind_3_2020_test, 'wind_3')


def blur_metrics(dat_tot, var_label, spec_lat=60, plot=True):
    """Cheap smoothness diagnostics; a blurrier forecast scores LOWER than ERA5 on all of them.
    1. Spatial std: per-timestep cos(lat)-weighted std over the region's grid, averaged over time
       (how much structure the map has at each moment).
    2. Gradient magnitude: mean |grad x| per 100 km (periodic in longitude, poles excluded).
       Most sensitive to small-scale sharpness.
    3. Zonal power spectrum: FFT along longitude for |lat| <= spec_lat, power averaged over time and
       (cos-lat weighted) latitude. Blurring shows up as a drop-off at high wavenumbers vs ERA5."""
    import matplotlib.pyplot as plt

    fields = _global_fields(dat_tot)
    R = 6371.0  # km
    units = 'K' if 'temp' in var_label else 'm/s'

    # --- gradient magnitude on the global grid (computed once, then sliced per region) ---
    grads = {}
    for m, da in fields.items():
        dlat = np.deg2rad(abs(float(da.latitude[1] - da.latitude[0])))
        dlon = np.deg2rad(float(da.longitude[1] - da.longitude[0]))
        coslat = _coslat(da)
        dx = (da.roll(longitude=-1) - da.roll(longitude=1)) / (2 * dlon * R * coslat)
        dy = (da.shift(latitude=-1) - da.shift(latitude=1)) / (2 * dlat * R)
        grads[m] = (np.sqrt(dx ** 2 + dy ** 2) * 100).where(np.abs(da.latitude) < 89)

    rows = []
    for r, region in enumerate(REGIONS):
        for m in MODELS:
            da = _region(fields[m], dat_tot, r)
            g = _region(grads[m], dat_tot, r)
            w = _coslat(da)
            sp = ('latitude', 'longitude')
            m_t = da.weighted(w).mean(sp)
            sstd = float(np.sqrt(((da - m_t) ** 2).weighted(w).mean(sp)).mean())
            rows.append({'Region': region, 'Model': m, 'spatial std': sstd,
                         'grad /100km': float(g.weighted(w).mean())})
    out = pd.DataFrame(rows).set_index(['Region', 'Model'])
    for col in ['spatial std', 'grad /100km']:
        era5 = out[col].xs('ERA5', level='Model')
        out[col + ' / ERA5'] = out[col] / era5.reindex(out.index.get_level_values('Region')).values

    print(f"\n=== Blur metrics: {var_label} ({units}), 3-day lead.  Ratio < 1 = smoother than ERA5 ===")
    with pd.option_context('display.max_rows', None):
        print(out.round(3).to_string())

    # --- zonal power spectrum ---
    spec = {}
    for m, da in fields.items():
        band = da.where(np.abs(da.latitude) <= spec_lat, drop=True).transpose(..., 'latitude', 'longitude')
        x = band.values.reshape(-1, band.sizes['latitude'], band.sizes['longitude'])
        P = np.nanmean(np.abs(np.fft.rfft(x, axis=-1)) ** 2, axis=0)          # (lat, k)
        wl = _coslat(band).values[:, None]
        spec[m] = (P * wl).sum(0) / wl.sum()
    k = np.arange(len(spec['ERA5']))

    print(f"\nZonal spectrum ratio vs ERA5 (|lat| <= {spec_lat}), mean over wavenumber bands:")
    bands = [(1, 10), (11, 40), (41, k[-1])]
    tbl = pd.DataFrame({m: [np.mean(spec[m][a:b + 1] / spec['ERA5'][a:b + 1]) for a, b in bands]
                        for m in ['My GC', 'WB GC']},
                       index=[f"k {a}-{b}" for a, b in bands])
    print(tbl.round(3).to_string())

    if plot:
        colors = {'ERA5': 'black', 'My GC': '#40B0A6', 'WB GC': '#E1BA6A'}
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
        for m in MODELS:
            a1.loglog(k[1:], spec[m][1:], label=m, color=colors[m])
        a1.set_ylabel(f'zonal power ({units}$^2$)')
        a1.legend(); a1.grid(alpha=0.3, which='both')
        for m in ['My GC', 'WB GC']:
            a2.semilogx(k[1:], spec[m][1:] / spec['ERA5'][1:], label=m, color=colors[m])
        a2.axhline(1, color='black', lw=0.8)
        a2.set_ylabel('ratio to ERA5'); a2.set_xlabel('zonal wavenumber k')
        a2.grid(alpha=0.3, which='both')
        fig.suptitle(f'{var_label}: zonal power spectrum, |lat| <= {spec_lat}, 3-day lead')
        fig.tight_layout()
        plt.show()

    return out, spec


# blur_temp_3, spec_temp_3 = blur_metrics(dat_temp_3_2020_test, 'temp_3')
# blur_wind_3, spec_wind_3 = blur_metrics(dat_wind_3_2020_test, 'wind_3')


#%% Scorecard inputs: only 3-day RMSE exists for the 2020 test run.
# Alias the 3-day frames to the names the scorecard code expects; fill other lead times with zeros.
# Reminder: in the 2020 test run the 'Pangu' column holds MY GraphCast and 'Graphcast' holds WeatherBench GraphCast.
def _zeros_like(df):
    z = df.copy()
    z.loc[:, :] = 0.0
    return z

for _var, _quants in [('temp', ['01', '05', '00', '95', '99']), ('wind', ['00', '95', '99'])]:
    for _q in _quants:
        _d3 = globals()[f'RMSE_{_var}_3_{_q}_oper_2020_test']
        globals()[f'RMSE_{_var}_3_{_q}_oper'] = _d3
        for _day in [1, 5, 7, 10]:
            globals()[f'RMSE_{_var}_{_day}_{_q}_oper'] = _zeros_like(_d3)


# Display labels. functions.py hardcodes 'Pangu'/'Graphcast' (it overwrites the index / fixes the categories),
# so instead of renaming the data we rename the Model categories on the ggplot each function returns.
MODEL_LABELS = {'Pangu': 'GraphCast - Me', 'Graphcast': 'GraphCast - WB2'}
LABEL_COLORS = {'HRES': '#DDDDDD', 'GraphCast - Me': '#40B0A6', 'GraphCast - WB2': '#E1BA6A'}


def _relabel(p):
    p.data['Model'] = p.data['Model'].cat.rename_categories(MODEL_LABELS)
    return p


# tile_depth_all calls plot_tile_depth through the functions module, so wrap it there (in memory only, file untouched)
import functions as _fn
_orig_plot_tile_depth = _fn.plot_tile_depth
_fn.plot_tile_depth = lambda *a, **k: _relabel(_orig_plot_tile_depth(*a, **k))


def _tile_comp_3day(*args, **kwargs):
    """tile_comp_plot, but keep only the 3-day column (otherwise idxmin over the zero-filled
    lead times picks HRES and shows it as best) and apply the display labels."""
    p = tile_comp_plot(*args, **kwargs)
    p.data = p.data[p.data['Day_quant'] == '3 days'].copy()
    return _relabel(p) + scale_fill_manual(values=LABEL_COLORS, drop=False)


#%%Scorecards

tile_depth_temp_01=tile_depth_all(RMSE_temp_1_01_oper, RMSE_temp_3_01_oper, RMSE_temp_5_01_oper, RMSE_temp_7_01_oper, RMSE_temp_10_01_oper, "Cold extremes")
tile_depth_temp_99=tile_depth_all(RMSE_temp_1_99_oper, RMSE_temp_3_99_oper, RMSE_temp_5_99_oper, RMSE_temp_7_99_oper, RMSE_temp_10_99_oper, "Hot extremes")
tile_depth_wind_99=tile_depth_all(RMSE_wind_1_99_oper, RMSE_wind_3_99_oper, RMSE_wind_5_99_oper, RMSE_wind_7_99_oper, RMSE_wind_10_99_oper, "Wind extremes")

tile_depth_temp_01.set_index("a", fontsize=50)
tile_depth_temp_99.set_index("b", fontsize=50)
tile_depth_wind_99.set_index("c", fontsize=50)
print('saving scorecard 01')
(tile_depth_temp_01|tile_depth_temp_99|tile_depth_wind_99).savefig('figs/01_rmse_scorecard_2020_test.png')

tile_depth_temp_05=tile_depth_all(RMSE_temp_1_05_oper, RMSE_temp_3_05_oper, RMSE_temp_5_05_oper, RMSE_temp_7_05_oper, RMSE_temp_10_05_oper, "Cold extremes")
tile_depth_temp_95=tile_depth_all(RMSE_temp_1_95_oper, RMSE_temp_3_95_oper, RMSE_temp_5_95_oper, RMSE_temp_7_95_oper, RMSE_temp_10_95_oper, "Hot extremes")
tile_depth_wind_95=tile_depth_all(RMSE_wind_1_95_oper, RMSE_wind_3_95_oper, RMSE_wind_5_95_oper, RMSE_wind_7_95_oper, RMSE_wind_10_95_oper, "Wind extremes")

tile_depth_temp_05.set_index("a", fontsize=50)
tile_depth_temp_95.set_index("b", fontsize=50)
tile_depth_wind_95.set_index("c", fontsize=50)
print('saving scorecard 05')
(tile_depth_temp_05|tile_depth_temp_95|tile_depth_wind_95).savefig('figs/05_rmse_scorecard_2020_test.png')


tile_depth_temp_00=tile_depth_all(RMSE_temp_1_00_oper, RMSE_temp_3_00_oper, RMSE_temp_5_00_oper, RMSE_temp_7_00_oper, RMSE_temp_10_00_oper, "2m temperature")
tile_depth_wind_00=tile_depth_all(RMSE_wind_1_00_oper, RMSE_wind_3_00_oper, RMSE_wind_5_00_oper, RMSE_wind_7_00_oper, RMSE_wind_10_00_oper, "10m windspeed")

tile_depth_temp_00.set_index("a", fontsize=50)
tile_depth_wind_00.set_index("b", fontsize=50)
print('saving scorecard all')
(tile_depth_temp_00|tile_depth_wind_00).savefig('figs/all_rmse_scorecard_2020_test.png')

# Tile best model table

model_colors = LABEL_COLORS

#Tile figure
RMSE_tile_temp_05=pw.load_ggplot(_tile_comp_3day(RMSE_temp_1_05_oper,RMSE_temp_3_05_oper,RMSE_temp_5_05_oper,RMSE_temp_7_05_oper,RMSE_temp_10_05_oper)+\
    ggtitle("Cold extremes 5%")+\
    scale_fill_manual(values=model_colors, guide=False))
    
    
RMSE_tile_temp_01=pw.load_ggplot(_tile_comp_3day(RMSE_temp_1_01_oper,RMSE_temp_3_01_oper,RMSE_temp_5_01_oper,RMSE_temp_7_01_oper,RMSE_temp_10_01_oper)+\
    ggtitle("Cold extremes 1%")+\
    scale_fill_manual(values=model_colors, guide=False))
    
RMSE_tile_temp_global=pw.load_ggplot(_tile_comp_3day(RMSE_temp_1_00_oper,RMSE_temp_3_00_oper,RMSE_temp_5_00_oper,RMSE_temp_7_00_oper,RMSE_temp_10_00_oper)+\
    ggtitle("2m temperature: all observations"))
    
RMSE_tile_temp_95=pw.load_ggplot(_tile_comp_3day(RMSE_temp_1_95_oper,RMSE_temp_3_95_oper,RMSE_temp_5_95_oper,RMSE_temp_7_95_oper,RMSE_temp_10_95_oper)+\
    ggtitle("Hot extremes 5%")+\
    scale_fill_manual(values=model_colors, guide=False))
    
RMSE_tile_temp_99=pw.load_ggplot(_tile_comp_3day(RMSE_temp_1_99_oper,RMSE_temp_3_99_oper,RMSE_temp_5_99_oper,RMSE_temp_7_99_oper,RMSE_temp_10_99_oper)+\
    ggtitle("Hot extremes 1%")+\
    scale_fill_manual(values=model_colors, guide=False))
    
RMSE_tile_wind_global=pw.load_ggplot(_tile_comp_3day(RMSE_wind_1_00_oper,RMSE_wind_3_00_oper,RMSE_wind_5_00_oper,RMSE_wind_7_00_oper,RMSE_wind_10_00_oper)+\
    ggtitle("10m windspeed: all observations"))
    
RMSE_tile_wind_95=pw.load_ggplot(_tile_comp_3day(RMSE_wind_1_95_oper,RMSE_wind_3_95_oper,RMSE_wind_5_95_oper,RMSE_wind_7_95_oper,RMSE_wind_10_95_oper)+\
    ggtitle("Windspeed extremes 5%")+\
    scale_fill_manual(values=model_colors, guide=False))
    
RMSE_tile_wind_99=pw.load_ggplot(_tile_comp_3day(RMSE_wind_1_99_oper,RMSE_wind_3_99_oper,RMSE_wind_5_99_oper,RMSE_wind_7_99_oper,RMSE_wind_10_99_oper)+\
    ggtitle("Windspeed extremes 1%")+\
    scale_fill_manual(values=model_colors, guide=False))
    
RMSE_tile_temp_05.set_index("a", fontsize=30)
RMSE_tile_temp_01.set_index("d", fontsize=30)
RMSE_tile_temp_global.set_index("g", fontsize=30)
RMSE_tile_temp_95.set_index("b", fontsize=30)
RMSE_tile_temp_99.set_index("e", fontsize=30) 
RMSE_tile_wind_global.set_index("h", fontsize=30)  
RMSE_tile_wind_95.set_index("c", fontsize=30)  
RMSE_tile_wind_99.set_index("f", fontsize=30)    
print('saving best model table')
((RMSE_tile_temp_05|RMSE_tile_temp_95|RMSE_tile_wind_95)/(RMSE_tile_temp_01|RMSE_tile_temp_99|RMSE_tile_wind_99)/(RMSE_tile_temp_global|RMSE_tile_wind_global)).savefig('figs/best_model_table_2020_test.png')



#%% QQ-plots

model_colors = {'HRES': '#DDDDDD', 'Pangu': '#40B0A6', 'Fuxi': '#99DDFF', 'Graphcast':'#E1BA6A'}

# Regional QQ plots, 5-day lead. Each call writes two files:
#   <prefix>_regions.png  (12 regions)   and   <prefix>_macro.png  (6 macro regions)
qq_runs = [
    # (data,       lead, var,    tail,   quant, greater, temperature)
    (dat_temp_5, 5, 'temp', 'cold', 0.1, False, True),
    (dat_temp_5, 5, 'temp', 'hot',  0.9, True,  True),
    (dat_wind_5, 5, 'wind', 'high', 0.9, True,  False),
]
print('=== QQ plots: starting ===')
for i, (dat, lead, var, tail, quant, greater, temperature) in enumerate(qq_runs, 1):
    prefix = f'figs/qqplot_{var}_{lead}d_{tail}_q{int(quant*100):02d}'
    print(f'[QQ {i}/{len(qq_runs)}] {var} {tail} q={quant}, {lead}-day lead: building 12 regional panels...')
    qqplot_all(dat, quant=quant, greater=greater, temperature=temperature,
               fig_prefix=prefix).savefig(f'{prefix}_regions.png')
    print(f'[QQ {i}/{len(qq_runs)}] saved {prefix}_macro.png and {prefix}_regions.png')
print('=== QQ plots: done ===')


# Global QQ plots across all lead times (disabled for now)

qq_co_01=pw.load_ggplot((qqplot_extreme(dat_temp_1[25] ,quant=0.1, greater=False, operational_comp=True)+labs(title=" ")))
qq_co_03=pw.load_ggplot((qqplot_extreme(dat_temp_3[25] ,quant=0.1, greater=False, operational_comp=True)+labs(title=" ")))
qq_co_05=pw.load_ggplot((qqplot_extreme(dat_temp_5[25] ,quant=0.1, greater=False, operational_comp=True)+labs(title=" ")))
qq_co_07=pw.load_ggplot((qqplot_extreme(dat_temp_7[25] ,quant=0.1, greater=False, operational_comp=True)+labs(title=" ")))
qq_co_10=pw.load_ggplot((qqplot_extreme(dat_temp_10[25] ,quant=0.1, greater=False, operational_comp=True)+labs(title=" ")))

qq_wa_01=pw.load_ggplot((qqplot_extreme(dat_temp_1[25] ,quant=0.9, greater=True, operational_comp=True)+labs(title=" ")))
qq_wa_03=pw.load_ggplot((qqplot_extreme(dat_temp_3[25] ,quant=0.9, greater=True, operational_comp=True)+labs(title=" ")))
qq_wa_05=pw.load_ggplot((qqplot_extreme(dat_temp_5[25] ,quant=0.9, greater=True, operational_comp=True)+labs(title=" ")))
qq_wa_07=pw.load_ggplot((qqplot_extreme(dat_temp_7[25] ,quant=0.9, greater=True, operational_comp=True)+labs(title=" ")))
qq_wa_10=pw.load_ggplot((qqplot_extreme(dat_temp_10[25] ,quant=0.9, greater=True, operational_comp=True)+labs(title=" ")))

qq_wi_01=pw.load_ggplot((qqplot_extreme(dat_wind_1[25] ,quant=0.9, greater=True, operational_comp=True, guide_true=True)+labs(title=" ")))
qq_wi_03=pw.load_ggplot((qqplot_extreme(dat_wind_3[25] ,quant=0.9, greater=True, operational_comp=True, guide_true=True)+labs(title=" ")))
qq_wi_05=pw.load_ggplot((qqplot_extreme(dat_wind_5[25] ,quant=0.9, greater=True, operational_comp=True, guide_true=True)+labs(title=" ")))
qq_wi_07=pw.load_ggplot((qqplot_extreme(dat_wind_7[25] ,quant=0.9, greater=True, operational_comp=True, guide_true=True)+labs(title=" ")))
qq_wi_10=pw.load_ggplot((qqplot_extreme(dat_wind_10[25] ,quant=0.9, greater=True, operational_comp=True, guide_true=True)+labs(title=" ")))


qq_co_01.set_index("a", fontsize=30)
qq_co_03.set_index("d", fontsize=30)
qq_co_05.set_index("g", fontsize=30)
qq_co_07.set_index("j", fontsize=30)
qq_co_10.set_index("m", fontsize=30)

qq_wa_01.set_index("b", fontsize=30)
qq_wa_03.set_index("e", fontsize=30)
qq_wa_05.set_index("h", fontsize=30)
qq_wa_07.set_index("k", fontsize=30)
qq_wa_10.set_index("n", fontsize=30)

qq_wi_01.set_index("c", fontsize=30)
qq_wi_03.set_index("f", fontsize=30)
qq_wi_05.set_index("i", fontsize=30)
qq_wi_07.set_index("l", fontsize=30)
qq_wi_10.set_index("o", fontsize=30)

qq_co=qq_co_01/qq_co_03/qq_co_05/qq_co_07/qq_co_10
qq_wa=qq_wa_01/qq_wa_03/qq_wa_05/qq_wa_07/qq_wa_10
qq_wi=qq_wi_01/qq_wi_03/qq_wi_05/qq_wi_07/qq_wi_10

qq_co.set_suptitle("Cold extremes", size=32, fontweight='bold')
qq_wa.set_suptitle("Hot extremes", size=32, fontweight='bold')
qq_wi.set_suptitle("Windspeed extremes", size=32, fontweight='bold')

qq_world=(qq_co|qq_wa|qq_wi)
qq_world.savefig('figs/qqplot_global_all_leads.png')
'''



#%% Figures grid-point level significance and magnitude


print('=== Grid-point figures: starting ===')
print('[grid] loading world map...')
#world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
world = gpd.read_file("https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip")
# The map plotting functions in functions.py reference a module-level `world`; inject it there.
import functions as _functions
_functions.world = world

print('[grid 1-day] computing grid-point RMSE + significance (5 cases)...')
te_1_00=RMSE_point_global(dat_temp_1[24], dat_temp_1[25], quant=0.00, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
co_1_05=RMSE_point_global(dat_temp_1[24], dat_temp_1[25], quant=0.05, greater=False, HRES_ground=False, operational_comp=True, fixed_number=False)
wa_1_95=RMSE_point_global(dat_temp_1[24], dat_temp_1[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
wi_1_00=RMSE_point_global(dat_wind_1[24], dat_wind_1[25], quant=0.00, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
wi_1_95=RMSE_point_global(dat_wind_1[24], dat_wind_1[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)


model_colors = {'HRES': 'red', 'Pangu': '#40B0A6', 'Fuxi': '#99DDFF', 'Graphcast':'#E1BA6A', 'DL':'blue'}
_functions.model_colors = model_colors  # plot_RMSE_line_lat uses a module-level model_colors

print('[grid 1-day] p-value correction + plotting maps...')
te_1_00=p_val_cor(te_1_00)
wi_1_00=p_val_cor(wi_1_00)

co_1_05=p_val_cor(co_1_05)
wa_1_95=p_val_cor(wa_1_95)
wi_1_95=p_val_cor(wi_1_95)

pl_co_1_05=plot_RMSE_point_global(co_1_05)
pl_wa_1_95=plot_RMSE_point_global(wa_1_95)
pl_wi_1_95=plot_RMSE_point_global(wi_1_95,guide_true=True)

pl_te_1_00=plot_RMSE_point_global(te_1_00)
pl_wi_1_00=plot_RMSE_point_global(wi_1_00,guide_true=True)

pl_co_1_05_magnitude=plot_RMSE_magnitude(co_1_05)
pl_wa_1_95_magnitude=plot_RMSE_magnitude(wa_1_95)
pl_wi_1_95_magnitude=plot_RMSE_magnitude(wi_1_95)

pl_te_1_00_magnitude=plot_RMSE_magnitude(te_1_00)
pl_wi_1_00_magnitude=plot_RMSE_magnitude(wi_1_00)


print('[grid 1-day] computing latitude RMSE lines...')
co_1_05_lat=RMSE_point_global(dat_temp_1[24], dat_temp_1[25], quant=0.05, greater=False, HRES_ground=False, operational_comp=True, fixed_number=False,along_lat=True)
wa_1_95_lat=RMSE_point_global(dat_temp_1[24], dat_temp_1[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False,along_lat=True)
wi_1_95_lat=RMSE_point_global(dat_wind_1[24], dat_wind_1[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False, along_lat=True)

pl_co_1_05_lat=plot_RMSE_line_lat(co_1_05_lat)
pl_wa_1_95_lat=plot_RMSE_line_lat(wa_1_95_lat)
pl_wi_1_95_lat=plot_RMSE_line_lat(wi_1_95_lat,guide_true=True)
    
    
print('[grid 3-day] computing grid-point RMSE + significance (5 cases)...')
te_3_00=RMSE_point_global(dat_temp_3[24], dat_temp_3[25], quant=0.00, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
co_3_05=RMSE_point_global(dat_temp_3[24], dat_temp_3[25], quant=0.05, greater=False, HRES_ground=False, operational_comp=True, fixed_number=False)
wa_3_95=RMSE_point_global(dat_temp_3[24], dat_temp_3[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
wi_3_00=RMSE_point_global(dat_wind_3[24], dat_wind_3[25], quant=0.00, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
wi_3_95=RMSE_point_global(dat_wind_3[24], dat_wind_3[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)


print('[grid 3-day] p-value correction + plotting maps...')
te_3_00=p_val_cor(te_3_00)
wi_3_00=p_val_cor(wi_3_00)

co_3_05=p_val_cor(co_3_05)
wa_3_95=p_val_cor(wa_3_95)
wi_3_95=p_val_cor(wi_3_95)

pl_co_3_05=plot_RMSE_point_global(co_3_05)
pl_wa_3_95=plot_RMSE_point_global(wa_3_95)
pl_wi_3_95=plot_RMSE_point_global(wi_3_95,guide_true=True)

pl_te_3_00=plot_RMSE_point_global(te_3_00)
pl_wi_3_00=plot_RMSE_point_global(wi_3_00,guide_true=True)

pl_co_3_05_magnitude=plot_RMSE_magnitude(co_3_05)
pl_wa_3_95_magnitude=plot_RMSE_magnitude(wa_3_95)
pl_wi_3_95_magnitude=plot_RMSE_magnitude(wi_3_95)

pl_te_3_00_magnitude=plot_RMSE_magnitude(te_3_00)
pl_wi_3_00_magnitude=plot_RMSE_magnitude(wi_3_00)

print('[grid 3-day] computing latitude RMSE lines...')
co_3_05_lat=RMSE_point_global(dat_temp_3[24], dat_temp_3[25], quant=0.05, greater=False, HRES_ground=False, operational_comp=True, fixed_number=False,along_lat=True)
wa_3_95_lat=RMSE_point_global(dat_temp_3[24], dat_temp_3[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False,along_lat=True)
wi_3_95_lat=RMSE_point_global(dat_wind_3[24], dat_wind_3[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False, along_lat=True)

pl_co_3_05_lat=plot_RMSE_line_lat(co_3_05_lat)
pl_wa_3_95_lat=plot_RMSE_line_lat(wa_3_95_lat)
pl_wi_3_95_lat=plot_RMSE_line_lat(wi_3_95_lat,guide_true=True)


print('[grid 5-day] computing grid-point RMSE + significance (5 cases)...')
te_5_00=RMSE_point_global(dat_temp_5[24], dat_temp_5[25], quant=0.00, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False, ML_vs_IFS=True, robust=True)
co_5_05=RMSE_point_global(dat_temp_5[24], dat_temp_5[25], quant=0.05, greater=False, HRES_ground=False, operational_comp=True, fixed_number=False, ML_vs_IFS=True, robust=True)
wa_5_95=RMSE_point_global(dat_temp_5[24], dat_temp_5[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False, ML_vs_IFS=True, robust=True)
wi_5_00=RMSE_point_global(dat_wind_5[24], dat_wind_5[25], quant=0.00, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False, ML_vs_IFS=True, robust=True)
wi_5_95=RMSE_point_global(dat_wind_5[24], dat_wind_5[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False, ML_vs_IFS=True, robust=True)


print('[grid 5-day] p-value correction + plotting maps...')
te_5_00=p_val_cor(te_5_00)
wi_5_00=p_val_cor(wi_5_00)

co_5_05=p_val_cor(co_5_05)
wa_5_95=p_val_cor(wa_5_95)
wi_5_95=p_val_cor(wi_5_95)

pl_co_5_05=plot_RMSE_point_global(co_5_05)
pl_wa_5_95=plot_RMSE_point_global(wa_5_95)
pl_wi_5_95=plot_RMSE_point_global(wi_5_95,guide_true=True)

pl_te_5_00=plot_RMSE_point_global(te_5_00)
pl_wi_5_00=plot_RMSE_point_global(wi_5_00,guide_true=True)

pl_co_5_05_magnitude=plot_RMSE_magnitude(co_5_05)
pl_wa_5_95_magnitude=plot_RMSE_magnitude(wa_5_95)
pl_wi_5_95_magnitude=plot_RMSE_magnitude(wi_5_95)

pl_te_5_00_magnitude=plot_RMSE_magnitude(te_5_00)
pl_wi_5_00_magnitude=plot_RMSE_magnitude(wi_5_00)

    
    
print('[grid 7-day] computing grid-point RMSE + significance (5 cases)...')
te_7_00=RMSE_point_global(dat_temp_7[24], dat_temp_7[25], quant=0.00, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
co_7_05=RMSE_point_global(dat_temp_7[24], dat_temp_7[25], quant=0.05, greater=False, HRES_ground=False, operational_comp=True, fixed_number=False)
wa_7_95=RMSE_point_global(dat_temp_7[24], dat_temp_7[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
wi_7_00=RMSE_point_global(dat_wind_7[24], dat_wind_7[25], quant=0.00, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
wi_7_95=RMSE_point_global(dat_wind_7[24], dat_wind_7[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)


print('[grid 7-day] p-value correction + plotting maps...')
te_7_00=p_val_cor(te_7_00)
wi_7_00=p_val_cor(wi_7_00)
co_7_05=p_val_cor(co_7_05)
wa_7_95=p_val_cor(wa_7_95)
wi_7_95=p_val_cor(wi_7_95)

pl_co_7_05=plot_RMSE_point_global(co_7_05)
pl_wa_7_95=plot_RMSE_point_global(wa_7_95)
pl_wi_7_95=plot_RMSE_point_global(wi_7_95,guide_true=True)
pl_te_7_00=plot_RMSE_point_global(te_7_00)
pl_wi_7_00=plot_RMSE_point_global(wi_7_00,guide_true=True)

pl_co_7_05_magnitude=plot_RMSE_magnitude(co_7_05)
pl_wa_7_95_magnitude=plot_RMSE_magnitude(wa_7_95)
pl_wi_7_95_magnitude=plot_RMSE_magnitude(wi_7_95)
pl_te_7_00_magnitude=plot_RMSE_magnitude(te_7_00)
pl_wi_7_00_magnitude=plot_RMSE_magnitude(wi_7_00)

    
print('[grid 10-day] computing grid-point RMSE + significance (5 cases)...')
te_10_00=RMSE_point_global(dat_temp_10[24], dat_temp_10[25], quant=0.00, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
co_10_05=RMSE_point_global(dat_temp_10[24], dat_temp_10[25], quant=0.05, greater=False, HRES_ground=False, operational_comp=True, fixed_number=False)
wa_10_95=RMSE_point_global(dat_temp_10[24], dat_temp_10[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
wi_10_00=RMSE_point_global(dat_wind_10[24], dat_wind_10[25], quant=0.00, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)
wi_10_95=RMSE_point_global(dat_wind_10[24], dat_wind_10[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False)


print('[grid 10-day] p-value correction + plotting maps...')
te_10_00=p_val_cor(te_10_00)
wi_10_00=p_val_cor(wi_10_00)

co_10_05=p_val_cor(co_10_05)
wa_10_95=p_val_cor(wa_10_95)
wi_10_95=p_val_cor(wi_10_95)

pl_co_10_05=plot_RMSE_point_global(co_10_05)
pl_wa_10_95=plot_RMSE_point_global(wa_10_95)
pl_wi_10_95=plot_RMSE_point_global(wi_10_95,guide_true=True)

pl_te_10_00=plot_RMSE_point_global(te_10_00)
pl_wi_10_00=plot_RMSE_point_global(wi_10_00,guide_true=True)

pl_co_10_05_magnitude=plot_RMSE_magnitude(co_10_05,guide_true=True)
pl_wa_10_95_magnitude=plot_RMSE_magnitude(wa_10_95)
pl_wi_10_95_magnitude=plot_RMSE_magnitude(wi_10_95,guide_true=True)

pl_te_10_00_magnitude=plot_RMSE_magnitude(te_10_00,guide_true=True)
pl_wi_10_00_magnitude=plot_RMSE_magnitude(wi_10_00,guide_true=True)


print('[grid 10-day] computing latitude RMSE lines...')
co_10_05_lat=RMSE_point_global(dat_temp_10[24], dat_temp_10[25], quant=0.05, greater=False, HRES_ground=False, operational_comp=True, fixed_number=False,along_lat=True)
wa_10_95_lat=RMSE_point_global(dat_temp_10[24], dat_temp_10[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False,along_lat=True)
wi_10_95_lat=RMSE_point_global(dat_wind_10[24], dat_wind_10[25], quant=0.95, greater=True, HRES_ground=False, operational_comp=True, fixed_number=False, along_lat=True)

pl_co_10_05_lat=plot_RMSE_line_lat(co_10_05_lat)
pl_wa_10_95_lat=plot_RMSE_line_lat(wa_10_95_lat)
pl_wi_10_95_lat=plot_RMSE_line_lat(wi_10_95_lat,guide_true=True)


#%% Build the panles
print('[grid] all lead times computed; assembling and saving panels...')

pl_te_1_00.set_index("a", fontsize=25)
pl_wi_1_00.set_index("b", fontsize=25)
pl_te_3_00.set_index("c", fontsize=25)
pl_wi_3_00.set_index("d", fontsize=25)
pl_te_5_00.set_index("e", fontsize=25)
pl_wi_5_00.set_index("f", fontsize=25)
pl_te_7_00.set_index("g", fontsize=25)
pl_wi_7_00.set_index("h", fontsize=25)
pl_te_10_00.set_index("i", fontsize=25)
pl_wi_10_00.set_index("j", fontsize=25)


a=pl_te_1_00/pl_te_3_00/pl_te_5_00/pl_te_7_00/pl_te_10_00
b=pl_wi_1_00/pl_wi_3_00/pl_wi_5_00/pl_wi_7_00/pl_wi_10_00

a.set_suptitle("2m temperature", size=28, fontweight='bold')
b.set_suptitle("10m windspeed", size=28, fontweight='bold')

ab=(a|b)

ab.set_supxlabel("longitude", size=24, fontweight='bold')
ab.set_supylabel("latitude", size=24, fontweight='bold')
print('saving gridpoint best model (all values)')
ab.savefig('figs/gridpoint_best_model_all_leads_all_values.png')

pl_co_1_05.set_index("a", fontsize=25)
pl_wa_1_95.set_index("b", fontsize=25)
pl_wi_1_95.set_index("c", fontsize=25)
pl_co_3_05.set_index("d", fontsize=25)
pl_wa_3_95.set_index("e", fontsize=25)
pl_wi_3_95.set_index("f", fontsize=25)
pl_co_5_05.set_index("g", fontsize=25)
pl_wa_5_95.set_index("h", fontsize=25)
pl_wi_5_95.set_index("i", fontsize=25)
pl_co_7_05.set_index("j", fontsize=25)
pl_wa_7_95.set_index("k", fontsize=25)
pl_wi_7_95.set_index("l", fontsize=25)
pl_co_10_05.set_index("m", fontsize=25)
pl_wa_10_95.set_index("n", fontsize=25)
pl_wi_10_95.set_index("o", fontsize=25)

a=pl_co_1_05/pl_co_3_05/pl_co_5_05/pl_co_7_05/pl_co_10_05
b=pl_wa_1_95/pl_wa_3_95/pl_wa_5_95/pl_wa_7_95/pl_wa_10_95
c=pl_wi_1_95/pl_wi_3_95/pl_wi_5_95/pl_wi_7_95/pl_wi_10_95

a.set_suptitle("Cold extremes", size=28, fontweight='bold')
b.set_suptitle("Hot extremes", size=28, fontweight='bold')
c.set_suptitle("Windspeed extremes", size=28, fontweight='bold')

abc=(a|b|c)

abc.set_supxlabel("longitude", size=24, fontweight='bold')
abc.set_supylabel("latitude", size=24, fontweight='bold')
print('saving gridpoint best model (extremes)')
abc.savefig('figs/gridpoint_best_model_all_leads_extremes.png')


#Magntiude


pl_te_1_00_magnitude.set_index("a", fontsize=20)
pl_wi_1_00_magnitude.set_index("b", fontsize=20)

pl_te_3_00_magnitude.set_index("c", fontsize=20)
pl_wi_3_00_magnitude.set_index("d", fontsize=20)

pl_te_5_00_magnitude.set_index("e", fontsize=20)
pl_wi_5_00_magnitude.set_index("f", fontsize=20)

pl_te_7_00_magnitude.set_index("g", fontsize=20)
pl_wi_7_00_magnitude.set_index("h", fontsize=20)

pl_te_10_00_magnitude.set_index("i", fontsize=20)
pl_wi_10_00_magnitude.set_index("j", fontsize=20)


a=pl_te_1_00_magnitude/pl_te_3_00_magnitude/pl_te_5_00_magnitude/pl_te_7_00_magnitude/pl_te_10_00_magnitude
b=pl_wi_1_00_magnitude/pl_wi_3_00_magnitude/pl_wi_5_00_magnitude/pl_wi_7_00_magnitude/pl_wi_10_00_magnitude

a.set_suptitle("2m temperature", size=28, fontweight='bold')
b.set_suptitle("10m windspeed", size=28, fontweight='bold')

ab=(a|b)

ab.set_supxlabel("longitude", labelpad=-15, size=24, fontweight='bold')
ab.set_supylabel("latitude", size=24, fontweight='bold')
print('saving gridpoint magnitude (all values)')
ab.savefig('figs/gridpoint_magnitude_all_leads_all_values.png')



pl_co_1_05_magnitude.set_index("a", fontsize=20)
pl_wa_1_95_magnitude.set_index("b", fontsize=20)
pl_wi_1_95_magnitude.set_index("c", fontsize=20)
pl_co_3_05_magnitude.set_index("d", fontsize=20)
pl_wa_3_95_magnitude.set_index("e", fontsize=20)
pl_wi_3_95_magnitude.set_index("f", fontsize=20)
pl_co_5_05_magnitude.set_index("g", fontsize=20)
pl_wa_5_95_magnitude.set_index("h", fontsize=20)
pl_wi_5_95_magnitude.set_index("i", fontsize=20)
pl_co_7_05_magnitude.set_index("j", fontsize=20)
pl_wa_7_95_magnitude.set_index("k", fontsize=20)
pl_wi_7_95_magnitude.set_index("l", fontsize=20)
pl_co_10_05_magnitude.set_index("m", fontsize=20)
pl_wa_10_95_magnitude.set_index("n", fontsize=20)
pl_wi_10_95_magnitude.set_index("o", fontsize=20)


a=pl_co_1_05_magnitude/pl_co_3_05_magnitude/pl_co_5_05_magnitude/pl_co_7_05_magnitude/pl_co_10_05_magnitude
b=pl_wa_1_95_magnitude/pl_wa_3_95_magnitude/pl_wa_5_95_magnitude/pl_wa_7_95_magnitude/pl_wa_10_95_magnitude
c=pl_wi_1_95_magnitude/pl_wi_3_95_magnitude/pl_wi_5_95_magnitude/pl_wi_7_95_magnitude/pl_wi_10_95_magnitude

a.set_suptitle("Cold extremes", size=28, fontweight='bold')
b.set_suptitle("Hot extremes", size=28, fontweight='bold')
c.set_suptitle("Windspeed extremes", size=28, fontweight='bold')

abc=(a|b|c)

abc.set_supxlabel("longitude", size=24, fontweight='bold')
abc.set_supylabel("latitude", size=24, fontweight='bold')
print('saving gridpoint magnitude (extremes)')
abc.savefig('figs/gridpoint_magnitude_all_leads_extremes.png')


# Zonal (along-latitude) RMSE lines. Only computed for 1, 3 and 10 day leads.
pl_co_1_05_lat.set_index("a", fontsize=25)
pl_wa_1_95_lat.set_index("b", fontsize=25)
pl_wi_1_95_lat.set_index("c", fontsize=25)
pl_co_3_05_lat.set_index("d", fontsize=25)
pl_wa_3_95_lat.set_index("e", fontsize=25)
pl_wi_3_95_lat.set_index("f", fontsize=25)
pl_co_10_05_lat.set_index("g", fontsize=25)
pl_wa_10_95_lat.set_index("h", fontsize=25)
pl_wi_10_95_lat.set_index("i", fontsize=25)

a=pl_co_1_05_lat/pl_co_3_05_lat/pl_co_10_05_lat
b=pl_wa_1_95_lat/pl_wa_3_95_lat/pl_wa_10_95_lat
c=pl_wi_1_95_lat/pl_wi_3_95_lat/pl_wi_10_95_lat

a.set_suptitle("Cold extremes", size=28, fontweight='bold')
b.set_suptitle("Hot extremes", size=28, fontweight='bold')
c.set_suptitle("Windspeed extremes", size=28, fontweight='bold')

print('saving zonal RMSE lines')
(a|b|c).savefig('figs/latitude_rmse_leads_1_3_10_extremes.png')
print('=== Grid-point figures: done ===')
