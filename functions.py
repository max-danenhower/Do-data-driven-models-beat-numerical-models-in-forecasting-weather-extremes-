# -*- coding: utf-8 -*-
"""
Created on Wed Mar  6 11:54:26 2024

@author: leool650

Data preparation and RMSE / significance computations work for any set of models
(see config.py). Results are keyed by the model keys of config.FORECASTS.
"""


#%% Libraries

import os
import time
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd
import patchworklib as pw
import statsmodels
import statsmodels.stats.multitest  # needed by p_val_cor; plain `import statsmodels` doesn't load submodules
import xarray as xr
from plotnine import *
from plotnine import scale_fill_manual, labs
from mizani.bounds import squish
from scipy.stats import t

import config
import data


def _duration(seconds):
    """'1:02:03', '2:03' or '4.2s'."""
    if seconds < 60:
        return f'{seconds:.1f}s'
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f'{h}:{m:02d}:{s:02d}' if h else f'{m}:{s:02d}'


#%% Data preparation

@dataclass
class Fields:
    """All fields for one variable and lead time, on one (sub-)grid.

    Arrays are numpy with dims (time, longitude, latitude); `time` is the valid time.
    truths:    {truth key: array}   e.g. 'era5', 'hres_t0'
    forecasts: {model key: array}   in the order given to load_fields
    """
    var: str
    lead_days: int
    lat: np.ndarray
    lon: np.ndarray
    time: np.ndarray
    truths: dict
    forecasts: dict
    region_name: str = 'Global'

    @property
    def models(self):
        return list(self.forecasts)

    @property
    def shape(self):
        return (len(self.time), len(self.lon), len(self.lat))

    # Flattened coordinates, matching arr.ravel() of a (time, lon, lat) array
    def cos_weights(self):
        w = np.cos(np.deg2rad(self.lat))
        return np.tile(w / np.mean(w), len(self.time) * len(self.lon))

    def flat_lat(self):
        return np.tile(self.lat, len(self.lon) * len(self.time))

    def flat_lon(self):
        return np.tile(np.repeat(self.lon, len(self.lat)), len(self.time))

    def flat_time(self):
        return np.repeat(self.time, len(self.lat) * len(self.lon))

    def flat_codes(self, keep=slice(None)):
        """Integer (grid point, time) cluster codes of arr.ravel()[keep], without building
        coordinate arrays: position p in a (time, lon, lat) array is time p // P, point p % P."""
        n_t, n_pts = len(self.time), len(self.lon) * len(self.lat)
        if isinstance(keep, slice) and keep == slice(None):
            return (np.tile(np.arange(n_pts, dtype=np.int32), n_t),
                    np.repeat(np.arange(n_t, dtype=np.int32), n_pts))
        pos = np.flatnonzero(keep)
        return (pos % n_pts).astype(np.int32), (pos // n_pts).astype(np.int32)

    def region(self, name):
        """Subset to one of config.REGIONS."""
        box = config.REGIONS[name]
        lat_m = _box_mask(self.lat, box.get('lat'))
        lon_m = _box_mask(self.lon, box.get('lon'))
        cut = lambda a: a[:, lon_m][:, :, lat_m]
        return Fields(self.var, self.lead_days, self.lat[lat_m], self.lon[lon_m], self.time,
                      {k: cut(v) for k, v in self.truths.items()},
                      {k: cut(v) for k, v in self.forecasts.items()}, region_name=name)

    def to_xarray(self, key):
        """A truth or forecast field as a DataArray (for plotting / quantiles)."""
        arr = self.truths[key] if key in self.truths else self.forecasts[key]
        return xr.DataArray(arr, dims=('time', 'longitude', 'latitude'),
                            coords=dict(time=self.time, longitude=self.lon, latitude=self.lat), name=key)


def _box_mask(coord, bounds):
    if bounds is None:
        return np.ones(coord.shape, bool)
    lo, hi = bounds
    if lo > hi:
        return (coord >= lo) | (coord <= hi)
    return (coord >= lo) & (coord <= hi)


def load_fields(var, lead_days, models=None, truths=('era5',)):
    """Load truths and forecasts for one variable and lead time (days).

    Forecasts are matched to the truth at valid time = init time + lead. Models that do not
    have this lead are skipped with a warning. Replaces prep_all().
    """
    models = list(config.ACTIVE_FORECASTS if models is None else models)
    lead_h = 24 * lead_days
    fc = {}
    for m in models:
        da = data.load(m, var)
        if lead_h not in da['prediction_timedelta'].values:
            warnings.warn(f'{m} has no {lead_days}-day lead; left out of this comparison')
            continue
        fc[m] = da.sel(prediction_timedelta=lead_h, drop=True).sel(time=slice(config.INIT_START, config.INIT_END))
    if not fc:
        raise ValueError(f'no model has a {lead_days}-day lead')

    init = fc[next(iter(fc))]['time'].values
    for m, da in fc.items():
        if not np.array_equal(da['time'].values, init):
            init = np.intersect1d(init, da['time'].values)
            warnings.warn(f'{m} covers different init times; using the {len(init)} common ones')
    valid = init + np.timedelta64(lead_h, 'h')

    order = ('time', 'longitude', 'latitude')
    tr = {}
    for k in truths:
        da = data.load(k, var)
        tr[k] = da.sel(time=valid).transpose(*order).values
        lat, lon = da['latitude'].values, da['longitude'].values
    arrs = {}
    for m, da in fc.items():
        if not (np.array_equal(da['latitude'].values, lat) and np.array_equal(da['longitude'].values, lon)):
            raise ValueError(f'{m} is not on the truth grid; re-run download_data.py')
        arrs[m] = da.sel(time=init).transpose(*order).values
    return Fields(var, lead_days, lat, lon, valid, tr, arrs)


#%% Significance tests

# Cluster-robust t-tests:
#   'numpy'    (default) closed-form formulas below; low memory, fast
#   'panelols' the original linearmodels PanelOLS code; gives the same numbers (checked by
#              verify_significance.py) but needs ~10x the data in memory and is much slower
SIGNIFICANCE_BACKEND = 'numpy'


def _panelols_twoway_tstat(diff, point, time_idx):
    """Reference implementation (original code): PanelOLS on an intercept, errors clustered by
    grid point and by time. Grid points are identified by integer codes (Fields.flat_codes)."""
    import linearmodels as lm
    df = pd.DataFrame({'Latlon': point, 'Time': time_idx, 'Predicted': diff}).set_index(['Latlon', 'Time'])
    res = lm.PanelOLS(df['Predicted'], pd.DataFrame({'Intercept': 1.0}, index=df.index)
                      ).fit(cov_type='clustered', cluster_entity=True, cluster_time=True)
    return float(res.tstats.iloc[0])


def _panelols_pointwise_tstats(diff, point, times, n_points):
    """Reference implementation (original code): one PanelOLS per grid point, clustered by time."""
    import linearmodels as lm
    tvals = np.full(n_points, np.nan)
    n_obs = np.bincount(point, minlength=n_points)
    order = np.argsort(point, kind='stable')
    bounds = np.r_[0, np.cumsum(n_obs)]
    t0 = time.perf_counter()
    for i in range(n_points):
        if (i + 1) % 5000 == 0 or i + 1 == n_points:
            el = time.perf_counter() - t0
            print(f'    grid-point tests {i + 1}/{n_points}: {_duration(el)} elapsed, '
                  f'~{_duration(el / (i + 1) * (n_points - i - 1))} left', flush=True)
        idx = order[bounds[i]:bounds[i + 1]]
        if idx.size == 0:
            continue
        y = pd.Series(diff[idx], index=pd.MultiIndex.from_arrays([np.zeros(idx.size), times[idx]],
                                                                 names=['Point', 'Time']), name='Values')
        res = lm.PanelOLS(y, pd.DataFrame({'Intercept': 1.0}, index=y.index)
                          ).fit(cov_type='clustered', cluster_entity=False, cluster_time=True)
        tvals[i] = res.tstats.iloc[0]
    return tvals, n_obs


def _twoway_clustered_tstat(diff, point, time_idx):
    """t-statistic of mean(diff), standard errors clustered two-way by grid point and by time.

    Same number as linearmodels PanelOLS(diff ~ intercept).fit(cov_type='clustered',
    cluster_entity=True, cluster_time=True), computed directly (verify_significance.py). With
    e = diff - mean(diff), each cluster dimension contributes the squared within-cluster sums of
    e, and the intersection (here: single observations, since every (point, time) pair occurs
    once) is subtracted (Cameron, Gelbach & Miller 2011). PanelOLS.fit's default debiased=True
    adds the small-sample factor n / (n - 1) (n - k with k = 1 regressor):
        Var(mean) = [sum_g (sum_{i in g} e_i)^2 + sum_t (sum_{i in t} e_i)^2 - sum_i e_i^2] / (n (n - 1))
    """
    d = np.asarray(diff, dtype=np.float64)
    n = d.size
    m = d.mean()
    e = d - m
    s_pt = np.bincount(point, weights=e)
    s_t = np.bincount(time_idx, weights=e)
    var = (s_pt @ s_pt + s_t @ s_t - e @ e) / (n * (n - 1))
    if var <= 0:   # possible in two-way clustering (the intersection term is subtracted)
        warnings.warn(f'two-way clustered variance is {var:.3g} (not positive); t-statistic set to NaN')
        return np.nan
    return m / np.sqrt(var)


def _pointwise_tstats(diff, point, n_points):
    """Per grid point: t-statistic of mean(diff) with standard errors clustered by time, and the
    number of observations. Every time occurs once per point, so clustering by time equals the
    heteroskedasticity-robust (White) variance; with PanelOLS's default small-sample factor
    n / (n - 1): Var(mean) = sum_i e_i^2 / (n (n - 1)). Same numbers as
    PanelOLS(...).fit(cov_type='clustered', cluster_entity=False, cluster_time=True) per point."""
    d = np.asarray(diff, dtype=np.float64)
    n = np.bincount(point, minlength=n_points).astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = np.bincount(point, weights=d, minlength=n_points) / n
        e = d - m[point]
        ss = np.bincount(point, weights=e * e, minlength=n_points)
        tvals = m / np.sqrt(ss / (n * (n - 1)))
    return tvals, n.astype(np.int64)


def _weighted_tstat(diff, w):
    """Non-clustered, cos-weighted t-statistic (robust=False; for debugging)."""
    var = np.sum(w * (diff - np.mean(diff)) ** 2) / (len(diff) - 1)
    return np.mean(w * diff) * len(diff) ** 0.5 / var ** 0.5


#%% Regional RMSE

def rmse_region(f, quant=None, greater=True, reference=config.DEFAULT_REFERENCE,
                score_truth='era5', select_by=None, robust=True, proper=False):
    """Cos-weighted RMSE of every model over one region, with significance tests.

    quant       None = all points; otherwise keep points beyond this quantile of the selector
    greater     True: upper tail (> quantile); False: lower tail (< quantile)
    reference   model the others are tested against ('s <model>' columns), or None
    score_truth truth the forecasts are scored against ('era5' or 'hres_t0')
    select_by   None = select extremes on ERA5; a model key = select on that model's forecast
                (the old no_hedging=True is select_by='hres')
    robust      True: errors clustered by grid point and time; False: plain weighted t-test
    proper      True: return the threshold-weighted scores of Appendix B instead

    Returns a Series: one RMSE per model, then 's <model>' (1 = significantly different from
    the reference, two-sided 5 %) for each non-reference model, then 's Best' (1 = best model
    significantly better than the runner-up, one-sided 5 %). Replaces comp_RMSE_tail().
    """
    models = f.models
    if reference is not None and reference not in models:
        raise ValueError(f'reference {reference!r} not among the models {models}')
    o_sel = f.truths['era5'].ravel()
    w = f.cos_weights()

    if proper:
        if quant is None:
            raise ValueError('proper=True needs a quantile')
        n = len(o_sel)
        a = np.quantile(o_sel, quant)
        first = np.sum(w[o_sel > a] * (o_sel[o_sel > a] - a) ** 2) / n
        out = {}
        for m in models:
            fc = f.forecasts[m].ravel()
            k = fc > a
            s2 = first - np.sum(w[k] * (fc[k] - a) ** 2) / n \
                 - np.sum(2 * w[k] * (o_sel[k] - fc[k]) * (fc[k] - a)) / n
            mse = np.sum(w * (fc - o_sel) ** 2) / n
            out[m] = s2 if greater else mse - s2
        return pd.Series(out, dtype=float)

    selector = o_sel if select_by is None else f.forecasts[select_by].ravel()
    if quant is None:
        keep = slice(None)
    else:
        thr = np.quantile(selector, quant)
        keep = selector > thr if greater else selector < thr

    obs = f.truths[score_truth].ravel()[keep]
    wq = w[keep]
    n = len(obs)
    sq = {m: (f.forecasts[m].ravel()[keep] - obs) ** 2 for m in models}
    rmse = {m: (np.sum(wq * sq[m]) / n) ** 0.5 for m in models}

    if robust:
        point, time_idx = f.flat_codes(keep)
        tfun = _panelols_twoway_tstat if SIGNIFICANCE_BACKEND == 'panelols' else _twoway_clustered_tstat
        test = lambda d: tfun(d, point, time_idx)
    else:
        test = lambda d: _weighted_tstat(d, wq)

    tstats = {}   # (a, b) -> t of mean(sq[a] - sq[b])

    def tstat(a, b):
        if (a, b) not in tstats:
            tstats[(a, b)] = -tstats[(b, a)] if (b, a) in tstats else test(sq[a] - sq[b])
        return tstats[(a, b)]

    out = dict(rmse)
    lo2, hi2 = t(df=n).ppf(0.025), t(df=n).ppf(0.975)
    if reference is not None:
        for m in models:
            if m != reference:
                ts = tstat(m, reference)
                out[f's {m}'] = float((ts > hi2) or (ts < lo2))
    if len(models) > 1:
        best, runner = sorted(models, key=lambda m: rmse[m])[:2]
        out['s Best'] = float(tstat(best, runner) < t(df=n).ppf(0.05))
    return pd.Series(out, dtype=float)


def rmse_table(fields, quant=None, greater=True, reference=config.DEFAULT_REFERENCE,
               regions=None, verbose=True, **kwargs):
    """rmse_region for every region -> DataFrame (rows = regions). Replaces RMSE_all()."""
    regions = list(config.REGIONS if regions is None else regions)
    rows = {}
    for r in regions:
        t0 = time.perf_counter()
        rows[r] = rmse_region(fields.region(r), quant=quant, greater=greater, reference=reference, **kwargs)
        if verbose:
            print(f'    RMSE {fields.var} {fields.lead_days}d q={quant}: {r} ({_duration(time.perf_counter() - t0)})',
                  flush=True)
    return pd.DataFrame(rows).T[list(rows[regions[0]].index)]


#%% Regional bias

def bias_region(f, quant=None, greater=True, score_truth='era5', select_by=None, robust=True):
    """Cos-weighted mean error (forecast - truth) of every model over one region.

    quant, greater, score_truth, select_by, robust: as in rmse_region (same point selection).

    Returns a Series: one bias per model, then 's <model>' for every model (1 = bias
    significantly different from 0, two-sided 5 %, errors clustered by grid point and time).
    The test is on w * (forecast - truth), whose plain mean is the reported bias.
    """
    models = f.models
    o_sel = f.truths['era5'].ravel()
    w = f.cos_weights()
    selector = o_sel if select_by is None else f.forecasts[select_by].ravel()
    if quant is None:
        keep = slice(None)
    else:
        thr = np.quantile(selector, quant)
        keep = selector > thr if greater else selector < thr

    obs = f.truths[score_truth].ravel()[keep]
    wq = w[keep]
    n = len(obs)
    werr = {m: wq * (f.forecasts[m].ravel()[keep] - obs) for m in models}
    out = {m: float(np.sum(werr[m]) / n) for m in models}

    if robust:
        point, time_idx = f.flat_codes(keep)
        test = lambda d: _twoway_clustered_tstat(d, point, time_idx)
    else:
        test = lambda d: _weighted_tstat(d, np.ones_like(d))
    lo2, hi2 = t(df=n).ppf(0.025), t(df=n).ppf(0.975)
    for m in models:
        ts = test(werr[m])
        out[f's {m}'] = float((ts > hi2) or (ts < lo2))
    return pd.Series(out, dtype=float)


def bias_table(fields, quant=None, greater=True, regions=None, verbose=True, **kwargs):
    """bias_region for every region -> DataFrame (rows = regions)."""
    regions = list(config.REGIONS if regions is None else regions)
    rows = {}
    for r in regions:
        t0 = time.perf_counter()
        rows[r] = bias_region(fields.region(r), quant=quant, greater=greater, **kwargs)
        if verbose:
            print(f'    bias {fields.var} {fields.lead_days}d q={quant}: {r} ({_duration(time.perf_counter() - t0)})',
                  flush=True)
    return pd.DataFrame(rows).T[list(rows[regions[0]].index)]


#%% Grid-point RMSE

def rmse_point(fields, quant=0.95, greater=True, reference=config.DEFAULT_REFERENCE, along_lat=False,
               score_truth='era5', select_by=None, robust=True):
    """RMSE at every grid point over the times beyond that point's own quantile.

    reference given: the non-reference models are merged into 'ML' (at each point, the one with
                     the lowest RMSE), and ML is compared with the reference.
    reference None:  all models are compared; the best and runner-up at each point are reported.
    along_lat=True:  RMSE per latitude instead (as % difference from the reference when given),
                     no tests.

    Returns one row per grid point: Latitude, Longitude (-180..180), t_stat (best minus
    runner-up, errors clustered by time; only if robust), Model (best), RMSE_best_model,
    RMSE_second_best_model. Replaces RMSE_point_global().
    """
    models = fields.models
    if reference is not None and reference not in models:
        raise ValueError(f'reference {reference!r} not among the models {models}')

    sel = fields.truths['era5'] if select_by is None else fields.forecasts[select_by]
    # per-point quantile over time (linear interpolation, as xarray's .quantile); plain numpy,
    # since dask's quantile passes `interpolation=`, which numpy >= 2.4 no longer accepts
    thr = np.quantile(sel, quant, axis=0)
    keep = (sel >= thr) if greater else (sel <= thr)
    keep = keep.ravel()

    obs = fields.truths[score_truth].ravel()[keep]
    lon = fields.flat_lon()[keep]
    samples = pd.DataFrame({'Latitude': fields.flat_lat()[keep],
                            'Longitude': np.where(lon > 180, lon - 360, lon),
                            'Time': fields.flat_time()[keep]})
    for m in models:
        samples[m] = (fields.forecasts[m].ravel()[keep] - obs) ** 2

    keys = ['Latitude'] if along_lat else ['Latitude', 'Longitude']
    # np.mean per group (float32, as in the original code) rather than groupby().mean(), so the
    # RMSEs, and therefore near-ties between models, are bit-identical to earlier results
    grouped = samples.groupby(keys)
    rmse = pd.DataFrame({m: grouped[m].apply(lambda x: np.sqrt(np.mean(x))) for m in models}).reset_index()

    if along_lat:
        if reference is not None:
            for m in models:
                if m != reference:
                    rmse[m] = (rmse[m] - rmse[reference]) * 100 / rmse[reference]
            rmse = rmse.drop(columns=[reference])
        return rmse.melt(id_vars='Latitude', var_name='Model')

    if reference is not None:
        others = [m for m in models if m != reference]
        best_other = rmse[others].values.argmin(axis=1)
        rmse['ML'] = rmse[others].min(axis=1)
        # per sample: squared error of the model that is best at that sample's grid point
        point_best = pd.Series(best_other, index=pd.MultiIndex.from_frame(rmse[['Latitude', 'Longitude']]))
        idx = point_best.reindex(pd.MultiIndex.from_frame(samples[['Latitude', 'Longitude']])).values
        samples['ML'] = samples[others].values[np.arange(len(samples)), idx]
        cols = [reference, 'ML']
    else:
        cols = models

    vals = rmse[cols].values
    best_i = vals.argmin(axis=1)
    best_v = vals.min(axis=1)
    masked = np.where(vals == best_v[:, None], np.inf, vals)
    second_i = masked.argmin(axis=1)
    second_v = np.where(np.isinf(masked.min(axis=1)), np.nan, masked.min(axis=1))
    out = pd.DataFrame({'Latitude': rmse['Latitude'], 'Longitude': rmse['Longitude']})
    names = np.array(cols)

    if not robust:
        out['Best_Model'] = names[best_i]
        out['Second_Best_Model'] = names[second_i]
        out['RMSE_Best_Model'] = best_v
        out['RMSE_Second_Best_Model'] = second_v
        out['Model'] = out['Best_Model']
        return out

    # row of `rmse` (grid point) of every sample, then best-minus-runner-up squared error per sample
    point = pd.MultiIndex.from_frame(rmse[['Latitude', 'Longitude']]).get_indexer(
        pd.MultiIndex.from_frame(samples[['Latitude', 'Longitude']]))
    sv = samples[cols].values
    rows = np.arange(len(samples))
    d = sv[rows, best_i[point]] - sv[rows, second_i[point]]
    if SIGNIFICANCE_BACKEND == 'panelols':
        tvals, n_obs = _panelols_pointwise_tstats(d, point, samples['Time'].values, len(rmse))
    else:
        tvals, n_obs = _pointwise_tstats(d, point, len(rmse))

    out['t_stat'] = tvals
    out['n_obs'] = n_obs   # observations per point = df of the t-test (see p_val_cor)
    out['Model'] = names[best_i]
    out['RMSE_best_model'] = best_v
    out['RMSE_second_best_model'] = second_v
    return out


def p_val_cor(dat, df=None, alpha=0.1):
    """Two-sided p-values of the grid-point t-tests, FDR (Benjamini-Hochberg) corrected.

    df: degrees of freedom of the t distribution. None (default) = each grid point's number of
    observations, the 'n_obs' column of rmse_point(). That reproduces the 36 the original code
    hard-coded for the 5 % tails of 2020 (702 times -> 36 per point) and adapts to any period,
    tail or lead time. A number = use that df for every point."""
    if df is None:
        if 'n_obs' not in dat:
            raise ValueError("rmse_point() result has no 'n_obs' column (computed before it existed); "
                             'recompute it, or pass df explicitly')
        df = dat['n_obs'].to_numpy()
    dat = dat.copy()
    dat['Model'] = np.where(dat['Model'] == 'ML', 'DL', dat['Model'])
    # Coerce to plain floats (handles entries that are 1-element Series from older runs)
    tstat = dat['t_stat'].apply(lambda x: float(np.asarray(x).item())).astype(float)
    dat['t_stat'] = tstat
    p_val = 2 * (t.cdf(-np.abs(tstat), df))
    dat['Significant_cor'] = statsmodels.stats.multitest.fdrcorrection(p_val, alpha=alpha)[0] * 1
    dat['Sig_Model_cor'] = np.where(dat['Significant_cor'] == 0, 'NA', dat['Model'])
    return dat


#%% Plot helpers
#
# Every plot function takes results keyed by model key (as returned by rmse_table / rmse_point)
# and works for any number of models. Display names and colours come from config.FORECASTS
# ('label', 'color'). Single-panel functions return a plotnine ggplot, so layers can still be
# added; panel_grid() combines panels into one patchworklib figure with panel letters.

# diverging blue-white-red scale used for "% difference" fills (white = no difference)
_DIVERGING = ["#0B559F", "#2B7BBA", "#539ECD", "#89BEDC", "#BAD6EB", "#DBE9F6", "#FFFFFF",
              "#FEDBCC", "#FCAF93", "#FC8161", "#F14E38", "#BD1E1D", "#A91016"]
_DIVERGING_AT = [0, 0.25, 0.4167, 0.4583, 0.483, 0.4916, 0.50, 0.5087, 0.5117, 0.5417, 0.5833, 0.75, 1]
_FALLBACK_COLORS = ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', '#AA3377', '#BBBBBB']

# kept separate from the model keys so it never clashes with a model called 'DL'
DL = 'DL'   # the merged "best data-driven model" of rmse_point(reference=...) ('ML' before p_val_cor)

world = None   # Natural Earth country outlines; loaded on first use by _world()


def label(m):
    """Display name of a model key ('ML'/'DL' -> 'DL')."""
    if m in ('ML', DL):
        return DL
    return config.FORECASTS.get(m, {}).get('label', m)


def _ordered(models):
    """Model keys in config.FORECASTS order (unknown keys last, in the order given)."""
    known = [m for m in config.FORECASTS if m in models]
    return known + [m for m in models if m not in known]


def palette(models, overrides=None):
    """{display label: colour} for the given model keys, from config.FORECASTS['color']."""
    out, spare = {}, iter(_FALLBACK_COLORS)
    for m in models:
        c = (overrides or {}).get(m) or config.FORECASTS.get(m, {}).get('color') or next(spare, 'gray')
        out[label(m)] = c
    return out


def model_columns(table):
    """Model columns of an rmse_table / rmse_region result (i.e. not the 's ...' test columns)."""
    return [c for c in table.columns if not str(c).startswith('s ')]


def _lead_label(days, short=False):
    if short:
        return f'{days} d'
    return f'{days} day' if days == 1 else f'{days} days'


def _world():
    global world
    if world is None:
        import geopandas as gpd
        world = gpd.read_file('https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip')
    return world


def _var_axis(var):
    return f'{config.VAR_LABELS.get(var, var)}, {config.UNITS.get(var, "")}'


def panel_grid(panels, ncol, letters=True, by='row', fontsize=30, figsize=None):
    """Combine ggplots (or patchworklib Bricks) into one figure.

    panels   list of ggplot / Bricks, in the order they should be lettered
    ncol     number of columns
    by       'row': fill rows first (a b c / d e f); 'col': fill columns first (a d / b e / c f)
    letters  True for a, b, c, ...; a list of strings for custom labels; False for none
    figsize  passed to pw.load_ggplot for every ggplot panel (None = the plot's own size)
    """
    bricks = [pw.load_ggplot(p, figsize=figsize) if isinstance(p, ggplot) else p for p in panels]
    if letters:
        labs_ = letters if isinstance(letters, (list, tuple)) else [chr(ord('a') + i) for i in range(len(bricks))]
        for b, l in zip(bricks, labs_):
            b.set_index(l, fontsize=fontsize)
    if by == 'row':
        groups = [bricks[i:i + ncol] for i in range(0, len(bricks), ncol)]
        join_in, join_out = (lambda a, b: a | b), (lambda a, b: a / b)
    else:
        nrow = int(np.ceil(len(bricks) / ncol))
        groups = [bricks[i:i + nrow] for i in range(0, len(bricks), nrow)]
        join_in, join_out = (lambda a, b: a / b), (lambda a, b: a | b)
    out = None
    for g in groups:
        part = g[0]
        for b in g[1:]:
            part = join_in(part, b)
        out = part if out is None else join_out(out, part)
    return out


#%% Scorecards (regional RMSE per lead time)

def _scorecard_data(tables, region, reference, short_leads, metric='rmse'):
    leads = sorted(tables)
    models = _ordered(list(dict.fromkeys(m for d in leads for m in model_columns(tables[d]))))
    if metric == 'bias':
        # fill = the bias itself (relative to 0); outline = significantly different from 0
        rows = []
        for d in leads:
            row = tables[d].loc[region]
            for m in models:
                if m in row.index and pd.notna(row[m]):
                    sig = row.get(f's {m}', 0.0)
                    rows.append(dict(Model=label(m), Days=_lead_label(d, short_leads), Value=f'{row[m]:.2f}',
                                     Difference=float(row[m]),
                                     Significance='yes' if (pd.notna(sig) and sig == 1) else 'no'))
        df = pd.DataFrame(rows)
        df['Model'] = pd.Categorical(df['Model'], categories=[label(m) for m in reversed(models)])
        df['Days'] = pd.Categorical(df['Days'], categories=[_lead_label(d, short_leads) for d in leads])
        return df, len(models)
    if reference is not None and reference not in models:
        raise ValueError(f'reference {reference!r} not among the models {models}')
    order = ([reference] if reference is not None else []) + [m for m in models if m != reference]
    rows = []
    for d in leads:
        row = tables[d].loc[region]
        present = [m for m in order if m in row.index and pd.notna(row[m])]
        if reference is not None and reference not in present:
            continue                                   # nothing to compare against at this lead
        vals = {m: float(row[m]) for m in present}
        base = vals[reference] if reference is not None else np.mean(list(vals.values()))
        best = min(vals, key=vals.get)
        for m in present:
            if reference is not None:
                sig = row.get(f's {m}', 0.0) if m != reference else 0.0
            else:
                sig = row.get('s Best', 0.0) if m == best else 0.0
            rows.append(dict(Model=label(m), Days=_lead_label(d, short_leads), Value=round(vals[m], 2),
                             Difference=(vals[m] - base) / base * 100,
                             Significance='yes' if (pd.notna(sig) and sig == 1) else 'no'))
    df = pd.DataFrame(rows)
    # first model at the top of the card
    df['Model'] = pd.Categorical(df['Model'], categories=[label(m) for m in reversed(order)])
    df['Days'] = pd.Categorical(df['Days'], categories=[_lead_label(d, short_leads) for d in leads])
    return df, len(order)


def plot_scorecard(tables, region, reference=config.DEFAULT_REFERENCE, limit=60,
                   text_size_table=38, text_size_axis=42, short_leads=True, metric='rmse', legend=None,
                   reverse=False):
    """One scorecard: models x lead times for one region, with the score written in each cell.

    tables     {lead_days: rmse_table(...)} (or bias_table(...) with metric='bias'); any lead
               times, any models. A model missing at a lead time leaves that cell empty.
    reference  model key: fill = % difference in RMSE vs that model; black outline = significantly
               different from it ('s <model>' column).
               None: fill = % difference from the mean RMSE of the models in that cell; black
               outline = the best model, if significantly better than the runner-up ('s Best').
               Ignored with metric='bias'.
    metric     'rmse', or 'bias': fill = the bias itself (white = 0), black outline = bias
               significantly different from 0.
    limit      the fill scale runs from -limit to +limit (% for rmse, data units for bias).
    legend     colour-bar title (None = default for the metric).
    reverse    metric='bias' only: flip the colours (blue = high), for scores where higher is
               better (e.g. a Brier skill score), so blue means better as on the RMSE cards.
    """
    df, _ = _scorecard_data(tables, region, reference, short_leads, metric)
    if metric == 'bias':
        legend = legend or 'Bias'
        fill = scale_fill_gradientn(colors=_DIVERGING[::-1] if reverse else _DIVERGING,
                                    values=list(np.linspace(0, 1, len(_DIVERGING))),
                                    limits=[-limit, limit], breaks=[limit * f for f in (-1, -.5, 0, .5, 1)],
                                    labels=lambda bs: [f'{b:g}' for b in bs], name=legend, oob=squish)
    else:
        legend = legend or (('% difference in RMSE vs ' + label(reference)) if reference is not None
                            else '% difference from mean RMSE of the models')
        fill = scale_fill_gradientn(colors=_DIVERGING, values=_DIVERGING_AT, limits=[-limit, limit],
                                    breaks=[round(limit * f) for f in (-1, -.5, -1 / 6, 0, 1 / 6, .5, 1)],
                                    name=legend)
    return (ggplot(df, aes(x='Days', y='Model'))
            + geom_tile(aes(fill='Difference', color='Significance', width=0.9, height=0.9), size=4)
            + scale_color_manual(values={'no': 'white', 'yes': 'black'}, guide=False)
            + geom_text(aes(label='Value'), color='black', size=text_size_table)
            + fill
            + scale_y_discrete(drop=False)
            + theme_minimal()
            + theme(plot_background=element_rect(fill='white'),
                    text=element_text(family='Verdana', color='black'),
                    axis_text=element_text(size=text_size_axis),
                    axis_title=element_text(size=50, face='bold'),
                    title=element_text(size=56, face='bold', hjust=0),
                    legend_title=element_text(size=46, face='bold'),
                    legend_text=element_text(size=40),
                    legend_key_width=20,
                    legend_key_height=150,
                    legend_position='bottom'))


def scorecard_grid(tables, title='', reference=config.DEFAULT_REFERENCE, regions=None, limit=60,
                   metric='rmse', legend=None, reverse=False):
    """Scorecards for all regions: 'Global' on top (with legend and title), the rest in pairs.
    Panel height grows with the number of models. Replaces tile_depth_all().
    metric / legend: see plot_scorecard."""
    regions = list(config.REGIONS if regions is None else regions)
    _, n_models = _scorecard_data(tables, regions[0], reference, True, metric)
    size = (8.0, 1.6 * n_models)                      # wide enough for the large axis labels
    kw = dict(metric=metric, legend=legend, reverse=reverse)
    panels = []
    if 'Global' in regions:
        panels.append(pw.load_ggplot(
            plot_scorecard(tables, 'Global', reference, limit, text_size_table=50, text_size_axis=48,
                           short_leads=False, **kw) + labs(x='', y='Global', title=title), figsize=size))
    rest = [pw.load_ggplot(plot_scorecard(tables, r, reference, limit, **kw) + labs(x='', y=r)
                           + theme(legend_position='none'), figsize=size)
            for r in regions if r != 'Global']
    pairs = panel_grid(rest, ncol=2, letters=False) if rest else None
    if not panels:
        return pairs
    return panels[0] / pairs if pairs is not None else panels[0]


#%% Best-model table

def plot_best_model(tables, regions=None, legend=True):
    """Best model (lowest RMSE) per region and lead time; black outline = significantly better
    than the runner-up ('s Best'). tables: {lead_days: rmse_table(...)}. Replaces tile_comp_plot()."""
    leads = sorted(tables)
    regions = [r for r in (config.REGIONS if regions is None else regions)
               if any(r in tables[d].index for d in leads)]
    all_models = _ordered(list(dict.fromkeys(m for d in leads for m in model_columns(tables[d]))))
    rows = []
    for d in leads:
        t_ = tables[d]
        models = model_columns(t_)
        for r in regions:
            if r not in t_.index:
                continue
            vals = t_.loc[r, models].astype(float)
            if vals.isna().all():
                continue
            sig = t_.loc[r].get('s Best', 0.0)
            rows.append(dict(Region=r, Day_quant=_lead_label(d), Model=label(vals.idxmin()),
                             Significance='yes' if (pd.notna(sig) and sig == 1) else 'no'))
    df = pd.DataFrame(rows)
    df['Region'] = pd.Categorical(df['Region'], categories=list(reversed(regions)))   # first region on top
    df['Day_quant'] = pd.Categorical(df['Day_quant'], categories=[_lead_label(d) for d in leads])
    df['Model'] = pd.Categorical(df['Model'], categories=[label(m) for m in all_models])
    return (ggplot(df)
            + geom_tile(aes(x='Day_quant', y='Region', fill='Model', color='Significance', width=0.9, height=0.9),
                        size=1.5)
            + scale_color_manual(values={'no': 'white', 'yes': 'black'}, guide=False)
            + scale_fill_manual(values=palette(all_models), drop=False, guide=('legend' if legend else False))
            + theme_minimal()
            + theme(plot_background=element_rect(fill='white'),
                    text=element_text(family='Verdana'),
                    axis_text=element_text(size=24),
                    axis_title=element_text(size=24, face='bold'),
                    title=element_text(size=28, face='bold'),
                    legend_title=element_text(size=22, face='bold'),
                    legend_text=element_text(size=22),
                    legend_key_size=50,
                    legend_position='bottom')
            + labs(x='', y=''))


#%% Grid-point maps

def _map_theme(legend, position='right', big_legend=True):
    if legend and big_legend:
        return theme(text=element_text(family='Verdana'),
                     axis_text=element_text(size=18),
                     axis_title=element_text(size=18, face='bold'),
                     title=element_text(size=20, face='bold'),
                     legend_title=element_text(size=16, face='bold'),
                     legend_text=element_text(size=22),
                     legend_key_size=30,
                     legend_position=position)
    return theme(text=element_text(family='Verdana'),
                 axis_text=element_text(size=22),
                 axis_title=element_text(size=22, face='bold'),
                 title=element_text(size=24, face='bold'))


def _map_layers():
    return [geom_map(_world(), color='black', fill='white', alpha=0),
            scale_x_continuous(expand=(0, 0)),
            scale_y_continuous(expand=(0, 0))]


def plot_gridpoint_best(df, reference=config.DEFAULT_REFERENCE, title='', legend=False, significant_only=True):
    """Map of the best model at each grid point. df = p_val_cor(rmse_point(...)).

    reference        as passed to rmse_point: the map shows the reference (red) vs the best
                     data-driven model 'DL' (blue); None: each model in its config colour.
    significant_only True: points where the difference is not significant after FDR correction
                     are gray. False: colour every point by its best model.
    Replaces plot_RMSE_point_global().
    """
    df = df.copy()
    df['Model'] = df['Model'].replace({'ML': DL})
    if reference is not None:
        colors = {label(reference): 'red', DL: 'blue'}
    else:
        ms = _ordered([m for m in df['Model'].unique()])
        colors = palette(ms, overrides={m: config.FORECASTS.get(m, {}).get('map_color') for m in ms})
    if significant_only:
        if 'Sig_Model_cor' not in df:
            raise ValueError('significant_only=True needs the output of p_val_cor()')
        shown = df[df['Sig_Model_cor'] != 'NA'].copy()
        gray = df[df['Sig_Model_cor'] == 'NA']
    else:
        shown, gray = df, df.iloc[:0]
    shown['Best'] = pd.Categorical(shown['Model'].map(label), categories=list(colors))
    p = (ggplot() + expand_limits(x=0, y=0) + theme_bw()
         + geom_tile(shown, aes(x='Longitude', y='Latitude', fill='Best')))
    if len(gray):
        p += geom_tile(gray, aes(x='Longitude', y='Latitude'), fill='gray', show_legend=False)
    return (p + _map_layers()
            + scale_fill_manual(values=colors, drop=False, guide=('legend' if legend else False))
            + labs(x='', y='', title=title, fill='Best model')
            + _map_theme(legend))


def plot_gridpoint_magnitude(df, reference=config.DEFAULT_REFERENCE, title='', legend=False, other=None):
    """Map of how much better the best model is at each grid point. df = rmse_point(...).

    reference given: % difference in RMSE of the best data-driven model vs the reference
                     (blue = DL better, red = reference better).
    reference None:  % by which the runner-up's RMSE exceeds the best model's (white -> blue).
    other:           the one data-driven model when rmse_point got only [reference, other]; only
                     names it in the legend title.
    Replaces plot_RMSE_magnitude().
    """
    df = df.rename(columns={'RMSE_Best_Model': 'RMSE_best_model',
                            'RMSE_Second_Best_Model': 'RMSE_second_best_model'}).copy()
    best, second = df['RMSE_best_model'], df['RMSE_second_best_model']
    if reference is not None:
        # = (DL - reference) / reference * 100 whichever of the two is best
        df['Magnitude'] = np.where(df['Model'] == reference, (second - best) * 100 / best,
                                   (best - second) * 100 / second)
        fill = scale_fill_gradientn(colors=_DIVERGING, values=_DIVERGING_AT, breaks=[-90, -50, -20, 0, 20, 50, 90],
                                    limits=[-100, 100],
                                    # two lines: one long line is wider than the map and squeezes
                                    # the bottom-row panels
                                    name=('% difference in RMSE,\n' + (f'{label(other)} ' if other else '')
                                          + 'vs ' + label(reference)))
    else:
        df['Magnitude'] = (second - best) * 100 / second
        fill = scale_fill_gradient(low='#FFFFFF', high='#0B559F', breaks=[0, 20, 40, 60, 80, 100], limits=[0, 90],
                                   name='% difference in RMSE between the two best models')
    if legend:
        th = theme(plot_background=element_rect(fill='white'),
                   text=element_text(family='Verdana', color='black'),
                   axis_text=element_text(size=22),
                   axis_title=element_text(size=22, face='bold'),
                   title=element_text(size=24, face='bold', hjust=0),
                   legend_title=element_text(size=24 if reference is not None else 20, face='bold'),
                   legend_text=element_text(size=18),
                   legend_key_width=15,
                   legend_key_height=70,
                   legend_position='bottom')
    else:
        th = _map_theme(False)
    return (ggplot() + expand_limits(x=0, y=0) + theme_bw()
            + geom_tile(df, aes(x='Longitude', y='Latitude', fill='Magnitude'), show_legend=legend)
            + _map_layers() + fill
            + labs(x='', y='', title=title)
            + th)


def plot_lat_lines(df, reference=config.DEFAULT_REFERENCE, title='', legend=False, ylim=50):
    """RMSE along latitude, one line per model. df = rmse_point(..., along_lat=True).
    reference given: lines are % difference vs the reference (y axis clipped to +-ylim).
    Replaces plot_RMSE_line_lat()."""
    df = df.copy()
    models = _ordered(list(df['Model'].unique()))
    colors = palette(models)
    df['Model'] = pd.Categorical(df['Model'].map(label), categories=list(colors))
    p = (ggplot() + theme_bw()
         + geom_line(df, aes(x='Latitude', y='value', color='Model'), show_legend=legend, size=0.7)
         + scale_color_manual(values=colors)
         + scale_x_continuous(expand=(0, 0), breaks=[-90, -60, -30, 0, 30, 60, 90])
         + scale_y_continuous(expand=(0, 0))
         + labs(x='', y='', title=title)
         + _map_theme(legend, big_legend=True))
    if reference is not None:
        p += coord_cartesian(ylim=[-ylim, ylim])
    return p


#%% QQ plots

def qq_data(fields, quant, greater=True, truth='era5'):
    """Quantiles of the tail of the truth vs the tail of each model (each beyond its own quant).
    Upper tail: percentiles 0..98 of the values above the quantile; lower: 1..99 below it."""
    pct = np.arange(0, 99, 1) if greater else np.arange(1, 100, 1)

    def tail(x):
        x = np.asarray(x).ravel()
        q = np.quantile(x, quant)
        return x[x > q] if greater else x[x < q]

    true_q = np.percentile(tail(fields.truths[truth]), pct)
    return pd.concat([pd.DataFrame({'True': true_q, 'Predicted': np.percentile(tail(fields.forecasts[m]), pct),
                                    'Model': m}) for m in fields.models], ignore_index=True)


def plot_qq(fields, quant, greater=True, title='', legend=False, reference=config.DEFAULT_REFERENCE, truth='era5'):
    """QQ plot of every model's tail vs the truth's tail for one region (fields.region(...)).
    The reference model is drawn in black. Replaces qqplot_extreme()."""
    df = qq_data(fields, quant, greater, truth)
    models = _ordered(fields.models)
    colors = palette(models, overrides={reference: 'black'} if reference is not None else None)
    df['Model'] = pd.Categorical(df['Model'].map(label), categories=list(colors))
    axis = _var_axis(fields.var)
    p = (ggplot(df, aes(x='True', y='Predicted', color='Model'))
         + geom_abline(intercept=0, slope=1, linetype='dashed', color='black')
         + geom_point(size=2.5)
         + scale_color_manual(values=colors, guide=('legend' if legend else False))
         + labs(x=f'{"ERA5" if truth == "era5" else truth} {axis}', y=f'Predicted {axis}', title=title)
         + theme_bw()
         + theme(text=element_text(family='Verdana'),
                 axis_text=element_text(size=15),
                 axis_title=element_text(size=21, face='bold'),
                 title=element_text(size=28, face='bold')))
    if legend:
        p += theme(legend_title=element_text(size=22, face='bold'), legend_text=element_text(size=22),
                   legend_key_size=50, legend_position='right')
        p += guides(colour=guide_legend(override_aes={'size': 8}, order=1))
    return p


def qq_grid(fields, quant, greater=True, regions=None, ncol=3, letters=True, **kwargs):
    """QQ plots for several regions of one Fields (global), lettered, legend on the last column.
    Replaces qqplot_all(); the old 6-panel 'macro' figure is
    qq_grid(f, q, regions=['Northern Hemisphere', ..., 'Antarctic'], ncol=2)."""
    regions = [r for r in config.REGIONS if r != 'Global'] if regions is None else list(regions)
    panels = [plot_qq(fields.region(r), quant, greater, title=r, legend=(i % ncol == ncol - 1), **kwargs)
              for i, r in enumerate(regions)]
    return panel_grid(panels, ncol=ncol, letters=letters)
