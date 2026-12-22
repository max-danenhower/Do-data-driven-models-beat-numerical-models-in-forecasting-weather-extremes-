"""
Statistics of the ground truth on its own (ERA5 by default): no forecasts needed.

What the models are up against: where and when the extremes are, how variable each region is,
and how many separate events the extreme points come from.

The sample and the extremes are exactly those of the forecast evaluation
(Evaluation_semi_operational_models.py / functions.rmse_region):
  - truth at the valid times of one lead time: every config.INIT_* initialisation (00/12 UTC)
    plus the lead, e.g. 4 Jan 00Z - 19 Dec 12Z for the 3-day lead;
  - extremes = values beyond the region's quantile, pooled over all its grid points and times.
lead='all' uses the union of the valid times of every lead in config.LEAD_HOURS (2 Jan - 26 Dec)
as a lead-independent description; no scorecard uses that sample.

Anomaly = value minus the 31-day running mean at the same grid point and hour of day. With one
year of data there is no real climatology; this removes the local mean, the seasonal cycle and
the 00/12 UTC difference, leaving day-to-day (weather) variability.

Make one figure from Python:

    import Evaluation_ground_truth as gt
    gt.figure_extreme_frequency('hot_95')                 # where, North Atlantic and the other boxes
    gt.figure_extreme_timing('hot_95', lead=5)            # when, every region
    gt.case_stats('hot_95')                               # table: spread, anomaly, events per region

or from the command line (default arguments):

    python Evaluation_ground_truth.py figure_region_maps figure_extreme_timing
    python Evaluation_ground_truth.py                     # everything
"""

import functools
import os
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy import ndimage

import config
import data
import functions as fn
import Evaluation_semi_operational_models as ev
from Evaluation_semi_operational_models import CASES, MACRO_REGIONS, log


#%% Settings

LEAD = 3                                        # lead time (days) whose valid times form the sample, or 'all'
TRUTHS_2022_2024 = 'era5'                                  # key of config.TRUTHS
FIG_DIR = os.path.join('figs', 'era5_2023-2024_stats')
TAG = ev.TAG                                    # appended to every file name
ANOM_WINDOW_DAYS = 31                           # running-mean window of the anomalies
REGION_MAP_X0 = -20                             # western edge of the region map; -20 keeps every box in one piece

EXTREME_CASES = [k for k, c in CASES.items() if c['quant'] is not None]
BOX_REGIONS = [r for r in config.REGIONS if r not in MACRO_REGIONS]     # the boxes plus Global

_TAIL_COLORS = {('temp', False): ('#92C5DE', '#2166AC'),     # (5 %, 1 %)
                ('temp', True): ('#F4A582', '#B2182B'),
                ('wind', True): ('#B2ABD2', '#5E3C99')}
_CMAPS = {('temp', False): 'Blues', ('temp', True): 'Reds', ('wind', True): 'Purples'}


def _offset(var):
    """Subtracted from values for display: temperatures are shown in degrees C (selection stays in K)."""
    return 273.15 if config.UNITS[var] == 'K' else 0.0


def _unit(var):
    return '°C' if config.UNITS[var] == 'K' else config.UNITS[var]


def _lead(lead):
    return LEAD if lead is None else lead


def _truth_key(key):
    return TRUTHS_2022_2024 if key is None else key


#%% Data

def init_times():
    """Initialisation times of the evaluation (config.INIT_START..INIT_END at config.INIT_HOURS)."""
    t = pd.date_range(config.INIT_START.floor('D'), config.INIT_END, freq='h')
    return t[(t >= config.INIT_START) & t.hour.isin(config.INIT_HOURS)]


def valid_times(lead=None):
    """Valid times scored at one lead time (days), or their union over config.LEAD_HOURS for 'all'."""
    lead = _lead(lead)
    hours = config.LEAD_HOURS if lead == 'all' else [24 * lead]
    out = pd.DatetimeIndex([])
    for h in hours:
        out = out.union(init_times() + pd.Timedelta(hours=h))
    return out


@functools.lru_cache(maxsize=4)
def _truth(var, lead, key):
    with ev._step(f'  loading {key} {var}, {lead}-day valid times'):
        da = data.load(key, var).sel(time=valid_times(lead).values)
        return da.transpose('time', 'latitude', 'longitude').load()


def truth(var, lead=None, key=None):
    """Truth field (time, latitude, longitude) at the valid times of one lead time, in memory.
    Kept in its file's dtype so that quantiles match functions.rmse_region bit for bit."""
    return _truth(var, _lead(lead), _truth_key(key))


@functools.lru_cache(maxsize=2)
def _anomalies(var, lead, key, window):
    da = truth(var, lead, key).astype('float64')
    clim = da.groupby('time.hour').map(lambda g: g.rolling(time=window, center=True, min_periods=1).mean())
    return da - clim      # aligned on time, whatever order groupby returns


def anomalies(var, lead=None, key=None, window_days=None):
    """Departure from the running mean (ANOM_WINDOW_DAYS) at the same grid point and hour of day."""
    return _anomalies(var, _lead(lead), _truth_key(key), window_days or ANOM_WINDOW_DAYS)


def extremes(case, region, lead=None, key=None):
    """(region field, boolean mask of the extremes, threshold), selected as rmse_region does."""
    c = CASES[case]
    if c['quant'] is None:
        raise ValueError(f'{case!r} is not an extreme case; choose from {EXTREME_CASES}')
    da = ev._region_cut(truth(c['var'], lead, key), region)
    thr = np.quantile(da.values, c['quant'])
    mask = da > thr if c['greater'] else da < thr
    return da, mask, float(thr)


def _weights(da):
    return np.cos(np.deg2rad(da['latitude'])).broadcast_like(da).values


def _wmean(x, w):
    return float(np.sum(x * w) / np.sum(w))


def _wstd(x, w):
    return float(np.sqrt(_wmean((x - _wmean(x, w)) ** 2, w)))


def _area_share(mask):
    """Fraction (%) of the region's area that is extreme at each time step."""
    w = np.cos(np.deg2rad(mask['latitude']))
    return (mask * w).sum(['latitude', 'longitude']) / (w.sum() * mask.sizes['longitude']) * 100


#%% Events: connected extreme points in (time, latitude, longitude)

def _label_events(mask, wrap_lon):
    """Label connected extreme points (neighbours in time, latitude and longitude, diagonals
    included; one time step = 12 h). wrap_lon joins the first and last longitude (full circle).
    Returns (labels array, number of events)."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
    if not (wrap_lon and n):
        return lab, n
    parent = np.arange(n + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first, last = lab[..., 0], lab[..., -1]
    T, L = first.shape
    pairs = []
    for dt in (-1, 0, 1):
        for dl in (-1, 0, 1):
            a = first[max(0, dt):T + min(0, dt), max(0, dl):L + min(0, dl)]
            b = last[max(0, -dt):T + min(0, -dt), max(0, -dl):L + min(0, -dl)]
            k = (a > 0) & (b > 0)
            pairs.append(np.stack([a[k], b[k]], 1))
    for i, j in np.unique(np.concatenate(pairs), axis=0):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n + 1)])
    _, new = np.unique(roots, return_inverse=True)        # 0 stays 0 (background)
    return new.reshape(roots.shape)[lab], int(new.max())


def event_table(mask, step_hours=12):
    """One row per event: size (extreme points), start, duration (h), max area at one time step (points)."""
    box_lon = mask.sizes['longitude'] * float(np.diff(mask['longitude'].values[:2])[0])
    lab, n = _label_events(mask.values, wrap_lon=box_lon >= 359)
    if n == 0:
        return pd.DataFrame(columns=['size', 'start', 'duration_h', 'max_points'])
    t, _, _ = np.nonzero(lab)
    ev_id = lab[lab > 0]
    df = pd.DataFrame({'event': ev_id, 't': t})
    g = df.groupby('event')['t']
    per_step = df.groupby(['event', 't']).size().groupby('event').max()
    times = mask['time'].values
    return pd.DataFrame({'size': g.size(), 'start': times[g.min().values],
                         'duration_h': (g.max() - g.min() + 1) * step_hours,
                         'max_points': per_step}).sort_values('size', ascending=False)


#%% Tables

def spread_stats(var='temp', lead=None, key=None, save=True):
    """Per region: cos-weighted mean and SD of all values and of the anomalies, and the quantile
    thresholds of the var's extreme cases."""
    full, anom = truth(var, lead, key), anomalies(var, lead, key)
    qs = sorted({c['quant'] for c in CASES.values() if c['var'] == var and c['quant'] is not None})
    rows = []
    for r in config.REGIONS:
        x = ev._region_cut(full, r)
        a = ev._region_cut(anom, r).values
        w = _weights(x)
        xv = x.values.astype('float64')
        row = {'Region': r, 'grid points': x.sizes['latitude'] * x.sizes['longitude'],
               'mean': _wmean(xv, w) - _offset(var), 'SD': _wstd(xv, w), 'SD anomaly': _wstd(a, w),
               'SD anomaly / SD': _wstd(a, w) / _wstd(xv, w)}
        row.update({f'q{100 * q:g}': float(np.quantile(x.values, q)) - _offset(var) for q in qs})
        rows.append(row)
    out = pd.DataFrame(rows).set_index('Region')
    print(f'\n=== Spread of {_truth_key(key)} {var} ({_unit(var)}), {_lead(lead)}-day valid times ===')
    print(out.round(2).to_string())
    if save:
        _save_table(out, f'spread_{var}', lead, key)
    return out


def case_stats(case='hot_95', lead=None, key=None, save=True):
    """Per region, for one extreme case:
    threshold        the region's quantile
    SD extremes      cos-weighted SD of the selected values
    mean anomaly     cos-weighted mean anomaly of the selected values: how unusual they are for
                     their place and season (near 0 = just the warmest place / time of year)
    % also anomaly-extreme  share of the selected points that are also beyond the same quantile of
                     the region's anomalies
    % points never   share of the region's grid points that are never selected
    % points for half  smallest share of grid points holding half of the selected points
    events, largest %, top-5 %  connected events (see event_table) and the share of the selected
                     points in the largest one / five
    median / max duration (h), median size (points)
    """
    c = CASES[case]
    anom = anomalies(c['var'], lead, key)
    rows = []
    for r in config.REGIONS:
        x, mask, thr = extremes(case, r, lead, key)
        m = mask.values
        n = int(m.sum())
        a = ev._region_cut(anom, r).values
        w = _weights(x)
        a_thr = np.quantile(a, c['quant'])
        a_ext = a > a_thr if c['greater'] else a < a_thr
        counts = np.sort(m.sum(axis=0).ravel())[::-1]
        half = np.searchsorted(np.cumsum(counts), n / 2) + 1
        ev_tab = event_table(mask)
        rows.append({'Region': r, 'threshold': thr - _offset(c['var']), 'points': n,
                     'SD extremes': _wstd(x.values[m].astype('float64'), w[m]),
                     'mean anomaly': _wmean(a[m], w[m]),
                     '% also anomaly-extreme': 100 * (m & a_ext).sum() / n,
                     '% points never': 100 * np.mean(counts == 0),
                     '% points for half': 100 * half / counts.size,
                     'events': len(ev_tab),
                     'largest %': 100 * ev_tab['size'].iloc[0] / n,
                     'top-5 %': 100 * ev_tab['size'].iloc[:5].sum() / n,
                     'median duration h': ev_tab['duration_h'].median(),
                     'max duration h': ev_tab['duration_h'].max(),
                     'median size': ev_tab['size'].median()})
    out = pd.DataFrame(rows).set_index('Region')
    print(f'\n=== {c["title"]} ({_unit(c["var"])}): {_truth_key(key)}, {_lead(lead)}-day valid times ===')
    with pd.option_context('display.width', 250, 'display.max_columns', None):
        print(out.round(2).to_string())
    if save:
        _save_table(out, f'case_stats_{case}', lead, key)
    return out


#%% Map helpers

def _x0_for(lon):
    """Western edge of a map window in which these longitudes are contiguous."""
    lon = np.unique(np.asarray(lon) % 360)
    step = np.min(np.diff(lon)) if lon.size > 1 else 1.0
    if lon.size * step >= 360 - 1e-6:
        return -180.0
    gaps = np.diff(np.r_[lon, lon[0] + 360])
    return float(lon[(np.argmax(gaps) + 1) % lon.size] - step / 2)


_LON_FORMAT = FuncFormatter(lambda t, _: f'{(t + 180) % 360 - 180:.0f}')    # any window -> -180..180


def _wrap(lon, x0):
    return (np.asarray(lon) - x0) % 360 + x0


def _coast(ax, lw=0.4):
    b = fn._world().boundary
    for dx in (-360, 0, 360):
        b.translate(xoff=dx).plot(ax=ax, color='black', linewidth=lw)


def _map(ax, da, title, cmap, vmin=0, vmax=None, label=''):
    """da (latitude, longitude) on a plate carree map, window chosen so that it is in one piece."""
    lat = da['latitude'].values
    dy = np.min(np.abs(np.diff(lat)))
    full = np.arange(lat.min(), lat.max() + dy / 2, dy)
    if full.size != lat.size:   # e.g. Extra-Tropics: leave the gap blank instead of stretching cells over it
        da = da.sortby('latitude').reindex(latitude=full, method='nearest', tolerance=dy / 4)
    lon, lat = da['longitude'].values, da['latitude'].values
    x0 = _x0_for(lon)
    x = _wrap(lon, x0)
    order = np.argsort(x)
    pm = ax.pcolormesh(x[order], lat, da.values[:, order], cmap=cmap, vmin=vmin, vmax=vmax, shading='nearest')
    _coast(ax)
    dx, dy = np.min(np.diff(np.sort(x))), np.min(np.abs(np.diff(lat)))
    ax.set_xlim(x.min() - dx / 2, x.max() + dx / 2)
    ax.set_ylim(lat.min() - dy / 2, lat.max() + dy / 2)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.xaxis.set_major_formatter(_LON_FORMAT)
    ax.tick_params(labelsize=8)
    cax = make_axes_locatable(ax).append_axes('right', size='2.5%', pad=0.08)   # as tall as the map
    plt.colorbar(pm, cax=cax, label=label)


def _region_list(regions):
    if regions in (None, 'boxes'):
        return BOX_REGIONS, 'regions'
    if regions == 'macro':
        return MACRO_REGIONS, 'macro'
    return list(regions), 'custom'


def _grid(n, ncol, w, h):
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def _name(base, lead, key):
    k = _truth_key(key)
    return f'{base}_{_lead(lead)}d{"" if k == "era5" else "_" + k}{TAG}'


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, f'{name}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    log(f'saved {path}')
    return fig


def _save_table(df, base, lead, key):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, f'{_name(base, lead, key)}.csv')
    df.to_csv(path)
    log(f'saved {path}')


def _bound_text(c, thr):
    return f'{">" if c["greater"] else "<"} {thr - _offset(c["var"]):.1f} {_unit(c["var"])}'


#%% Figures

@ev._timed
def figure_region_maps(save=True):
    """The regions of config.REGIONS: boxes on a world map, latitude bands as bars beside it."""
    boxes = {r: b for r, b in config.REGIONS.items() if 'lon' in b}
    bands = {r: b for r, b in config.REGIONS.items() if 'lon' not in b}
    fig = plt.figure(figsize=(17, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[5, 1.4], wspace=0.05)
    ax = fig.add_subplot(gs[0])
    x0 = REGION_MAP_X0
    _coast(ax, lw=0.5)

    def lat_pieces(b):
        lo, hi = b.get('lat', (-90, 90))
        lo, hi = max(lo, -90), min(hi, 90)
        return [(lo, hi)] if lo <= hi else [(lo, 90), (-90, hi)]

    colors = plt.cm.tab10.colors
    for i, (r, b) in enumerate(boxes.items()):
        lo, hi = b['lon']
        start, width = _wrap(lo, x0), (hi - lo) % 360
        lon_pieces = ([(start, width)] if start + width <= x0 + 360
                      else [(start, x0 + 360 - start), (x0, start + width - x0 - 360)])
        for la, lb in lat_pieces(b):
            for xs, xw in lon_pieces:
                ax.add_patch(Rectangle((xs, la), xw, lb - la, facecolor=colors[i % 10], alpha=0.25,
                                       edgecolor=colors[i % 10], linewidth=2))
        la, lb = lat_pieces(b)[0]
        ax.text(lon_pieces[0][0] + 1, lb - 1.5, r, va='top', fontsize=10, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1))
    ax.set_xlim(x0, x0 + 360)
    ax.set_ylim(-90, 90)
    ax.set_aspect('equal')
    ticks = np.arange(np.ceil(x0 / 60) * 60, x0 + 361, 60)
    ax.set_xticks(ticks, [f'{(t + 180) % 360 - 180:.0f}' for t in ticks])
    ax.set_yticks(np.arange(-90, 91, 30))
    ax.set_xlabel('longitude (degrees E)')
    ax.set_ylabel('latitude')
    ax.set_title('Regional boxes', fontsize=13, fontweight='bold')

    ax2 = fig.add_subplot(gs[1], sharey=ax)
    for i, (r, b) in enumerate(bands.items()):
        for la, lb in lat_pieces(b):
            ax2.bar(i, lb - la, bottom=la, width=0.6, color=colors[(i + len(boxes)) % 10], alpha=0.6)
    ax2.set_xticks(range(len(bands)), list(bands), rotation=60, ha='right', fontsize=9)
    ax2.axhline(0, color='gray', lw=0.5)
    ax2.tick_params(labelleft=False)
    ax2.set_title('Latitude bands', fontsize=13, fontweight='bold')
    ax2.set_aspect('auto')
    if save:
        _save(fig, f'region_maps{TAG}')
    return fig


@ev._timed
def figure_extreme_frequency(case='hot_95', regions=None, lead=None, key=None, ncol=None, save=True):
    """Where the extremes are: per region, % of time steps each grid point is beyond the
    region's threshold (title). regions: None/'boxes' (the boxes and Global), 'macro' (the
    latitude bands) or a list."""
    c = CASES[case]
    regions, which = _region_list(regions)
    if which == 'macro' and ncol is None:
        # latitude bands span all longitudes: one column, row heights proportional to latitude span
        spans = [np.ptp(ev._region_cut(truth(c['var'], lead, key), r)['latitude'].values) + 20 for r in regions]
        fig, axes = plt.subplots(len(regions), 1, figsize=(12, sum(spans) * 10.5 / 360 + 1),
                                 gridspec_kw=dict(height_ratios=spans))
        axes = np.atleast_1d(axes).flat
    else:
        fig, axes = _grid(len(regions), ncol or 4, 5.2, 3.8)
    for ax, r in zip(axes, regions):
        _, mask, thr = extremes(case, r, lead, key)
        _map(ax, mask.mean('time') * 100, f'{r} ({_bound_text(c, thr)})', _CMAPS[(c['var'], c['greater'])],
             label='% of time steps')
    fig.suptitle(f'{c["title"]}: how often each grid point is selected '
                 f'({_truth_key(key)}, {_lead(lead)}-day valid times)', fontsize=14, fontweight='bold')
    fig.tight_layout()
    if save:
        _save(fig, _name(f'extreme_frequency_{case}_{which}', lead, key))
    return fig


@ev._timed
def figure_extreme_timing(case='hot_95', regions=None, lead=None, key=None, save=True):
    """When the extremes are: left, % of each region's area that is extreme at each time step
    (events show up as streaks); right, % of each region's extreme points falling in each month."""
    c = CASES[case]
    regions = list(config.REGIONS) if regions is None else list(regions)
    shares, months = [], []
    for r in regions:
        _, mask, _ = extremes(case, r, lead, key)
        shares.append(_area_share(mask).values)
        cnt = mask.sum(['latitude', 'longitude']).groupby('time.month').sum().to_series()
        months.append(cnt.reindex(range(1, 13), fill_value=0).values / cnt.sum() * 100)
    shares, months = np.array(shares), np.array(months)
    times = truth(c['var'], lead, key)['time'].values
    cmap = _CMAPS[(c['var'], c['greater'])]

    fig = plt.figure(figsize=(20, 0.42 * len(regions) + 2.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[4, 1.25], wspace=0.04)
    ax = fig.add_subplot(gs[0])
    pm = ax.pcolormesh(mdates.date2num(times), np.arange(len(regions)), shares, cmap=cmap, vmin=0,
                       vmax=np.percentile(shares, 99.5), shading='nearest')
    ax.set_yticks(range(len(regions)), regions)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.set_title('% of region area beyond its threshold, per time step', fontsize=12)
    plt.colorbar(pm, ax=ax, orientation='horizontal', pad=0.08, fraction=0.05, aspect=60, label='% of area')

    ax2 = fig.add_subplot(gs[1], sharey=ax)
    im = ax2.pcolormesh(np.arange(1, 13), np.arange(len(regions)), months, cmap=cmap, vmin=0, shading='nearest')
    for i in range(len(regions)):
        for j in range(12):
            v = months[i, j]
            ax2.text(j + 1, i, f'{v:.0f}', ha='center', va='center', fontsize=7,
                     color='white' if v > 0.6 * months.max() else 'black')
    ax2.set_xticks(range(1, 13), list('JFMAMJJASOND'))
    ax2.tick_params(labelleft=False)
    ax2.set_title('% of extremes per month', fontsize=12)
    plt.colorbar(im, ax=ax2, orientation='horizontal', pad=0.08, fraction=0.05, label='%')
    fig.suptitle(f'{c["title"]}: timing ({_truth_key(key)}, {_lead(lead)}-day valid times)',
                 fontsize=14, fontweight='bold')
    if save:
        _save(fig, _name(f'extreme_timing_{case}', lead, key))
    return fig


@ev._timed
def figure_value_histograms(var='temp', regions=None, lead=None, key=None, ncol=4, save=True):
    """Distribution of all values per region (cos-weighted), with the extreme tails of every case
    of this variable shaded (light = 5 %, dark = 1 %) and their thresholds marked."""
    regions = list(config.REGIONS) if regions is None else list(regions)
    cases = [k for k in EXTREME_CASES if CASES[k]['var'] == var]
    full = truth(var, lead, key)
    fig, axes = _grid(len(regions), ncol, 4.2, 3.0)
    for ax, r in zip(axes, regions):
        x = ev._region_cut(full, r)
        xv, w = x.values.ravel() - _offset(var), _weights(x).ravel()
        h, edges = np.histogram(xv, bins=80, weights=w, density=True)
        mid = (edges[:-1] + edges[1:]) / 2
        col = np.full(mid.shape, '#BBBBBB', dtype=object)
        for k in sorted(cases, key=lambda k: abs(CASES[k]['quant'] - 0.5)):     # 5 % first, 1 % on top
            ck = CASES[k]
            thr = np.quantile(x.values, ck['quant']) - _offset(var)
            light, dark = _TAIL_COLORS[(var, ck['greater'])]
            shade = dark if min(ck['quant'], 1 - ck['quant']) < 0.03 else light
            col[(mid > thr) if ck['greater'] else (mid < thr)] = shade
            ax.axvline(thr, color=shade, lw=1)
        ax.bar(mid, h, width=np.diff(edges), color=list(col), linewidth=0)
        ax.set_title(r, fontsize=11)
        ax.set_yticks([])
        ax.tick_params(labelsize=8)
    fig.supxlabel(f'{config.VAR_LABELS[var]}, {_unit(var)}')
    fig.suptitle(f'{config.VAR_LABELS[var]}: all values ({_truth_key(key)}, {_lead(lead)}-day valid times; '
                 f'shaded: 5 % and 1 % tails)', fontsize=14, fontweight='bold')
    fig.tight_layout()
    if save:
        _save(fig, _name(f'histograms_{var}', lead, key))
    return fig


@ev._timed
def figure_extreme_anomalies(case='hot_95', regions=None, lead=None, key=None, ncol=4, save=True):
    """Are the extremes unusual weather, or just the warmest places / season? Per region, the
    selected extremes (colour) and what is normal at the same grid points and times (gray: the
    running mean over ANOM_WINDOW_DAYS at that point and hour of day). Little offset between the
    two = the extremes are ordinary for their place and time of year."""
    c = CASES[case]
    var, off, unit = c['var'], _offset(c['var']), _unit(c['var'])
    regions = list(config.REGIONS) if regions is None else list(regions)
    anom = anomalies(var, lead, key)
    color = _TAIL_COLORS[(var, c['greater'])][1]
    fig, axes = _grid(len(regions), ncol, 4.2, 3.0)
    for ax, r in zip(axes, regions):
        x, mask, _ = extremes(case, r, lead, key)
        m, w = mask.values, _weights(x)
        val = x.values[m].astype('float64') - off
        dep = ev._region_cut(anom, r).values[m]
        normal = val - dep
        both = np.r_[val, normal]
        bins = np.linspace(np.percentile(both, 0.1), np.percentile(both, 99.9), 70)
        ax.hist(normal, bins=bins, weights=w[m], density=True, color='#BBBBBB', label='normal there and then')
        ax.hist(val, bins=bins, weights=w[m], density=True, color=color, alpha=0.6, label='extremes')
        ax.set_title(f'{r}\nextremes {_wmean(dep, w[m]):+.1f} {unit} vs normal', fontsize=10)
        ax.set_yticks([])
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=8)
    fig.supxlabel(f'{config.VAR_LABELS[var]}, {unit}  (normal = {ANOM_WINDOW_DAYS}-day running mean '
                  f'at the same grid point and hour)')
    fig.suptitle(f'{c["title"]}: selected extremes vs normal at the same points and times '
                 f'({_truth_key(key)}, {_lead(lead)}-day valid times)', fontsize=14, fontweight='bold')
    fig.tight_layout()
    if save:
        _save(fig, _name(f'extreme_anomalies_{case}', lead, key))
    return fig


@ev._timed
def figure_spread(lead=None, key=None, save=True):
    """Variability per region: SD of all values (includes geography and season) and SD of the
    anomalies (day-to-day weather only), one panel per variable. Also saves the spread tables."""
    vars_ = list(config.VARIABLES)
    fig, axes = plt.subplots(1, len(vars_), figsize=(6 * len(vars_), 0.4 * len(config.REGIONS) + 1.5), squeeze=False)
    for ax, var in zip(axes.flat, vars_):
        s = spread_stats(var, lead, key, save=save)
        y = np.arange(len(s))
        ax.hlines(y, s['SD anomaly'], s['SD'], color='#CCCCCC', lw=2)
        ax.plot(s['SD'], y, 'o', color='black', label='all values')
        ax.plot(s['SD anomaly'], y, 's', color='#D55E00', label='anomalies')
        ax.set_yticks(y, s.index)
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.grid(axis='x', alpha=0.3)
        ax.set_xlabel(f'SD ({_unit(var)})')
        ax.set_title(config.VAR_LABELS[var], fontsize=12, fontweight='bold')
    axes.flat[0].legend(fontsize=9)
    fig.suptitle(f'Spread of {_truth_key(key)} per region ({_lead(lead)}-day valid times)', fontsize=14)
    fig.tight_layout()
    if save:
        _save(fig, _name('spread', lead, key))
    return fig


#%% Run

def make_all(lead=None, key=None):
    """Every figure and table above for the extreme cases of the evaluation."""
    figure_region_maps()
    plt.close('all')
    figure_spread(lead, key)
    for var in config.VARIABLES:
        figure_value_histograms(var, lead=lead, key=key)
        plt.close('all')
    for case in EXTREME_CASES:
        case_stats(case, lead, key)
        for regions in ('boxes', 'macro'):
            figure_extreme_frequency(case, regions, lead, key)
            plt.close('all')
        figure_extreme_timing(case, lead=lead, key=key)
        figure_extreme_anomalies(case, lead=lead, key=key)
        plt.close('all')


if __name__ == '__main__':
    names = sys.argv[1:]
    if not names:
        make_all()
    for n in names:
        f = globals().get(n)
        if not (callable(f) and (n.startswith('figure_') or n.endswith('_stats'))):
            sys.exit(f'unknown figure {n!r}; choose from: '
                     + ', '.join(k for k in globals() if k.startswith('figure_') or k.endswith('_stats')))
        f()
        plt.close('all')
    log('all done')
