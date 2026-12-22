"""
Probability of extremes from the FCN3 20-member ensemble (2024): Brier score analysis.

Event: the value at a grid point is beyond that point's own ERA5 extreme threshold, e.g. above
its 99th percentile (hot / wind) or below its 1st percentile (cold). The threshold is the ERA5
quantile over every valid time that is evaluated (2 Jan - 26 Dec 2024, 00/12 UTC), so it is the
same for every lead time.

Forecast probability p = share of the ensemble members beyond the threshold. IFS HRES, AIFS and
GraphCast are single forecasts: p is 0 or 1.

Scores (cos-latitude weighted over grid points and times, per region of config.REGIONS):
  Brier score        BS = mean (p - o)^2, o = 1 if ERA5 is beyond the threshold
  Brier skill score  BSS = 1 - BS / BS_clim, BS_clim = the score of always forecasting the
                     climatological probability (the tail size, e.g. 0.01). 1 = perfect,
                     0 = no better than climatology, < 0 = worse.
  fair BSS           per member subset of N >= 2: BS_fair = mean[(k/N - o)^2 - k (N - k) / (N^2 (N - 1))],
                     k of the N members beyond the threshold (Ferro 2014). Removes the penalty a
                     finite ensemble pays for its size; shown as a line on the BSS-vs-members plots.
  'FCN3-ENS-inf'     fair Brier score (Ferro 2014) of the 20 members: an unbiased estimate of
                     the score of an infinitely large ensemble of the same model.
  BS of N members    for members drawn at random from the same model,
                     E[BS_N] = BS_inf + U / N, with U = the mean of k (M - k) / (M (M - 1)),
                     k of the M = 20 members beyond the threshold (unbiased p (1 - p)).
                     The curve figure uses this; the scorecard uses the actual subsets.
Significance (scorecard outline): Brier score different from IFS HRES, two-sided 5 %, errors
clustered by grid point and time (as for the bias scorecards).

Run (weatherbench env; ESM_PERIOD defaults to 2024 here):
    python Evaluation_ensemble_probability.py             # compute (or load cache) + all figures
Scores are cached in results/ensemble_probability_2024.pkl; delete it (or RECOMPUTE = True)
after changing the data or the settings below.
"""

import os

os.environ.setdefault('ESM_PERIOD', '2024')

import pickle
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import t as t_dist

import config
import data
import functions as fn
from Evaluation_semi_operational_models import _step, log

if config.PERIOD != '2024':
    sys.exit(f'the FCN3 ensemble covers 2024 only; ESM_PERIOD is {config.PERIOD!r}')


#%% Settings

MEMBERS_FILE = os.path.join(config.DATA_DIR, 'fcn3_ens_2024_members_1p5deg.zarr')
N_MEMBERS = 20
DETERMINISTIC = ['ifs_op', 'aifs', 'graphcast_op']
REFERENCE = 'ifs_op'                     # significance is tested against this model
# member subsets scored as ensembles; keys (and labels) as in config.FORECASTS
SUBSETS = {
    'fcn3_ens_m0': [0],
    'fcn3_ens_m18_19': [18, 19],
    'fcn3_ens_m15_17': [15, 16, 17],
    'fcn3_ens_m10_14': list(range(10, 15)),
    'fcn3_ens_m0_9': list(range(10)),
    'fcn3_ens': list(range(20)),
}
INF = 'fcn3_ens_inf'
config.FORECASTS[INF] = dict(label='FCN3-ENS-∞ (est.)', color='#555555', map_color='#333333')
# fair Brier score (Ferro 2014) of each subset with >= 2 members: the subset's score corrected
# for its ensemble size, i.e. an estimate of what an infinite ensemble would score, from that
# subset alone (undefined for 1 member). Shown as the 'fair BSS' line; not on the scorecards.
FAIR = {m: f'{m}_fair' for m, idx in SUBSETS.items() if len(idx) > 1}
MODELS = DETERMINISTIC + list(SUBSETS) + [INF] + list(FAIR.values())
# True: also show the infinite-ensemble estimate (scorecard row, line) and the expected-score
# curve extrapolated beyond 20 members. False: figures show only actual member subsets.
SHOW_ESTIMATE = False

LEADS = [1, 3, 5, 7, 10]
# tail = climatological probability of the event; upper = above (True) or below the threshold
CASES = {
    'cold_01': dict(var='temp', tail=0.01, upper=False, card='Cold extremes 1%'),
    'hot_99':  dict(var='temp', tail=0.01, upper=True, card='Hot extremes 1%'),
    'wind_99': dict(var='wind', tail=0.01, upper=True, card='Wind extremes 1%'),
    'cold_05': dict(var='temp', tail=0.05, upper=False, card='Cold extremes 5%'),
    'hot_95':  dict(var='temp', tail=0.05, upper=True, card='Hot extremes 5%'),
    'wind_95': dict(var='wind', tail=0.05, upper=True, card='Wind extremes 5%'),
}
SETS = {'01': ['cold_01', 'hot_99', 'wind_99'], '05': ['cold_05', 'hot_95', 'wind_95']}

FIG_DIR = os.environ.get('ESM_FIG_DIR', os.path.join('figs', '2024-fcn3-brier'))
TAG = os.environ.get('ESM_TAG', '_2024_fcn3-brier')
CACHE = os.path.join('results', 'ensemble_probability_2024.pkl')
RECOMPUTE = False


#%% Thresholds and per-point scores

def threshold(var, tail, upper):
    """ERA5 quantile at every grid point (lon x lat) over all evaluated valid times."""
    lo = config.INIT_START + pd.Timedelta(hours=min(config.LEAD_HOURS))
    hi = config.INIT_END + pd.Timedelta(hours=max(config.LEAD_HOURS))
    da = data.load('era5', var).sel(time=slice(lo, hi)).transpose('time', 'longitude', 'latitude')
    return np.quantile(da.values, 1 - tail if upper else tail, axis=0), da


def load_members(var, lead, valid, lat, lon):
    """Members (time, member, lon, lat) for the inits whose valid time is `valid`."""
    init = valid - np.timedelta64(24 * lead, 'h')
    da = (xr.open_zarr(MEMBERS_FILE)[config.VARIABLES[var]]
          .sel(prediction_timedelta=24 * lead, time=init)
          .transpose('time', 'ensemble', 'longitude', 'latitude'))
    if not (np.array_equal(da.latitude.values, lat) and np.array_equal(da.longitude.values, lon)):
        raise ValueError('members file is not on the ERA5 grid')
    if list(da.ensemble.values) != list(range(N_MEMBERS)):
        raise ValueError(f'unexpected members {da.ensemble.values}')
    return da.values


def point_scores(case, f, members, thr):
    """Per-point Brier scores of every model, as a functions.Fields (so .region() works).
    truths: 'obs' (event 0/1), 'clim' (BS of climatology), 'unc' (unbiased p(1-p) of the
    20 members); forecasts: BS of each model. Also the global reliability counts."""
    c = CASES[case]
    beyond = (lambda x: x > thr) if c['upper'] else (lambda x: x < thr)
    o = beyond(f.truths['era5']).astype(np.float32)
    ex = beyond(members)                                   # (time, member, lon, lat) bool
    bs, prob = {}, {}
    for m in DETERMINISTIC:
        prob[m] = beyond(f.forecasts[m]).astype(np.float32)
        bs[m] = (prob[m] - o) ** 2
    for m, idx in SUBSETS.items():
        kn = ex[:, idx].sum(axis=1, dtype=np.float32)
        n = len(idx)
        bs[m] = (kn / n - o) ** 2
        if m in FAIR:
            bs[FAIR[m]] = bs[m] - kn * (n - kn) / (n * n * (n - 1))
    k = ex.sum(axis=1, dtype=np.float32)
    M = N_MEMBERS
    bs[INF] = (k / M - o) ** 2 - k * (M - k) / (M * M * (M - 1))
    truths = dict(obs=o, clim=(c['tail'] - o) ** 2, unc=k * (M - k) / (M * (M - 1)))
    fields = fn.Fields(c['var'], f.lead_days, f.lat, f.lon, f.time, truths, bs)

    # reliability (global, 20 members): weighted counts per number of members k
    w = f.cos_weights()
    kk = k.ravel().astype(np.int64)
    rel = dict(w=np.bincount(kk, weights=w, minlength=M + 1),
               wo=np.bincount(kk, weights=w * o.ravel(), minlength=M + 1))
    for m in DETERMINISTIC:
        d = prob[m].ravel().astype(np.int64)
        rel[m] = dict(w=np.bincount(d, weights=w, minlength=2),
                      wo=np.bincount(d, weights=w * o.ravel(), minlength=2))
    return fields, rel


def score_region(f):
    """Rows (one per model) of BS, BSS and significance vs REFERENCE for one region."""
    w = f.cos_weights()
    n = w.size
    mean = lambda a: float(np.sum(w * a.ravel()) / n)
    clim, unc, base = mean(f.truths['clim']), mean(f.truths['unc']), mean(f.truths['obs'])
    point, tidx = f.flat_codes()
    ref = f.forecasts[REFERENCE].ravel()
    crit = t_dist(df=n).ppf(0.975)
    rows = []
    for m in MODELS:
        a = f.forecasts[m].ravel()
        sig = 0.0
        if m != REFERENCE and m not in FAIR.values():      # no tests for the fair scores
            ts = fn._twoway_clustered_tstat(w * (a - ref), point, tidx)
            sig = float(np.isfinite(ts) and abs(ts) > crit)
        bs = mean(a)
        rows.append(dict(region=f.region_name, model=m, bs=bs, bss=1 - bs / clim, sig=sig,
                         bs_clim=clim, unc=unc, base_rate=base))
    return rows


def compute():
    """All scores: (DataFrame of rows, {(case, lead): reliability counts})."""
    rows, rel = [], {}
    for var in ('temp', 'wind'):
        cases = [c for c in CASES if CASES[c]['var'] == var]
        thr = {}
        for c in cases:
            thr[c], era5 = threshold(var, CASES[c]['tail'], CASES[c]['upper'])
        for lead in LEADS:
            with _step(f'{var} {lead}-day'):
                f = fn.load_fields(var, lead, DETERMINISTIC)
                if not (np.array_equal(era5.latitude.values, f.lat) and np.array_equal(era5.longitude.values, f.lon)):
                    raise ValueError('threshold grid differs from the forecast grid')
                members = load_members(var, lead, f.time, f.lat, f.lon)
                for c in cases:
                    pf, rel[(c, lead)] = point_scores(c, f, members, thr[c])
                    for r in config.REGIONS:
                        for row in score_region(pf.region(r)):
                            rows.append(dict(case=c, lead=lead, **row))
                    del pf
                del members, f
    return pd.DataFrame(rows), rel


def results():
    if os.path.exists(CACHE) and not RECOMPUTE:
        with open(CACHE, 'rb') as fh:
            res = pickle.load(fh)
        if set(MODELS) <= set(res[0].model):            # else: cache from an older version
            return res
    res = compute()
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, 'wb') as fh:
        pickle.dump(res, fh)
    return res


#%% Figures

def _save_mpl(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, f'{name}{TAG}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    log(f'saved {path}')


def _tables(df, case):
    """{lead: DataFrame (rows = regions, columns = models + 's <model>')} for fn.scorecard_grid."""
    out = {}
    for lead in LEADS:
        d = df[(df.case == case) & (df.lead == lead)]
        ms = [m for m in MODELS if m not in FAIR.values() and (SHOW_ESTIMATE or m != INF)]
        vals = d.pivot(index='region', columns='model', values='bss')[ms]
        sig = d.pivot(index='region', columns='model', values='sig')[ms].add_prefix('s ')
        out[lead] = pd.concat([vals, sig], axis=1).loc[list(config.REGIONS)]
    return out


def figure_bss_scorecards(df, which='01'):
    """BSS scorecards (models x leads, one card per region) for the cases of SETS[which].
    Fill = BSS (blue = better than climatology); outline = BS significantly different from
    IFS HRES."""
    panels = [fn.scorecard_grid(_tables(df, c), title=CASES[c]['card'], reference=None, limit=1,
                                metric='bias', reverse=True,
                                legend='Brier skill score vs climatology (outline: differs from IFS HRES)')
              for c in SETS[which]]
    fig = fn.panel_grid(panels, ncol=len(panels), fontsize=50)
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, f'{which}_bss_scorecard{TAG}.png')
    fig.savefig(path)
    log(f'saved {path}')


_STYLES = {'ifs_op': '-', 'aifs': '--', 'graphcast_op': '-.'}
_X_AT_ONE = {'ifs_op': 1.0, 'aifs': 1.035, 'graphcast_op': 0.965}   # spread so markers don't overlap


def figure_bss_vs_members(df, which='01', region='Global'):
    """BSS of the FCN3 member subsets vs ensemble size (cases x leads), with the single models
    as lines. SHOW_ESTIMATE adds the expected-score curve (to 100 members) and the
    infinite-ensemble estimate."""
    cases = SETS[which]
    fig, axes = plt.subplots(len(cases), len(LEADS), figsize=(3.2 * len(LEADS), 2.9 * len(cases)),
                             sharex=True, sharey='row', squeeze=False)   # one y-scale per case
    n = np.unique(np.round(np.logspace(0, np.log10(100), 60)))
    for i, c in enumerate(cases):
        for j, lead in enumerate(LEADS):
            ax = axes[i, j]
            d = df[(df.case == c) & (df.lead == lead) & (df.region == region)].set_index('model')
            sizes = [len(SUBSETS[m]) for m in SUBSETS]
            actual = [d.loc[m, 'bss'] for m in SUBSETS]
            if SHOW_ESTIMATE:
                inf, unc, clim = d.loc[INF, 'bs'], d.loc[INF, 'unc'], d.loc[INF, 'bs_clim']
                bss_n = 1 - (inf + unc / n) / clim
                ax.plot(n[n <= N_MEMBERS], bss_n[n <= N_MEMBERS], color='#9467BD', lw=2)
                ax.plot(n[n >= N_MEMBERS], bss_n[n >= N_MEMBERS], color='#9467BD', lw=2, ls=':')
                ax.axhline(d.loc[INF, 'bss'], color='#9467BD', lw=1, alpha=0.5)
            else:
                ax.plot(sizes, actual, color='#9467BD', lw=2)
            ax.plot(sizes, actual, 'o', ms=6, mfc='white', mec='#9467BD', mew=1.5)
            fair = [(len(SUBSETS[m]), d.loc[f, 'bss']) for m, f in FAIR.items()]
            ax.plot(*zip(*fair), color='#9467BD', lw=1.5, ls='--', marker='s', ms=5, mfc='#9467BD', mec='white')
            for m in DETERMINISTIC:
                ax.axhline(d.loc[m, 'bss'], color=config.FORECASTS[m]['map_color'], lw=1.5, ls=_STYLES[m])
            ax.axhline(0, color='#888888', lw=0.8)
            ax.set_xscale('log')
            ticks = [1, 2, 5, 10, 20, 50, 100] if SHOW_ESTIMATE else [1, 2, 3, 5, 10, 20]
            ax.set_xticks(ticks, labels=[str(x) for x in ticks])
            ax.minorticks_off()
            ax.grid(alpha=0.25, lw=0.5)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(f'{lead}-day lead', fontsize=11)
            if j == 0:
                ax.set_ylabel(f'{CASES[c]["card"]}\nBrier skill score', fontsize=10)
            if i == len(cases) - 1:
                ax.set_xlabel('ensemble members')
    if SHOW_ESTIMATE:
        handles = [plt.Line2D([], [], color='#9467BD', lw=2, label='FCN3, N members (expected)'),
                   plt.Line2D([], [], color='#9467BD', lw=2, ls=':', label='FCN3, extrapolated beyond 20'),
                   plt.Line2D([], [], color='#9467BD', lw=1, alpha=0.5, label='FCN3, infinite ensemble (est.)'),
                   plt.Line2D([], [], ls='', marker='o', ms=6, mfc='white', mec='#9467BD', mew=1.5,
                              label='FCN3 member subsets (actual)')]
    else:
        handles = [plt.Line2D([], [], color='#9467BD', lw=2, marker='o', ms=6, mfc='white', mec='#9467BD',
                              mew=1.5, label='FCN3 ensemble (members 0 | 18-19 | 15-17 | 10-14 | 0-9 | 0-19)')]
    handles.append(plt.Line2D([], [], color='#9467BD', lw=1.5, ls='--', marker='s', ms=5, mfc='#9467BD',
                              mec='white', label='FCN3 fair BSS (corrected for ensemble size)'))
    handles += [plt.Line2D([], [], color=config.FORECASTS[m]['map_color'], lw=1.5, ls=_STYLES[m],
                           label=fn.label(m)) for m in DETERMINISTIC]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f'Brier skill score vs ensemble size, {region}, 2024 (0 = climatology)', y=1.0)
    fig.tight_layout()
    _save_mpl(fig, f'{which}_bss_vs_members_{region.replace(" ", "_")}')


def figure_reliability(rel, which='01'):
    """Reliability (top row per case) and how often each probability is forecast (bottom row),
    global, 20 members; single models as points at p = 1."""
    cases = SETS[which]
    p = np.arange(N_MEMBERS + 1) / N_MEMBERS
    fig, axes = plt.subplots(2 * len(cases), len(LEADS), figsize=(3.0 * len(LEADS), 4.2 * len(cases)),
                             gridspec_kw=dict(height_ratios=[3, 1] * len(cases)), squeeze=False)
    for i, c in enumerate(cases):
        for j, lead in enumerate(LEADS):
            r = rel[(c, lead)]
            ax, axh = axes[2 * i, j], axes[2 * i + 1, j]
            with np.errstate(invalid='ignore', divide='ignore'):
                freq = r['wo'] / r['w']
            share = r['w'] / r['w'].sum()
            ok = share > 1e-5                                  # skip almost empty bins
            ax.plot([0, 1], [0, 1], color='#888888', lw=0.8)
            ax.axhline(CASES[c]['tail'], color='#888888', lw=0.8, ls=':')
            ax.plot(p[ok], freq[ok], '-o', color='#9467BD', lw=2, ms=4)
            for m in DETERMINISTIC:
                d = r[m]
                ax.plot(_X_AT_ONE[m], d['wo'][1] / d['w'][1], marker={'ifs_op': 's', 'aifs': '^', 'graphcast_op': 'D'}[m],
                        ms=7, ls='', color=config.FORECASTS[m]['map_color'], mec='white', mew=1)
            ax.set(xlim=(-0.03, 1.06), ylim=(-0.03, 1.05), aspect='equal')
            ax.grid(alpha=0.25, lw=0.5)
            axh.bar(p, share, width=0.04, color='#9467BD')
            axh.set_yscale('log')
            axh.set_ylim(1e-6, 1.5)
            axh.set_xlim(-0.03, 1.05)
            for a in (ax, axh):
                for s in ('top', 'right'):
                    a.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(f'{lead}-day lead', fontsize=11)
            if j == 0:
                ax.set_ylabel(f'{CASES[c]["card"]}\nobserved frequency', fontsize=10)
                axh.set_ylabel('share of\nforecasts', fontsize=9)
            if i == len(cases) - 1:
                axh.set_xlabel('forecast probability (FCN3, 20 members)')
    handles = [plt.Line2D([], [], color='#9467BD', lw=2, marker='o', ms=4, label='FCN3-ENS-20'),
               plt.Line2D([], [], color='#888888', lw=0.8, label='perfect reliability'),
               plt.Line2D([], [], color='#888888', lw=0.8, ls=':', label='climatology')]
    handles += [plt.Line2D([], [], ls='', marker={'ifs_op': 's', 'aifs': '^', 'graphcast_op': 'D'}[m], ms=7,
                           color=config.FORECASTS[m]['map_color'], label=f'{fn.label(m)} (when it forecasts the event)')
                for m in DETERMINISTIC]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle('Reliability of extreme-event probabilities, global, 2024', y=1.0)
    fig.tight_layout()
    _save_mpl(fig, f'{which}_reliability_global')


def make_all():
    df, rel = results()
    os.makedirs(FIG_DIR, exist_ok=True)
    df.to_csv(os.path.join(FIG_DIR, f'brier_scores{TAG}.csv'), index=False)
    for which in SETS:
        figure_bss_scorecards(df, which)
        for region in ('Global', 'Northern Hemisphere', 'Europe'):
            figure_bss_vs_members(df, which, region)
        figure_reliability(rel, which)
    g = df[df.region == 'Global'].pivot_table(index=['case', 'model'], columns='lead', values='bss')
    print(g.reindex(MODELS, level=1).round(3).to_string())


if __name__ == '__main__':
    make_all()
    log('all done')
    os._exit(0)
