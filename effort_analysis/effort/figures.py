"""The four figures of the analysis. Each function takes data frames and returns a matplotlib figure."""
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

TASKS = ('tap', 'grip')
COL = {'tap': '#1D4ED8', 'grip': '#C2410C'}
NAME = {'tap': 'Tapping', 'grip': 'Gripping'}
MARK = {'tap': 'o', 'grip': 's'}
ORDER_NAME = {'tap_first': 'Tapping first', 'grip_first': 'Gripping first'}
INK, GREY = '#0F172A', '#64748B'
STYLE = {'font.size': 11, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True, 'grid.alpha': .18,
         'legend.frameon': False, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'figure.facecolor': 'white', 'axes.facecolor': 'white'}

Y_CHOICE = 'Harder option chosen (%)'
X_EFFORT = 'Effort difference (points)'
X_LEVEL = 'Effort level (% of capacity)'


def mean_ci(wide):
    """Mean and half-width of the 95% CI over participants (rows) for every column."""
    n = wide.count()
    return wide.mean(), stats.t.ppf(.975, np.maximum(n - 1, 1)) * wide.std(ddof=1) / np.sqrt(n)


def p_text(p):
    return 'p < .001' if p < .001 else f'p = {p:.3f}'.replace('0.', '.')


def _minus(x, d=2):
    return f'{x:.{d}f}'.replace('-', '−')


def _task_ticks(a):
    a.set_xticks([0, 1]); a.set_xticklabels([NAME[t] for t in TASKS], fontweight='bold')
    for lab, t in zip(a.get_xticklabels(), TASKS):
        lab.set_color(COL[t])
    a.grid(axis='x', visible=False)


def _jitter(n, seed, width=.1):
    return np.random.default_rng(seed).uniform(-width, width, n)


# ---------------------------------------------------------------- 1 calibration
def calibration(person, trials):
    """A to C: the calibration measures per participant. D: successful trials per effort level."""
    measures = [(c, lab) for c, lab in (('mvc_force_units', 'Maximum grip force\n(sensor units)'),
                                        ('sustained_grip_pct_mvc', 'Sustained grip\n(% of maximum force)'),
                                        ('tap_response_vigor_taps', 'Calibrated tap count\n(taps in 10 s)')) if c in person]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, len(measures) + 1, figsize=(3.1 * (len(measures) + 1.5), 3.6),
                               gridspec_kw={'width_ratios': [1] * len(measures) + [1.5]})
        groups = sorted(person.sex.dropna().unique()) if 'sex' in person and person.sex.notna().any() else [None]
        for i, (a, (col, lab)) in enumerate(zip(ax, measures)):
            task = 'tap' if col.startswith('tap') else 'grip'
            for j, g in enumerate(groups):
                v = (person[col] if g is None else person.loc[person.sex == g, col]).dropna().astype(float)
                a.scatter(j + _jitter(len(v), 3 + j), v, s=26, color=COL[task], marker=MARK[task], alpha=.55, lw=0)
                a.plot([j - .22, j + .22], [v.mean()] * 2, color=INK, lw=2)
            a.set(title='ABC'[i], ylabel=lab, xlim=(-.6, len(groups) - .4))
            a.set_xticks(range(len(groups))); a.set_xticklabels(['All'] if groups == [None] else [str(g).capitalize() for g in groups])
            a.grid(axis='x', visible=False)
        a = ax[-1]
        done = trials[trials.success.notna()].assign(ok=lambda d: d.success.astype(str).str.lower().eq('true'))
        for t in TASKS:
            s = done[done.modality == t].groupby('selected_effort_pct').ok.mean() * 100
            a.plot(s.index, s, color=COL[t], marker=MARK[t], lw=2, ms=6, mec='white', label=NAME[t])
        a.set(title='ABCD'[len(measures)], xlabel=X_LEVEL, ylabel='Successful trials (%)', ylim=(min(80, a.get_ylim()[0]), 101))
        a.legend(loc='lower left')
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 2 choice model
def _observed(a, fitted, t, letter, rewards, efforts):
    shade = dict(zip(rewards, np.linspace(.4, 1, len(rewards))))                     # larger reward difference = darker
    for reward, dx in zip(rewards, np.linspace(-.8, .8, len(rewards))):
        cell = fitted[(fitted.extra_reward == reward) & (fitted.modality == t)].groupby(['id', 'extra_effort_pct'])[['hard', 'fit']].mean() * 100
        m, ci = mean_ci(cell.hard.unstack())
        a.errorbar(m.index + dx, m, yerr=ci, fmt=MARK[t], color=COL[t], alpha=shade[reward], ms=5.5, mec='white', capsize=3, lw=1.2, zorder=3)
        a.plot(m.index, cell.fit.unstack().mean(), color=COL[t], alpha=shade[reward], lw=2.2, zorder=2)
    a.set(title=f'{letter}  {NAME[t]}', xticks=efforts, ylim=(0, 104))
    a.legend(handles=[Line2D([], [], color=COL[t], alpha=shade[r], lw=2.2, marker=MARK[t], mec='white', label=f"+{r:g} coin{'s' if r != 1 else ''}")
                      for r in rewards[::-1]], title='Reward difference', loc='lower left', fontsize=9.5, title_fontsize=9.5)


def _quantity(a, person, col, letter, ylabel, fixed, difference):
    """One quantity in both modalities: participants (small), fixed effect with 95% CI (large), bracket with the comparison."""
    tops, lows = [], []
    for i, (t, term) in enumerate(zip(TASKS, fixed)):
        v = person[f'{col}_{t}'].dropna()
        a.scatter(i - .14 + _jitter(len(v), 5 + i), v, s=22, color=COL[t], marker=MARK[t], alpha=.42, lw=0, zorder=2)
        a.errorbar(i + .24, term['est'], yerr=[[term['est'] - term['lo']], [term['hi'] - term['est']]], color=COL[t], marker=MARK[t],
                   ms=9, capsize=4, lw=2, zorder=3)
        a.text(i + .36, term['est'], _minus(term['est']), va='center', ha='left', fontsize=10.5)
        tops.append(max(v.max(), term['hi'])); lows.append(min(v.min(), term['lo']))
    low, top = min(min(lows), 0), max(max(tops), 0)
    span = top - low; y = top + .09 * span; sig = difference['p'] < .05; c = INK if sig else GREY
    a.plot([0, 0, 1, 1], [y - .025 * span, y, y, y - .025 * span], color=c, lw=1.1)
    a.text(.5, y + .015 * span, p_text(difference['p']), ha='center', va='bottom', color=c, fontweight='bold' if sig else 'normal', fontsize=10.5)
    a.axhline(0, color=GREY, lw=1, zorder=1)
    a.set(title=letter, ylabel=ylabel, xlim=(-.55, 1.75), ylim=(low - .05 * span, y + .14 * span))
    _task_ticks(a)


def _cost(a, choice, letter, efforts, example):
    """The cost of an effort difference in coins, one line per modality. The slope of a line is k."""
    top = efforts[-1]; x = np.linspace(0, top, 121); inside = x >= efforts[0]
    for t in TASKS:
        k = choice['k'][t]
        a.fill_between(x, k['lo'] * x / 10, k['hi'] * x / 10, color=COL[t], alpha=.13, lw=0, zorder=2)
        a.plot(x[~inside], k['est'] * x[~inside] / 10, color=COL[t], lw=1.4, ls='--', zorder=3)      # below the smallest offer
        a.plot(x[inside], k['est'] * x[inside] / 10, color=COL[t], lw=2.6, zorder=3)
        a.plot(example, k['est'] * example / 10, 'o', color=COL[t], ms=7, mec='white', zorder=4)
        a.text(top * 1.03, k['est'] * top / 10, f"{NAME[t]}\n{k['est']:.2f} [{k['lo']:.2f}, {k['hi']:.2f}]", color=COL[t], va='center', fontsize=10)
    r = choice['ratio']
    a.text(.03, .96, f"ratio {r['est']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}], {p_text(r['p'])}", transform=a.transAxes, va='top', fontsize=10.5, fontweight='bold')
    a.set(xlim=(0, top * 1.42), ylim=(0, 1.12 * max(choice['k'][t]['hi'] for t in TASKS) * top / 10), xticks=[0, *efforts],
          xlabel=X_EFFORT, ylabel='Cost of the effort difference (coins)', title=letter)


def choice_model(fitted, person, choice):
    """A, B: share of harder-option choices by effort difference, one line per reward difference; points are the
    observed means with 95% CI over participants, lines the fit of the choice model.
    C to E: baseline, reward slope and effort slope per modality.  F: the cost of effort, k, in coins per 10 points."""
    rewards = sorted(fitted.extra_reward.unique()); efforts = sorted(int(e) for e in fitted.extra_effort_pct.unique())
    term = {f['term']: f for f in choice['fixed']}; diff = choice['difference']
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(13.2, 9.3))
        top = fig.add_gridspec(1, 2, left=.07, right=.98, top=.96, bottom=.565, wspace=.08)
        low = fig.add_gridspec(1, 4, left=.07, right=.98, top=.445, bottom=.06, width_ratios=(1, 1, 1, 1.75), wspace=.62)
        a, b = fig.add_subplot(top[0]), fig.add_subplot(top[1])
        _observed(a, fitted, 'tap', 'A', rewards, efforts); _observed(b, fitted, 'grip', 'B', rewards, efforts)
        b.tick_params(labelleft=False); a.set_ylabel(Y_CHOICE)
        fig.text(.525, .515, X_EFFORT, ha='center', va='top', fontsize=11)
        c, d, e, f = (fig.add_subplot(low[i]) for i in range(4))
        _quantity(c, person, 'base', 'C', 'Baseline\n(log-odds at the middle offer)', (term['T'], term['G']), diff['baseline'])
        _quantity(d, person, 'R', 'D', 'Reward slope\n(log-odds per coin)', (term['R_t'], term['R_g']), diff['reward'])
        _quantity(e, person, 'E', 'E', 'Effort slope\n(log-odds per 10 points)', (term['E_t'], term['E_g']), diff['effort'])
        if choice['k']['valid']:
            _cost(f, choice, 'F', efforts, example=efforts[len(efforts) // 2])
        else:
            f.axis('off'); f.text(0, .5, 'F  No cost of effort:\na reward slope is not positive\nor an effort slope is not negative.', va='center')
    return fig


# ---------------------------------------------------------------- 3 effort ratings
def ratings(r):
    """A: effort rating per effort level (thin lines: participants; points: mean with 95% CI).
    B: each participant's mean rating in the two modalities."""
    wide = r.groupby(['id', 'modality', 'level']).rating.mean().unstack('level')
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={'width_ratios': (1.9, 1)})
        for t, dx in zip(TASKS, (-.6, .6)):
            w = wide.xs(t, level='modality')
            a.plot(w.columns, w.T, color=COL[t], alpha=.1, lw=1, zorder=1)
            m, ci = mean_ci(w)
            a.errorbar(m.index + dx, m, yerr=ci, color=COL[t], marker=MARK[t], ms=6, mec='white', capsize=3, lw=2.2, zorder=3, label=NAME[t])
        a.set(title='A', xlabel=X_LEVEL, ylabel='Effort rating', xticks=list(wide.columns)); a.legend(loc='upper left')
        per = r.groupby(['id', 'modality']).rating.mean().unstack()[list(TASKS)]
        b.plot([0, 1], per.T, color=GREY, alpha=.35, lw=1, zorder=1)
        for i, t in enumerate(TASKS):
            b.scatter([i] * len(per), per[t], s=24, color=COL[t], marker=MARK[t], alpha=.6, lw=0, zorder=2)
            b.plot([i - .18, i + .18], [per[t].mean()] * 2, color=INK, lw=2.4, zorder=3)
        b.set(title='B', ylabel='Mean effort rating', xlim=(-.5, 1.5)); _task_ticks(b)
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 4 fatigue
def fatigue(f):
    """Fatigue on each participant's own range (0 = own lowest, 1 = own highest rating).
    A: course over the session per modality order. B: course within a modality block."""
    switch = f.loc[f.block == 1, 'rating_no'].max() + .5
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={'width_ratios': (1.7, 1)})
        for o, colour in (('tap_first', COL['tap']), ('grip_first', COL['grip'])):
            w = f[f.order == o].pivot_table(index='id', columns='rating_no', values='own_range')
            if len(w):
                m, ci = mean_ci(w)
                a.fill_between(m.index, m - ci, m + ci, color=colour, alpha=.14, lw=0)
                a.plot(m.index, m, color=colour, marker='o', ms=4.5, lw=2, label=f'{ORDER_NAME[o]} (n = {len(w)})')
        a.axvline(switch, color=INK, lw=1, ls='--'); a.text(switch + .2, .02, 'modality switch', fontsize=9.5, va='bottom')
        a.set(title='A', xlabel='Fatigue rating number', ylabel='Fatigue (own range)', ylim=(0, 1)); a.legend(loc='upper left')
        for t, dx in zip(TASKS, (-.12, .12)):
            m, ci = mean_ci(f[f.modality == t].pivot_table(index='id', columns='position', values='own_range'))
            b.errorbar(m.index + dx, m, yerr=ci, color=COL[t], marker=MARK[t], ms=5.5, mec='white', capsize=2.5, lw=2, label=NAME[t])
        b.set(title='B', xlabel='Rating number within the modality', ylabel='Fatigue (own range)', ylim=(0, 1)); b.legend(loc='upper left')
        fig.tight_layout()
    return fig
