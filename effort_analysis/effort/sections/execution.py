"""What an effort level changed in the executed trials: the duration of a trial, the time and the intensity per effort
level, and the cost of a harder option split into time and intensity (execution.R)."""
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import Section, data, figures, report as rp
from .choices import paired_t
from .sample import summary, true

TITLE = 'What an effort level changed: time and intensity'
NEEDS = ('choice_model',)
COUNTDOWN_S = 2                # duration_s of a trial includes the countdown of the app
TAP_WINDOW_S = 10              # the calibrated tap count is the number of taps in 10 s
TIME, INTENSITY = '#0F766E', '#B45309'
MEASURES = (('time', TIME, 'o'), ('intensity', INTENSITY, 's'))
NEEDED = ('duration_s', 'success', 'target_value', 'tap_count', 'tap_median_iti_ms', 'mean_held_force')
ACTIVE = ('force_active_s', 'force_active_mean')                       # optional columns of the trials table, see per_level


def has(table, *columns):
    return all(c in table and table[c].notna().any() for c in columns)


def holm(p):
    """Holm-corrected p values, in the order given."""
    p = np.asarray(p, float); order = np.argsort(p); out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return out


def stars(p):
    return '*' if p < .05 else 'n.s.'


def bracket(a, x0, x1, y, h, p):
    """A bracket from x0 to x1 at height y with a star above it; grey and 'n.s.' if not significant."""
    c = figures.INK if p < .05 else figures.GREY
    a.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color=c, lw=1.1)
    a.text((x0 + x1) / 2, y + h * .6, stars(p), ha='center', va='bottom', color=c, fontsize=12, fontweight='bold' if p < .05 else 'normal')


# ---------------------------------------------------------------- 1 duration of the trials
def durations(trials):
    """Duration of the executed choice trials (the countdown included) and the length of the choice block per modality."""
    c = trials[(trials.trial_kind == 'choice') & trials.duration_s.notna()]
    by_level = c.groupby(['modality', 'selected_effort_pct']).duration_s.agg(['count', 'mean', 'std'])
    res = {'by_level': by_level.reset_index().rename(columns={'selected_effort_pct': 'level', 'count': 'n', 'std': 'sd'}),
           'overall': {t: summary(c.duration_s[c.modality == t]) for t in data.MODALITIES},
           's_per_10_points': {t: np.polyfit(by_level.loc[t].index, by_level.loc[t]['mean'], 1)[0] * 10 for t in data.MODALITIES}}
    head = ['Effort level (%)'] + [f'{rp.NAME[t]}: {x}' for t in data.MODALITIES for x in ('trials', 'M (s)', 'SD')]
    wide = by_level.unstack('modality')
    rows = [(f'{level:g}', *(x for t in data.MODALITIES for x in (rp.num(r[('count', t)], 0), rp.num(r[('mean', t)]), rp.num(r[('std', t)]))))
            for level, r in wide.iterrows()]
    o = res['overall']
    text = ('Duration of the executed choice trials, the countdown included. Over all effort levels: '
            + '; '.join(f"{rp.NAME[t].lower()} M = {rp.num(o[t]['mean'])} s (SD = {rp.num(o[t]['sd'])})" for t in data.MODALITIES) + '. Per 10 points of the '
            'effort level (slope of the means below): ' + ', '.join(f"{rp.NAME[t].lower()} {rp.num(v)} s" for t, v in res['s_per_10_points'].items()) + '.')
    if has(c, 'started_at', 'completed_at'):
        by = [c.upload_id, c.modality]
        block = ((pd.to_datetime(c.completed_at).groupby(by).max() - pd.to_datetime(c.started_at).groupby(by).min()).dt.total_seconds() / 60).unstack()
        res['choice_block_min'] = {**{t: summary(block[t]) for t in data.MODALITIES}, 'longer_in_tapping': int((block.tap > block.grip).sum()), 'n': len(block)}
        b = res['choice_block_min']
        text += (' The choice block took ' + ' and '.join(f"M = {rp.num(b[t]['mean'], 1)} min (SD = {rp.num(b[t]['sd'], 1)}) in {rp.NAME[t].lower()}" for t in data.MODALITIES)
                 + f"; it was longer in tapping for {b['longer_in_tapping']} of {b['n']} participants.")
    return res, rp.p(text) + rp.table(head, rows)


# ---------------------------------------------------------------- 2 time and intensity per effort level
def per_level(tables, levels):
    """Time (s) and intensity (share of the calibrated value) per participant, modality and effort level.
    Per successful trial, time and output (intensity x time) are
      tapping   number of taps x mean interval between taps, if the tap times are known (table tap_trial_times, built
                from uploads), otherwise number of taps x median interval between taps;  output = taps / calibrated rate
      gripping  the time with a force of at least 5 % of the sustained grip force and the mean force during that time, if
                the trials table has them (columns ACTIVE), otherwise the duration of the trial without the countdown and
                the mean held force;  output = mean force / sustained grip force x time.
    Per level: the median time and the median output over the trials; intensity = output / time. A level that a participant
    never executed is read from the participant's straight lines of time and output over the executed levels.
    Participants without all levels in both modalities are left out. Returns the table and, per modality, whether the
    first of the two definitions was used."""
    t, taps = tables['trials'], tables.get('tap_trial_times')
    t = t[true(t.success)]
    exact = {'tap': taps is not None and has(taps, 'first_tap_ms', 'last_tap_ms'), 'grip': has(t, *ACTIVE)}
    if exact['tap']:
        t = t.merge(taps[['upload_id', 'overall_ordinal', 'first_tap_ms', 'last_tap_ms']], how='left', on=['upload_id', 'overall_ordinal'])
        tap_time = ((t.last_tap_ms - t.first_tap_ms) / 1000 * t.tap_count / (t.tap_count - 1)).where(t.tap_count > 1)
    else:
        tap_time = t.tap_count * t.tap_median_iti_ms / 1000
    grip_time, force = (t.force_active_s, t.force_active_mean) if exact['grip'] else (t.duration_s - COUNTDOWN_S, t.mean_held_force)
    calibrated = t.target_value / (t.selected_effort_pct / 100)       # the target of a trial is level x calibrated value
    tap = t.modality == 'tap'
    x = pd.DataFrame({'id': t.upload_id, 'modality': t.modality, 'level': t.selected_effort_pct, 'time': np.where(tap, tap_time, grip_time),
                      'output': np.where(tap, t.tap_count * TAP_WINDOW_S, force * grip_time) / calibrated})

    def line(row):
        ok = row.notna()
        if ok.sum() >= 2 and not ok.all():
            row = row.copy(); row[~ok] = np.polyval(np.polyfit(row.index[ok], row[ok], 1), row.index[~ok])
        return row
    wide = {m: x.groupby(['id', 'modality', 'level'])[m].median().unstack('level').reindex(columns=levels).apply(line, axis=1) for m in ('time', 'output')}
    lv = pd.DataFrame({'time': wide['time'].stack(), 'intensity': (wide['output'] / wide['time']).stack()}).dropna().reset_index()
    complete = lv.groupby('id').size() == len(data.MODALITIES) * len(levels)
    return lv[lv.id.map(complete)], exact


def level_tests(lv):
    """Per modality: time and intensity as % of the participant's own maximum over the levels, each participant's change
    per 10 points of the level (least-squares slope), and paired t tests of time against intensity (Holm over the levels)."""
    res, wide = {}, {}
    for t in data.MODALITIES:
        w = {m: lv[lv.modality == t].pivot(index='id', columns='level', values=m) for m, _, _ in MEASURES}
        w = {m: 100 * v.div(v.max(axis=1), axis=0) for m, v in w.items()}
        slope = {m: v.apply(lambda row: np.polyfit(v.columns, row, 1)[0] * 10, axis=1) for m, v in w.items()}
        by_level = pd.DataFrame({level: paired_t(w['time'][level], w['intensity'][level]) for level in w['time'].columns}).T
        by_level['p_holm'] = holm(by_level.p)
        res[t] = {**{m: {**paired_t(s, 0), 'positive': int((s > 0).sum())} for m, s in slope.items()},
                  'time_minus_intensity': {**paired_t(slope['time'], slope['intensity']), 'time_steeper': int((slope['time'] > slope['intensity']).sum())},
                  'by_level': by_level.rename_axis('level').reset_index()}
        wide[t] = (w, slope)
    return res, wide


def level_figure(wide, tests):
    """A, B: time and intensity per effort level as % of the own maximum (thin lines: participants; thick: mean, 95% CI).
    C: each participant's change per 10 points of the level, time (left) and intensity (right) per modality."""
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(10.6, 4.6), gridspec_kw={'wspace': .3, 'width_ratios': [1, 1, .8]})
        c = ax[2]; c.axhline(0, color=figures.GREY, lw=1, zorder=0)
        for i, (a, t, letter) in enumerate(zip(ax, data.MODALITIES, 'AB')):
            w, slope = wide[t]
            for m, colour, marker in MEASURES:
                mean, ci = figures.mean_ci(w[m])
                a.plot(w[m].columns, w[m].T, color=colour, lw=.6, alpha=.16, zorder=1)
                a.errorbar(w[m].columns, mean, yerr=ci, color=colour, lw=2.6, marker=marker, ms=6, mec='white', capsize=3, elinewidth=1.3, zorder=3)
            lev = tests[t]['by_level']
            if (lev.p_holm < .05).all():                               # one bracket over all levels in place of a star per level
                bracket(a, lev.level.min(), lev.level.max(), 105, 2, lev.p_holm.max())
            else:
                for level, p in zip(lev.level, lev.p_holm):
                    a.text(level, 104, stars(p), ha='center', va='bottom', fontsize=12 if p < .05 else 8, fontweight='bold' if p < .05 else None)
            a.set(xticks=list(lev.level), ylim=(-3, 112), yticks=range(0, 101, 20), title=f'{letter}  {figures.NAME[t]}', xlabel=figures.X_LEVEL)
            x = np.array([i - .2, i + .2])                             # panel C: time left, intensity right
            c.plot(x, np.c_[slope['time'], slope['intensity']].T, color=figures.GREY, lw=.6, alpha=.3, zorder=1)
            for xi, side, (m, colour, marker) in zip(x, (-1, 1), MEASURES):
                s = tests[t][m]
                c.plot(np.full(len(slope[m]), xi), slope[m], ls='', marker='.', ms=5, color=colour, alpha=.35, zorder=2)
                c.errorbar(xi + side * .13, s['mean'], yerr=[[s['mean'] - s['lo']], [s['hi'] - s['mean']]], color=colour, marker=marker,
                           ms=7.5, mec='white', capsize=3.5, elinewidth=1.6, zorder=3)
            top = max(slope['time'].max(), slope['intensity'].max())
            bracket(c, x[0], x[1], top + .8, .35, tests[t]['time_minus_intensity']['p'])
        ax[1].tick_params(labelleft=False); ax[0].set_ylabel('Time and intensity (% of own maximum)')
        ax[1].legend(handles=[Line2D([], [], color=colour, lw=2.6, marker=marker, mec='white', label=m) for m, colour, marker in MEASURES], loc='lower right', fontsize=9.5)
        c.set(xticks=[0, 1], xticklabels=[figures.NAME[t] for t in data.MODALITIES], xlim=(-.6, 1.6), title='C', ylabel='Change per 10 points of the level')
        c.set_ylim(top=c.get_ylim()[1] + 1.2); c.grid(axis='x', visible=False)
    return fig


HOW = {('tap', True): 'time = number of taps times the mean interval between taps (first to last tap)',
       ('tap', False): 'time = number of taps times the median interval between taps',
       ('grip', True): 'time = time with a force of at least 5 % of the sustained grip force, intensity = mean force during that time as a share of '
                       'the sustained grip force',
       ('grip', False): 'time = duration of the trial without the countdown, intensity = mean held force as a share of the sustained grip force'}


def level_html(tests, n, exact):
    cell = lambda s: f"{rp.num(s['mean'], 1)} [{rp.num(s['lo'], 1)}, {rp.num(s['hi'], 1)}]"
    test = lambda s: f"t({s['df']}) = {rp.num(s['t'])}, {rp.p_text(s['p'])}, d = {rp.num(s['d'])}"
    rows = [(rp.NAME[t], cell(r['time']), test(r['time']), cell(r['intensity']), test(r['intensity']), test(r['time_minus_intensity'])) for t, r in tests.items()]
    levels = '; '.join(f"{rp.NAME[t].lower()} at {int((r['by_level'].p_holm < .05).sum())} of {len(r['by_level'])} levels" for t, r in tests.items())
    return (rp.note(f"Time and intensity of the successful trials, per participant, modality and effort level. Tapping: {HOW['tap', exact['tap']]}, "
                    f"intensity = tapping rate as a share of the calibrated rate. Gripping: {HOW['grip', exact['grip']]}. Per level, the median "
                    'time and the median output (intensity times time) over the trials are taken, and intensity is output divided by time. A level a '
                    "participant never executed is read from the participant's straight lines over the executed levels. Both measures are expressed "
                    f"as % of the participant's own highest value over the levels; n = {n} participants.")
            + rp.table(['Change per 10 points of the level', 'Time, M [95% CI]', 'against zero', 'Intensity, M [95% CI]', 'against zero', 'Time against intensity (paired)'], rows)
            + rp.p(f'Time and intensity differed (paired t tests, Holm-corrected over the levels of a modality, p &lt; .05): {levels}.') + '{fig:level_changed}'
            + rp.note('A, B: thin lines are participants, thick lines the mean with 95% CI. The bracket marks that time and intensity differed at every '
                      "level; otherwise each level has its own mark. C: each participant's change per 10 points of the level, time (left) and intensity "
                      '(right), with the mean and 95% CI beside them; the bracket is the paired t test. * p &lt; .05.'))


# ---------------------------------------------------------------- 3 the cost split into time and intensity
def prices(ctx, lv):
    """Choice model with the seconds (dt) and the intensity (di, steps of 10 points of the calibrated value) that the
    harder option added in place of the effort difference. Returns the numbers of execution.R plus what a step of 10 points added."""
    c = ctx.sets['core']
    for side in ('hard', 'easy'):
        c = c.merge(lv.rename(columns={'level': f'{side}_effort_pct', 'time': f't_{side}', 'intensity': f'i_{side}'}), on=['id', 'modality', f'{side}_effort_pct'])
    c['dt'] = c.t_hard - c.t_easy; c['di'] = 10 * (c.i_hard - c.i_easy)
    res_r = {t: {'time': np.corrcoef(d.dt, d.extra_effort_pct)[0, 1], 'intensity': np.corrcoef(d.di, d.extra_effort_pct)[0, 1]} for t, d in c.groupby('modality')}
    c[['dt', 'di']] -= c[['dt', 'di']].mean()
    c[['id', 'modality', 'hard', 'R', 'E', 'dt', 'di']].to_csv(ctx.models / 'execution_core.csv', index=False)
    m = ctx.r('execution.R')
    m['step'] = {}
    for t in data.MODALITIES:                                          # what 10 points of the level added: median of the participants' slopes
        d, p = lv[lv.modality == t], m['prices'][t]
        seconds, steps = (np.median(np.polyfit(w.index, w, 1)[0]) * 10 for w in (d.pivot(index='level', columns='id', values='time'),
                                                                                 10 * d.pivot(index='level', columns='id', values='intensity')))
        m['step'][t] = {'seconds': seconds, 'intensity_steps': steps, 'coins_time': seconds * p['time']['est'], 'coins_intensity': steps * p['intensity']['est']}
        m['step'][t]['coins'] = m['step'][t]['coins_time'] + m['step'][t]['coins_intensity']
    m['r_with_effort_difference'] = res_r
    return m


def prices_figure(m, k):
    """The cost of 10 more points of an effort level as the sum of the cost of the time and of the intensity the step added."""
    with plt.rc_context(figures.STYLE):
        fig, a = plt.subplots(figsize=(4.9, 4.3))
        for i, t in enumerate(data.MODALITIES):
            s = m['step'][t]
            a.bar(i, s['coins_time'], width=.56, color=TIME); a.bar(i, s['coins_intensity'], bottom=s['coins_time'], width=.56, color=INTENSITY)
            a.text(i + .33, s['coins_time'] / 2, f"{s['coins_time']:.2f}", ha='left', va='center', color=TIME, fontsize=10)
            a.text(i + .33, s['coins_time'] + s['coins_intensity'] / 2, f"{s['coins_intensity']:.2f}", ha='left', va='center', color=INTENSITY, fontsize=10)
            if k:
                a.plot([i - .4, i + .4], [k[t]['est']] * 2, color=figures.INK, lw=1.6, ls=(0, (4, 2)))
                a.text(i, k[t]['est'] + .015, f"choice model: {k[t]['est']:.2f}", ha='center', va='bottom', fontsize=9.5, color=figures.INK)
        a.axhline(0, color=figures.GREY, lw=1)
        a.set_xticks([0, 1]); a.set_xticklabels([figures.NAME[t] for t in data.MODALITIES])
        a.set(xlim=(-.6, 1.75), ylabel='Cost of 10 more points of the level (coins)'); a.set_ylim(top=a.get_ylim()[1] * 1.22)
        a.text(.04, .96, 'intensity', color=INTENSITY, fontweight='bold', fontsize=10.5, transform=a.transAxes, va='top')
        a.text(.04, .89, 'time', color=TIME, fontweight='bold', fontsize=10.5, transform=a.transAxes, va='top')
        a.grid(axis='x', visible=False)
    return fig


def prices_html(m, k):
    rows, pv = [], lambda p: rp.p_text(p).replace('p ', '').replace('= ', '')
    for t in data.MODALITIES:
        p, s, r = m['prices'][t], m['step'][t], m['r_with_effort_difference'][t]
        rows += [(f'{rp.NAME[t]}, one more second', rp.ci(p['time']), pv(p['time']['p']), f"{rp.num(s['seconds'])} s", rp.num(s['coins_time']), rp.num(r['time'])),
                 (f'{rp.NAME[t]}, 10 more points of intensity', rp.ci(p['intensity']), pv(p['intensity']['p']), f"{rp.num(10 * s['intensity_steps'], 1)} points",
                  rp.num(s['coins_intensity']), rp.num(r['intensity']))]
    same, common = m['same_random_effects'], m['common']
    text = 'Summed over its two parts, a step of 10 points cost ' + ' and '.join(f"{rp.num(m['step'][t]['coins'])} coins in {rp.NAME[t].lower()}" for t in data.MODALITIES)
    text += '; the choice model with the same random effects gives ' + ' and '.join(f"{rp.num(same['k'][t]['est'])}" for t in data.MODALITIES) + ' coins. '
    text += (f"AIC: time and intensity model {rp.num(m['AIC'], 1)}, choice model with the same random effects {rp.num(same['AIC'], 1)} "
             f"(difference {rp.num(same['AIC'] - m['AIC'], 1)}). Slopes common to both modalities against slopes per modality: "
             f"χ²({common['lrt']['df']}) = {rp.num(common['lrt']['chisq'])}, {rp.p_html(common['lrt']['p'])}.")
    ratios = [f"{name} {rp.ci(m['ratio'][q])}, {rp.p_html(m['ratio'][q]['p'])}" for q, name in (('time', 'one second'), ('intensity', '10 points of intensity'))
              if m['ratio'][q]]
    if ratios:
        text += ' Ratio of the prices, gripping to tapping: ' + '; '.join(ratios) + '.'
    return (rp.h3('The cost of a harder option split into time and intensity')
            + rp.note('Choice model in which the effort difference of an offer is replaced by the seconds and by the intensity (in steps of 10 points of '
                      "the calibrated value) that the harder option added, taken from the participant's own time and intensity at the two effort levels; "
                      'a slope per modality for each. Each participant has an own baseline per modality and an own reward slope. A price is the slope '
                      'divided by the reward slope of the modality (95% CI by the delta method). What a step of 10 points added is the median over '
                      "participants of each participant's slope over the levels; r is the correlation with the effort difference over the offers.")
            + rp.table(['', 'Price (coins) [95% CI]', 'p of the slope', '10 points of the level added', 'Cost of that (coins)', 'r'], rows)
            + rp.fit_note(m) + rp.p(text) + '{fig:time_intensity_prices}'
            + rp.note('The cost of 10 more points of an effort level as the sum of its two parts (point estimates). Dashed line: cost of effort (k) of the choice model.'))


def run(ctx):
    trials = ctx.tables['trials']
    res, figs, html = {}, {}, ''
    if has(trials, 'duration_s'):
        res['trial_duration'], html = durations(trials)
    missing = [c for c in NEEDED if not has(trials, c)]
    if missing:
        html += rp.note(f"Time and intensity per effort level are left out: the trials table has no values in {', '.join(missing)}.")
        return Section(res, figs, html) if res else None
    core = ctx.sets['core']
    levels = sorted(set(trials.selected_effort_pct.dropna()) | set(core.hard_effort_pct) | set(core.easy_effort_pct))
    lv, exact = per_level(ctx.tables, levels)
    if lv.id.nunique() < 3:
        return Section(res, figs, html + rp.note('Time and intensity per effort level are left out: fewer than three participants executed enough effort levels.'))
    tests, wide = level_tests(lv)
    lv.to_csv(ctx.models / 'execution_levels.csv', index=False)
    res['time_and_intensity'] = {'n': lv.id.nunique(), 'measures': {t: HOW[t, e] for t, e in exact.items()}, **tests}
    figs['level_changed'] = level_figure(wide, tests)
    html += rp.h3('Time and intensity per effort level') + level_html(tests, lv.id.nunique(), exact)

    m = prices(ctx, lv)
    k = ctx.results['choice_model']['k']
    res['prices'] = m
    same = m['same_random_effects']
    if same['k']['valid']:
        res['ratios'] = [{'label': 'Own baselines and reward slope per participant, no own effort slope',
                          **{x: same['ratio'][x] for x in ('est', 'lo', 'hi', 'p')}, 'n': same['n_participants']}]
    figs['time_intensity_prices'] = prices_figure(m, k if k['valid'] else None)
    return Section(res, figs, html + prices_html(m, k))
