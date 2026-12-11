"""Fatigue beyond the fatigue model: fatigue and choices (fatigue_checks.R), the change of fatigue at the modality
switch with the comparison of the modality orders, and the fatigue item with the final questionnaire."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy import stats

from .. import Section, figures, report as rp
from ..figures import COL, GREY, INK, MARK, NAME, ORDER_NAME, TASKS
from .choices import paired_t
from .sample import summary

TITLE = 'Fatigue: choices, modality switch, final questionnaire'
NEEDS = ('fatigue', 'choice_model')
TERTILES = ('Low', 'Middle', 'High')
SAME = ('more_fatiguing_modality', 'more_effortful_modality', 'more_difficult_modality')


def _p(p):
    return rp.p_text(p).replace('p ', '').replace('= ', '')


def _time(s):
    return pd.to_datetime(s, utc=True, format='ISO8601', errors='coerce')


# ---------------------------------------------------------------- fatigue and choices
def at_choice(ctx):
    """Every core choice with the last fatigue rating of the same modality before it, the tertile of that rating within
    participant and modality, and the number of the choice within the modality. Tertiles are cut on average ranks, so
    choices with the same rating share a tertile (with many equal ratings a participant can lack a tertile)."""
    trials, fat = ctx.tables['trials'], ctx.tables['fatigue']
    if 'started_at' not in trials or 'recorded_at' not in fat or fat.empty:
        return None
    c = ctx.sets['core'][['id', 'modality', 'overall_ordinal', 'hard']].merge(
        trials[['upload_id', 'overall_ordinal', 'started_at']].rename(columns={'upload_id': 'id'}), on=['id', 'overall_ordinal'])
    c = c.sort_values(['id', 'overall_ordinal'])
    c['trial_no'] = c.groupby(['id', 'modality']).cumcount() + 1
    c['t'] = _time(c.started_at)
    rated = pd.DataFrame({'id': fat.upload_id, 'modality': fat.modality, 't': _time(fat.recorded_at), 'fatigue': fat.fatigue.astype(float)}).dropna()
    d = pd.merge_asof(c.dropna(subset=['t']).sort_values('t'), rated.sort_values('t'), on='t', by=['id', 'modality']).dropna(subset=['fatigue'])
    g = d.groupby(['id', 'modality']).fatigue
    d['tertile'] = np.ceil(3 * g.rank() / g.transform('size')).astype(int)
    return d.sort_values(['id', 'overall_ordinal'])


def contrasts(m):
    """The tertile contrasts of a model on the log-odds scale: (label, estimate with 95% CI and p)."""
    term = {f['term']: f for f in m['fixed']}; rows = []
    for t, s in zip(TASKS, 'TG'):
        rows += [(f'{NAME[t]}: middle against low', term[f'{s}_mid']), (f'{NAME[t]}: high against low', term[f'{s}_high']),
                 (f'{NAME[t]}: high against middle', m['high_vs_middle'][t])]
    return rows + [('Gripping against tapping: high against low', m['grip_minus_tap']['high'])]


def within_ci(w):
    """Half-width of the within-participant 95% CI (Cousineau-Morey) for every column of a participants x conditions table."""
    n, k = w.shape; centred = w.sub(w.mean(axis=1), axis=0) + w.values.mean()
    return stats.t.ppf(.975, n - 1) * centred.std(ddof=1) / np.sqrt(n) * np.sqrt(k / (k - 1))


def fig_tertiles(shares, model):
    """A: observed share of harder-option choices per fatigue tertile (mean with within-participant 95% CI).
    B: odds of choosing the harder option against the low tertile, from the model, with 95% CI; a star marks p < .05."""
    term = {f['term']: f for f in model['fixed']}; ends = [1]
    with plt.rc_context(figures.STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={'wspace': .3})
        for t, s, dx in zip(TASKS, 'TG', (-.05, .05)):
            w = shares.xs(t, level='modality').dropna(); x = np.arange(3) + dx
            if len(w) > 1:
                a.errorbar(x, w.mean(), yerr=within_ci(w), color=COL[t], marker=MARK[t], ms=8, lw=2.4, capsize=4, mec='white', label=f'{NAME[t]} (n = {len(w)})')
            mid, high = term[f'{s}_mid'], term[f'{s}_high']
            est, lo, hi = (np.exp([0, mid[k], high[k]]) for k in ('est', 'lo', 'hi')); ends += [*lo, *hi]
            b.plot(x, est, color=COL[t], lw=2.4)
            b.errorbar(x[1:], est[1:], yerr=[est[1:] - lo[1:], hi[1:] - est[1:]], color=COL[t], fmt=MARK[t], ms=8, mec='white', capsize=4, lw=2)
            b.plot(x[0], 1, MARK[t], color=COL[t], ms=8, mec='white')
            for xi, c, top in zip(x[1:], (mid, high), hi[1:]):
                if c['p'] < .05:
                    b.text(xi + dx * 1.6, top, '*', color=COL[t], va='bottom', ha='center', fontsize=13, fontweight='bold')
        a.set(title='A', xticks=range(3), xlim=(-.45, 2.45), xlabel='Fatigue tertile', ylabel=figures.Y_CHOICE); a.set_xticklabels(TERTILES); a.legend(loc='lower left')
        b.axhline(1, color=INK, lw=1); b.set_yscale('log'); b.set_ylim(min(ends) / 1.25, max(ends) * 1.3)
        b.set_yticks([v for v in 2.0 ** np.arange(-6, 7) if min(ends) / 1.25 <= v <= max(ends) * 1.3]); b.minorticks_off()
        b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        b.set(title='B', xticks=range(3), xlim=(-.45, 2.55), xlabel='Fatigue tertile', ylabel='Odds ratio against the low tertile'); b.set_xticklabels(TERTILES)
    return fig


def fatigue_and_choices(ctx):
    d = at_choice(ctx)
    if d is None or d.groupby('modality').tertile.nunique().reindex(list(TASKS)).fillna(0).min() < 3:    # a tertile is empty in a modality
        return None
    d[['id', 'modality', 'overall_ordinal', 'tertile', 'trial_no']].to_csv(ctx.models / 'fatigue_choice.csv', index=False)
    m = ctx.r('fatigue_checks.R'); main, timed = m['tertiles'], m['with_trial_number']
    shares = d.groupby(['id', 'modality', 'tertile']).hard.mean().unstack('tertile') * 100
    with_time = pd.Series({k: g.fatigue.corr(g.trial_no) for k, g in d.groupby(['id', 'modality'])})
    missing = len(ctx.sets['core']) - len(d)
    observed = {t: {'n': int(len(w)), **dict(zip(TERTILES, w.mean()))} for t in TASKS for w in [shares.xs(t, level='modality').dropna()]}
    res = {'choices_without_rating': missing, 'observed_share': observed, 'tertiles': main, 'with_trial_number': timed,
           'fatigue_against_trial_number': summary(with_time)}
    ratios = [{'label': label, **{k: x['ratio'][k] for k in ('est', 'lo', 'hi', 'p')}, 'n': x['n_participants']}
              for label, x in (('With fatigue tertiles in the model', main), ('With fatigue tertiles and trial number in the model', timed)) if x['k']['valid']]

    html = rp.h3('Fatigue and choices')
    html += rp.note("Each participant's core choices in each modality were split into a low, a middle and a high tertile of the last fatigue rating before "
                    'the choice. The tertile and its interaction with the modality were added to the choice model; a second model also holds the number of '
                    'the choice within the modality, per modality.' + (f' {missing} choices without an earlier rating were left out.' if missing else ''))
    html += rp.table(['Harder option chosen (%), observed', *TERTILES, 'Participants with all tertiles'],
                     [(NAME[t], *(rp.num(o[k], 1) for k in TERTILES), o['n']) for t, o in observed.items()])
    odds = lambda c: (f"{rp.num(np.exp(c['est']))} [{rp.num(np.exp(c['lo']))}, {rp.num(np.exp(c['hi']))}]", _p(c['p']))
    html += rp.table(['Odds of choosing the harder option', 'Odds ratio [95% CI]', 'p', 'With the trial number: odds ratio [95% CI]', 'p'],
                     [(label, *odds(c), *odds(c2)) for (label, c), (_, c2) in zip(contrasts(main), contrasts(timed))])
    html += rp.fit_note(main) + rp.fit_note(timed)
    html += rp.p(' '.join(f"{x['label']}: cost ratio, gripping to tapping, {rp.ci(x)}, {rp.p_html(x['p'])}." for x in ratios)
                 + f" Fatigue against the trial number, correlation per participant and modality: M = {rp.num(with_time.mean())}, SD = {rp.num(with_time.std())}.")
    html += '{fig:fatigue_tertiles}' + rp.note('A: mean over participants with within-participant 95% CI. B: odds against the low tertile, estimated by the '
                                               'model, with 95% CI (logarithmic axis); a star marks a difference from the low tertile (p &lt; .05).')
    return {'choices': res, 'ratios': ratios}, {'fatigue_tertiles': fig_tertiles(shares, main)}, html


# ---------------------------------------------------------------- modality switch and modality order
def z_scores(f):
    """Each rating as a z-score within participant (the answer before the task counts for mean and SD, as in own_range)."""
    z = pd.Series(np.nan, index=f.index)
    for _, g in f.groupby('id'):
        every = pd.concat([g.fatigue, g.baseline.iloc[:1]]).dropna()
        if len(every) > 1 and every.std() > 0:
            z[g.index] = (g.fatigue - every.mean()) / every.std()
    return z


def fig_switch(w, tests):
    """Fatigue at the last rating of the first modality and the first rating of the second, per modality order.
    Thin lines: participants. Symbols: mean with 95% CI, in the colour of the modality of that rating."""
    with plt.rc_context(figures.STYLE):
        fig, a = plt.subplots(figsize=(6.4, 4.6)); a.axhline(0, color=GREY, lw=1); ticks, labels = [], []
        top = w[['end', 'start']].max().max()
        for i, (o, test) in enumerate(tests.items()):
            g = w[w.order == o]; first = o.replace('_first', ''); pair = (first, [t for t in TASKS if t != first][0]); x = np.array([0, 1]) + 2.4 * i
            a.plot(x, g[['end', 'start']].T, color=COL[first], alpha=.25, lw=.8, zorder=2)
            a.plot(x, g[['end', 'start']].mean(), color=GREY, lw=2, zorder=3)
            m, ci = figures.mean_ci(g[['end', 'start']])
            for xi, col, t in zip(x, ('end', 'start'), pair):
                a.errorbar(xi, m[col], yerr=ci[col], color=COL[t], marker=MARK[t], ms=8.5, mec='white', capsize=4, lw=2.4, zorder=4)
            a.text(x.mean(), top + .25, f"{ORDER_NAME[o]} (n = {test['n']})\nchange {test['mean']:+.2f} [{test['lo']:+.2f}, {test['hi']:+.2f}]\n".replace('-', '−')
                   + figures.p_text(test['p']), ha='center', va='bottom', fontsize=9, fontweight='bold' if test['p'] < .05 else None)
            ticks += list(x); labels += [f'{NAME[pair[0]]}\nlast rating', f'{NAME[pair[1]]}\nfirst rating']
        a.set(xticks=ticks, xlim=(-.5, max(ticks) + .5), ylim=(None, top + 1.3), ylabel='Fatigue (z-score within participant)')
        a.set_xticklabels(labels, fontsize=10); a.grid(axis='x', visible=False)
    return fig


def choice_block_rise(ctx, f):
    """Last minus first fatigue rating of the choice block per participant and modality, on the rating scale."""
    t = ctx.tables['fatigue']
    if 'top_level_phase' not in t or t.top_level_phase.isna().all():
        return None
    t = t.sort_values(['upload_id', 'recorded_at'])                                     # the order of rating_no (data.prepare)
    phase = pd.DataFrame({'id': t.upload_id, 'rating_no': t.groupby('upload_id').cumcount() + 1,
                          'familiarisation': t.top_level_phase.astype(str).str.contains('familiar', case=False)})
    c = f.merge(phase, on=['id', 'rating_no']); g = c[~c.familiarisation].sort_values('rating_no').groupby(['id', 'modality']).fatigue
    rise = (g.last() - g.first())[g.size() > 1].unstack()
    return {t: {'n_rose': int((rise[t] > 0).sum()), **summary(rise[t])} for t in TASKS if t in rise} or None


def switch_and_order(ctx, f):
    f = f.assign(z=z_scores(f)); per = f.groupby('id')
    end = f[f.block == 1].sort_values('rating_no').groupby('id').z.last(); start = f[f.block == 2].sort_values('rating_no').groupby('id').z.first()
    w = pd.DataFrame({'end': end, 'start': start, 'order': per['order'].first(), 'during': per.own_range.mean(), 'before': per.baseline.first()})
    sw = w.dropna(subset=['end', 'start'])
    tests = {o: {'n': int((sw.order == o).sum()), **paired_t(sw.start[sw.order == o], sw.end[sw.order == o])} for o in ORDER_NAME if (sw.order == o).sum() > 1}
    if not tests:
        return None
    res = {'switch': tests}; figs = {'fatigue_switch': fig_switch(sw, tests)}
    html = rp.h3('Fatigue at the modality switch')
    html += rp.note('Change from the last rating of the first modality to the first rating of the second, in SD of the ratings of a participant '
                    '(z-scores within participant; one-sample t tests of the change per modality order).')
    html += rp.table(['Modality order', 'n', 'Change (SD)', '95% CI', 't', 'p'],
                     [(ORDER_NAME[o], x['n'], rp.num(x['mean']), f"[{rp.num(x['lo'])}, {rp.num(x['hi'])}]", f"t({x['df']}) = {rp.num(x['t'])}", _p(x['p'])) for o, x in tests.items()])
    html += '{fig:fatigue_switch}' + rp.note('Thin lines are participants. Symbols: mean with 95% CI, in the colour of the modality of that rating.')

    groups = {o: w[w.order == o] for o in ORDER_NAME}
    if all(len(g) > 1 for g in groups.values()):                                        # both modality orders were run
        a, b = groups.values(); during = stats.ttest_ind(a.during.dropna(), b.during.dropna(), equal_var=False)
        res['order_groups'] = {'during_task': {**{o: summary(g.during) for o, g in groups.items()}, 't': during.statistic, 'df': during.df, 'p': during.pvalue}}
        line = ('Mean fatigue during the task (own range): ' + ', '.join(f"{ORDER_NAME[o].lower()} M = {rp.num(g.during.mean())}" for o, g in groups.items())
                + f"; Welch t({rp.num(during.df, 1)}) = {rp.num(during.statistic)}, {rp.p_html(during.pvalue)}.")
        if all(g.before.notna().sum() > 1 for g in groups.values()):
            before = stats.mannwhitneyu(a.before.dropna(), b.before.dropna())
            res['order_groups']['before_task'] = {**{o: summary(g.before) for o, g in groups.items()}, 'U': before.statistic, 'p': before.pvalue}
            line += (' Fatigue before the task (questionnaire, rating scale): '
                     + ', '.join(f"{ORDER_NAME[o].lower()} M = {rp.num(g.before.mean(), 1)}, SD = {rp.num(g.before.std(), 1)}" for o, g in groups.items())
                     + f"; Mann-Whitney U test, {rp.p_html(before.pvalue)}.")
        html += rp.h3('Modality order') + rp.p(line)
    rise = choice_block_rise(ctx, f)
    if rise:
        res['choice_block_rise'] = rise
        html += rp.h3('Fatigue over the choice block')
        html += rp.p('Last minus first fatigue rating of the choice block, on the rating scale. '
                     + ' '.join(f"{NAME[t]}: the rating rose for {x['n_rose']} of {x['n']} participants (M = {rp.num(x['mean'], 1)}, SD = {rp.num(x['sd'], 1)})." for t, x in rise.items()))
    return res, figs, html


# ---------------------------------------------------------------- fatigue item and final questionnaire
def questionnaire(ctx):
    q = ctx.tables['questionnaire']
    wide = lambda section: q[q.section == section].pivot_table(index='upload_id', columns='item', values='value', aggfunc='first')
    base, post = wide('baseline'), wide('post'); res, html = {}, ''
    items = {}                                                                          # the fatigue item against related items before the task
    for item, label in (('state_tired', 'feeling tired'), ('state_slept_well', 'having slept well')):
        pair = base[['state_fatigue', item]].apply(pd.to_numeric, errors='coerce').dropna() if {'state_fatigue', item} <= set(base) else []
        if len(pair) > 3:
            rho = stats.spearmanr(pair.state_fatigue, pair[item])
            items[item] = {'label': label, 'rho': rho.statistic, 'p': rho.pvalue, 'n': len(pair)}
    if items:
        res['fatigue_item'] = items
        html += rp.p('Fatigue rating before the task against other items of the first questionnaire. '
                     + ' '.join(f"Against {x['label']}: Spearman ρ = {rp.num(x['rho'])}, {rp.p_html(x['p'])}, n = {x['n']}." for x in items.values()))
    named = post[[c for c in post if c.startswith('more_') and c.endswith('_modality')]]
    named = named.where(named.isin(TASKS)).dropna(how='all')
    if len(named) and len(named.columns):
        counts = {c: {'n': int(named[c].notna().sum()), **{t: int((named[c] == t).sum()) for t in TASKS}} for c in named}
        res['named_modality'] = counts
        html += rp.table(['Modality named after the session as', *(NAME[t] for t in TASKS), 'Answers'],
                         [('more ' + c[5:-9].replace('_', ' '), *(x[t] for t in TASKS), x['n']) for c, x in counts.items()])
        if set(SAME) <= set(named):
            three = named[list(SAME)].dropna(); same = int((three.nunique(axis=1) == 1).sum())
            res['same_answer_fatiguing_effortful_difficult'] = {'n_same': same, 'n': int(len(three))}
            html += rp.p(f'{same} of {len(three)} participants named the same modality as more fatiguing, more effortful and more difficult.')
    overall = {c: summary(pd.to_numeric(post[c], errors='coerce')) for c in ('overall_fatigue', 'overall_motivation') if c in post}
    if overall:
        res['overall'] = overall
        html += rp.p('After the session: ' + '; '.join(f"{c.replace('_', ' ')} M = {rp.num(x['mean'], 1)}, SD = {rp.num(x['sd'], 1)}, n = {x['n']}" for c, x in overall.items()) + '.')
    return (res, {}, rp.h3('Fatigue item and final questionnaire') + html) if html else None


def run(ctx):
    f = ctx.sets['fatigue']; res, figs, html = {}, {}, ''
    parts = [questionnaire(ctx)]
    if not f.empty and 'fatigue' in ctx.results:
        parts = [fatigue_and_choices(ctx), switch_and_order(ctx, f), *parts]
    for part in parts:
        if part:
            res.update(part[0]); figs.update(part[1]); html += part[2]
    return Section(res, figs, html) if html else None
