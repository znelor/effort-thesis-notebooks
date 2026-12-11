"""Shape of the cost: is the cost linear in the effort difference? The choice model (linear cost) against a curved
cost and against separate weights for the levels of the two options (cost_shape.R)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .. import Section, figures, report as rp
from ..figures import GREY, INK, NAME, TASKS, Y_CHOICE, mean_ci

TITLE = 'Shape of the cost'
NEEDS = ('choice_model',)
CURVED, GREEN, AMBER = '#7C3AED', '#047857', '#B45309'
FITS = [('fit_linear', 'Linear cost', GREY, ':'), ('fit_curved', 'Curved cost', CURVED, '--'), ('fit_two_weights', 'Two weights', GREEN, '-')]
LABEL = {'linear': 'Linear cost (the choice model)', 'curved': 'Curved cost', 'two_weights': 'Two weights',
         'hard_only': 'Level of the harder option only', 'linear_slope_hard': 'Linear cost, participant slope on the level of the harder option'}
X_HARD, X_EASY = 'Level of the harder option (% of capacity)', 'Level of the easier option (% of capacity)'
MEASURE = {'tap_response_vigor_taps': 'calibrated tap count', 'mvc_force_units': 'maximum grip force', 'sustained_grip_force_units': 'sustained grip force',
           'sustained_grip_pct_mvc': 'sustained grip (% of maximum force)', 'task_order': 'modality order'}


def same_difference(c):
    """The offers with one effort difference at several levels: the difference with the most pairs of levels that were
    offered with every reward difference (the smallest such difference if several have as many)."""
    rewards = c.groupby(['extra_effort_pct', 'hard_effort_pct']).extra_reward.nunique()
    pairs = rewards[rewards == c.extra_reward.nunique()].reset_index()
    count = pairs.groupby('extra_effort_pct').size()
    if count.empty or count.max() < 2:
        return None
    return c.merge(pairs[pairs.extra_effort_pct == count.idxmax()][['extra_effort_pct', 'hard_effort_pct']])


def same_harder(c):
    """The offers with one level of the harder option: the level with the most levels of the easier option (the highest such level)."""
    count = c.groupby('hard_effort_pct').easy_effort_pct.nunique()
    return c[c.hard_effort_pct == count[count == count.max()].index.max()] if count.max() > 1 else None


def along(offers, x):
    """Share of harder-option choices along one level, observed and fitted: per participant first, then the mean over
    participants. Returns the means (one row per level) and the half-width of the 95% CI of the observed share."""
    per = offers.assign(Observed=offers.hard).rename(columns={c: lab for c, lab, _, _ in FITS}) \
        .groupby(['id', x])[['Observed'] + [lab for _, lab, _, _ in FITS]].mean() * 100
    return per.groupby(level=x).mean(), mean_ci(per.Observed.unstack())[1]


def figure(panels, models):
    """Observed share of harder-option choices (mean and 95% CI over participants) and the three models along a level;
    last panel: fit of the curved cost and of the two weights against the linear cost."""
    n = len(panels)
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(1, n + 1, figsize=(4.5 * n + 3.4, 4.3), gridspec_kw={'width_ratios': [1] * n + [.62]}, squeeze=False)
        ax = ax[0]
        low = min(m.min().min() for m, _, _ in panels) if panels else 0
        for i, (a, (m, ci, xlabel)) in enumerate(zip(ax, panels)):
            for _, lab, colour, style in FITS:
                a.plot(m.index, m[lab], color=colour, ls=style, lw=2.4, label=lab)
            a.errorbar(m.index, m.Observed, yerr=ci, fmt='o', color=INK, ms=6, capsize=3, lw=1.4, label='Observed', zorder=5)
            a.set(title='ABC'[i], xlabel=xlabel, xticks=list(m.index), ylim=(max(0, 10 * np.floor((low - 12) / 10)), 100), ylabel=Y_CHOICE if i == 0 else '')
            a.set_xticklabels([f'{v:g}' for v in m.index])
        if panels:
            ax[0].legend(loc='lower left', fontsize=9.5)
        a = ax[-1]
        gain = models.set_index('model').loc[['curved', 'two_weights'], ['dAIC', 'dBIC']]
        span = max(gain.abs().max().max(), 1)
        for i, (model, colour) in enumerate((('curved', CURVED), ('two_weights', GREEN))):
            for j, k in enumerate(('dAIC', 'dBIC')):
                x, v = j + (i - .5) * .38, gain.loc[model, k]
                a.bar(x, v, .34, color=colour, label=LABEL[model] if j == 0 else None)
                a.text(x, v + .02 * span * np.sign(v), f'{v:+.0f}'.replace('-', '−'), ha='center', va='bottom' if v >= 0 else 'top', fontsize=9)
        a.axhline(0, color=INK, lw=1)
        a.set(title='ABC'[n], xticks=[0, 1], xlim=(-.6, 1.6), ylabel='Fit gain over the linear cost')
        a.set_ylim(min(a.get_ylim()[0], 0) - (.08 * span if gain.min().min() < 0 else 0), max(a.get_ylim()[1], 0) + .2 * span)
        a.set_xticklabels(['ΔAIC', 'ΔBIC']); a.grid(axis='x', visible=False); a.legend(loc='upper center', fontsize=9, ncol=2, columnspacing=1)
        fig.tight_layout()
    return fig


def heatmap(core):
    """Share of harder-option choices for every pair of levels, per modality (per participant first, then the mean)."""
    per = core.groupby(['modality', 'id', 'easy_effort_pct', 'hard_effort_pct']).hard.mean() * 100
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True, layout='constrained', gridspec_kw={'wspace': .06})
        for a, t in zip(ax, TASKS):
            cells = per.xs(t).groupby(['easy_effort_pct', 'hard_effort_pct']).mean().unstack()
            image = a.imshow(cells.values, origin='lower', cmap='Purples', vmin=0, vmax=100, aspect='auto')
            for (i, j), v in np.ndenumerate(cells.values):
                if v == v:                                             # not every pair was offered
                    a.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=9.5, color='white' if v > 55 else 'black')
            a.set(xticks=range(cells.shape[1]), yticks=range(cells.shape[0]), title=NAME[t])
            a.set_xticklabels([f'{v:g}' for v in cells.columns]); a.set_yticklabels([f'{v:g}' for v in cells.index]); a.grid(False)
            a.spines[['left', 'bottom']].set_visible(False)
        ax[0].set_ylabel(X_EASY); ax[1].tick_params(left=False); fig.supxlabel(X_HARD, fontsize=11)
        fig.colorbar(image, ax=ax, shrink=.8, pad=.02, label=Y_CHOICE)
    return fig


def participants_figure(change, gain, top, text):
    """A: each participant's change in harder-option choices from the lowest to the highest level of the harder option
    at the same effort difference. B: each participant's part of the fit gain of the two weights."""
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(1, 2 if change is not None else 1, figsize=(10.6 if change is not None else 5.6, 4.3), squeeze=False)
        ax = ax[0]
        if change is not None:
            a, x = ax[0], np.arange(1, len(change) + 1)
            colour = np.where(change < 0, GREEN, np.where(change > 0, AMBER, GREY))
            a.axhline(0, color=INK, lw=1); a.vlines(x, 0, change, color=colour, lw=1.6, alpha=.6); a.scatter(x, change, s=34, color=colour, zorder=3)
            a.set(title='A', xticks=[], xlabel='Participants, sorted', ylabel='Change in harder-option choices\n(percentage points)')
            a.text(.03, .97, text, transform=a.transAxes, ha='left', va='top', fontsize=10)
        a = ax[-1]
        a.bar(np.arange(1, len(gain) + 1), gain, .8, color=[GREEN if i < top else '#94A3B8' for i in range(len(gain))]); a.axhline(0, color=INK, lw=1)
        a.set(title='B' if change is not None else '', xticks=[], xlabel='Participants, sorted', ylabel='Fit gain over the linear cost\n(log-likelihood)')
        for a in ax:
            a.grid(axis='x', visible=False)
        fig.tight_layout()
    return fig


def measures(ctx):
    """One column per participant measure: calibration, age, modality order, questionnaire answers, rate of failed trials.
    Answers with two values are coded 0 and 1; other text answers are left out."""
    m = ctx.person.set_index('upload_id').rename(columns=MEASURE)
    q = ctx.tables['questionnaire']
    if len(q):
        q = q.assign(name=q.section + ': ' + q['item']).pivot_table(index='upload_id', columns='name', values='value', aggfunc='first')
        m = m.join(q[[c for c in q if c.split(': ')[1] not in m]])
    done = ctx.tables['trials'][ctx.tables['trials'].success.notna()]
    m['failed trials (share)'] = 1 - done.assign(ok=done.success.astype(str).str.lower().eq('true')).groupby('upload_id').ok.mean()
    out = {}
    for name, col in m.items():
        num = pd.to_numeric(col, errors='coerce')
        if num.notna().sum() < col.notna().sum() and col.nunique() == 2:
            num = (col == sorted(col.dropna().unique())[1]).astype(float).where(col.notna()); name = f'{name} = {sorted(col.dropna().unique())[1]}'
        if num.notna().sum() == col.notna().sum() and num.nunique() > 1:
            out[name] = num
    return pd.DataFrame(out)


def run(ctx):
    core = ctx.sets['core']
    if np.linalg.matrix_rank(np.column_stack([np.ones(len(core)), core.hard_effort_pct, core.easy_effort_pct])) < 3:
        return None                                                    # the levels of the two options do not vary separately
    res = ctx.r('cost_shape.R')
    fit, person = ctx.csv('cost_shape_fitted.csv'), ctx.csv('cost_shape_person.csv')
    models, power, n = pd.DataFrame(res['models']), res['power'], len(person)
    main = ctx.results['choice_model']

    # observed and fitted shares along a level
    panels, tables = [], []
    A, B = same_difference(fit), same_harder(fit)
    if A is not None:
        d, (m, ci) = A.extra_effort_pct.iloc[0], along(A, 'hard_effort_pct'); panels.append((m, ci, X_HARD))
        tables.append((f'Effort difference {d:g} points, level of the harder option', m))
    if B is not None:
        h, (m, ci) = B.hard_effort_pct.iloc[0], along(B, 'easy_effort_pct'); panels.append((m, ci, X_EASY))
        tables.append((f'Harder option at {h:g}%, level of the easier option', m))
    res['observed'] = {title: m.reset_index().to_dict('records') for title, m in tables}

    html = rp.note('The choice model has a linear cost: only the effort difference of an offer counts. Two other models are fitted to the same core choices. '
                   'Curved cost: each effort level is raised to a power before the difference is taken; the power is the value of a grid in steps of 0.25 '
                   'with the highest log-likelihood and counts as a parameter. Two weights: the level of the harder option and the level of the easier '
                   "option have separate weights. In these two models the participants' effort slope is on the model's own effort term (two weights: on the "
                   'level of the harder option). New predictors are centred at their mean.')
    html += '{fig:cost_shape}'
    letters = iter('ABC')
    caption = ''
    if A is not None:
        caption += f'{next(letters)}: offers with an effort difference of {d:g} points. '
    if B is not None:
        caption += f'{next(letters)}: offers with the harder option at {h:g}%. '
    html += rp.note(caption + 'Both modalities together; points are observed means with 95% CI over participants, lines the fitted shares of the '
                    f'three models for the same offers. {next(letters)}: difference in AIC and BIC against the linear cost (positive: better fit).')
    for title, m in tables:
        html += rp.table([title, 'Observed (%)'] + [f'{lab} (%)' for _, lab, _, _ in FITS],
                         [[f'{lev:g}'] + [rp.num(v, 1) for v in row] for lev, row in zip(m.index, m[['Observed'] + [lab for _, lab, _, _ in FITS]].values)])

    # the models and the cost ratio under each
    edge = ' The limits reach the end of the grid.' if power['at_edge'] else ''
    text = f"<b>Curved cost.</b> Power {rp.num(power['est'])} [{rp.num(power['lo'])}, {rp.num(power['hi'])}] (grid from 0.5 to 6).{edge}"
    if A is not None:
        lo_h, hi_h = A.hard_effort_pct.min(), A.hard_effort_pct.max()
        times = {k: (hi_h ** power[k] - (hi_h - d) ** power[k]) / (lo_h ** power[k] - (lo_h - d) ** power[k]) for k in ('est', 'lo', 'hi')}
        res['power']['top_over_bottom'] = times
        text += (f" With this power, {d:g} points from {hi_h - d:g}% to {hi_h:g}% cost {rp.num(times['est'], 1)} times as much as from {lo_h - d:g}% to {lo_h:g}% "
                 f"({rp.num(times['lo'], 1)} and {rp.num(times['hi'], 1)} at the limits).")
    html += rp.p(text)
    ratio = {'linear': main['ratio'] if main['k']['valid'] else None, 'curved': res['ratios'][0], 'two_weights': res['ratios'][1],
             'hard_only': res['ratios'][3], 'linear_slope_hard': res['ratios'][4]}
    ok = lambda q: q is not None and q['lo'] is not None             # no ratio if a cost is not positive
    rows = []
    for _, r in models.iterrows():
        q = ratio[r.model]
        rows.append([LABEL[r.model] + (f" (power {power['est']:g})" if r.model == 'curved' else ''), r.k, rp.num(r.logLik, 1), rp.num(r.AIC, 1), rp.num(r.BIC, 1),
                     rp.num(r.dAIC, 1), rp.num(r.dBIC, 1), rp.ci(q) if ok(q) else '–', rp.p_text(q['p']).replace('p ', '').replace('= ', '') if ok(q) else '–'])
    html += rp.table(['Model', 'Parameters', 'Log-likelihood', 'AIC', 'BIC', 'ΔAIC', 'ΔBIC', 'Cost ratio, gripping to tapping', 'p'], rows)
    html += rp.note('ΔAIC and ΔBIC: linear cost minus the model (positive: the model fits better). Cost ratio of the two weights: the effort difference '
                    'widens by the same amount on both options. The last two rows are the comparison models of the tests below.')
    bad = models[models.singular | ~models.converged]
    if len(bad):
        html += rp.warn('Check these models (singular fit or convergence warning): ' + ', '.join(LABEL[m] for m in bad.model) + '.')

    w, t = res['weights'], res['tests']
    html += rp.p(f"<b>Two weights.</b> Coins that outweigh 10 points on one option, with 95% CI. Equal weights of the two levels (linear cost with the same "
                 f"participant slope): χ²({t['equal_weights']['df']}) = {rp.num(t['equal_weights']['chisq'], 1)}, {rp.p_html(t['equal_weights']['p'])}. "
                 f"No weight of the easier option: χ²({t['easier_level_counts']['df']}) = {rp.num(t['easier_level_counts']['chisq'], 1)}, "
                 f"{rp.p_html(t['easier_level_counts']['p'])}."
                 + (f" Cost ratio for the level of the harder option alone: {rp.ci(res['ratios'][2])}, {rp.p_html(res['ratios'][2]['p'])}." if ok(res['ratios'][2]) else ''))
    cell = lambda e: rp.ci(e) if e['lo'] is not None else rp.num(e['est'])
    html += rp.table(['', '10 more points on the harder option (coins)', '10 fewer points on the easier option (coins)', 'Harder over easier'],
                     [[rp.NAME[m], cell(w[m]['hard']), cell(w[m]['easy']), cell(w[m]['hard_over_easy'])] for m in TASKS])
    base = {f['term']: f['est'] for f in res['fixed']['two_weights']}; base_main = {f['term']: f['est'] for f in main['fixed']}
    html += rp.p(f"Baseline under the two weights: tapping {rp.num(base['T'])}, gripping {rp.num(base['G'])} log-odds "
                 f"(choice model: {rp.num(base_main['T'])} and {rp.num(base_main['G'])}).")

    # participants
    gain = person.gain_two_weights.sort_values(ascending=False).reset_index(drop=True); top = max(1, round(n / 4))
    who = {'gain_total': gain.sum(), 'top': top, 'top_share': gain[:top].sum() / gain.sum() if gain.sum() > 0 else None, 'gain_above_2': int((gain > 2).sum()),
           'weight_hard_negative': int((person.weight_hard < 0).sum()), 'weight_hard_min': person.weight_hard.min(), 'weight_hard_max': person.weight_hard.max()}
    change, text = None, ''
    if A is not None:
        share = A.groupby(['id', 'hard_effort_pct']).hard.mean().unstack()
        change = (100 * (share[hi_h] - share[lo_h])).dropna().sort_values()
        who.update(less=int((change < 0).sum()), same=int((change == 0).sum()), more=int((change > 0).sum()))
        text = (f"With an effort difference of {d:g} points, {who['less']} of {len(change)} participants chose the harder option less often when it was at "
                f"{hi_h:g}% than at {lo_h:g}%, {who['same']} as often and {who['more']} more often. ")
    carry = f"the {top} participants with the largest gain carry {rp.num(100 * who['top_share'], 0)}% of it; " if who['top_share'] is not None else ''
    html += rp.p(f"<b>Participants.</b> {text}Fit gain of the two weights over the linear cost (log-likelihood of the own choices): "
                 f"{rp.num(who['gain_total'], 1)} in total; {carry}{who['gain_above_2']} of {n} gain more than 2. The own weight of the level "
                 f"of the harder option is negative for {who['weight_hard_negative']} of {n} (from {rp.num(who['weight_hard_min'], 1)} to "
                 f"{rp.num(who['weight_hard_max'], 1)} log-odds per 10 points).")
    html += '{fig:cost_shape_participants}'
    html += rp.note((f'A: change from {lo_h:g}% to {hi_h:g}% at the effort difference of {d:g} points, both modalities together. B: ' if change is not None else '')
                    + f"Each participant's part of the fit gain of the two weights; the {top} largest are highlighted.")
    fig_who = participants_figure(change, gain, top, f"less often: {who['less']}   as often: {who['same']}   more often: {who['more']}" if change is not None else '')

    # participant measures and the own weight of the harder option's level
    table = measures(ctx).reindex(person.id)
    rho = [{'measure': name, 'n': int(col.notna().sum()), **dict(zip(('rho', 'p'), stats.spearmanr(col.values, person.weight_hard.values, nan_policy='omit')))}
           for name, col in table.items() if col.notna().sum() > 3]
    rho = sorted(rho, key=lambda r: r['p']); low = [r for r in rho if r['p'] < .05]
    if rho:
        html += rp.p(f"<b>Participant measures.</b> Spearman correlation of the own weight of the level of the harder option with {len(rho)} participant "
                     f"measures (calibration, age, modality order, questionnaire answers, share of failed trials): {len(low)} with p &lt; .05, uncorrected"
                     + (': ' + '; '.join(f"{r['measure']}, ρ = {rp.num(r['rho'])}, {rp.p_html(r['p'])}" for r in low) if low else '') + '.')
    res.update(participants=who, measures=rho, ratios=res.pop('ratios'))

    html += '{fig:choice_heatmap}' + rp.note('Share of harder-option choices (%) for every pair of levels that was offered: per participant first, then the mean over participants.')
    return Section(res, {'cost_shape': figure(panels, models), 'cost_shape_participants': fig_who, 'choice_heatmap': heatmap(core)}, html)
