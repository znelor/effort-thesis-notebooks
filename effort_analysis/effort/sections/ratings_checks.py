"""Effort ratings beyond the rating model: the modality difference per effort level, the ratings against the displayed
level, the ratings per participant, and the choices in units of felt effort (ratings_checks.R)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .. import Section, figures, report as rp
from ..figures import COL, GREY, INK, MARK, NAME, TASKS
from .choices import paired_t

TITLE = 'Effort ratings: per level, per participant, and choices in felt effort'
NEEDS = ('ratings', 'choice_model')
MIN_FELT = 5                                 # fewest participants for the choice model in units of felt effort
TERMS = {'T': 'Baseline, tapping', 'G': 'Baseline, gripping', 'R_t': 'Reward slope, tapping (per coin)', 'R_g': 'Reward slope, gripping (per coin)',
         'Ef_t': 'Effort slope, tapping (per 10 rating points)', 'Ef_g': 'Effort slope, gripping (per 10 rating points)'}


def holm(p):
    """Holm-corrected p values, in the order given."""
    p = np.asarray(p, float); order = np.argsort(p); out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return out


def minus_level(wide):
    """Rating minus effort level per level and modality: one-sample t tests over participants, Holm over the levels."""
    out = {}
    for t in TASKS:
        w = wide.xs(t, level='modality'); w = w - w.columns.values
        tests = pd.DataFrame({level: paired_t(w[level].dropna(), 0) for level in w.columns}).T.astype(float)
        tests['p_holm'] = holm(tests.p)
        out[t] = tests.rename_axis('level').reset_index()
    return out


def person_lines(r):
    """A straight line through each participant's ratings in each modality: the rating at the middle level, the slope
    per 10 points, and the rank correlation of rating and level. Participants with ratings in both modalities."""
    rows = []
    for (i, t), g in r.groupby(['id', 'modality']):
        if g.level.nunique() > 1:
            slope, middle = np.polyfit(g.level_c, g.rating, 1)
            rows.append({'id': i, 'modality': t, 'middle': middle, 'slope': slope, 'rho': g.level.corr(g.rating, method='spearman')})
    wide = pd.DataFrame(rows, columns=['id', 'modality', 'middle', 'slope', 'rho']).pivot(index='id', columns='modality')
    wide = wide.reindex(columns=pd.MultiIndex.from_product([['middle', 'slope', 'rho'], TASKS], names=[None, 'modality']))
    return wide.dropna(subset=[('slope', t) for t in TASKS])


def sign_test(d):
    """Gripping minus tapping over participants: how many are above zero, the median and the sign test."""
    return {'n_positive': int((d > 0).sum()), 'n': int(len(d)), 'median': d.median(), 'sign_test_p': stats.binomtest(int((d > 0).sum()), len(d), .5).pvalue}


def ratings_and_choices(r, core):
    """Per participant: rating difference (gripping minus tapping) against the difference in harder-option choices
    (tapping minus gripping, percentage points). Differences are rounded so that equal values get equal ranks."""
    felt = r.groupby(['id', 'modality']).rating.mean().unstack(); chosen = core.groupby(['id', 'modality']).hard.mean().unstack() * 100
    d = pd.DataFrame({'felt': felt.grip - felt.tap, 'choice': chosen.tap - chosen.grip}).dropna().round(9)
    if len(d) < 4 or d.felt.nunique() < 2 or d.choice.nunique() < 2:
        return d, None
    rho = stats.spearmanr(d.felt, d.choice); line = stats.linregress(d.felt, d.choice)
    return d, {'rho': rho.statistic, 'p': rho.pvalue, 'n': len(d), 'gap_at_equal_rating': line.intercept, 'slope': line.slope, 'mean_gap': d.choice.mean(),
               'min_detectable_rho': np.tanh((stats.norm.ppf(.975) + stats.norm.ppf(.8)) * np.sqrt(1.06 / (len(d) - 3)))}   # 80% power, two-sided .05


def _marks(a, levels, p, y, colour, sig_colour=None):
    """A star (p < .05) or n.s. above every level."""
    for level, pv in zip(levels, p):
        sig = pv < .05
        a.text(level, y, '*' if sig else 'n.s.', ha='center', va='bottom', fontsize=11 if sig else 8, fontweight='bold' if sig else None,
               color=(sig_colour or colour) if sig else colour)


def fig_levels(wide, model, per_level, minus, centre):
    """A: rating per effort level (thin: participants, dots: means, lines: rating model; marks: modality difference).
    B: rating minus effort level, mean with 95% CI; marks per modality: difference from zero."""
    b = {f['term']: f['est'] for f in model['fixed']}; levels = np.array(sorted(wide.columns)); step = np.diff(levels).min() if len(levels) > 1 else 10
    lim = (levels[0] - step / 2, levels[-1] + step / 2)
    with plt.rc_context(figures.STYLE):
        fig, (a, c) = plt.subplots(1, 2, figsize=(10.2, 4.5), gridspec_kw={'wspace': .27})
        top = max(100, np.nanmax(wide.values))
        for t in TASKS:
            w = wide.xs(t, level='modality'); grip = int(t == 'grip'); x = (levels[[0, -1]] - centre) / 10
            a.plot(w.columns, w.T, color=COL[t], lw=.6, alpha=.12, zorder=1)
            a.scatter(w.columns, w.mean(), color=COL[t], marker=MARK[t], s=36, edgecolors='white', zorder=4)
            a.plot(levels[[0, -1]], b['(Intercept)'] + grip * b['modalitygrip'] + (b['level_c'] + grip * b['modalitygrip:level_c']) * x,
                   color=COL[t], lw=2.6, zorder=3, label=f'{NAME[t]} (rating model)')
        a.plot(lim, lim, ls=':', color=GREY, lw=1)
        _marks(a, [r['level'] for r in per_level], [r['p_holm'] for r in per_level], top * 1.02, GREY, INK)
        a.set(title='A', xticks=levels, xlim=lim, ylim=(0, top * 1.12), xlabel=figures.X_LEVEL, ylabel='Effort rating'); a.legend(loc='lower right', fontsize=9)

        c.axhline(0, ls=':', color=GREY, lw=1)
        ends = [v for t in TASKS for v in (*(minus[t]['lo']), *(minus[t]['hi']))]; low, high = min(ends), max(ends); span = high - low
        for i, (t, dx) in enumerate(zip(TASKS, (-.08 * step, .08 * step))):
            m = minus[t]
            c.errorbar(m.level + dx, m['mean'], yerr=[m['mean'] - m.lo, m.hi - m['mean']], color=COL[t], marker=MARK[t], lw=2, ms=6, mec='white',
                       capsize=3, elinewidth=1.1, label=NAME[t])
            _marks(c, m.level, m.p_holm, high + (.16 - .1 * i) * span, COL[t])
        c.set(title='B', xticks=levels, xlim=lim, ylim=(low - .08 * span, high + .28 * span), xlabel=figures.X_LEVEL, ylabel='Effort rating − effort level (points)')
        c.legend(loc='lower left', fontsize=9)
    return fig


def fig_choices(d, line):
    """Rating difference against choice difference per participant, with the least-squares line and its 95% band."""
    n = len(d); x = np.linspace(d.felt.min() - 2, d.felt.max() + 2, 50); y = line['gap_at_equal_rating'] + line['slope'] * x
    resid = d.choice - (line['gap_at_equal_rating'] + line['slope'] * d.felt)
    half = stats.t.ppf(.975, n - 2) * np.sqrt((resid ** 2).sum() / (n - 2)) * np.sqrt(1 / n + (x - d.felt.mean()) ** 2 / ((d.felt - d.felt.mean()) ** 2).sum())
    with plt.rc_context(figures.STYLE):
        fig, a = plt.subplots(figsize=(5.4, 4.5))
        a.axhline(0, color=INK, lw=.8); a.axvline(0, color=INK, lw=.8)
        a.fill_between(x, y - half, y + half, color='#E2E8F0', lw=0); a.plot(x, y, color=INK, lw=2)
        a.scatter(d.felt, d.choice, s=38, color='#475569', edgecolor='white', zorder=3)
        a.set(xlabel='Effort rating, gripping − tapping (rating points)', ylabel='Harder option chosen, tapping − gripping\n(percentage points)')
    return fig


def run(ctx):
    r, core = ctx.sets['ratings'], ctx.sets['core']
    if r.empty or r.groupby('id').modality.nunique().max() < 2 or 'ratings' not in ctx.results:
        return None
    centre = ctx.centre['level']; n_all = core.id.nunique()
    wide = r.groupby(['id', 'modality', 'level']).rating.mean().unstack('level')           # one mean per participant, modality and level
    lines = person_lines(r)
    if lines.empty:
        return None
    keep = lines.index[(lines['slope'] > 0).all(axis=1)]                                    # a positive rating slope in both modalities
    felt = len(keep) >= MIN_FELT and ctx.results['choice_model']['k']['valid']
    lines['slope'].loc[keep].stack().rename('slope').reset_index().to_csv(ctx.models / 'felt_effort.csv', index=False)
    m = ctx.r('ratings_checks.R', *(['felt'] if felt else []))

    minus = minus_level(wide)
    res = {'per_level': m['per_level'], 'rating_minus_level': {t: minus[t].to_dict('records') for t in TASKS},
           'participants': {'n': len(lines), 'rises_with_level': {t: int((lines['rho'][t] > 0).sum()) for t in TASKS},
                            'middle_level': sign_test(lines['middle'].grip - lines['middle'].tap), 'slope': sign_test(lines['slope'].grip - lines['slope'].tap)}}
    figs = {'rating_levels': fig_levels(wide, ctx.results['ratings'], m['per_level'], minus, centre)}

    html = rp.h3('Modality difference per effort level')
    html += rp.note('Gripping minus tapping at each effort level, estimated from the rating model (t tests with Satterthwaite degrees of freedom; '
                    'p values Holm-corrected over the levels).')
    html += rp.table(['Effort level (%)', 'Difference (points)', 'SE', 'df', 't', 'p (Holm)'],
                     [(f"{x['level']:g}", rp.num(x['est'], 1), rp.num(x['se'], 1), rp.num(x['df'], 1), rp.num(x['t']), _p(x['p_holm'])) for x in m['per_level']])
    html += rp.h3('Ratings against the displayed effort level')
    html += rp.note('Rating minus effort level, mean over participants with 95% CI (one-sample t tests against zero; p values Holm-corrected over the '
                    'levels of a modality; d = mean / SD).')
    cells = lambda x: (f"{rp.num(x['mean'], 1)} [{rp.num(x['lo'], 1)}, {rp.num(x['hi'], 1)}]", rp.num(x['t']), _p(x['p_holm']), rp.num(x['d']))
    html += rp.table(['Effort level (%)', *(f'{NAME[t]}: {c}' for t in TASKS for c in ('mean [95% CI]', 't', 'p (Holm)', 'd'))],
                     [(f"{a['level']:g}", *cells(a), *cells(b)) for a, b in zip(*(res['rating_minus_level'][t] for t in TASKS))])
    html += '{fig:rating_levels}' + rp.note('A: thin lines are participants, symbols the means over participants, thick lines the rating model; the dotted line '
                                            'marks a rating equal to the level. The marks at the top give the modality difference at that level. B: mean with 95% CI '
                                            'over participants; the marks, one row per modality, give the difference from zero. * p &lt; .05 (Holm-corrected); n.s., not significant.')

    pt = res['participants']; mid, slope = pt['middle_level'], pt['slope']
    html += rp.h3('Ratings per participant')
    html += rp.p(f"Ratings rose with the effort level (rank correlation above zero) for {pt['rises_with_level']['tap']} of {pt['n']} participants in tapping and "
                 f"for {pt['rises_with_level']['grip']} of {pt['n']} in gripping. A straight line was fitted to each participant's ratings in each modality. "
                 f"At the middle level ({rp.num(centre, 0)} %), {mid['n_positive']} of {mid['n']} participants rated gripping higher (median difference "
                 f"{rp.num(mid['median'], 1)} points, sign test {rp.p_html(mid['sign_test_p'])}). The slope was steeper in gripping for {slope['n_positive']} of "
                 f"{slope['n']} (median difference {rp.num(slope['median'])} points per 10 points of the level, sign test {rp.p_html(slope['sign_test_p'])}).")

    d, link = ratings_and_choices(r, core)
    if link:
        res['ratings_and_choices'] = link; figs['felt_effort'] = fig_choices(d, link)
        html += rp.h3('Ratings and choices')
        html += rp.p(f"Per participant, the difference in the mean rating (gripping minus tapping) was compared with the difference in the share of harder-option "
                     f"choices (tapping minus gripping): Spearman ρ = {rp.num(link['rho'])}, {rp.p_html(link['p'])}, n = {link['n']}. With this number of participants, "
                     f"a correlation of {rp.num(link['min_detectable_rho'])} or more is detected with 80% power. Where both modalities were rated equally "
                     f"(least-squares line), the difference in choices was {rp.num(link['gap_at_equal_rating'], 1)} percentage points; the mean difference was "
                     f"{rp.num(link['mean_gap'], 1)} percentage points.")
        html += '{fig:felt_effort}' + rp.note('Each symbol is a participant. Line: least-squares fit with its 95% band.')

    html += rp.h3('Choice model in units of felt effort')
    if felt:
        f = m['felt_effort']; f.update(n=f['n_participants'], excluded=n_all - f['n_participants']); res['felt_effort'] = f
        html += rp.note("The effort difference of each offer was multiplied by the participant's rating slope in that modality, so that effort is in the "
                        f"participant's own rating units (steps of 10 rating points). Participants without a positive rating slope in both modalities were left out "
                        f"({f['excluded']} of {n_all}; n = {f['n']}).")
        html += rp.model_table(f, TERMS) + rp.fit_note(f)
        if f['k']['valid']:
            res['ratios'] = [{'label': 'Effort in own rating units (felt effort)', **{k: f['ratio'][k] for k in ('est', 'lo', 'hi', 'p')}, 'n': f['n']}]
            html += rp.p(f"Cost of effort (k), coins per 10 rating points: tapping {rp.ci(f['k']['tap'])}, gripping {rp.ci(f['k']['grip'])}. "
                         f"<b>Ratio, gripping to tapping: {rp.ci(f['ratio'])}</b>, z = {rp.num(f['ratio']['z'])}, {rp.p_html(f['ratio']['p'])}.")
        else:
            html += rp.warn('No cost of effort can be computed: a reward slope is not positive or an effort slope is not negative.')
        html += rp.p(f"AIC: {rp.num(f['AIC'], 1)}, against {rp.num(f['AIC_choice_model'], 1)} for the choice model on the same participants "
                     f"(difference {rp.num(f['dAIC'], 1)}; a negative difference means that the choice model fits better).")
    else:
        html += rp.note(f'Not run: {len(keep)} participants have a positive rating slope in both modalities, or the choice model gives no cost of effort.')
    return Section(res, figs, html)


def _p(p):
    return rp.p_text(p).replace('p ', '').replace('= ', '')
