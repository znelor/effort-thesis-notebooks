"""Participants at ceiling: who chose the harder option in nearly all core choices of a modality."""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from .. import Section, data, figures, report as rp
from .choices import paired_t

TITLE = 'Participants at ceiling'
CEILING = 95                   # at ceiling: the harder option chosen in at least this % of the core choices of a modality
BAND = '#F1F5F9'


def time_ratio(diff, order):
    """Decision time in gripping relative to tapping from each participant's difference of the mean log times
    (1.2 = 20 % longer in gripping), with 95% CI. If both modality orders occur, the ratio is the intercept of a
    regression of the difference on the order (coded -0.5 and 0.5), so it holds for a balanced order."""
    X = np.ones((len(diff), 1))
    if order.nunique() == 2 and len(diff) > 3:
        X = np.c_[X, np.where(order == order.iloc[0], -.5, .5)]
    b = np.linalg.lstsq(X, diff, rcond=None)[0]; df = len(diff) - X.shape[1]
    se = np.sqrt(((diff - X @ b) ** 2).sum() / df * np.linalg.inv(X.T @ X)[0, 0]); half = stats.t.ppf(.975, df) * se
    return {'n': len(diff), 'ratio': np.exp(b[0]), 'lo': np.exp(b[0] - half), 'hi': np.exp(b[0] + half), 'p': 2 * stats.t.sf(abs(b[0] / se), df),
            'adjusted_for_order': X.shape[1] == 2}


def decision_times(ctx, share):
    """Gripping against tapping decision times of the participants at ceiling in a modality (groups of at least three)."""
    trials = ctx.tables['trials']
    if 'decision_rt_s' not in trials or trials.decision_rt_s.notna().sum() == 0:
        return {}
    rt = trials.set_index(['upload_id', 'overall_ordinal']).decision_rt_s
    c = ctx.sets['core'].join(rt, on=['id', 'overall_ordinal']).dropna(subset=['decision_rt_s'])
    log = np.log(c.decision_rt_s.clip(lower=.05)).groupby([c.id, c.modality]).mean().unstack()
    diff = (log.grip - log.tap).dropna()
    order = ctx.person.set_index('upload_id').task_order
    out = {}
    for t in data.MODALITIES:
        d = diff[diff.index.isin(share.index[share[t] >= CEILING])]
        if len(d) >= 3:
            out[t] = time_ratio(d.values, order.reindex(d.index))
    return out


def figure(share, test):
    """A: number of participants by their share of harder-option choices. B: the same shares, paired per participant."""
    edges = np.arange(0, 101, 5)
    with plt.rc_context(figures.STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={'wspace': .25, 'width_ratios': [1.5, 1]})
        a.axvspan(CEILING, 100, color=BAND, lw=0, zorder=0)
        for i, t in enumerate(data.MODALITIES):
            counts, _ = np.histogram(share[t].clip(upper=99.9), bins=edges)
            a.bar(edges[:-1] + 1.25 + i * 2.5, counts, 2.4, color=figures.COL[t], label=figures.NAME[t])
        a.text(.5, .95, f'≥ {CEILING}% (grey band):\n' + '\n'.join(f'{figures.NAME[t].lower()} {(share[t] >= CEILING).sum()} of {len(share)}' for t in data.MODALITIES),
               transform=a.transAxes, ha='center', va='top', fontsize=9.5)
        a.set(xticks=range(0, 101, 10), xlim=(0, 100), xlabel=figures.Y_CHOICE, ylabel='Number of participants', title='A')
        a.legend(loc='upper left'); a.grid(axis='x', visible=False)

        rng = np.random.default_rng(4); x = {t: i + rng.uniform(-.06, .06, len(share)) for i, t in enumerate(data.MODALITIES)}
        b.axhspan(CEILING, 100, color=BAND, lw=0, zorder=0)
        b.plot([x['tap'], x['grip']], [share.tap, share.grip], color='#CBD5E1', lw=.8, zorder=1)
        m, ci = figures.mean_ci(share)
        for i, t in enumerate(data.MODALITIES):
            b.scatter(x[t], share[t], s=22, color=figures.COL[t], marker=figures.MARK[t], zorder=3)
            b.errorbar(i + (-.24, .24)[i], m[t], yerr=ci[t], color=figures.INK, marker='o', ms=6, capsize=4, lw=1.6, zorder=4)
        sig = test['p'] < .05; colour = figures.INK if sig else figures.GREY
        b.plot([0, 0, 1, 1], [104, 106, 106, 104], color=colour, lw=1.1)
        b.text(.5, 107, '*' if sig else 'n.s.', ha='center', va='bottom', color=colour, fontweight='bold' if sig else 'normal')
        b.set(xlim=(-.5, 1.5), ylim=(0, 113), yticks=range(0, 101, 20), ylabel=figures.Y_CHOICE, title='B')
        b.set_xticks([0, 1]); b.set_xticklabels([figures.NAME[t] for t in data.MODALITIES]); b.grid(axis='x', visible=False)
    return fig


def run(ctx):
    share = 100 * ctx.sets['core'].groupby(['id', 'modality']).hard.mean().unstack()[list(data.MODALITIES)]
    at = share >= CEILING
    test = paired_t(share.tap, share.grip)
    res = {'threshold_pct': CEILING, 'n': len(share),
           'at_ceiling': {**at.sum().to_dict(), 'both': int(at.all(axis=1).sum()), 'either': int(at.any(axis=1).sum())},
           'always_harder': (share == 100).sum().to_dict(), 'mean': share.mean().to_dict(), 'median': share.median().to_dict(),
           'tap_minus_grip': test, 'higher_in_tapping': int((share.tap > share.grip).sum()), 'equal': int((share.tap == share.grip).sum()),
           'decision_time_grip_vs_tap': decision_times(ctx, share)}
    n, c = res['n'], res['at_ceiling']
    html = rp.p(f"At ceiling means: the harder option was chosen in at least {CEILING} % of the core choices of a modality. "
                + ' '.join(f"{rp.NAME[t]}: {c[t]} of {n} participants ({res['always_harder'][t]} chose it every time)." for t in data.MODALITIES)
                + f" In both modalities: {c['both']}; in at least one: {c['either']}. The share was higher in tapping for {res['higher_in_tapping']} "
                  f"participants and equal for {res['equal']}.")
    for t, r in res['decision_time_grip_vs_tap'].items():
        html += rp.p(f"Decision times of the {r['n']} participants at ceiling in {rp.NAME[t].lower()}: gripping took {rp.num(100 * (r['ratio'] - 1), 0)} % longer than "
                     f"tapping, 95% CI [{rp.num(100 * (r['lo'] - 1), 0)}, {rp.num(100 * (r['hi'] - 1), 0)}], {rp.p_html(r['p'])} (ratio of the geometric means"
                     + (', adjusted for modality order).' if r['adjusted_for_order'] else ').'))
    html += '{fig:ceiling}' + rp.note('A: number of participants by their share of harder-option choices; the grey band marks the ceiling. B: the same '
                                      'shares, with a line joining the two values of a participant; black: mean with 95% CI; the bracket is the paired '
                                      't test between the modalities (* p &lt; .05).')
    return Section(res, {'ceiling': figure(share, test)}, html)
