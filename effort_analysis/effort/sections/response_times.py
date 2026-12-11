"""Decision times of the core choices: gripping against tapping, harder against easier option chosen, and offers
with mixed answers against offers that were answered the same way every time."""
import numpy as np
from scipy import stats

from .. import Section, report as rp

TITLE = 'Decision times'
CEILING = .95                  # participants at the ceiling: harder option chosen in at least this share of the tapping choices
FASTEST_S = .05                # shorter decision times count as this long (the logarithm needs a positive time)


def paired(d):
    """Mean of the participants' log differences as a ratio with 95% CI, and the t test against 0."""
    d = d.dropna()
    if len(d) < 2:
        return None
    lo, hi = stats.t.interval(.95, len(d) - 1, d.mean(), d.sem())
    return {'n': len(d), 'ratio': np.exp(d.mean()), 'lo': np.exp(lo), 'hi': np.exp(hi), 'p': stats.ttest_1samp(d, 0).pvalue}


def adjusted(d, order):
    """Gripping minus tapping (log), adjusted for modality order: regression of the participants' differences on order
    coded +-0.5. The intercept is the difference at balanced order; half the slope is the first block against the
    second. With one modality order only (or under four participants): the plain mean."""
    d = d.dropna(); o = order.reindex(d.index)
    if o.nunique() < 2 or len(d) < 4:
        return paired(d)
    X = np.column_stack([np.ones(len(d)), o]); b = np.linalg.lstsq(X, d.to_numpy(), rcond=None)[0]
    df = len(d) - 2; rest = d.to_numpy() - X @ b
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (rest @ rest) / df)
    half = stats.t.ppf(.975, df) * se[0]; p = 2 * stats.t.sf(np.abs(b / se), df)
    return {'n': len(d), 'ratio': np.exp(b[0]), 'lo': np.exp(b[0] - half), 'hi': np.exp(b[0] + half), 'p': p[0],
            'first_block_ratio': np.exp(b[1] / 2), 'first_block_p': p[1]}


def run(ctx):
    trials = ctx.tables['trials']
    if 'decision_rt_s' not in trials or trials.decision_rt_s.notna().sum() == 0:
        return None
    c = ctx.sets['core'].merge(trials[['upload_id', 'overall_ordinal', 'decision_rt_s']].rename(columns={'upload_id': 'id'}), on=['id', 'overall_ordinal'])
    c = c[c.decision_rt_s.notna()].assign(lrt=lambda d: np.log(d.decision_rt_s.clip(lower=FASTEST_S)))
    order = c.groupby('id').order.first().map({'grip_first': .5, 'tap_first': -.5})
    m = c.groupby(['id', 'modality']).lrt.mean().unstack()                                   # mean log decision time per participant and modality
    share = ctx.sets['core'].groupby(['id', 'modality']).hard.mean().unstack()
    ceiling = share.index[share.tap >= CEILING]
    # an offer = one pair of options; per participant and modality: was it answered with the harder option always, never or sometimes
    cell = c.groupby(['id', 'modality', 'hard_effort_pct', 'easy_effort_pct', 'extra_reward']).agg(p=('hard', 'mean'), lrt=('lrt', 'mean')).reset_index()
    cell['mixed'] = (cell.p > 0) & (cell.p < 1)
    per = lambda rows: rows.groupby(['id', 'modality']).lrt.mean().unstack().reindex(columns=['tap', 'grip'])
    always, mixed = per(cell[cell.p == 1]), per(cell[cell.mixed])
    by_mixed = cell.groupby(['id', 'mixed']).lrt.mean().unstack().reindex(columns=[False, True])
    by_choice = c.groupby(['id', 'modality', 'hard']).lrt.mean().unstack('hard').reindex(columns=[0, 1])
    harder = {t: (by_choice[1] - by_choice[0]).xs(t, level='modality') for t in ('tap', 'grip')}   # harder minus easier option chosen

    res = {'median_s': c.groupby(['id', 'modality']).decision_rt_s.median().unstack().median().to_dict(),
           'grip_vs_tap': adjusted(m.grip - m.tap, order),
           'grip_vs_tap_ceiling_in_tapping': adjusted((m.grip - m.tap)[ceiling], order),
           'grip_vs_tap_others': adjusted((m.grip - m.tap).drop(ceiling), order),
           'grip_vs_tap_offers_always_harder': adjusted(always.grip - always.tap, order),
           'grip_vs_tap_offers_mixed': adjusted(mixed.grip - mixed.tap, order),
           'mixed_vs_unanimous_offers': paired(by_mixed[True] - by_mixed[False]),
           'harder_vs_easier_chosen': {'tap': paired(harder['tap']), 'grip': paired(harder['grip']), 'modality_difference': paired(harder['grip'] - harder['tap'])}}

    h = res['harder_vs_easier_chosen']
    rows = [('Gripping against tapping, all core choices', res['grip_vs_tap']),
            (f'Gripping against tapping, participants at the ceiling in tapping (harder option in at least {100 * CEILING:g} % of the choices)', res['grip_vs_tap_ceiling_in_tapping']),
            ('Gripping against tapping, the other participants', res['grip_vs_tap_others']),
            ('Gripping against tapping, offers always answered with the harder option', res['grip_vs_tap_offers_always_harder']),
            ('Gripping against tapping, offers with mixed answers', res['grip_vs_tap_offers_mixed']),
            ('Offers with mixed answers against offers answered the same way every time', res['mixed_vs_unanimous_offers']),
            ('Harder against easier option chosen, tapping', h['tap']), ('Harder against easier option chosen, gripping', h['grip']),
            ('Harder against easier option chosen, gripping against tapping', h['modality_difference'])]
    html = rp.p('Decision time of a core choice: from the appearance of the offer to the first selection. Median over participants of the participant medians: '
                + ', '.join(f'{rp.NAME[t].lower()} {rp.num(res["median_s"][t])} s' for t in ('tap', 'grip') if t in res['median_s']) + '.')
    html += rp.table(['', 'Participants', 'Ratio', '95% CI', 'p'],
                     [(label, r['n'], rp.num(r['ratio']), f"[{rp.num(r['lo'])}, {rp.num(r['hi'])}]", rp.p_text(r['p']).replace('p ', '').replace('= ', '')) for label, r in rows if r])
    text = ("Ratios of decision times from each participant's mean log decision time: 1.18 means 18 % longer. A comparison includes the participants who have both "
            'kinds of choices.')
    g = res['grip_vs_tap']
    if g and 'first_block_ratio' in g:
        text += (' Gripping against tapping is adjusted for modality order (regression of the difference on modality order; the ratio is the one at balanced order). '
                 f"First against second block: {rp.num(g['first_block_ratio'])}, {rp.p_html(g['first_block_p'])}.")
    return Section(res, {}, html + rp.note(text))
