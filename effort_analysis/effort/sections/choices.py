"""Choices: how often the harder option was chosen in each modality."""
import numpy as np
from scipy import stats

from .. import Section, data, report as rp
from .sample import summary

TITLE = 'Choices'


def paired_t(x, y):
    """Paired t test of x against y over participants: mean difference with 95% CI, t, df, p and Cohen's d."""
    d = np.asarray(x, float) - np.asarray(y, float); n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(.975, n - 1) * se
    return {'mean': d.mean(), 'lo': d.mean() - half, 'hi': d.mean() + half, 't': d.mean() / se, 'df': n - 1,
            'p': 2 * stats.t.sf(abs(d.mean() / se), n - 1), 'd': d.mean() / d.std(ddof=1)}


def run(ctx):
    share = ctx.sets['core'].groupby(['id', 'modality']).hard.mean().unstack()[list(data.MODALITIES)]
    d = paired_t(share.tap, share.grip)
    res = {'share_hard': {t: summary(share[t]) for t in share}, 'at_ceiling_95': (share >= .95).sum().to_dict(), 'tap_minus_grip': d}
    html = rp.p(' '.join(f"{rp.NAME[t]}: the harder option was chosen in {rp.num(100 * v['mean'], 1)} % of the core choices (SD = {rp.num(100 * v['sd'], 1)})."
                         for t, v in res['share_hard'].items())
                + f" Difference, tapping minus gripping: {rp.num(100 * d['mean'], 1)} points [{rp.num(100 * d['lo'], 1)}, {rp.num(100 * d['hi'], 1)}], "
                  f"t({d['df']}) = {rp.num(d['t'])}, {rp.p_html(d['p'])}, d = {rp.num(d['d'])}.")
    return Section(res, {}, html)
