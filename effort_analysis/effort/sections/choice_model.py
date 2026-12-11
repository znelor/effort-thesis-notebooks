"""Choice model and the cost of effort k (choice_model.R)."""
from .. import Section, figures, report as rp

TITLE = 'Choice model and the cost of effort'
TERMS = {'T': 'Baseline, tapping', 'G': 'Baseline, gripping', 'R_t': 'Reward slope, tapping (per coin)', 'R_g': 'Reward slope, gripping (per coin)',
         'E_t': 'Effort slope, tapping (per 10 points)', 'E_g': 'Effort slope, gripping (per 10 points)'}


def run(ctx):
    m = ctx.r('choice_model.R')
    k, ratio = m['k'], m['ratio']
    html = rp.note('Logistic mixed model of the core choices: a baseline, a reward slope and an effort slope per modality; each participant has an '
                   f"own baseline per modality and own slopes. Reward difference centred at {rp.num(ctx.centre['reward'], 0)} coins, effort difference "
                   f"at {rp.num(ctx.centre['effort'], 0)} points. Estimates are log-odds.")
    html += rp.model_table(m, TERMS) + rp.fit_note(m)
    if k['valid']:
        html += rp.p(f"<b>Cost of effort (k)</b>, the coins that outweigh 10 points of effort: tapping {rp.ci(k['tap'])}, gripping {rp.ci(k['grip'])}. "
                     f"<b>Ratio, gripping to tapping: {rp.ci(ratio)}</b>, z = {rp.num(ratio['z'])}, {rp.p_html(ratio['p'])}.")
    else:
        html += rp.warn('No cost of effort can be computed: a reward slope is not positive or an effort slope is not negative.')
    html += '{fig:choice_model}' + rp.note('A, B: points are observed means with 95% CI over participants, lines the fit of the model. C to E: small symbols '
                                           'are participants, large symbols the fixed effects with 95% CI; the bracket compares the modalities. F: the slope of a line is k.')
    fig = figures.choice_model(ctx.csv('choice_fitted.csv'), ctx.csv('choice_person.csv'), m)
    return Section(m, {'choice_model': fig}, html)
