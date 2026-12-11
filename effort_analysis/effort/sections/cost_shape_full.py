"""Shape of the cost, the long runs (cost_shape_full.R): where the fit gain comes from, the power per modality, one cost
function against separate weights with a simulation, and the prediction of held-out choices. Runs only with --full."""
import matplotlib.pyplot as plt
import pandas as pd

from .. import Section, figures, report as rp
from .cost_shape import LABEL

TITLE = 'Shape of the cost: long runs'
NEEDS = ('choice_model', 'cost_shape')
SLOW = True
N_SIM, N_FOLDS = 100, 10                                               # simulated data sets (the thesis: 150); folds within a participant
FORMS = [('difference', 'Difference\n(linear cost)'), ('power', 'Power cost'), ('hard_only', 'Level of the\nharder option only'), ('two_weights', 'Two weights')]
SLOPES = [('E', 'participant slope on the effort difference', '#94A3B8'), ('H', 'participant slope on the level of the harder option', '#0F766E')]


def fit_grid(grid):
    """Fit gain over the choice model for four ways effort can enter, each with the participants' effort slope on the
    effort difference or on the level of the harder option."""
    g = grid.set_index(['form', 'slope']); span = max(g.dAIC.abs().max(), 1)
    with plt.rc_context(figures.STYLE):
        fig, a = plt.subplots(figsize=(7.2, 4.3))
        for j, (slope, label, colour) in enumerate(SLOPES):
            for i, (form, _) in enumerate(FORMS):
                x, v = i + (j - .5) * .38, g.dAIC[(form, slope)]
                a.bar(x, v, .36, color=colour, label=label if i == 0 else None)
                text = '0' if v == 0 else f'{v:+.0f}'
                if form == 'power':
                    text += f"\npower {g.power[(form, slope)]:g}"
                a.text(x, max(v, 0) + .015 * span, text, ha='center', va='bottom', fontsize=9.5, linespacing=.95)
        a.axhline(0, color=figures.INK, lw=1)
        a.set(xticks=range(len(FORMS)), ylabel='Fit gain over the choice model (ΔAIC)')
        a.set_ylim(top=max(a.get_ylim()[1], 0) + .28 * span)
        a.set_xticklabels([label for _, label in FORMS]); a.grid(axis='x', visible=False); a.legend(loc='upper left', fontsize=9.5)
        fig.tight_layout()
    return fig


def run(ctx):
    if 'cost_shape' not in ctx.results:
        return None
    res = ctx.r('cost_shape_full.R', N_SIM, N_FOLDS)
    grid, n = pd.DataFrame(res['grid']), res['n_participants']
    chi = lambda t: f"χ²({t['df']}) = {rp.num(t['chisq'], 1)}, {rp.p_html(t['p'])}"
    power = lambda e: f"{rp.num(e['est'])} [{rp.num(e['lo'])}, {rp.num(e['hi'])}]" + (' (the limits reach the end of the grid)' if e['at_edge'] else '')

    html = rp.h3('Where the fit gain comes from')
    html += rp.note("Four ways effort can enter the model, each with the participants' effort slope on the effort difference (as in the choice model) or on the "
                    'level of the harder option. The power of the power cost is estimated for each of the two (grid from 0.5 to 6 in steps of 0.25) and '
                    'counts as a parameter. ΔAIC and ΔBIC: choice model minus the model.')
    name = dict(FORMS); slope = {'E': 'effort difference', 'H': 'level of the harder option'}
    html += '{fig:fit_grid}' + rp.table(['Effort enters as', 'Participant slope on', 'Parameters', 'ΔAIC', 'ΔBIC', 'Power'],
                                        [[name[r.form].replace('\n', ' '), slope[r.slope], r.k, rp.num(r.dAIC, 1), rp.num(r.dBIC, 1),
                                          '–' if pd.isna(r.power) else f"{rp.num(r.power)} [{rp.num(r.power_lo)}, {rp.num(r.power_hi)}]"] for r in grid.itertuples()])
    bad = grid[grid.singular | ~grid.converged]
    if len(bad):
        html += rp.warn('Check these models (singular fit or convergence warning): '
                        + ', '.join(f"{name[r.form]} with the slope on the {slope[r.slope]}".replace('\n', ' ') for r in bad.itertuples()) + '.')

    pm, sl = res['power_per_modality'], res['slopes_per_modality']
    html += rp.h3('Power per modality; two weights with more terms')
    html += rp.p(f"Curved cost fitted to the choices of one modality alone: power {power(pm['tap'])} in tapping and {power(pm['grip'])} in gripping.")
    html += rp.p("Two weights with a participant slope on the level of the harder option per modality instead of one for both: "
                 f"{chi(sl)}; the two slopes correlate at r = {rp.num(sl['correlation'])} (model estimate)."
                 + (' This model is singular.' if sl['singular'] else '')
                 + f" Two weights with the squared level of the harder option added: {chi(res['squared_term'])}.")

    html += rp.h3('One cost function or separate weights')
    one = res.get('one_function')
    if one is None:
        html += rp.note('Not tested: fewer than two effort levels were offered both as the harder and as the easier option.')
    else:
        text = (f"Free cost per effort level. One cost function for both options against separate steps for the harder and the easier option "
                f"(participant slope on the level of the harder option): {chi(one)}; {one['n_shared_levels']} levels were offered in both roles.")
        if 'without_ceiling' in one:
            text += (f" Without the participants who chose the harder option in 95% or more of the choices of a modality "
                     f"(n = {one['without_ceiling']['n']}): {chi(one['without_ceiling'])}.")
        if 'simulation' in one:
            s = one['simulation']
            text += (f" In {s['n_sim']} data sets simulated from the curved cost (the offers and the fitted participants of the data; N_SIM in "
                     f"cost_shape_full.py sets the number), {s['n_as_large']} had a statistic at least as large; from the simulation, {rp.p_html(s['p'])}.")
        html += rp.p(text)

    html += rp.h3('Prediction of held-out choices')
    html += rp.note(f"Log loss per choice (lower is better). Left-out participant: the model is fitted without the participant and predicts the choices "
                    f"averaged over the estimated distribution of participants. Within a participant: {res['n_folds']} folds within participant and modality; "
                    "the model predicts the left-out choices with the participant's own estimated effects. The power of the curved cost is the one of all data.")
    html += rp.table(['Model', 'Left-out participant', 'Within a participant'],
                     [[LABEL[r['model']], rp.num(r['new_participant'], 3), rp.num(r['within_participant'], 3)] for r in res['held_out']]
                     + [['Always the overall share of harder-option choices', rp.num(res['held_out_base'], 3), rp.num(res['held_out_base'], 3)]])
    html += rp.note(f"Run time: {rp.num(sum(res['seconds'].values()) / 60, 1)} minutes on {res['workers']} cores, n = {n}.")
    return Section(res, {'fit_grid': fit_grid(grid)}, html)
