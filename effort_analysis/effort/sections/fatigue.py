"""Fatigue ratings over the session: the fatigue model (fatigue.R)."""
from .. import Section, figures, report as rp

TITLE = 'Fatigue'
TERMS = {'(Intercept)': 'Intercept', 'modalitygrip': 'Gripping minus tapping', 't_c': 'Per rating within a modality, tapping',
         'block': 'Second minus first modality block', 'ordergrip_first': 'Gripping first minus tapping first',
         'modalitygrip:t_c': 'Per rating, gripping minus tapping'}


def run(ctx):
    f = ctx.sets['fatigue'].dropna(subset=['own_range'])
    if f.empty:
        return None
    m = ctx.r('fatigue.R')
    html = rp.note("Linear mixed model of the fatigue ratings on each participant's own range (0 = own lowest, 1 = own highest rating; the answer "
                   'before the task counts if it was asked): modality, position of the rating within the modality, block and modality order.')
    html += rp.model_table(m, TERMS, 3) + rp.fit_note(m) + '{fig:fatigue}'
    html += rp.note('A: mean with 95% CI per modality order over the session. B: mean with 95% CI per modality over the ratings within a modality.')
    return Section(m, {'fatigue': figures.fatigue(f)}, html)
