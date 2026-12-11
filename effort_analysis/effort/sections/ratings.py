"""Effort ratings of the familiarisation: the rating model (ratings.R)."""
from .. import Section, figures, report as rp

TITLE = 'Effort ratings'
TERMS = {'(Intercept)': 'Rating at the middle level, tapping', 'modalitygrip': 'Gripping minus tapping at the middle level',
         'level_c': 'Slope per 10 points, tapping', 'modalitygrip:level_c': 'Slope, gripping minus tapping'}


def run(ctx):
    if ctx.sets['ratings'].empty:
        return None
    m = ctx.r('ratings.R')
    html = rp.note('Linear mixed model of the effort ratings of the familiarisation: modality by effort level, level centred at '
                   f"{rp.num(ctx.centre['level'], 0)} % and in steps of 10 points; all effects vary between participants.")
    html += rp.model_table(m, TERMS) + rp.fit_note(m) + '{fig:effort_ratings}'
    html += rp.note("A: thin lines are participants, points the mean with 95% CI. B: each participant's mean rating in the two modalities.")
    return Section(m, {'effort_ratings': figures.ratings(ctx.sets['ratings'])}, html)
