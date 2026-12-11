"""Calibration: the measures each participant's effort levels are scaled to."""
from .. import Section, data, figures, report as rp
from .sample import summary

TITLE = 'Calibration'
MEASURE = {'mvc_force_units': 'Maximum grip force (sensor units)', 'sustained_grip_force_units': 'Sustained grip force (sensor units)',
           'sustained_grip_pct_mvc': 'Sustained grip (% of maximum force)', 'tap_response_vigor_taps': 'Calibrated tap count (taps in 10 s)'}


def run(ctx):
    res = {c: summary(ctx.person[c]) for c in data.CALIBRATION.values() if c in ctx.person}
    if not res:
        return None
    html = rp.table(['', 'M', 'SD', 'Min', 'Max'], [(MEASURE[n], *(rp.num(v[x], 1) for x in ('mean', 'sd', 'min', 'max'))) for n, v in res.items()])
    html += '{fig:calibration}' + rp.note('A to C: one point per participant, the line marks the mean. D: share of successful trials per effort level.')
    return Section(res, {'calibration': figures.calibration(ctx.person, ctx.tables['trials'])}, html)
