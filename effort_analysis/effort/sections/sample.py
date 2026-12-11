"""Sample and data quality, straight from the tables."""
import pandas as pd

from .. import Section, report as rp

TITLE = 'Sample and data quality'


def summary(x):
    x = pd.Series(x, dtype=float).dropna()
    return {'n': int(len(x)), 'mean': x.mean(), 'sd': x.std(ddof=1), 'min': x.min(), 'max': x.max()}


def true(s):
    return s.astype(str).str.lower().eq('true')


def run(ctx):
    trials, runs, person = ctx.tables['trials'], ctx.tables['run_summary'], ctx.person
    s = {'n': int(len(runs)), 'order': runs.task_order.value_counts().to_dict(), 'trials': int(len(trials)),
         'core_choices': int(len(ctx.sets['core']))}
    if 'duration_min' in runs and runs.duration_min.notna().any():
        s['session_min'] = summary(runs.duration_min)
    if 'sex' in person:
        s['sex'] = person.sex.value_counts().to_dict()
    if 'age' in person:
        s['age'] = summary(pd.to_numeric(person.age, errors='coerce'))
    done = trials[trials.success.notna()]
    checks = trials[(trials.trial_kind == 'choice') & trials.dominant_chosen.notna()]     # offers with one option better on reward or effort
    q = {'success': true(done.success).groupby(done.modality).mean().to_dict(),
         'check_offers_correct': true(checks.dominant_chosen).groupby(checks.offer_category).mean().to_dict(),
         'check_offers_correct_lowest_participant': true(checks.dominant_chosen).groupby(checks.upload_id).mean().min() if len(checks) else None}

    order = ', '.join(f"{n} {o.replace('_', ' ')}" for o, n in s['order'].items())
    line = f"{s['n']} participants ({order}), {s['trials']} trials, {s['core_choices']} core choices."
    if s.get('sex'):
        line += ' Sex: ' + ', '.join(f'{n} {g}' for g, n in s['sex'].items()) + '.'
    if s.get('age'):
        line += f" Age: M = {rp.num(s['age']['mean'], 1)}, SD = {rp.num(s['age']['sd'], 1)}."
    if s.get('session_min'):
        line += f" Session: M = {rp.num(s['session_min']['mean'], 0)} min."
    rows = [(f'Successful trials, {rp.NAME[t].lower()}', rp.num(100 * v, 1) + ' %') for t, v in q['success'].items()]
    rows += [(f"Better option chosen, {c.replace('_', ' ')} offers", rp.num(100 * v, 1) + ' %') for c, v in q['check_offers_correct'].items()]
    return Section({**s, 'quality': q}, {}, rp.p(line) + rp.table(['', ''], rows))
