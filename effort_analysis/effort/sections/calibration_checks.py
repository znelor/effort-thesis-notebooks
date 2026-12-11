"""Calibration checks: could every effort level be achieved, did participants do more in a trial than in the calibration,
and (from uploads) was the best calibration attempt repeatable and what did the attempts with the cue add?"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .. import Section, figures, report as rp
from .sample import summary, true

TITLE = 'Calibration: checks'
TAP_WINDOW_S = 10              # the calibrated tap count is the number of taps in 10 s
LONG_TRIALS = 50               # tapping trials below this effort level are short; their tap counts are not compared
TEST = {'mvc_force_units': 'Maximum grip force', 'sustained_grip_force_units': 'Sustained grip force', 'tap_response_vigor_taps': 'Tap count'}


def has(table, *columns):
    return table is not None and all(c in table and table[c].notna().any() for c in columns)


def signed_rank(d):
    """p of the Wilcoxon signed-rank test of the differences d against 0; None if there is nothing to test."""
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    return float(wilcoxon(d).pvalue) if len(d) > 1 and np.any(d != 0) else None


def compare(values, reference=None):
    """Per modality: mean, SD and median over participants. Wilcoxon signed-rank tests between the modalities and, if
    given, of each modality against a reference value."""
    out = {t: {**summary(v), 'median': v.median()} for t, v in values.items()}
    if reference is not None:
        for t, v in values.items():
            out[t]['p_against_reference'] = signed_rank(v - reference)
    if len(values) == 2:
        both = pd.concat(values, axis=1).dropna()
        out['p_tap_vs_grip'] = signed_rank(both.tap - both.grip)
    return out


def best_trial(executed, person, tap_times):
    """Each participant's best successful trial as % of the calibrated value. Gripping: mean held force against the
    sustained grip force. Tapping (uploads only): taps against the taps of the best calibration attempt in the same time."""
    best = {}
    if has(tap_times, 'calibration_taps_same_time') and has(executed, 'tap_count'):
        t = executed[executed.ok & (executed.selected_effort_pct >= LONG_TRIALS)].merge(tap_times, on=['upload_id', 'overall_ordinal'])
        t = t[t.calibration_taps_same_time > 0]
        if len(t):
            best['tap'] = (100 * t.tap_count / t.calibration_taps_same_time).groupby(t.upload_id).max()
    if has(executed, 'mean_held_force') and has(person, 'sustained_grip_force_units'):
        g = executed[executed.ok & (executed.modality == 'grip') & executed.mean_held_force.notna()]
        if len(g):
            best['grip'] = (100 * g.mean_held_force / g.upload_id.map(person.set_index('upload_id').sustained_grip_force_units)).groupby(g.upload_id).max()
    return best


def trials_above(executed, person):
    """How many trials went beyond the calibration. Gripping: mean held force above the sustained and the maximum grip force.
    Tapping: tapping rate (from the median time between two taps) above the calibrated rate."""
    res, cal = {}, person.set_index('upload_id')
    if has(executed, 'mean_held_force') and has(person, 'sustained_grip_force_units'):
        g = executed[(executed.modality == 'grip') & executed.mean_held_force.notna()]
        res['grip'] = {'trials': len(g), 'above_sustained': (g.mean_held_force > g.upload_id.map(cal.sustained_grip_force_units)).sum()}
        if has(person, 'mvc_force_units'):
            res['grip']['above_maximum'] = (g.mean_held_force > g.upload_id.map(cal.mvc_force_units)).sum()
    if has(executed, 'tap_median_iti_ms') and has(person, 'tap_response_vigor_taps'):
        t = executed[(executed.modality == 'tap') & (executed.tap_median_iti_ms > 0)]
        ratio = (1000 / t.tap_median_iti_ms) / (t.upload_id.map(cal.tap_response_vigor_taps) / TAP_WINDOW_S)
        res['tap'] = {'trials': len(t), 'above_calibrated_rate': (ratio > 1).sum(), 'median_rate_ratio': ratio.median(),
                      'median_rate_ratio_by_level': ratio.groupby(t.selected_effort_pct).median().to_dict()}
    return res


def attempts(att):
    """Per calibration test: the second-best attempt as % of the best, how often the best attempt was an attempt with
    the cue (a line at the best value so far), the gain of all attempts over those without the cue, and the first and the
    last attempt as % of the best. Returns the numbers and, per test, each participant's second-best attempt."""
    res, second = {}, {}
    for measure, g in att.groupby('measure'):
        g = g.sort_values(['upload_id', 'attempt']).assign(cued=lambda d: d.cued.eq(True))
        g = g[g.groupby('upload_id').value.transform('size') > 1]
        if g.empty:
            continue
        best = g.loc[g.groupby('upload_id').value.idxmax()].set_index('upload_id')          # the first of equal attempts counts
        second[measure] = g.groupby('upload_id').value.apply(lambda v: 100 * v.nlargest(2).iloc[1] / v.max())
        of_best = 100 * g.value / g.upload_id.map(best.value)
        res[measure] = {'participants': len(best), 'attempts': int(g.attempt.max()), 'second_best_pct': summary(second[measure]),
                        'first_attempt_pct': summary(of_best[g.attempt == g.attempt.min()]),
                        'last_attempt_pct': summary(of_best[g.attempt == g.attempt.max()])}
        if g.cued.any() and not g.cued.all():
            res[measure].update(cued_attempts=sorted(g.attempt[g.cued].unique()), best_was_cued=best.cued.sum(),
                                gain_pct=summary(100 * (best.value / g[~g.cued].groupby('upload_id').value.max() - 1)))
    return res, second


def stars(p):
    return '' if p is None else '*' if p < .05 else 'n.s.'


def strips(a, values, tests, reference=None):
    """One column of points per modality (participants) with the mean as a bar and a number; marks for the tests."""
    top = max(v.max() for v in values.values()); span = (top - min(v.min() for v in values.values())) or 1
    for t, v in values.items():
        i = figures.TASKS.index(t)
        a.scatter(i + figures._jitter(len(v), 1 + i, .17), v, s=22, color=figures.COL[t], marker=figures.MARK[t], alpha=.55, lw=0, zorder=3)
        a.hlines(v.mean(), i - .3, i + .3, color=figures.INK, lw=1.8, zorder=4)
        a.text(i + .34, v.mean(), f'{v.mean():.0f}%', va='center', fontsize=9.5, color=figures.INK)
        if reference is not None:                                      # each modality against the reference
            p = tests[t]['p_against_reference']
            a.text(i, v.max() + .02 * span, stars(p), ha='center', va='bottom', color=figures.COL[t], fontsize=12 if (p or 1) < .05 else 8)
    if reference is not None:
        a.axhline(reference, color=figures.INK, lw=1, zorder=1); top += .09 * span
    p = tests.get('p_tap_vs_grip')
    if p is not None:                                                  # bracket: tapping against gripping
        c = figures.INK if p < .05 else figures.GREY; y = top + .05 * span
        a.plot([0, 0, 1, 1], [y - .015 * span, y, y, y - .015 * span], color=c, lw=1.1)
        a.text(.5, y + .01 * span, stars(p), ha='center', va='bottom', color=c, fontsize=12 if p < .05 else 8)
    a.set(xlim=(-.55, 1.75), ylim=(min(v.min() for v in values.values()) - .08 * span, top + .2 * span)); figures._task_ticks(a)


def figure(repeat, best, success, res):
    """Second-best calibration attempt, best trial against the calibrated value, successful trials per effort level."""
    panels = [p for p in ('repeat', 'best', 'success') if {'repeat': repeat, 'best': best, 'success': success}[p]]
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(1, len(panels), figsize=(3.4 * len(panels) + 1.2, 3.7), squeeze=False,
                               gridspec_kw={'wspace': .38, 'width_ratios': [1.35 if p == 'success' else 1 for p in panels]})
        for a, panel, letter in zip(ax[0], panels, 'ABC'):
            if panel == 'repeat':
                strips(a, repeat, res['second_best']); a.set(ylabel='Second-best attempt\n(% of best attempt)')
            elif panel == 'best':
                strips(a, best, res['best_trial'], reference=100); a.set(ylabel='Best trial\n(% of calibrated value)')
            else:
                for t, dx in zip(figures.TASKS, (1.2, -1.2)):
                    s = success[t]; m, ci = figures.mean_ci(s)
                    for j, level in enumerate(s.columns):
                        a.scatter(level + dx + figures._jitter(len(s), 1 + j, 1), s[level], s=12, color=figures.COL[t], alpha=.22, lw=0, zorder=2)
                    a.errorbar(m.index + dx, m, yerr=[ci.fillna(0), ((m + ci.fillna(0)).clip(upper=100) - m)], color=figures.COL[t], marker=figures.MARK[t],
                               lw=1.2, ms=5, mec='white', capsize=0, elinewidth=1.4, zorder=3, label=figures.NAME[t])
                a.set(xticks=list(success['tap'].columns.union(success['grip'].columns)), ylim=(50, 102), xlabel=figures.X_LEVEL, ylabel='Successful trials (%)')
                a.legend(loc='lower left', fontsize=9.5)
            a.set_title(letter)
    return fig


def m_sd(s, d=1, n=False):
    return f"{rp.num(s['mean'], d)} ({rp.num(s['sd'], d)})" + (f", n = {s['n']}" if n else '')


def run(ctx):
    trials, person = ctx.tables['trials'], ctx.person
    executed = trials[trials.success.notna()].assign(ok=lambda d: true(d.success))
    if executed.empty:
        return None
    # successful trials per effort level: per participant, then over participants
    success = {t: executed[executed.modality == t].groupby(['upload_id', 'selected_effort_pct']).ok.mean().unstack() * 100 for t in figures.TASKS}
    top = executed.selected_effort_pct.max()
    res = {'failed_trials': {t: {'failed': (~g.ok).sum(), 'trials': len(g)} for t, g in executed.groupby('modality')},
           'success_pct_by_level': {t: s.mean().to_dict() for t, s in success.items()},
           'success_highest_level': {'level': top, **{t: {'mean_over_participants': s[top].mean(),
                                                         'of_all_trials': 100 * executed.ok[(executed.modality == t) & (executed.selected_effort_pct == top)].mean()}
                                                     for t, s in success.items() if top in s}},
           'participant_values_below_50': sum((s < 50).sum().sum() for s in success.values())}
    f, h = res['failed_trials'], res['success_highest_level']
    html = rp.p('Failed trials: ' + ', '.join(f"{rp.NAME[t].lower()} {f[t]['failed']:,} of {f[t]['trials']:,}" for t in figures.TASKS if t in f)
                + f". Successful trials at the {top:g} % effort level, mean over participants: "
                + ', '.join(f"{rp.NAME[t].lower()} {rp.num(h[t]['mean_over_participants'], 1)} %" for t in figures.TASKS if t in h) + '.')

    best = best_trial(executed, person, ctx.tables.get('tap_trial_times'))
    att, repeat = ctx.tables.get('calibration_attempts'), {}
    if has(att, 'value'):
        res['attempts'], second = attempts(att)
        repeat = {t: second[m] for t, m in (('tap', 'tap_response_vigor_taps'), ('grip', 'mvc_force_units')) if m in second}
    rows = []
    if repeat:
        res['second_best'] = s = compare(repeat)
        rows.append(('Second-best calibration attempt (% of the best attempt)', *(m_sd(s[t], n=True) if t in s else '–' for t in figures.TASKS),
                     rp.p_text(s['p_tap_vs_grip']) if s.get('p_tap_vs_grip') is not None else '–', '–', '–'))
    if best:
        res['best_trial'] = s = compare(best, reference=100)
        p = lambda x: rp.p_text(x) if x is not None else '–'
        rows.append(('Best successful trial (% of the calibrated value)', *(m_sd(s[t], n=True) if t in s else '–' for t in figures.TASKS), p(s.get('p_tap_vs_grip')),
                     *(p(s[t]['p_against_reference']) if t in s else '–' for t in figures.TASKS)))
    if rows:
        html += rp.table(['One value per participant', 'Tapping, M (SD), participants', 'Gripping, M (SD), participants', 'Tapping against gripping', 'Tapping against 100 %', 'Gripping against 100 %'], rows)
        html += rp.note('Tests: Wilcoxon signed-rank. Second-best attempt: tapping test and quick maximum grip. Best trial, gripping: mean held force against the '
                        f'sustained grip force. Best trial, tapping: taps of a trial at effort levels from {LONG_TRIALS} % against the taps of the best calibration '
                        'attempt in the same time. Attempts and tap times come from the uploads; a participant whose calibration was taken over from another run has none.'
                        + ('' if 'tap' in best else ' Tapping is missing here: the data are tables, not uploads.'))
    html += '{fig:calibration_checks}' + rp.note(('Points are participants. Bars with numbers give the mean; brackets and marks give the tests of the table '
                                                  '(* p &lt; .05). ' if rows else '')
                                                 + 'Successful trials: small points are participants, large points the mean with 95% CI over participants; '
                                                 f"the axis starts at 50 %, {res['participant_values_below_50']} participant values below it are not shown.")

    above, text = trials_above(executed, person), []
    if above:
        res['trials_above_calibration'] = above
    if 'grip' in above:
        g = above['grip']
        text.append(f"Gripping: the mean held force was above the sustained grip force in {g['above_sustained']:,} of {g['trials']:,} executed trials"
                    + (f" and above the maximum grip force in {g['above_maximum']:,}." if 'above_maximum' in g else '.'))
    if 'tap' in above:
        t = above['tap']
        text.append(f"Tapping: the tapping rate of a trial (from the median time between two taps) was above the calibrated rate in {t['above_calibrated_rate']:,} of "
                    f"{t['trials']:,} executed trials; median of trial rate / calibrated rate = {rp.num(t['median_rate_ratio'])}.")
    if text:
        html += rp.p(' '.join(text))

    if res.get('attempts'):
        html += rp.h3('Calibration attempts') + rp.table(
            ['', 'Participants', 'Attempts', 'Best attempt was a cued attempt (participants)', 'Gain over the attempts without cue, % M (SD)', 'Largest gain, %',
             'First attempt, % of best, M (SD)', 'Last attempt, % of best, M (SD)'],
            [(TEST.get(m, m), a['participants'], a['attempts'], a.get('best_was_cued', '–'), m_sd(a['gain_pct']) if 'gain_pct' in a else '–',
              rp.num(a['gain_pct']['max'], 0) if 'gain_pct' in a else '–', m_sd(a['first_attempt_pct'], 0), m_sd(a['last_attempt_pct'], 0)) for m, a in res['attempts'].items()])
        html += rp.note('Value of an attempt: highest force (maximum grip force), highest mean force over the hold time (sustained grip force), taps (tap count). '
                        'Cued attempts showed a line at the best value so far. Gain: best of all attempts against the best attempt without cue.')
    return Section(res, {'calibration_checks': figure(repeat, best, success, res)}, html)
