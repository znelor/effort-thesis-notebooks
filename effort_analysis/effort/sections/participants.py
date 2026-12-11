"""Cost of effort per participant, and whether participant measures relate to it (participants.R)."""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .. import Section, data, figures, report as rp

TITLE = 'Participants'
NEEDS = ('choice_model', 'robustness')         # robustness.R leaves the model that the tests of the measures start from
CALIBRATION = ('mvc_force_units', 'sustained_grip_pct_mvc', 'tap_response_vigor_taps')
LABEL = {'mvc_force_units': 'Maximum grip force', 'sustained_grip_pct_mvc': 'Sustained grip (% of maximum force)',
         'tap_response_vigor_taps': 'Calibrated tap count', 'age': 'Age', 'sex': 'Sex', 'hand_span_cm': 'Hand span (cm)',
         'state_fatigue': 'Fatigue before the task', 'state_tired': 'Tired', 'state_slept_well': 'Slept well', 'state_happy': 'Happy',
         'state_finish_things_motivation': 'Motivation to finish things', 'state_friend_plans': 'Plans with friends',
         'state_starting_conversations': 'Starting conversations', 'state_effort_difficult': 'Effort feels difficult',
         'tapping_experience_level': 'Tapping experience', 'hand_use_level': 'Hand use in daily life',
         'modality_order': 'Modality order (gripping first = 1)'}
BODY = ('age', 'sex', 'hand_span_cm', 'mvc_force_units', 'sustained_grip_pct_mvc', 'tap_response_vigor_taps')      # the measures of the figure


def measures(ctx):
    """One column per participant measure: the calibration measures, every answer before the task that is a number or has two
    categories (coded 0 and 1), and the modality order. Returns the table (one row per participant) and the labels."""
    person = ctx.person.set_index('upload_id')
    q = ctx.tables['questionnaire']
    base = q[q.section == 'baseline'].pivot_table(index='upload_id', columns='item', values='value', aggfunc='first')
    m = pd.DataFrame({c: pd.to_numeric(person[c], errors='coerce') for c in CALIBRATION if c in person}, index=person.index)
    label = dict(LABEL)
    for item in base.columns:
        answers = base[item].dropna(); number = pd.to_numeric(answers, errors='coerce')
        if item.startswith('attention'):                                # an attention check is no participant measure
            continue
        if number.notna().all():
            m[item] = number
        elif answers.nunique() == 2:
            second = sorted(answers.unique())[1]
            m[item] = (answers == second).astype(float); label[item] = f"{LABEL.get(item, item.replace('_', ' ').capitalize())} ({second} = 1)"
    if person.task_order.nunique() == 2:
        m['modality_order'] = (person.task_order == 'grip_first').astype(float)
    m = m.loc[:, m.nunique() > 1]
    return m, {c: label.get(c, c.replace('_', ' ').capitalize()) for c in m}


def spearman(x, y):
    ok = x.notna() & y.notna()
    if ok.sum() < 4 or x[ok].nunique() < 2:
        return {'n': int(ok.sum()), 'rho': None, 'p': None}
    r = stats.spearmanr(x[ok], y[ok])
    return {'n': int(ok.sum()), 'rho': r.statistic, 'p': r.pvalue}


def cost_figure(k):
    """k of each participant in tapping against gripping, on logarithmic axes."""
    above = k.k_grip > k.k_tap
    low, high = k[['k_tap', 'k_grip']].min().min() / 1.6, k[['k_tap', 'k_grip']].max().max() * 1.6
    ticks = [t for t in 2.0 ** np.arange(-8, 12, 2) if low <= t <= high] or [t for t in 2.0 ** np.arange(-8, 12) if low <= t <= high]
    with plt.rc_context(figures.STYLE):
        fig, a = plt.subplots(figsize=(4.9, 4.7))
        a.plot([low, high], [low, high], color=figures.INK, lw=1)
        for sel, t in ((above, 'grip'), (~above, 'tap')):
            a.scatter(k.k_tap[sel], k.k_grip[sel], s=46, alpha=.8, color=figures.COL[t], edgecolor='white', zorder=3)
        a.set_xscale('log'); a.set_yscale('log')
        a.set(xlim=(low, high), ylim=(low, high), aspect='equal', xlabel='k in tapping (coins per 10 points)', ylabel='k in gripping (coins per 10 points)')
        a.set_xticks(ticks); a.set_yticks(ticks); a.set_xticklabels([f'{t:g}' for t in ticks]); a.set_yticklabels([f'{t:g}' for t in ticks]); a.minorticks_off()
        note = dict(transform=a.transAxes, fontweight='bold', fontsize=10)
        a.text(.04, .96, f'gripping costs more\n{above.sum()} of {len(k)}', ha='left', va='top', color=figures.COL['grip'], **note)
        a.text(.96, .04, f'tapping costs more\n{(~above).sum()} of {len(k)}', ha='right', va='bottom', color=figures.COL['tap'], **note)
    return fig


def measures_figure(m, label, k, rows):
    """One panel per body measure: the measure against k of each participant, per modality."""
    shown = [c for c in BODY if c in m]
    rho = {r['name']: r for r in rows}
    with plt.rc_context(figures.STYLE):
        cols = min(len(shown), 3); lines = -(-len(shown) // cols)
        fig, ax = plt.subplots(lines, cols, figsize=(3.1 * cols + .6, 3.5 * lines), sharey=True, squeeze=False)
        for a in ax.flat[len(shown):]:
            a.axis('off')
        for a, c in zip(ax.flat, shown):
            two = m[c].dropna().nunique() == 2                          # two groups: spread the points sideways
            for t, side in zip(data.MODALITIES, (-.12, .12)):
                y = k.loc[k[f'valid_{t}'], f'k_{t}']; x = m[c].reindex(y.index)
                x = x + side + np.random.default_rng(1).uniform(-.07, .07, len(x)) if two else x
                r = rho[c][t]['rho']
                a.scatter(x, y, s=20, color=figures.COL[t], marker=figures.MARK[t], alpha=.65, lw=0,
                          label=f"{figures.NAME[t]}, ρ = {'–' if r is None else rp.num(round(r, 2) + 0)}")
            a.set_yscale('log'); a.set_xlabel(textwrap.fill(label[c], 24), fontsize=10); a.legend(loc='upper left', fontsize=8, handletextpad=.1, borderpad=0)
            if two:
                a.set_xticks([0, 1]); a.set_xlim(-.6, 1.6)
            else:
                a.locator_params(axis='x', nbins=4)
        for a in ax[:, 0]:
            a.set_ylabel('k (coins per 10 points)')
        low, high = a.get_ylim(); a.set_ylim(low, high * (high / low) ** .22)                         # room for the legends
        ticks = [t for t in 4.0 ** np.arange(-6, 8) if low <= t <= high]
        a.set_yticks(ticks); a.set_yticklabels([f'{t:g}' for t in ticks]); a.minorticks_off()
        fig.tight_layout()
    return fig


def run(ctx):
    m, label = measures(ctx)
    m.rename_axis('id').to_csv(ctx.models / 'participant_measures.csv')
    r = ctx.r('participants.R', int(ctx.full and len(m.columns) > 0))
    k = ctx.csv('participants_k.csv').set_index('id')
    both = k[k.valid_tap & k.valid_grip]
    ratio = both.k_grip / both.k_tap; above = int((ratio > 1).sum())
    res = {'model': {x: r[x] for x in ('k', 'ratio', 'n_participants', 'singular', 'converged')}, 'n_valid': len(both), 'gripping_costs_more': above,
           'median_ratio': ratio.median() if len(both) else None, 'sign_test_p': stats.binomtest(above, len(both)).pvalue if len(both) else None,
           'ratios': []}
    html = rp.p('Cost of effort (k) per participant and modality, from a choice model in which the baseline, the reward slope and the effort slope vary '
                'per modality and participant (random effects without correlations). The k of a participant counts when the own reward slope is '
                f"positive and the own effort slope negative; this held in both modalities for {len(both)} of {len(k)} participants."
                + (f" Gripping cost more than tapping for {above} of them (median ratio {rp.num(res['median_ratio'])}, sign test {rp.p_html(res['sign_test_p'])})."
                   if len(both) else ''))
    html += rp.fit_note(r)
    figs = {}
    if len(both):
        figs['cost_per_person'] = cost_figure(both)
        html += '{fig:cost_per_person}' + rp.note('One point per participant. The values are estimates of the model and are drawn towards the group mean, so the '
                                                  'count is not independent of the ratio of the choice model. Both axes are logarithmic.')
    if r['k']['valid']:
        res['ratios'].append({'label': 'Own slopes per modality, random effects not correlated', **{x: r['ratio'][x] for x in ('est', 'lo', 'hi', 'p')},
                              'n': r['n_participants'], 'singular': r['singular']})
        html += rp.p(f"Ratio of the fixed effects of this model, gripping to tapping: {rp.ci(r['ratio'])}, {rp.p_html(r['ratio']['p'])}.")

    # ---- participant measures
    if len(m.columns):
        tested = {f['name']: f for f in r.get('measures', [])}
        rows = []
        for c in m:
            row = {'name': c, 'label': label[c], **{t: spearman(m[c], k.loc[k[f'valid_{t}'], f'k_{t}'].reindex(m.index)) for t in data.MODALITIES}}
            if c in tested:
                f = tested[c]
                row['in_choice_model'] = {'n': f['n_participants'], **f['test'], 'ratio': f['ratio'], 'singular': f['singular']}
                if f['k']['valid']:
                    res['ratios'].append({'label': f'Choice model with: {label[c]}', **{x: f['ratio'][x] for x in ('est', 'lo', 'hi', 'p')},
                                          'n': f['n_participants'], 'singular': f['singular']})
            rows.append(row)
        res['measures'] = rows
        cell = lambda s: '–' if s['rho'] is None else f"{rp.num(round(s['rho'], 2) + 0)} ({rp.p_text(s['p'])})"
        head = ['Measure', 'n', 'ρ with k in tapping', 'ρ with k in gripping']
        body = [[w['label'], w['tap']['n'], cell(w['tap']), cell(w['grip'])] for w in rows]
        if tested:
            head += ['Added to the choice model', 'Ratio with the measure']
            for line, w in zip(body, rows):
                t = w.get('in_choice_model')
                line += [f"χ²({t['df']}) = {rp.num(t['chisq'], 1)}, {rp.p_text(t['p'])}", rp.ci(t['ratio'])] if t else ['–', '–']
        html += rp.h3('Participant measures') + rp.table(head, body)
        text = ('ρ: Spearman correlation between the measure and the k of the participants (those with a k in the modality; n is the number in tapping). '
                'The p values are not corrected for the number of measures.')
        if tested:
            text += (' Added to the choice model: the choice model with all random effects correlated, plus the measure on the baseline and on the effort '
                     'slope of each modality (4 terms); likelihood-ratio test against the model without the measure. The ratio is the one at the mean of the measure.')
        else:
            text += ' With --full, each measure is also added to the choice model and tested (one model per measure).'
        html += rp.note(text)
        if any(c in m for c in BODY):
            figs['participant_measures'] = measures_figure(m, label, k, rows)
            html += '{fig:participant_measures}' + rp.note('One point per participant and modality: the measure against the k of the participant (logarithmic axis).')
    return Section(res, figs, html)
