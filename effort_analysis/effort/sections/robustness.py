"""Robustness of the cost ratio (gripping to tapping): choice consistency, baseline, modality order, other random effects,
participants at ceiling and, with --full, the largest random-effects structure and a bootstrap of participants (robustness.R)."""
import numpy as np

from .. import Section, data, report as rp
from .sample import true

TITLE = 'Cost ratio: robustness'
NEEDS = ('choice_model',)
CEILING = .95                  # at ceiling: the harder option chosen in at least this share of the core choices of a modality
BOOTSTRAP = 1000               # samples of the bootstrap of participants (only with --full)
LABEL = {'no_slopes': 'No participant slopes', 'all_correlated': 'All random effects correlated',
         'per_modality': 'Own slopes per modality, all random effects correlated',
         'tap_first': 'Participants who tapped first', 'grip_first': 'Participants who gripped first',
         'first_modality': 'First modality of each participant only', 'second_modality': 'Second modality of each participant only',
         'below_ceiling': 'Without participants at ceiling'}
GROUP = {'all': 'All participants', 'below_ceiling': 'Below the ceiling in both modalities', 'at_ceiling': 'At ceiling in a modality'}


def p_cell(p):
    return '–' if p is None else rp.p_text(p).replace('p ', '').replace('= ', '')


def pct(x, d=0):
    return '–' if x is None else rp.num(100 * x, d)


def baseline(ctx, main):
    """The baseline of the choice model as a probability, per participant, at a zero offer, and the check offers with equal rewards."""
    term = {f['term']: f for f in main['fixed']}
    expit = lambda x: 1 / (1 + np.exp(-x))
    own = ctx.csv('choice_person.csv')
    res = {'probability': {t: {k: expit(term[c][k]) for k in ('est', 'lo', 'hi')} for t, c in (('tap', 'T'), ('grip', 'G'))},
           'log_odds': {'tap': term['T']['est'], 'grip': term['G']['est']}, 'difference': main['difference']['baseline'],
           'lower_in_gripping': int((own.base_grip < own.base_tap).sum()), 'n': len(own),
           # the choice model extrapolated to no reward difference and no effort difference
           'zero_offer': {t: term[c]['est'] - ctx.centre['reward'] * term[f'R_{c.lower()}']['est'] - ctx.centre['effort'] / 10 * term[f'E_{c.lower()}']['est']
                          for t, c in (('tap', 'T'), ('grip', 'G'))}}
    trials = ctx.tables['trials']
    equal = trials[(trials.trial_kind == 'choice') & (trials.offer_category != 'core') & (trials.extra_reward == 0) & (trials.extra_effort_pct > 0)]
    if len(equal):                                                      # check offers: same reward, one option harder
        res['equal_rewards'] = {t: {'harder': int(true(d.hard_chosen).sum()), 'of': len(d)} for t, d in equal.groupby('modality')}
    return res


def run(ctx):
    main = ctx.results['choice_model']
    if not main['k']['valid']:
        return None                                                     # no cost of effort, so no ratio to check
    r = ctx.r('robustness.R', CEILING, BOOTSTRAP if ctx.full else 0, int(ctx.full))
    fits, s, base = r['fits'], r['slopes'], baseline(ctx, main)
    ratios = [{'label': LABEL[name], **{k: f['ratio'][k] for k in ('est', 'lo', 'hi', 'p')}, 'n': f['n_participants'], 'singular': f['singular']}
              for name, f in fits.items() if f['k']['valid']]
    boot = r.get('bootstrap')
    if boot:
        ratios.append({'label': f"Bootstrap of participants (median of {boot['ok']} samples)", 'est': boot['median'], 'lo': boot['lo'], 'hi': boot['hi'],
                       'p': None, 'n': main['n_participants']})
    res = {'ceiling': CEILING, 'slopes': s, 'mixed_answers': r['mixed'], 'baseline': base, 'fits': fits,
           'order_difference': r.get('order_difference'), 'ceiling_participants': r['ceiling_participants'], 'bootstrap': boot, 'ratios': ratios}

    # ---- choice consistency
    html = rp.h3('Choice consistency') + rp.p(
        'Noisier choices lower the reward slope and the effort slope of a modality by the same factor. Combined size of the two slopes (their '
        f"geometric mean), gripping to tapping: {rp.ci(s)}, {rp.p_html(s['p'])}. Reward slope in gripping relative to tapping: "
        f"{100 * (s['reward_ratio'] - 1):+.0f} %; effort slope: {100 * (s['effort_ratio'] - 1):+.0f} %.".replace('-', '−'))
    mixed = r['mixed']
    html += rp.table(['Offers with mixed answers', 'n', 'Tapping (%)', 'Gripping (%)', 'p'],
                     [(GROUP[g], mixed[g]['n'], pct(mixed[g]['tap']), pct(mixed[g]['grip']), p_cell(mixed[g]['p'])) for g in GROUP if mixed[g]['n']])
    html += rp.note(f"Each offer (a reward difference with an effort difference) was shown {rp.num(mixed['repetitions'], 0)} times per modality. An offer has "
                    f"mixed answers when the participant chose both options across the repetitions. At ceiling: harder option chosen in at least "
                    f"{pct(CEILING)} % of the core choices of a modality. p: Wilcoxon signed-rank test, gripping against tapping.")

    # ---- baseline
    pr, d = base['probability'], base['difference']
    text = (f"At the middle offer ({rp.num(ctx.centre['reward'], 0)} coins more for {rp.num(ctx.centre['effort'], 0)} points more), the choice model gives a "
            'probability of choosing the harder option of '
            + ' and '.join(f"{pct(pr[t]['est'])} % [{pct(pr[t]['lo'])}, {pct(pr[t]['hi'])}] in {rp.NAME[t].lower()}" for t in data.MODALITIES)
            + f" (log-odds {rp.num(base['log_odds']['tap'])} and {rp.num(base['log_odds']['grip'])}; difference {rp.ci(d)}, {rp.p_html(d['p'])}). "
            f"The baseline was lower in gripping for {base['lower_in_gripping']} of {base['n']} participants. Extrapolated to an offer with no reward "
            f"difference and no effort difference, the log-odds are {rp.num(base['zero_offer']['tap'])} in tapping and {rp.num(base['zero_offer']['grip'])} in gripping.")
    if base.get('equal_rewards'):
        text += ' In the check offers with equal rewards, the harder option was chosen in ' + ' and '.join(
            f"{e['harder']} of {e['of']} choices in {rp.NAME[t].lower()}" for t in data.MODALITIES if (e := base['equal_rewards'].get(t))) + '.'
    html += rp.h3('Baseline') + rp.p(text)

    # ---- the ratio in other models and subsamples
    start = lambda label, f: (label, f['n_participants'], rp.num(f['k']['tap']['est']), rp.num(f['k']['grip']['est']), rp.ci(f['ratio']), p_cell(f['ratio']['p']))
    rows = [(*start('Choice model', main), '', '')]
    for name, f in fits.items():
        t = f.get('test')
        rows.append((*start(LABEL[name], f),
                     f"χ²({t['df']}) = {rp.num(t['chisq'], 1)}, {rp.p_text(t['p'])}" if t else '',
                     ', '.join(w for w, on in (('singular fit', f['singular']), ('convergence warning', not f['converged'])) if on)))
    if boot:
        rows.append((f"Bootstrap of participants (median of {boot['ok']} samples)", main['n_participants'], '', '', rp.ci({'est': boot['median'], **boot}), '', '', ''))
    html += rp.h3('The ratio in other models and subsamples')
    html += rp.table(['', 'n', 'k tapping', 'k gripping', 'Ratio, gripping to tapping', 'p', 'Test against the choice model', ''], rows)
    html += rp.note('k: coins that outweigh 10 points of effort. The first rows change the random effects of the choice model (likelihood-ratio test against '
                    'the choice model). The other rows fit the choice model to a part of the data.'
                    + (' With one modality per participant the random effects are one baseline, one reward slope and one effort slope.' if 'first_modality' in fits else '')
                    + (f" {r['ceiling_participants']} participants were at ceiling in a modality." if 'below_ceiling' in fits else ''))
    od = r.get('order_difference')
    if od:
        html += rp.p(f"Ratio of the two modality orders (tapped first to gripped first), from the two separate fits: {rp.ci(od)}, {rp.p_html(od['p'])}.")
    if boot:
        html += rp.p(f"Bootstrap: participants were drawn with replacement and the choice model was fitted again ({boot['ok']} of {boot['samples']} samples "
                     f"gave a ratio). Median {rp.num(boot['median'])}, 2.5th to 97.5th percentile [{rp.num(boot['lo'])}, {rp.num(boot['hi'])}]; "
                     f"{rp.num(100 * boot['share_above_1'], 1)} % of the samples were above 1.")
    if not ctx.full:
        html += rp.note(f"With --full: the model with '{LABEL['per_modality'].lower()}', and a bootstrap of participants ({BOOTSTRAP} fits of the choice model).")
    html += rp.note('To see the ratio without particular participants (for example after doubts about a calibration), run the analysis again with '
                    '--exclude and their upload ids.')
    return Section(res, {}, html)
