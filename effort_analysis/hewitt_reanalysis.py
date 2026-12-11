"""Reanalysis of published data: is the cost of effort linear in the effort difference?

    python hewitt_reanalysis.py PATH/TO/HEWITT_DATA [--out FOLDER]

The data: Hewitt, S. R. C., Norbury, A., Huys, Q. J. M., & Hauser, T. U. (2025). Day-to-day fluctuations in motivation
drive effort-based decision-making. PNAS, 122(12), e2417964122 (doi 10.1073/pnas.2417964122). In a smartphone task
participants chose between two routes that differed in effort (button presses, in % of the calibrated maximum) and in
reward (coins), in up to eight sessions. The authors share the data on the Open Science Framework, project 3mhqb.
The download is one archive (3mhqb-osfstorage-archive.zip); the tables are in its folder anonymised-data.
Unpack the archive and name the folder. This script downloads nothing.

The folder (or a subfolder) must hold
    long_data_exclCatch_anon.csv     one row per choice, without catch trials and excluded sessions
    behavioural_data_CFA_anon.csv    the sessions of the participants the paper analyses (used for the list of participants)

Two logistic mixed models are fitted to the choices of these participants (effort/extras/hewitt.R):
    linear-cost model    reward difference and effort difference
    two-weights model    reward difference, effort level of the harder option, effort level of the easier option
Results: report.html, results.json, figures/ and models/ in a folder 'hewitt_results' next to the data (or in --out).
Takes about a minute.
"""
from pathlib import Path
import argparse
import html
import json
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from effort import DataError, figures, find_rscript, report as rp
from effort.extras.hewitt_prepare import prepare

EXTRAS = Path(__file__).resolve().parent / 'effort' / 'extras'
SOURCE = 'Hewitt, Norbury, Huys & Hauser (2025), PNAS 122(12), e2417964122; data: Open Science Framework, project 3mhqb'
TERMS = {'(Intercept)': 'Baseline', 'R': 'Reward slope (per coin)', 'E': 'Effort slope (per 10 points of effort difference)',
         'H': 'Harder option (per 10 points of its effort level)', 'L': 'Easier option (per 10 points of its effort level)'}
MODELS = {'linear_cost': ('Linear-cost model', figures.GREY, '--'), 'two_weights': ('Two-weights model', figures.COL['tap'], '-')}


def figure(fitted):
    """Share of harder-option choices by the effort level of the harder (A) and of the easier option (B): observed and fitted."""
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
        for a, col, letter, label in zip(ax, ('hard_effort_pct', 'easy_effort_pct'), 'AB', ('harder', 'easier')):
            g = fitted.groupby(col)[['hard', 'fit_linear_cost', 'fit_two_weights']].mean() * 100
            for key, (name, colour, style) in MODELS.items():
                a.plot(g.index, g[f'fit_{key}'], color=colour, ls=style, lw=2, label=name)
            a.plot(g.index, g.hard, 'o', color=figures.INK, ms=6, mec='white', label='Observed', zorder=3)
            a.set(title=letter, xlabel=f'Effort level of the {label} option (% of capacity)', xticks=list(g.index))
        ax[0].set_ylabel(figures.Y_CHOICE); ax[0].legend(loc='lower left')
        fig.tight_layout()
    return fig


def run(data_folder, out=None, rscript=None):
    data_folder = Path(data_folder).expanduser().resolve()
    out = Path(out).expanduser().resolve() if out else data_folder.parent / 'hewitt_results'
    trials = prepare(data_folder)
    models = out / 'models'; models.mkdir(parents=True, exist_ok=True); (out / 'figures').mkdir(exist_ok=True)
    d = trials[trials.paper_sample == 1]
    if d.empty:
        raise DataError('No participant of the trial table is in behavioural_data_CFA_anon.csv.')
    d.to_csv(models / 'hewitt_trials.csv', index=False)
    sample = {'participants': d.id.nunique(), 'sessions': d.session_id.nunique(), 'choices': len(d), 'harder_option_chosen': d.hard.mean(),
              'participants_left_out': trials.id.nunique() - d.id.nunique(),
              'effort_levels_harder_option': sorted(d.hard_effort_pct.unique()), 'effort_levels_easier_option': sorted(d.easy_effort_pct.unique())}
    print(f"{sample['participants']} participants, {sample['sessions']} sessions, {sample['choices']} choices. Fitting two models ...", flush=True)

    done = subprocess.run([find_rscript(rscript), str(EXTRAS.parent / 'common.R'), str(EXTRAS / 'hewitt.R'), str(models)], capture_output=True, text=True)
    if done.returncode != 0:
        raise DataError('hewitt.R failed. Message of R:\n' + done.stderr.strip()[-2500:])
    m = json.loads((models / 'hewitt.json').read_text(encoding='utf-8'))
    share, test = m['easy_share_of_hard'], m['comparison']
    fig = figure(pd.read_csv(models / 'hewitt_fitted.csv'))
    fig.savefig(out / 'figures' / 'hewitt_models.png', dpi=200, bbox_inches='tight'); fig.savefig(out / 'figures' / 'hewitt_models.pdf', bbox_inches='tight')

    levels = lambda v: ', '.join(f'{x:g}' for x in v)
    body = rp.p(f"{sample['participants']} participants, {sample['sessions']} sessions, {sample['choices']} choices; the harder option was chosen in "
                f"{rp.num(100 * sample['harder_option_chosen'], 1)}% of the choices. {sample['participants_left_out']} participants of the trial table "
                'are not in the list of the paper and were left out. Effort levels of the harder option: '
                f"{levels(sample['effort_levels_harder_option'])}% of capacity; of the easier option: {levels(sample['effort_levels_easier_option'])}%.")
    body += rp.note('Two logistic mixed models of the choices (harder option chosen or not). Both have an own baseline, an own reward slope and an own slope of the '
                    'effort difference per participant, and an own baseline per session. Reward difference in coins, effort in steps of 10 points; all predictors are '
                    'centred at their mean. Estimates are log-odds.')
    for key, (name, _, _) in MODELS.items():
        body += rp.h3(name) + rp.model_table(m[key], TERMS, 3) + rp.fit_note(m[key])
    body += rp.h3('Comparison')
    body += rp.p(f"<b>The weight of the easier option is {rp.num(100 * share['est'], 1)}% [{rp.num(100 * share['lo'], 1)}, {rp.num(100 * share['hi'], 1)}] "
                 "of the weight of the harder option</b> (two-weights model, 95% CI by the delta method). In the linear-cost model the two weights are equal. "
                 f"<b>Two-weights model against the linear-cost model: χ²({test['df']}) = {rp.num(test['chisq'])}</b>, {rp.p_html(test['p'])}; "
                 f"AIC difference {rp.num(test['delta_AIC'])} (negative: the two-weights model fits better).")
    body += rp.figure(out / 'figures', 'hewitt_models') + rp.note('Points: observed share of harder-option choices at each effort level. Lines: mean fitted probability of the two models in the same choices.')

    results = {'data_folder': str(data_folder), 'source': SOURCE, 'sample': sample, **m}
    (out / 'results.json').write_text(json.dumps(results, indent=1, default=float), encoding='utf-8')
    page = (f"<!DOCTYPE html><html lang='en'><meta charset='utf-8'><title>Reanalysis of published data</title><style>{rp.CSS}</style>"
            '<h1>Reanalysis of published data: linear cost or two weights</h1>'
            + rp.note(f'Data: {html.escape(SOURCE)}. Read from {html.escape(str(data_folder))}. All numbers are in results.json, the figure in figures/, the fitted choices in models/.') + body + '</html>')
    (out / 'report.html').write_text(page, encoding='utf-8')
    print(f"Done. Open {out / 'report.html'}")
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', help='folder with the published tables (the unpacked archive)')
    p.add_argument('--out', help="output folder (default: 'hewitt_results' next to the data folder)")
    p.add_argument('--rscript', help='path to Rscript, if R is not found by itself')
    a = p.parse_args()
    try:
        run(a.data, out=a.out, rscript=a.rscript)
    except DataError as e:
        sys.exit(f'Stopped: {e}')
