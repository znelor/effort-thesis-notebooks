"""The library behind the result notebooks in this folder. Every notebook starts with  `from thesis_lib import *`.

It does four things:
  1. Paths, colours, axis labels and plot style (the same as 2_analysis/figures/common.py).
  2. Loads the data tables and the saved model output:   trials(), core(), person(), results(), output('name.json'), ...
  3. Knows which script wrote which output (SCRIPTS) and can run it again:   refit('results_v5_shape.R')
     A refit never overwrites the saved output. It runs in a copy (8_notebooks/_refit/) and the fresh output is read
     with output(name, fresh=True) or compared with compare(name).
  4. Small helpers for the notebooks:  check(rows) puts a value from the thesis next to the computed value;
     show_script(name) prints the source of a script.

The thesis reports the saved output (2_analysis/model_output). The notebooks read it by default, so their numbers are
the numbers of the thesis; a refit on this machine can differ in the third decimal.
"""
from functools import lru_cache
from pathlib import Path
import json
import math
import shutil
import subprocess
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '1_data/analysis_tables'                # tables every analysis reads
MODELS = ROOT / '2_analysis/models'                   # the scripts (R and Python)
OUT = ROOT / '2_analysis/model_output'                # saved model output: the values the thesis reports
RESULTS_JSON = OUT / 'results.json'                   # main analysis, values of record
REFIT = Path(__file__).resolve().parent / '_refit'    # sandbox for refits; a copy of the project layout

# ---------------------------------------------------------------- style (same as 2_analysis/figures/common.py)
TASKS = ('tap', 'grip')
COL = {'tap': '#1D4ED8', 'grip': '#C2410C'}
NAME = {'tap': 'Tapping', 'grip': 'Gripping'}
MARK = {'tap': 'o', 'grip': 's'}
INK, GREY, GREEN, BAND = '#0F172A', '#64748B', '#047857', '#F1F5F9'
CURVED = '#7C3AED'
TIME, INTENSITY = '#0F766E', '#B45309'
ORDER_NAME = {'tap_first': 'Tap first', 'grip_first': 'Grip first'}

Y_CHOICE = 'Harder option chosen (%)'
X_LEVEL = 'Effort level (% of capacity)'
X_EXTRA_EFFORT = 'Additional effort (points)'
Y_RATING = 'Effort rating (1 to 100)'
Y_FATIGUE = 'Fatigue (z within participant)'
K_UNIT = 'coins per 10 points'
Y_FIT = 'Fit gain over the linear-cost model'

plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True,
                     'grid.alpha': .18, 'legend.frameon': False, 'savefig.dpi': 300, 'pdf.fonttype': 42,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'figure.dpi': 110})

# ---------------------------------------------------------------- which script wrote which output
# script (in 2_analysis/models) -> the files it writes to 2_analysis/model_output, and how long a run takes.
# 'here': False means the script reads files that are not in this folder (they are in the main project), so refit() refuses it.
SCRIPTS = {
    'upstream/analysis.R':             dict(writes=['results.json', 'table1_calibration.csv', 'model_output.txt'], minutes='several', note='rating model, choice model, fatigue model and the robustness models; needs lmerTest, emmeans, ggplot2, patchwork. Also writes its own plots into the output folder.'),
    'upstream/cost_model_ladder.R':    dict(writes=['cost_model_ladder.json', 'cost_model_ladder_predictions.csv'], minutes='15 to 30'),
    'upstream/effort_metrics_checks.R': dict(writes=['effort_metrics_checks.json'], minutes='several'),
    'results_v5_models.R':             dict(writes=['results_v5_models.json', 'results_v5_fatigue_thirds.csv'], minutes='several'),
    'results_v5_shape.R':              dict(writes=['results_v5_shape.json'], minutes='several'),
    'results_v5_shape_power.R':        dict(writes=['results_v5_shape_power.json'], minutes='several'),
    'results_v5_shape_task.R':         dict(writes=['results_v5_shape_task.json'], minutes='1 to 3'),
    'results_v5_shape_person.R':       dict(writes=['results_v5_shape_person.csv', 'results_v5_shape_person_fixed.json'], minutes='1 to 3'),
    'results_v5_m1_person.R':          dict(writes=['m1_person_effects.csv', 'm1_margin_in_coins.csv'], minutes='1'),
    'person_k_per_task.R':             dict(writes=['person_k_per_task.csv'], minutes='1 to 3'),
    'time_intensity_prices.R':         dict(writes=['time_intensity_prices.json'], minutes='1 to 3'),
    'hl_combined_cost.R':              dict(writes=['hl_combined_cost.json'], minutes='1'),
    'choice_consistency.R':            dict(writes=['choice_consistency.json'], minutes='1'),
    'comment_checks.R':                dict(writes=['comment_checks.json'], minutes='several'),
    'role_check_simulation.R':         dict(writes=['role_check_simulation.json'], minutes='6 on 10 cores'),
    'choice_response_times.py':        dict(writes=['choice_response_times.json'], minutes='under 1'),
    'results_v5_extras.py':            dict(writes=['results_v5_extras.json'], minutes='under 1', in_place=True),
    'results_v5_shape_person_measures.py': dict(writes=['results_v5_shape_person_measures.json'], minutes='under 1', in_place=True),
    'reference_population.py':         dict(writes=['nhanes_grip_18_40.csv', 'reference_population.json'], minutes='under 1', in_place=True),
    'methods_facts.py':                dict(writes=['methods_facts.json'], minutes='under 1'),
    'upstream/hewitt_models.R':        dict(writes=[], here=False, note='reads data/hewitt_2025/ of the main project'),
}
# Outputs whose script is not in this folder. They were written in the main project (see README.md, "This folder is a copy").
NO_SCRIPT_HERE = ['fatigue_checks.json', 'fatigue_normalized.json', 'fatigue_choice_overview.json', 'fatigue_reward_check.json',
                  'fatigue_with_baseline.json', 'm1_contrasts.json', 'm1_calibration_exclusion.json', 'task_block_split.json',
                  'outline_results.json', 'time_under_load.json', 'time_under_load_levels.csv', 'tap_trial_times.csv',
                  'calibration_attempts.csv', 'hard_easy_refinement.json', 'sample_vs_population.json']


def written_by(name):
    """The script that writes an output file, or None if that script is not in this folder."""
    return next((s for s, d in SCRIPTS.items() if name in d['writes']), None)


# ---------------------------------------------------------------- run a script again (R or Python)
def _sandbox():
    """Build 8_notebooks/_refit/: the data and the scripts as links, the model output as a copy that a script may overwrite."""
    for rel in ('1_data', '2_analysis/models'):
        link = REFIT / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(ROOT / rel, target_is_directory=True)
    box = REFIT / '2_analysis/model_output'
    box.mkdir(parents=True, exist_ok=True)
    for f in OUT.iterdir():                                   # inputs that some scripts read (for example the power exponent)
        if f.is_file() and not (box / f.name).exists():
            shutil.copy2(f, box / f.name)
    return box


def refit(script, *args, quiet=False):
    """Run one script of 2_analysis/models again and return the folder with its fresh output.

    refit('results_v5_shape.R')        R scripts run with Rscript, Python scripts with python3.
    The script runs inside 8_notebooks/_refit/, so the saved output of the thesis stays as it is.
    Read the fresh output with output(name, fresh=True); compare it with the saved one with compare(name)."""
    info = SCRIPTS.get(script)
    if info is None:
        raise KeyError(f'{script} is not in SCRIPTS. Known scripts: {", ".join(SCRIPTS)}')
    if info.get('here') is False:
        raise RuntimeError(f'{script} cannot run in this folder: {info.get("note", "its input data are in the main project")}.')
    box = _sandbox()
    src = (ROOT / '2_analysis/models' / script).read_text()
    if script.endswith('.py') and info.get('in_place'):       # these scripts find the project from their own location
        run_file = REFIT / '2_analysis' / '_run' / Path(script).name      # same depth as models/, so parents[2] is the sandbox
        run_file.parent.mkdir(parents=True, exist_ok=True)
        run_file.write_text(src)
    else:
        run_file = ROOT / '2_analysis/models' / script
    cmd = (['Rscript'] if script.endswith('.R') else ['python3']) + [str(run_file), *map(str, args)]
    if not quiet:
        print(f'running {script} (about {info["minutes"]} min) in {REFIT.relative_to(ROOT)}/ ...')
    start = time.time()
    done = subprocess.run(cmd, cwd=REFIT, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f'{script} failed:\n{done.stderr[-3000:]}')
    if not quiet:
        print(f'done in {time.time() - start:.0f} s. Fresh output: {", ".join(info["writes"])}')
    output.cache_clear()
    return box


def have_r(packages=('lme4', 'dplyr', 'jsonlite')):
    """Is R installed with the packages the model scripts need? Returns the missing packages (empty list = ready)."""
    if shutil.which('Rscript') is None:
        return ['Rscript']
    code = 'cat(Filter(function(p) !requireNamespace(p, quietly = TRUE), c(%s)))' % ', '.join(f'"{p}"' for p in packages)
    return subprocess.run(['Rscript', '-e', code], capture_output=True, text=True).stdout.split()


def show_script(script, lines=None):
    """Show the source of a script of 2_analysis/models in the notebook (lines=(first, last) for a part of it)."""
    from IPython.display import Code, display
    text = (MODELS / script).read_text().splitlines()
    if lines:
        text = text[lines[0] - 1:lines[1]]
    display(Code('\n'.join(text), language='r' if script.endswith('.R') else 'python'))


# ---------------------------------------------------------------- read output
@lru_cache(maxsize=None)
def output(name, fresh=False):
    """One file of the model output: a dict for .json, a DataFrame for .csv. fresh=True reads the output of the last refit."""
    path = (REFIT / '2_analysis/model_output' if fresh else OUT) / name
    if fresh and not path.exists():
        raise FileNotFoundError(f'no fresh {name}; run refit({written_by(name)!r}) first')
    return json.loads(path.read_text()) if name.endswith('.json') else pd.read_csv(path)


read_json = output          # name used by the figure code


def _leaves(o, path=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, f'{path}.{k}' if path else str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaves(v, f'{path}[{i}]')
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path, float(o)


def compare(name, show=8):
    """Saved output against the output of the last refit: how many numbers there are and the largest differences."""
    old, new = output(name), output(name, fresh=True)
    if not name.endswith('.json'):
        num = old.select_dtypes('number').columns
        diff = (new[num] - old[num]).abs().max().sort_values(ascending=False)
        return diff.head(show).rename('largest absolute difference').to_frame()
    a, b = dict(_leaves(old)), dict(_leaves(new))
    rows = sorted(((abs(a[k] - b[k]), k, a[k], b[k]) for k in a if k in b and not (math.isnan(a[k]) and math.isnan(b[k]))), reverse=True)
    print(f'{name}: {len(rows)} numbers in both, {sum(r[0] > 5e-4 for r in rows)} differ by more than 0.0005')
    return pd.DataFrame([(k, x, y, d) for d, k, x, y in rows[:show]], columns=['value', 'saved', 'refit', 'difference'])


def terms(rows, key='term'):
    """A list of coefficient rows from a JSON file as a table indexed by the term."""
    return pd.DataFrame(rows).set_index(key)


def ratio_row(r):
    """The 11 numbers of a cost-ratio vector of results.json as a labelled Series."""
    names = ['k_tap', 'k_tap_lo', 'k_tap_hi', 'k_grip', 'k_grip_lo', 'k_grip_hi', 'ratio', 'ratio_lo', 'ratio_hi', 'z', 'p']
    return pd.Series(r, index=names)


# ---------------------------------------------------------------- thesis value next to computed value
def _decimals(text):
    text = str(text).replace('−', '-').replace('%', '').replace('+', '').strip()
    return float(text), (len(text.split('.')[1]) if '.' in text else 0)


def check(rows):
    """rows: (what, value as printed in the thesis, computed value). Returns a table with both; 'same' is True when the
    printed value is the computed value rounded to the printed decimals. A computed value that lies exactly between two
    printed values (6.05 for a printed 6.0) counts as the same and is shown with one more decimal."""
    table = []
    for what, printed, value in rows:
        target, d = _decimals(printed)
        value = float(value)
        same = abs(value - target) <= .5 * 10 ** -d + 1e-9
        shown = f'{value:.{d}f}'
        if same and float(shown) != target:
            shown = f'{value:.{d + 1}f}'
        table.append((what, printed, shown, same))
    df = pd.DataFrame(table, columns=['', 'thesis', 'computed', 'same']).set_index('')
    if not df.same.all():
        print(f'{(~df.same).sum()} of {len(df)} values differ from the thesis')
    return df


# ---------------------------------------------------------------- data, read once
@lru_cache
def results():
    """results.json: the main analysis (rating model, choice model, fatigue model and robustness models). Values of record."""
    return json.loads(RESULTS_JSON.read_text())


@lru_cache
def trials():
    return pd.read_csv(DATA / 'trials.csv', low_memory=False)


@lru_cache
def person():
    return pd.read_csv(DATA / 'person.csv')


@lru_cache
def core():
    """The 3,720 core choices, with hard = 1 if the harder option was chosen."""
    t = trials()
    c = t[(t.trial_kind == 'choice') & (t.offer_category == 'core')].copy()
    c['hard'] = c.hard_chosen.astype(str).str.lower().eq('true').astype(int)
    return c


@lru_cache
def ratings():
    """Effort ratings of the familiarisation: one mean per participant, task and level (rows = participants)."""
    t = trials()
    fam = t[(t.trial_kind == 'familiarization') & t.subjective_effort_rating.notna()]
    return fam.groupby(['upload_id', 'modality', 'selected_effort_pct']).subjective_effort_rating.mean()


@lru_cache
def fatigue():
    """All 23 fatigue ratings per participant with z (within participant), pos (1 to 11 within a task) and task order."""
    d = pd.read_csv(DATA / 'fatigue_with_baseline.csv').sort_values(['upload_id', 'rating_no'])
    d['z'] = d.groupby('upload_id').fatigue.transform(lambda s: (s - s.mean()) / s.std())
    d['pos'] = d[d.modality.isin(TASKS)].groupby(['upload_id', 'modality']).cumcount() + 1
    return d.merge(person()[['upload_id', 'task_order']], on='upload_id')


@lru_cache
def predictions():
    """Every core choice with the fitted probability of each cost model (upstream/cost_model_ladder.R)."""
    return pd.read_csv(OUT / 'cost_model_ladder_predictions.csv')


@lru_cache
def shape():
    return output('results_v5_shape.json')


@lru_cache
def models():
    """Model overview (results_v5_models.R). Where the thesis reports a value of record from another script,
    that value replaces the local refit, so that every figure shows the same number as the text."""
    J = json.loads((OUT / 'results_v5_models.json').read_text()); M = J['models']
    r = results()['M1']['ratio']                                     # choice model: 1.55 [1.09, 2.21]
    M['m1']['ratio'].update({'k_tap': r[0], 'k_grip': r[3], 'ratio': r[6], 'lo': r[7], 'hi': r[8], 'p': r[10]})
    r = results()['R1']['ratio']                                     # felt effort
    M['felt']['ratio'].update({'ratio': r[6], 'lo': r[7], 'hi': r[8], 'p': r[10]})
    r = output('effort_metrics_checks.json')['B_without_ge95']['ratio']          # without ceiling choosers
    M['no_ceiling']['ratio'].update({k: r[k] for k in ('ratio', 'lo', 'hi', 'p')})
    r = output('hl_combined_cost.json')['moves']['combined']         # two weights, gap widened on both sides
    M['two']['ratio'].update({k: r[k] for k in ('ratio', 'lo', 'hi', 'p')})
    return J


# ---------------------------------------------------------------- small helpers for the figures
def p_text(p):
    return 'p < .001' if p < .001 else f'p = {p:.3f}'.replace('0.', '.')


def ratio_text(r, d=2):
    return f"{r['ratio']:.{d}f} [{r['lo']:.{d}f}, {r['hi']:.{d}f}]"


def mean_ci(wide):
    """Mean and half-width of the 95% CI over participants (rows) for every column."""
    n = wide.count()
    return wide.mean(), stats.t.ppf(.975, n - 1) * wide.std(ddof=1) / np.sqrt(n)


def stars(p):
    """Significance mark, as in every figure: one star for p < .05, otherwise n.s. (no further levels)."""
    return '*' if p < .05 else 'n.s.'


def t_test(x, y=0.0):
    """Paired t test of x against y over participants (y = 0: one-sample test of x).
    Returns what the text reports: mean difference with 95% CI, t, df, p and Cohen's d (mean / SD of the differences)."""
    d = np.asarray(x, float) - np.asarray(y, float); n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    t = d.mean() / se; half = stats.t.ppf(.975, n - 1) * se
    return {'mean': d.mean(), 'lo': d.mean() - half, 'hi': d.mean() + half, 't': t, 'df': n - 1,
            'p': 2 * stats.t.sf(abs(t), n - 1), 'd': d.mean() / d.std(ddof=1)}


def holm(p):
    """Holm-corrected p values, in the order given."""
    p = np.asarray(p, float); order = np.argsort(p); out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return out


def task_ticks(a, order=TASKS):
    """Tapping and gripping as bold, coloured tick labels at x = 0 and 1."""
    a.set_xticks([0, 1]); a.set_xticklabels([NAME[t] for t in order], fontweight='bold')
    for lab, t in zip(a.get_xticklabels(), order):
        lab.set_color(COL[t])
    a.grid(axis='x', visible=False)


def shared_xlabel(fig, ax, text, drop=.31):
    """One x label for panels that share the axis, centred under them. drop: distance below the axes in inches."""
    boxes = [a.get_position() for a in ax]
    x = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2
    y = min(b.y0 for b in boxes) - drop / fig.get_figheight()
    return fig.text(x, y, text, ha='center', va='top', fontsize=plt.rcParams['font.size'])


def bracket(a, x0, x1, y, h, text, sig=True, **kw):
    """A bracket from x0 to x1 at height y with a label above it; grey if not significant."""
    c = INK if sig else GREY
    a.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color=c, lw=1.1)
    a.text((x0 + x1) / 2, y + h * .6, text, ha='center', va='bottom', color=c, fontweight='bold' if sig else 'normal', **kw)


__all__ = [n for n in dir() if not n.startswith('_')]
