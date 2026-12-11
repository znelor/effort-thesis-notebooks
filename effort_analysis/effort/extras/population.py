"""The sample against a reference population: age, sex and grip strength (the command is population_comparison.py).

run(data_folder, references)      compares the participants with each reference file and writes the report
nhanes_reference(...)             builds the grip-strength reference file of the thesis from the public NHANES files
eurostat_reference(...)           builds an age and sex reference file from a Eurostat population table

A reference file is a CSV with one row per person of the reference population, or one row per group of people:
    sex       female or male
    age       years
    grip_kg   maximum grip strength in kg
    weight    number of people the row stands for (leave the column out if every row is one person)
Every column is optional; what a file does not hold is not compared.
"""
from pathlib import Path
import html
import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .. import DataError, data, figures, plain, report as rp

SEX = {'female': 'Women', 'male': 'Men'}
CODES = {'f': 'female', 'w': 'female', 'woman': 'female', 'women': 'female', 'm': 'male', 'man': 'male', 'men': 'male'}
SAMPLE = '#475569'


# ---------------------------------------------------------------- build a reference file from public files
def nhanes_reference(grip_files, demo_files, ages=(18, 40)):
    """Grip strength of the adults in the US National Health and Nutrition Examination Survey (NHANES), as in the thesis:
    best of the six grip trials (three per hand) of everyone aged 18 to 40, cycles 2011-2012 and 2013-2014.
    grip_files: MGX_G.xpt, MGX_H.xpt; demo_files: DEMO_G.xpt, DEMO_H.xpt, saved by hand from
    https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/ and .../2013/DataFiles/ .
    Returns a table with sex, age and grip_kg; save it with .to_csv(file, index=False)."""
    trials = [f'MGXH{hand}T{k}' for hand in (1, 2) for k in (1, 2, 3)]
    grip = pd.concat(pd.read_sas(f, format='xport') for f in grip_files)
    demo = pd.concat(pd.read_sas(f, format='xport') for f in demo_files)[['SEQN', 'RIAGENDR', 'RIDAGEYR']]
    d = grip.merge(demo, on='SEQN')
    d = d[d.RIDAGEYR.between(*ages)]
    d = d.assign(grip_kg=d[trials].max(axis=1))                        # best of the trials a person has (up to six)
    d = d[d.grip_kg.notna()]
    return pd.DataFrame({'sex': d.RIAGENDR.map({1.0: 'male', 2.0: 'female'}), 'age': d.RIDAGEYR.astype(int), 'grip_kg': d.grip_kg})


def eurostat_reference(file, min_age=18):
    """The population of a country by age and sex from the Eurostat table demo_pjan, saved as JSON for one country and one
    year. The thesis used Germany on 1 January 2024:
    https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/demo_pjan?format=JSON&geo=DE&time=2024&sex=F&sex=M&lang=en
    Returns a table with age, sex and weight (number of people); the open group "100 years and older" has age 100."""
    j = json.loads(Path(file).read_text(encoding='utf-8'))
    ids, size = j['id'], j['size']
    stride = np.cumprod([1] + size[::-1][:-1])[::-1]                   # JSON-stat: the place of a value follows from the places in each dimension
    place = {k: j['dimension'][k]['category']['index'] for k in ids}
    rows = []
    for code in place['age']:
        age = 100 if code == 'Y_OPEN' else int(code[1:]) if code.startswith('Y') and code[1:].isdigit() else None
        if age is None or age < min_age:
            continue
        for s, sex in (('F', 'female'), ('M', 'male')):
            at = {'age': code, 'sex': s}                               # the other dimensions have one category, at place 0
            i = str(int(sum(place[k][at[k]] * step for k, step in zip(ids, stride) if k in at)))
            rows.append({'age': age, 'sex': sex, 'weight': j['value'].get(i)})
    return pd.DataFrame(rows).dropna().sort_values(['age', 'sex']).reset_index(drop=True)


# ---------------------------------------------------------------- describe a table of people
def read_reference(file):
    file = Path(file).expanduser()
    if not file.is_file():
        raise DataError(f'The reference file {file} was not found.')
    ref = pd.read_csv(file)
    ref.columns = [c.strip().lower() for c in ref.columns]
    if not {'age', 'sex', 'grip_kg'} & set(ref.columns):
        raise DataError(f'{file} has none of the columns age, sex, grip_kg.')
    return people(ref.get('age'), ref.get('sex'), ref.get('grip_kg'), ref.get('weight'), len(ref))


def people(age, sex, grip, weight, n):
    """One table with the columns age, sex (female, male or missing), grip and weight; a quantity that is not there is all missing."""
    col = lambda x: pd.to_numeric(pd.Series(x).reset_index(drop=True), errors='coerce') if x is not None else pd.Series(np.nan, index=range(n))
    sex = pd.Series(sex).reset_index(drop=True).astype(str).str.strip().str.lower().replace(CODES) if sex is not None else pd.Series(np.nan, index=range(n))
    return pd.DataFrame({'age': col(age), 'sex': sex.where(sex.isin(list(SEX))), 'grip': col(grip), 'weight': col(weight).fillna(0) if weight is not None else 1.0})


def _mean_sd(x, w):
    m = np.average(x, weights=w)
    return m, np.sqrt(np.sum(w * (x - m) ** 2) / (w.sum() - 1)) if w.sum() > 1 else np.nan


def _median(x, w):
    if w.nunique() == 1:
        return float(np.median(x))
    x, w = x.sort_values(), w[x.sort_values().index]
    return float(x[(w.cumsum() >= w.sum() / 2).to_numpy()].iloc[0])     # the first value with half of the people at or below it


def describe(t):
    """Age, share of women and grip strength of a table of people (see people); the weights count as numbers of people."""
    out = {}
    a = t[t.age.notna()]
    if len(a):
        m, sd = _mean_sd(a.age, a.weight)
        out['age'] = {'n': a.weight.sum(), 'median': _median(a.age, a.weight), 'mean': m, 'sd': sd, 'min': a.age.min(), 'max': a.age.max()}
    s = t[t.sex.notna()].groupby('sex').weight.sum().reindex(list(SEX), fill_value=0)
    if s.sum():
        out['sex'] = {'women': s['female'], 'men': s['male'], 'women_share': s['female'] / s.sum()}
    g = t[t.grip.notna() & t.sex.notna()]
    if len(g):
        by = {sex: dict(zip(('mean', 'sd'), _mean_sd(x.grip, x.weight)), n=x.weight.sum()) for sex, x in g.groupby('sex')}
        out['grip'] = {k: {sex: v[k] for sex, v in by.items()} for k in ('n', 'mean', 'sd')}
        out['grip']['cv'] = {sex: v['sd'] / v['mean'] for sex, v in by.items()}
        if len(by) == 2:
            out['grip']['ratio_men_women'] = by['male']['mean'] / by['female']['mean']
    return out


# ---------------------------------------------------------------- figure and report
def _age_groups(low, high):
    """Groups of five years from the lowest age on; everyone of 80 or older is one group."""
    low, top = int(low), min(int(high) + 1, 80)
    edges = [low, *range(5 * (low // 5 + 1), top, 5), top] if low < top else [low]
    labels = [f'{a}-{b - 1}' if b - 1 > a else f'{a}' for a, b in zip(edges, edges[1:])]
    if high >= 80:
        edges.append(np.inf); labels.append('80+')
    return edges, labels


def _share(t, edges, labels):
    t = t[t.age.notna()]
    return 100 * t.weight.groupby(pd.cut(t.age, edges, right=False, labels=labels), observed=False).sum() / t.weight.sum()


def figure(sample, ref, kg):
    """One panel per quantity that the sample and the reference both have. Filled: the sample; dashed: the reference."""
    s, r = describe(sample), describe(ref)
    panels = [k for k in ('age', 'sex', 'grip') if k in s and k in r and (k != 'grip' or ('ratio_men_women' in s[k] and 'ratio_men_women' in r[k]))]
    if not panels:
        return None
    width = {'age': 1.3, 'sex': .7, 'grip': 1.3}
    with plt.rc_context(figures.STYLE):
        fig, ax = plt.subplots(1, len(panels), figsize=(3.6 * sum(width[k] for k in panels) + .6, 3.7), gridspec_kw={'width_ratios': [width[k] for k in panels]}, squeeze=False)
        for a, k, letter in zip(ax[0], panels, 'ABC'):
            a.set_title(letter)
            if k == 'age':
                edges, labels = _age_groups(min(s['age']['min'], r['age']['min']), max(s['age']['max'], r['age']['max']))
                x = np.arange(len(labels))
                a.bar(x, _share(sample, edges, labels), .8, color=SAMPLE)
                a.bar(x, _share(ref, edges, labels), .8, facecolor='none', edgecolor=figures.INK, ls='--', lw=1)
                a.set(xticks=x, xlabel='Age (years)', ylabel='Share (%)'); a.set_xticklabels(labels, rotation=60, ha='right', fontsize=8.5)
                a.grid(axis='x', visible=False)
            elif k == 'sex':
                pair = (100 * s['sex']['women_share'], 100 * r['sex']['women_share'])
                a.bar(0, pair[0], .6, color=SAMPLE); a.bar(1, pair[1], .6, facecolor='white', edgecolor=figures.INK, ls='--', lw=1.2)
                for x, v in enumerate(pair):
                    a.text(x, v + 1.5, f'{v:.0f}%', ha='center', fontsize=9.5)
                a.set(xticks=[0, 1], xlim=(-.6, 1.6), ylim=(0, max(80, max(pair) + 10)), ylabel='Women (%)'); a.set_xticklabels(['Sample', 'Reference'])
                a.grid(axis='x', visible=False)
            else:                                                      # in kg, or each data set relative to the mean of its own women
                unit_s, unit_r = (1, 1) if kg else (s['grip']['mean']['female'], r['grip']['mean']['female'])
                gs, gr = sample[sample.grip.notna() & sample.sex.notna()], ref[ref.grip.notna() & ref.sex.notna()]
                grid = np.linspace(.8 * min(gs.grip.min() / unit_s, gr.grip.min() / unit_r), 1.1 * max(gs.grip.max() / unit_s, gr.grip.max() / unit_r), 300)
                top = 0
                for sex, style in (('female', '--'), ('male', '-.')):
                    x = gr[gr.sex == sex]
                    if x.grip.nunique() > 1:
                        density = stats.gaussian_kde(x.grip / unit_r, weights=x.weight)(grid); top = max(top, density.max())
                        a.plot(grid, density, color=figures.INK, ls=style, lw=1.2, label=f'Reference, {SEX[sex].lower()}')
                top = top or 1
                for i, sex in enumerate(SEX):
                    v = gs.loc[gs.sex == sex, 'grip'] / unit_s
                    a.plot(v, np.full(len(v), -(.1 + .13 * i) * top), '|', color=SAMPLE, ms=8, mew=1.3)
                    a.text(0, -(.1 + .13 * i) * top, f'Sample, {SEX[sex].lower()}', transform=a.get_yaxis_transform(), va='center', fontsize=8.5)
                a.set(xlim=(grid[0] - .3 * (grid[-1] - grid[0]), grid[-1]), ylim=(-.32 * top, 1.45 * top), yticks=[],
                      xlabel='Grip strength (kg)' if kg else "Grip strength (women's mean = 1)")
                a.grid(False); a.spines['left'].set_visible(False); a.legend(loc='upper right', fontsize=8.5)
        fig.tight_layout()
    return fig


def _rows(s, r, kg):
    """The lines of the table: quantity, sample, reference."""
    cell = lambda d, f: f(d) if d is not None else '–'
    both = lambda key, f: (cell(s.get(key), f), cell(r.get(key), f))
    rows = []
    if 'age' in s or 'age' in r:
        rows += [('Age: people', *both('age', lambda d: f"{d['n']:,.0f}")),
                 ('Age, median (years)', *both('age', lambda d: rp.num(d['median'], 1))),
                 ('Age, mean (SD)', *both('age', lambda d: f"{rp.num(d['mean'], 1)} ({rp.num(d['sd'], 1)})")),
                 ('Age, lowest to highest', *both('age', lambda d: f"{d['min']:g} to {d['max']:g}"))]
    if 'sex' in s or 'sex' in r:
        rows += [('Women, men', *both('sex', lambda d: f"{d['women']:,.0f}, {d['men']:,.0f}")),
                 ('Women (%)', *both('sex', lambda d: rp.num(100 * d['women_share'], 1)))]
    if 'grip' in s and 'grip' in r:
        pick = lambda key, sex, d: d[key].get(sex)
        rows += [('Grip strength: women, men', *both('grip', lambda d: f"{d['n'].get('female', 0):,.0f}, {d['n'].get('male', 0):,.0f}")),
                 ('Grip strength, mean of the men relative to the women', *both('grip', lambda d: rp.num(d.get('ratio_men_women'))))]
        for sex, name in SEX.items():
            rows.append((f'Grip strength, SD relative to the mean, {name.lower()}', *both('grip', lambda d: rp.num(pick('cv', sex, d)))))
        if kg:
            for sex, name in SEX.items():
                rows.append((f'Grip strength in kg, mean (SD), {name.lower()}',
                             *both('grip', lambda d: f"{rp.num(pick('mean', sex, d), 1)} ({rp.num(pick('sd', sex, d), 1)})" if sex in d['mean'] else '–')))
    return rows


def run(data_folder, references, out=None, units_per_kg=None, min_id=None, exclude=()):
    """Compare the participants in data_folder with each reference file and write report.html, results.json and figures/
    to out (default: a folder 'population_results' next to the data).
    units_per_kg: sensor units of the gripper per kg of grip force; with it grip strength is also compared in kg."""
    matplotlib.use('Agg')
    data_folder = Path(data_folder).expanduser().resolve()
    out = Path(out).expanduser().resolve() if out else data_folder.parent / 'population_results'
    tables, _ = data.load(data_folder, min_id=min_id, exclude=exclude)
    person = data.person(tables)
    grip = person.get('mvc_force_units')
    sample = people(person.get('age'), person.get('sex'), grip / units_per_kg if grip is not None and units_per_kg else grip, None, len(person))
    s = describe(sample)
    (out / 'figures').mkdir(parents=True, exist_ok=True)

    notes = [f'{k.capitalize()} is not in the data and was left out.' for k in ('age', 'sex') if k not in s]
    if 'grip' not in s:
        notes.append('Grip strength was left out: ' + ('it is compared within women and within men, and the data hold no sex.'
                                                       if grip is not None and grip.notna().any() else 'the data hold no maximum grip force.'))
    if 'grip' in s and not units_per_kg:
        notes.append('Grip strength in kg was left out: the data hold the maximum grip force in sensor units, and they hold no conversion to a physical '
                     'unit. The sample and the reference are each divided by the mean of their own women, so only the ratio of men to women and the '
                     'spread are compared. If the gripper was calibrated with known weights, pass --units-per-kg to compare in kg as well.')
    body = rp.p(f'{len(person)} participants.') + ''.join(map(rp.note, notes))
    results = {'data_folder': str(data_folder), 'n': len(person), 'grip_unit': None if 'grip' not in s else 'kg' if units_per_kg else 'sensor units',
               'sample': s, 'references': []}
    for i, file in enumerate(references, 1):
        ref = read_reference(file)
        r = describe(ref)
        name = Path(file).name
        body += rp.h3(f'Reference: {name}') + rp.table(['', 'Sample', 'Reference'], _rows(s, r, bool(units_per_kg)))
        fig = figure(sample, ref, bool(units_per_kg))
        if fig is not None:
            stem = f'{i:02d}_sample_vs_{Path(file).stem}'
            fig.savefig(out / 'figures' / f'{stem}.png', dpi=200, bbox_inches='tight'); fig.savefig(out / 'figures' / f'{stem}.pdf', bbox_inches='tight')
            plt.close(fig)
            body += rp.figure(out / 'figures', stem) + rp.note('Filled bars and ticks: the sample. Dashed lines: the reference.')
        results['references'].append({'file': name, **r})

    (out / 'results.json').write_text(json.dumps(plain(results), indent=1), encoding='utf-8')
    page = (f"<!DOCTYPE html><html lang='en'><meta charset='utf-8'><title>Sample and reference population</title><style>{rp.CSS}</style>"
            '<h1>The sample against a reference population</h1>'
            + rp.note(f'Data: {html.escape(str(data_folder))}. All numbers are in results.json, the figures in figures/ (PNG and PDF).') + body + '</html>')
    (out / 'report.html').write_text(page, encoding='utf-8')
    print(f"Done. Open {out / 'report.html'}")
    return results
