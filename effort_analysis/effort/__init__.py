"""Analysis of a tapping and gripping effort study run with the effort app.

    from effort import run
    result = run('path/to/my/data')          # writes effort_results/ next to the data and returns everything it computed

run() reads the data (effort/data.py) and then runs the sections of the analysis one after the other
(effort/sections/, the order is in effort/sections/__init__.py). A section computes numbers, may fit models in R,
may draw figures, and writes its part of the report.
"""
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
import glob
import json
import os
import shutil
import subprocess

import matplotlib
import numpy as np
import pandas as pd

from . import data, report
from .data import DataError
from .sections import ORDER

HERE = Path(__file__).resolve().parent


@dataclass
class Section:
    """What a section returns: its numbers, its figures and its text for the report.
    In html, the place of a figure is marked with {fig:name}; figures that are not placed are appended."""
    results: dict = field(default_factory=dict)
    figures: dict = field(default_factory=dict)
    html: str = ''


@dataclass
class Context:
    """What a section gets: the data, the results of the sections before it, and a way to run R."""
    tables: dict                 # the five tables (trials, calibration, fatigue, questionnaire, run_summary)
    sets: dict                   # the model data sets: core, ratings, fatigue (see data.prepare)
    centre: dict                 # the centring of reward difference, effort difference and effort level
    person: pd.DataFrame         # one row per participant (see data.person)
    out: Path                    # the output folder; model data and model output are in out / 'models'
    full: bool = False           # True: also run the slow parts
    rscript: str = None
    data_folder: Path = None     # the folder the data were read from (the uploads, if the data are uploads)
    results: dict = field(default_factory=dict)        # section name -> results of that section

    @property
    def models(self):
        return self.out / 'models'

    def r(self, script, *args):
        """Run an R script of effort/sections/ (through effort/common.R). Returns the content of <script name>.json
        if the script wrote it into the models folder."""
        try:
            done = subprocess.run([find_rscript(self.rscript), str(HERE / 'common.R'), str(HERE / 'sections' / script), str(self.models),
                                   *map(str, args)], capture_output=True, text=True)
        except FileNotFoundError:
            raise DataError(f'Rscript was not found at {self.rscript}.') from None
        if done.returncode != 0:
            raise DataError(f'{script} failed. Message of R:\n' + done.stderr.strip()[-2500:])
        return self.json(Path(script).stem + '.json') if (self.models / (Path(script).stem + '.json')).exists() else None

    def json(self, name):
        return json.loads((self.models / name).read_text(encoding='utf-8'))

    def csv(self, name):
        return pd.read_csv(self.models / name)


def find_rscript(given=None):
    """Rscript: the path given, the one on the PATH, or the newest R under the usual install folders."""
    if given:
        return str(given)
    found = shutil.which('Rscript')
    if found:
        return found
    places = glob.glob(r'C:\Program Files\R\R-*\bin\Rscript.exe') + glob.glob('/Library/Frameworks/R.framework/Resources/bin/Rscript') \
        + glob.glob('/usr/local/bin/Rscript') + glob.glob('/opt/homebrew/bin/Rscript')
    if os.environ.get('R_HOME'):
        places.append(str(Path(os.environ['R_HOME']) / 'bin' / 'Rscript'))
    if not places:
        raise DataError('R was not found. Install R (https://cran.r-project.org) or pass the path to Rscript: --rscript PATH')
    return sorted(places)[-1]


def plain(o):
    """numpy and pandas values as plain Python, NaN as None, so that the result can be written as JSON."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return plain(o.to_dict('records'))
    if isinstance(o, pd.Series):
        return plain(o.to_dict())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _module(name):
    try:
        return import_module(f'.sections.{name}', __name__)
    except ModuleNotFoundError as e:
        if e.name == f'{__name__}.sections.{name}':
            return None                                                # a section of ORDER that does not exist (yet)
        raise


def run(data_folder, out=None, min_id=None, exclude=(), rscript=None, show=False, full=False, only=None):
    """Analyse the data in data_folder and write everything to out (default: a folder 'effort_results' next to the data).

    min_id, exclude   leave out uploads by id (pilot runs, restarts)
    full              also run the slow parts (they take minutes to half an hour)
    only              names of sections to run (the sections they need are run as well); default: all
    rscript           path to Rscript if R is not found by itself
    show              keep the figures open (notebook); otherwise they are only saved
    Returns a dict with the tables, the model data sets, the numbers ('results') and the figures."""
    if not show:
        matplotlib.use('Agg')
    data_folder = Path(data_folder).expanduser().resolve()
    out = Path(out).expanduser().resolve() if out else data_folder.parent / 'effort_results'
    tables, skipped = data.load(data_folder, min_id=min_id, exclude=exclude)
    sets, centre = data.prepare(tables)
    (out / 'tables').mkdir(parents=True, exist_ok=True); (out / 'models').mkdir(exist_ok=True); (out / 'figures').mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / 'tables' / f'{name}.csv', index=False)
    for name, table in sets.items():
        table.to_csv(out / 'models' / f'{name}.csv', index=False)
    ctx = Context(tables, sets, centre, data.person(tables), out, full=full, rscript=rscript, data_folder=data_folder)
    print(f'{len(tables["run_summary"])} participants, {len(sets["core"])} core choices.')

    modules = {name: _module(name) for name in ORDER}
    wanted = set(only or ORDER)
    for _ in ORDER:                                                    # a section may need the results of others
        for name in list(wanted):
            wanted |= set(getattr(modules.get(name), 'NEEDS', ()))
    parts, figures, n_fig = [], {}, 0
    for name in ORDER:
        mod = modules[name]
        if mod is None or name not in wanted:
            continue
        if getattr(mod, 'SLOW', False) and not full:
            parts.append((mod.TITLE, "<p class='note'>Not run: this part takes long. Run the analysis with --full to include it.</p>"))
            continue
        print(f'  {mod.TITLE} ...', flush=True)
        section = mod.run(ctx)
        if section is None:                                            # the data do not allow this section
            continue
        ctx.results[name] = plain(section.results)
        html = section.html
        for fig_name, fig in section.figures.items():
            n_fig += 1; file = f'{n_fig:02d}_{fig_name}'
            fig.savefig(out / 'figures' / f'{file}.png', dpi=200, bbox_inches='tight')
            fig.savefig(out / 'figures' / f'{file}.pdf', bbox_inches='tight')
            figures[file] = fig
            tag = report.figure(out / 'figures', file)
            html = html.replace(f'{{fig:{fig_name}}}', tag) if f'{{fig:{fig_name}}}' in html else html + tag
        parts.append((mod.TITLE, html))

    results = plain({'data_folder': str(data_folder), 'left_out': [{'upload_id': i, 'reason': r} for i, r in skipped], 'centre': centre, **ctx.results})
    (out / 'results.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
    (out / 'report.html').write_text(report.page(results, parts), encoding='utf-8')
    try:
        shown = os.path.relpath(out / 'report.html')                    # short if the results lie below the working folder
    except ValueError:
        shown = out / 'report.html'
    print(f'Done. Open {shown}')
    return {'tables': tables, 'sets': sets, 'results': results, 'figures': figures, 'out': out}
