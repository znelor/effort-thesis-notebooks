"""The report: one HTML file with the numbers and the figures (figures are embedded, so the file can be sent on its own).
The sections write their own part with the helpers below; page() puts the parts together."""
import base64
import html as _html

NAME = {'tap': 'Tapping', 'grip': 'Gripping'}
CSS = """body{font:15px/1.5 system-ui,Segoe UI,Helvetica,Arial,sans-serif;color:#0F172A;max-width:980px;margin:2em auto;padding:0 1.2em}
h1{font-size:1.6em}h2{font-size:1.2em;margin-top:2.2em;border-bottom:1px solid #CBD5E1;padding-bottom:.2em}h3{font-size:1.02em;margin-top:1.6em}
table{border-collapse:collapse;margin:.6em 0}th,td{padding:.25em .8em;text-align:right;border-bottom:1px solid #E2E8F0}
th:first-child,td:first-child{text-align:left}th{font-weight:600}img{max-width:100%}.note{color:#64748B;font-size:.92em}
.warn{background:#FEF3C7;padding:.5em .8em;border-radius:4px}nav a{margin-right:1em;white-space:nowrap}"""


def num(x, d=2):
    return '–' if x is None else f'{x:.{d}f}'.replace('-', '−')


def p_text(p):
    """p = .014 or p < .001, as plain text (for figures)."""
    return 'p < .001' if p < .001 else f'p = {p:.3f}'.replace('0.', '.')


def p_html(p):
    return _html.escape(p_text(p))


def ci(e, d=2):
    """'1.55 [1.09, 2.21]' from a dict with est, lo and hi."""
    return f"{num(e['est'], d)} [{num(e['lo'], d)}, {num(e['hi'], d)}]"


def p(text, cls=None):
    return f"<p class='{cls}'>{text}</p>" if cls else f'<p>{text}</p>'


def note(text):
    return p(text, 'note')


def warn(text):
    return p(text, 'warn')


def h3(text):
    return f'<h3>{_html.escape(text)}</h3>'


def table(head, rows):
    """An HTML table; the cells are escaped."""
    cells = lambda tag, row: ''.join(f'<{tag}>{_html.escape(str(c))}</{tag}>' for c in row)
    return '<table><tr>' + cells('th', head) + '</tr>' + ''.join('<tr>' + cells('td', r) + '</tr>' for r in rows) + '</table>'


def model_table(model, names=None, d=2):
    """The fixed effects of a model (the list 'fixed' written by fixed() in common.R) with readable row names."""
    names = names or {}
    return table(['', 'Estimate', '95% CI', 'p'],
                 [(names.get(f['term'], f['term']), num(f['est'], d), f"[{num(f['lo'], d)}, {num(f['hi'], d)}]", p_text(f['p']).replace('p ', '').replace('= ', ''))
                  for f in model['fixed']])


def fit_note(model):
    """A warning if a model is singular or did not converge (fit_info() in common.R), otherwise nothing."""
    notes = []
    if model.get('singular'):
        notes.append('the random effects are at the boundary (singular fit)')
    if not model.get('converged', True):
        notes.append('the optimiser reported a convergence warning')
    return warn(f"Check this model: {' and '.join(notes)}. With few participants the estimates are unstable.") if notes else ''


def figure(folder, name):
    data = base64.b64encode((folder / f'{name}.png').read_bytes()).decode()
    return f"<p><img alt='{name}' src='data:image/png;base64,{data}'></p>"


def page(results, parts):
    """parts: (title, html) per section, in order."""
    out = [f"<!DOCTYPE html><html lang='en'><meta charset='utf-8'><title>Effort analysis</title><style>{CSS}</style>",
           '<h1>Effort analysis: tapping and gripping</h1>',
           note(f"Data: {_html.escape(results['data_folder'])}. All numbers are in results.json, the figures in figures/ (PNG and PDF)."),
           '<nav>' + ''.join(f"<a href='#s{i}'>{_html.escape(t)}</a>" for i, (t, _) in enumerate(parts)) + '</nav>']
    for i, (title, html) in enumerate(parts):
        out.append(f"<h2 id='s{i}'>{_html.escape(title)}</h2>\n{html}")
    return '\n'.join(out) + '</html>'
