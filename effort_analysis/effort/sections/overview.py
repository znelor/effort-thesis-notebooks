"""All models side by side: every cost ratio (gripping to tapping) that the sections estimated, in one forest plot with a table.
A section adds to the plot by putting a list 'ratios' in its results: {'label', 'est', 'lo', 'hi', 'p', 'n'} per ratio."""
from importlib import import_module

import matplotlib.pyplot as plt

from .. import Section, figures, report as rp

TITLE = 'All models side by side'
NEEDS = ('choice_model', 'robustness')
BAND = '#F1F5F9'
MAIN = 'Main model'             # the heading of the first group: the choice model itself
LIMITS = (.2, 20)              # the widest range of the ratio axis; longer intervals run to the edge


def collect(ctx):
    """The ratios of all sections that ran, as groups (heading, rows). The first group is the choice model itself."""
    main = ctx.results['choice_model']
    groups = []
    if main['k']['valid']:
        groups.append((MAIN, [{'label': 'Choice model', **{k: main['ratio'][k] for k in ('est', 'lo', 'hi', 'p')}, 'n': main['n_participants']}]))
    for name, res in ctx.results.items():
        rows = [r for r in (res.get('ratios') or [] if isinstance(res, dict) else []) if r.get('est') is not None and r.get('lo') is not None]
        if rows:
            groups.append((import_module(f'{__package__}.{name}').TITLE, rows))
    return groups


def figure(groups):
    """Left: the models with the number of participants. Middle: ratio with 95% CI (the band is the CI of the choice model). Right: the numbers."""
    rows = [r for _, g in groups for r in g]
    low = max(LIMITS[0], min(min(r['lo'] for r in rows) / 1.15, .8)); high = min(LIMITS[1], max(max(r['hi'] for r in rows) * 1.15, 2.5))
    height = .245 * sum(len(g) + 1.25 for _, g in groups) + .95; bottom = .9 / height
    with plt.rc_context(figures.STYLE):
        fig = plt.figure(figsize=(10.6, height))
        table, forest, numbers = (fig.add_axes([x, bottom, w, .985 - bottom]) for x, w in ((0, .55), (.565, .2), (.775, .225)))
        for a in (table, numbers):
            a.axis('off'); a.set_xlim(0, 1)
        forest.grid(False)
        for side in ('left', 'top', 'right'):
            forest.spines[side].set_visible(False)
        if groups[0][0] == MAIN:
            forest.axvspan(groups[0][1][0]['lo'], groups[0][1][0]['hi'], color=BAND, zorder=0)
        forest.axvline(1, color=figures.INK, lw=1.1)
        head = dict(va='center', fontweight='bold', fontsize=9.5)
        table.text(1, -.1, 'n', ha='right', **head); numbers.text(.04, -.1, 'Ratio [95% CI]', **head); numbers.text(1, -.1, 'p', ha='right', **head)
        y = 0
        for title, group in groups:
            y -= 1.25
            table.text(0, y, title, fontweight='bold', fontsize=10.5, va='center')
            for r in group:
                y -= 1
                label = r['label'] + (' (singular fit)' if r.get('singular') else '')
                table.text(.025, y, label if len(label) <= 80 else label[:79] + '…', va='center', fontsize=9)
                if r.get('n') is not None:
                    table.text(1, y, f"{r['n']:g}", ha='right', va='center', fontsize=9.5)
                forest.plot([max(r['lo'], low), min(r['hi'], high)], [y, y], color=figures.INK, lw=1.8)
                if low <= r['est'] <= high:
                    forest.plot(r['est'], y, 's', color=figures.INK, ms=6)
                numbers.text(.04, y, f"{r['est']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]", va='center', fontsize=9.5)
                if r.get('p') is not None:
                    sig = r['p'] < .05
                    numbers.text(1, y, rp.p_text(r['p']).replace('p ', '').replace('= ', ''), ha='right', va='center', fontsize=9,
                                 color=figures.INK if sig else figures.GREY, fontweight='bold' if sig else 'normal')
        for a in (table, forest, numbers):
            a.set_ylim(y - .7, .5)
        ticks = [t for t in (.25, .5, 1, 2, 4, 8, 16) if low <= t <= high]
        forest.set_xscale('log'); forest.set_xlim(low, high); forest.set_xticks(ticks); forest.set_xticklabels([f'{t:g}' for t in ticks])
        forest.minorticks_off(); forest.set_yticks([]); forest.tick_params(labelsize=9.5)
        forest.set_xlabel('Cost ratio, gripping to tapping\n(95% CI)', fontsize=9.5)
    return fig


def run(ctx):
    groups = collect(ctx)
    if not groups:
        return None
    rows = [{'section': title, **r} for title, g in groups for r in g]
    est = [r['est'] for r in rows]
    res = {'rows': rows, 'n_ratios': len(rows), 'lowest': min(est), 'highest': max(est), 'ci_above_1': sum(r['lo'] > 1 for r in rows)}
    html = rp.p(f"{len(rows)} estimates of the cost ratio, gripping to tapping, from the sections of this report. They lie between {rp.num(min(est))} and "
                f"{rp.num(max(est))}; the 95% CI is above 1 for {res['ci_above_1']} of them.")
    html += '{fig:model_overview}' + rp.note('Each row is one model or one part of the data; the headings name the section of the report that describes it. '
                                             'n: participants. Square: ratio; line: 95% CI; grey band: the 95% CI of the choice model. p: test of the ratio '
                                             'against 1, not corrected for the number of models. A row that measures effort in other units has its ratio in those units.')
    return Section(res, {'model_overview': figure(groups)}, html)
