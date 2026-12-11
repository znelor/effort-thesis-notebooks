"""The sections of the analysis, in the order of the report. Each name is a module in this folder.

A section module has
    TITLE            the heading in the report
    run(ctx)         returns a Section (numbers, figures, text) or None if the data do not allow the section
    NEEDS = (...)    optional: names of sections whose results it reads from ctx.results
    SLOW = True      optional: the section only runs with --full
See Context and Section in effort/__init__.py, the helpers in effort/report.py and effort/figures.py, and effort/common.R.
"""
ORDER = [
    'sample',               # participants, trials, data quality
    'calibration',          # maximum force, sustained grip, tap count
    'calibration_checks',   # calibration attempts, tap times within a trial
    'choices',              # share of harder-option choices
    'choice_model',         # baseline, reward slope, effort slope; cost of effort k and the ratio
    'robustness',           # the ratio under other models, subsamples and predictors
    'execution',            # time and force per effort level; time and intensity as prices
    'ratings',              # effort ratings: rating model
    'ratings_checks',       # ratings per participant; choices in units of felt effort
    'fatigue',              # fatigue ratings: fatigue model
    'fatigue_checks',       # fatigue and choices, modality switch, final questionnaire
    'ceiling',              # participants who chose the harder option nearly always
    'cost_shape',           # is the cost linear in the effort difference?
    'cost_shape_full',      # the long runs of the cost shape (only with --full)
    'response_times',       # decision times
    'participants',         # cost of effort per participant; participant measures
    'overview',             # all models side by side
]
