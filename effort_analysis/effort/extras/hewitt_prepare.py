"""The published trial table of Hewitt et al. (2025) in the form the choice model needs.

prepare(folder) -> one row per choice: id, session_id, hard (1 = harder option chosen), the effort level (% of the
calibrated maximum) and the reward (coins) of the harder and of the easier option, their differences, and paper_sample
(1 = participant of the analyses of the paper).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .. import DataError

TRIALS = 'long_data_exclCatch_anon.csv'       # one row per choice; catch trials and excluded sessions are already removed
COHORT = 'behavioural_data_CFA_anon.csv'      # the sessions of the participants the paper analyses
COLUMNS = ['user_id', 'sess', 'day', 'trialNo', 'choice', 'trialReward1', 'trialReward2', 'trialEffortPropMax1', 'trialEffortPropMax2']


def _read(folder, name, columns):
    found = sorted(folder.rglob(name))
    if not found:
        raise DataError(f'{name} was not found in {folder} or its subfolders.')
    table = pd.read_csv(found[0])
    missing = [c for c in columns if c not in table]
    if missing:
        raise DataError(f'{found[0]} has no column {", ".join(missing)}.')
    return table


def prepare(folder):
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise DataError(f'{folder} is not a folder.')
    t = _read(folder, TRIALS, COLUMNS).dropna(subset=COLUMNS)
    cohort = _read(folder, COHORT, ['user_id']).user_id.unique()
    t = t[t.trialEffortPropMax1 != t.trialEffortPropMax2]              # the harder option is the one with more effort
    first_hard = t.trialEffortPropMax1 > t.trialEffortPropMax2
    effort = 100 * t[['trialEffortPropMax1', 'trialEffortPropMax2']]
    d = pd.DataFrame({'id': t.user_id, 'session_id': t.user_id.astype(str) + '_' + t.sess.astype(int).astype(str),
                      'day': t.day, 'trial_index': t.trialNo + 1,
                      'hard': (t.choice.eq('route 1') == first_hard).astype(int),
                      'hard_effort_pct': effort.max(axis=1).round(6), 'easy_effort_pct': effort.min(axis=1).round(6),
                      'hard_reward_coins': np.where(first_hard, t.trialReward1, t.trialReward2),
                      'easy_reward_coins': np.where(first_hard, t.trialReward2, t.trialReward1)})
    # the published column deltaReward has no sign, so the reward difference is taken from the two options
    d['extra_effort_pct'] = d.hard_effort_pct - d.easy_effort_pct
    d['extra_reward'] = d.hard_reward_coins - d.easy_reward_coins
    d['paper_sample'] = d.id.isin(cohort).astype(int)
    if 'higherEffChosen' in t and not d.hard.eq(t.higherEffChosen).all():
        raise DataError(f'The choices rebuilt from the two options do not agree with the column higherEffChosen of {TRIALS}.')
    return d.reset_index(drop=True)
