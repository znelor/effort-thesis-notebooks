"""Write simulated data to example_data/ in the table format, to try the analysis without own data:

    python make_example_data.py          then          python analyse.py example_data

The participants are invented. Gripping is simulated with a steeper effort slope than tapping (1.5 times).
The files also show which columns the analysis needs when the tables do not come from the app.
"""
from pathlib import Path

import numpy as np
import pandas as pd

N, SEED = 24, 1
LEVELS = range(20, 90, 10)                    # effort levels of the familiarisation, 5 trials each
REWARDS, EFFORTS, REPEATS = (1, 2, 3), (20, 30, 40, 50, 60), 4      # core offers: every combination, 4 times per modality
K = {'tap': 1.0, 'grip': 1.5}                  # simulated effort slope of gripping relative to tapping

rng = np.random.default_rng(SEED)
out = Path(__file__).resolve().parent / 'example_data'
out.mkdir(exist_ok=True)
trials, calibration, fatigue, questionnaire, runs = [], [], [], [], []

for i in range(N):
    uid = 101 + i
    order = ('tap_first', 'grip_first')[i % 2]
    clock = pd.Timestamp('2026-01-05 09:00:00') + pd.Timedelta(days=i)
    start, ordinal = clock, 0
    sex = ('female', 'male')[int(rng.random() < .4)]
    mvc = rng.normal(390000 if sex == 'male' else 260000, 40000); pct = float(np.clip(rng.normal(80, 8), 50, 97))
    for measure, value in (('mvc_force_units', mvc), ('sustained_grip_force_units', mvc * pct / 100),
                           ('sustained_grip_pct_mvc', pct), ('tap_response_vigor_taps', round(rng.normal(72, 9)))):
        calibration.append({'upload_id': uid, 'measure': measure, 'value': value})
    tired = int(rng.integers(10, 50))
    for item, value in (('age', int(rng.integers(19, 36))), ('sex', sex), ('handedness', 'right'), ('state_fatigue', tired)):
        questionnaire.append({'upload_id': uid, 'section': 'baseline', 'item': item, 'value': value})

    base = {'tap': rng.normal(2.0, 1.4), 'grip': rng.normal(1.1, 1.4)}                 # own baseline per modality
    reward_slope = max(rng.normal(1.0, .5), .2); effort_slope = max(rng.normal(.55, .2), .1)
    rating_level, rating_slope, rating_grip, rating_grip_slope = rng.normal(42, 12), rng.normal(8, 2), rng.normal(6, 6), rng.normal(0, 1.5)
    fatigue_rise, fatigue_grip, fatigue_noise = rng.normal(3.2, 1.2), rng.normal(14, 9), rng.uniform(3, 14)
    first = order.replace('_first', '')
    for block, modality in enumerate((first, 'grip' if first == 'tap' else 'tap'), 1):
        def trial(kind, index, **more):
            global clock, ordinal
            ordinal += 1; begin = clock + pd.Timedelta(seconds=float(rng.uniform(4, 8))); clock = begin + pd.Timedelta(seconds=float(rng.uniform(5, 9)))
            trials.append({'upload_id': uid, 'overall_ordinal': ordinal, 'modality': modality, 'trial_kind': kind, 'trial_index': index,
                           'started_at': begin.isoformat(), 'completed_at': clock.isoformat(), 'duration_s': (clock - begin).total_seconds(), **more})

        def ask_fatigue(position):
            value = tired + fatigue_rise * position + (fatigue_grip if modality == 'grip' else 0) + 12 * (block - 1) + rng.normal(0, fatigue_noise)
            fatigue.append({'upload_id': uid, 'fatigue': int(np.clip(value, 1, 100)), 'modality': modality, 'recorded_at': clock.isoformat(),
                            'top_level_phase': f'{modality}{"Familiarization" if position <= 3 else "Choice"}',
                            'minutes_from_run_start': (clock - start).total_seconds() / 60})

        levels = rng.permutation(np.repeat(list(LEVELS), 5))
        for j, level in enumerate(levels, 1):
            grip = modality == 'grip'
            rating = rating_level + grip * rating_grip + (rating_slope + grip * rating_grip_slope) * (level - 50) / 10 + rng.normal(0, 9)
            trial('familiarization', j, success=bool(rng.random() < 1 - .0008 * (level - 20)), selected_effort_pct=int(level), selected_reward_coins=0,
                  subjective_effort_rating=int(np.clip(rating, 1, 100)))
            if j % 12 == 0:
                ask_fatigue(j // 12)
        offers = [('core', r, e) for r in REWARDS for e in EFFORTS] * REPEATS + [('catch', -int(rng.integers(1, 4)), int(rng.choice(EFFORTS))) for _ in range(8)]
        for j, k in enumerate(rng.permutation(len(offers)), 1):
            category, reward, effort = offers[k]
            easy_effort = int(rng.choice([e for e in (10, 20) if e + effort <= 80])); hard_effort = easy_effort + effort
            easy_reward = int(rng.integers(1, 5)) + max(-reward, 0); hard_reward = easy_reward + reward
            logit = base[modality] + reward_slope * (reward - 2) - effort_slope * K[modality] / K['tap'] * (effort - 40) / 10
            hard = bool(rng.random() < 1 / (1 + np.exp(-logit))) if category == 'core' else bool(rng.random() < .04)
            hard_side = ('left', 'right')[int(rng.integers(2))]; easy_side = 'right' if hard_side == 'left' else 'left'
            side = {hard_side: (hard_effort, hard_reward), easy_side: (easy_effort, easy_reward)}
            trial('choice', j, success=bool(rng.random() < .99), selected_side=hard_side if hard else easy_side,
                  selected_effort_pct=hard_effort if hard else easy_effort, selected_reward_coins=hard_reward if hard else easy_reward,
                  offer_category=category, left_effort_pct=side['left'][0], left_reward_coins=side['left'][1],
                  right_effort_pct=side['right'][0], right_reward_coins=side['right'][1], hard_side=hard_side,
                  hard_effort_pct=hard_effort, easy_effort_pct=easy_effort, hard_reward_coins=hard_reward, easy_reward_coins=easy_reward,
                  hard_chosen=hard, extra_effort_pct=effort, extra_reward=reward,
                  dominant_side=easy_side if category == 'catch' else None, dominant_chosen=(not hard) if category == 'catch' else None)
            if j % 8 == 0 and j <= 64:
                ask_fatigue(3 + j // 8)
    runs.append({'upload_id': uid, 'status': 'completed', 'protocol_mode': 'study', 'task_order': order, 'declared_trials': ordinal,
                 'observed_trials': ordinal, 'duration_min': (clock - start).total_seconds() / 60, 'bonus_euros': None})

for name, rows in (('trials', trials), ('calibration', calibration), ('fatigue', fatigue), ('questionnaire', questionnaire), ('run_summary', runs)):
    pd.DataFrame(rows).to_csv(out / f'{name}.csv', index=False)
print(f'{N} simulated participants written to {out}')
