"""Read the data of a study run with the effort app and bring them into the form the models need.

A data folder holds one of two things:
  1. the uploads of the app:  *.json or *.json.gz, one file per run (formats study_run_v1 and study_run_v2), or
  2. five tables:  trials.csv, calibration.csv, fatigue.csv, questionnaire.csv, run_summary.csv.
     Every analysis writes these tables to <output>/tables, so a corrected copy of them can be analysed again.
Uploads also hold the raw tap events, force samples and the event log. From them come further columns of the trials table
(taps, held force, decision times) and two more tables: calibration_attempts and tap_trial_times (see OPTIONAL).

load(folder)     -> the five tables as a dict of DataFrames, plus a list of the runs that were left out
prepare(tables)  -> the three data sets of the models: core choices, effort ratings, fatigue ratings
"""
from bisect import bisect_right
from pathlib import Path
import gzip
import json

import numpy as np
import pandas as pd

TABLES = ('trials', 'calibration', 'fatigue', 'questionnaire', 'run_summary')
OPTIONAL = ('calibration_attempts', 'tap_trial_times')            # built from uploads; a folder of tables may not have them
MODALITIES = ('tap', 'grip')
CALIBRATION = {'mvc': 'mvc_force_units', 'sustained_grip_force': 'sustained_grip_force_units',
               'sustained_grip_percent_mvc': 'sustained_grip_pct_mvc', 'response_vigor_taps': 'tap_response_vigor_taps'}
ATTEMPT = {'grip_calibration_started': 'mvc_force_units', 'g3max_calibration_started': 'sustained_grip_force_units',
           'tap_calibration_started': 'tap_response_vigor_taps'}   # the event that starts a calibration attempt -> its measure
GRIP_HZ = 80                                                       # force samples per second of the gripper


class DataError(Exception):
    """The data folder cannot be analysed; the message says what is missing."""


# ---------------------------------------------------------------- read
def load(folder, min_id=None, exclude=()):
    """The five tables of a data folder (from uploads: also the OPTIONAL ones). min_id and exclude leave out uploads by
    their id (pilot runs, restarts)."""
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise DataError(f'{folder} is not a folder.')
    for place in (folder, folder / 'tables'):
        if (place / 'trials.csv').exists():
            missing = [n for n in TABLES if not (place / f'{n}.csv').exists()]
            if missing:
                raise DataError(f'{place} has trials.csv but not {", ".join(n + ".csv" for n in missing)}.')
            tables = {n: pd.read_csv(place / f'{n}.csv', low_memory=False) for n in TABLES + OPTIONAL if (place / f'{n}.csv').exists()}
            skipped = []
            break
    else:
        files = sorted(f for f in folder.rglob('*') if f.name.endswith(('.json', '.json.gz')))
        if not files:
            raise DataError(f'{folder} holds neither app uploads (*.json, *.json.gz) nor the tables (trials.csv, ...).')
        tables, skipped = from_uploads(files)
    drop = set(exclude) | ({i for i in tables['run_summary'].upload_id if i < min_id} if min_id is not None else set())
    if drop:
        skipped += [(i, 'left out on request') for i in sorted(drop & set(tables['run_summary'].upload_id))]
        tables = {n: t[~t.upload_id.isin(drop)].reset_index(drop=True) for n, t in tables.items()}
    if tables['run_summary'].empty:
        raise DataError('No complete run is left. A run counts when it was recorded in study mode and has all its trials.')
    return tables, skipped


def from_uploads(files):
    """Build the five tables (and the OPTIONAL ones) from the uploads of the app. A run is kept when it was recorded in study
    mode and all declared trials are there. Returns the tables and the list of (upload id, reason) of the runs left out."""
    rows = {n: [] for n in TABLES + OPTIONAL}
    skipped = []
    for file in files:
        opener = gzip.open if file.name.endswith('.gz') else open
        with opener(file, 'rt', encoding='utf-8') as fh:
            up = json.load(fh)
        participants = (up.get('payload') or {}).get('participants') if isinstance(up, dict) else None
        if not isinstance(participants, dict):
            continue                                                   # another JSON file, not an upload of the app
        for person in participants.values():
            for run in person.get('study_runs', []):
                uid, trials = up['id'], run.get('trials', [])
                if run.get('protocol_mode') != 'study':
                    skipped.append((uid, f"recorded in {run.get('protocol_mode')} mode")); continue
                if not trials or len(trials) != run.get('total_trials'):
                    skipped.append((uid, f"{len(trials)} of {run.get('total_trials')} trials")); continue
                _one_run(rows, uid, person, run, up['payload'].get('event_log') or [])
    if not rows['run_summary']:
        return {n: pd.DataFrame(columns=['upload_id']) for n in TABLES}, skipped
    return {n: pd.DataFrame(r) for n, r in rows.items() if r or n in TABLES}, skipped


def _seconds(a, b):
    return (pd.Timestamp(b) - pd.Timestamp(a)).total_seconds()


def _execution(t):
    """What was done in one trial, from its tap events or force samples (the streams themselves stay in the upload)."""
    taps, force = t.get('tap_events') or [], t.get('force_samples') or []
    out = {'tap_event_count': len(taps), 'force_sample_count': len(force)}
    if t['modality'] == 'tap':
        gaps = np.diff([x['t_ms'] for x in taps])                      # time between two taps
        need = taps[0].get('target_taps') if taps else None            # the count the app asked for; without taps: the target, rounded
        out.update(tap_count=taps[-1]['tap_count'] if taps else 0, tap_required_count=int((t.get('target_value') or 0) + .5) if need is None else need)
        out['tap_completion_margin'] = out['tap_count'] - out['tap_required_count']
        if len(gaps):
            out.update(tap_median_iti_ms=float(np.median(gaps)), tap_min_iti_ms=float(gaps.min()))
    if force:
        once = list({x.get('sensor_seq', n): x for n, x in enumerate(force)}.values())   # a sample can be logged twice: keep its last copy
        held = [x['measured_force'] for x in once if x.get('holding')]
        if held and t.get('target_value'):
            out.update(mean_held_force=float(np.mean(held)), force_ratio_to_target=float(np.mean(held)) / t['target_value'])
        level = (t.get('selected_option') or {}).get('effort_percent')
        if level and t.get('target_value') and len(once) > 1:           # time under load: force at or above 5% of the calibrated force
            f = np.array([x['measured_force'] for x in once]); ms = np.array([x['t_ms'] for x in once])
            on = f >= .05 * t['target_value'] / (level / 100)
            if on.any():
                out.update(force_active_s=float(np.append(np.diff(ms), 0)[on].sum() / 1000), force_active_mean=float(f[on].mean()))
        clock = [x['sensor_device_time_us'] for x in once if x.get('sensor_device_time_us') is not None]
        if len(clock) > 1:
            gaps = np.diff(clock) % 2 ** 32 / 1000                      # the sensor clock starts again at 2^32 microseconds
            out.update(force_median_gap_ms=float(np.median(gaps)), force_max_gap_ms=float(gaps.max()))
    return out


def _choice_times(events, n_choices):
    """For each choice trial, in order: when the offer appeared (the screen came up or the selection of the trial before was
    cleared) and every selection (time, side) made before the trial started."""
    out, picks, shown = [], [], None
    for e in events:
        kind, d = e.get('type'), e.get('details') or {}
        if kind == 'choice_selection':
            picks.append((e['recorded_at'], d.get('selected_side')))
        elif kind == 'trial_started' and d.get('trial_kind') == 'choice':
            out.append((shown, picks)); picks = []
        elif not picks and kind in ('screen_enter', 'choice_selection_cleared'):
            shown = e['recorded_at']
    return out if len(out) == n_choices else []                        # an event log that does not fit the trials is not used


def _attempts(rows, uid, run, events, stored):
    """The single attempts of each calibration test. A sample belongs to the last attempt that started before it. Value of an
    attempt: the highest force (maximum force), the highest mean force over the hold time (sustained grip; the app stores a
    value up to some percent lower), the taps (tapping).
    A test whose best attempt does not reach the stored calibration value was not run here (the value was taken over from
    another run) and is left out.
    Returns the tap times of the best tapping attempt."""
    starts = [e for e in events if e.get('type') in ATTEMPT]
    times, samples = [e['recorded_at'] for e in starts], [[] for _ in starts]
    for cal in run.get('calibrations', []):
        for stream in ('force_samples', 'tap_events'):
            for x in cal.get(stream) or []:
                i = bisect_right(times, x['recorded_at']) - 1
                if i >= 0 and (stream == 'tap_events') == (starts[i]['type'] == 'tap_calibration_started'):
                    samples[i].append(x)
    tests = {}
    for e, s in zip(starts, samples):
        d, measure = e.get('details') or {}, ATTEMPT[e['type']]
        if measure.startswith('tap'):
            value = max((x['tap_count'] for x in s), default=None)
        else:
            width = round(d.get('hold_duration_ms', 3000) * GRIP_HZ / 1000) if measure.startswith('sustained') else 1
            force = np.array([x['measured_force'] for x in s], float)
            value = np.convolve(force, np.ones(width) / width, 'valid').max() if len(force) >= width else None
        if value is not None:
            tests.setdefault(measure, []).append(({'upload_id': uid, 'measure': measure, 'attempt': d.get('trial_index', d.get('run_index')),
                                                   'cued': d.get('exceedance_cued'), 'value': float(value)}, s))
    key, best_taps = {m: k for k, m in CALIBRATION.items()}, None
    for measure, attempts in tests.items():
        best = max(attempts, key=lambda a: a[0]['value'])
        if stored.get(key[measure]) is not None and best[0]['value'] >= .99 * stored[key[measure]]:
            rows['calibration_attempts'] += [a[0] for a in attempts]
            if measure.startswith('tap'):
                best_taps = [x['t_ms'] for x in best[1]]
    return best_taps


def _one_run(rows, uid, person, run, events=()):
    choices = iter(_choice_times(events, sum(t['trial_kind'] == 'choice' for t in run['trials'])))
    best_taps = _attempts(rows, uid, run, events, person.get('calibration') or {})
    for i, t in enumerate(run['trials'], 1):
        sel = t.get('selected_option') or {}
        row = {'upload_id': uid, 'overall_ordinal': i, 'modality': t['modality'], 'trial_kind': t['trial_kind'],
               'trial_index': t.get('trial_index'), 'started_at': t.get('started_at'), 'completed_at': t.get('completed_at'),
               'duration_s': _seconds(t['started_at'], t['completed_at']), 'success': t.get('success'),
               'selected_side': t.get('selected_side'), 'selected_effort_pct': sel.get('effort_percent'),
               'selected_reward_coins': sel.get('reward_coins'),
               'subjective_effort_rating': (t.get('post_trial') or {}).get('subjective_effort'),
               'target_value': t.get('target_value'), 'reward_earned_coins': t.get('reward_earned_coins'),
               'choice_model_eligible': t.get('choice_model_eligible'), **_execution(t)}
        offer = t.get('offer_pair')
        if offer:
            left, right = offer['left_option'], offer['right_option']
            row.update(offer_category=offer['category'], dominant_side=offer.get('dominant_side'),
                       matrix_cell=offer.get('matrix_cell'), offer_repetition_index=offer.get('repetition_index'),
                       left_effort_pct=left['effort_percent'], left_reward_coins=left['reward_coins'],
                       right_effort_pct=right['effort_percent'], right_reward_coins=right['reward_coins'])
            if offer.get('dominant_side'):
                row['dominant_chosen'] = t.get('selected_side') == offer['dominant_side']
            if left['effort_percent'] != right['effort_percent']:      # the harder option is the one with more effort
                hard_side = 'left' if left['effort_percent'] > right['effort_percent'] else 'right'
                hard, easy = (left, right) if hard_side == 'left' else (right, left)
                row.update(hard_side=hard_side, hard_effort_pct=hard['effort_percent'], easy_effort_pct=easy['effort_percent'],
                           hard_reward_coins=hard['reward_coins'], easy_reward_coins=easy['reward_coins'],
                           hard_chosen=t.get('selected_side') == hard_side,
                           extra_effort_pct=hard['effort_percent'] - easy['effort_percent'],
                           extra_reward=hard['reward_coins'] - easy['reward_coins'])
        shown, picks = next(choices, (None, [])) if t['trial_kind'] == 'choice' else (None, [])
        if shown and picks:                                            # decision time: from the offer to the first selection
            row.update(choice_available_at=shown, first_choice_selected_at=picks[0][0], final_choice_selected_at=picks[-1][0],
                       first_selected_side=picks[0][1], decision_rt_s=_seconds(shown, picks[0][0]),
                       final_selection_rt_s=_seconds(shown, picks[-1][0]), reselection_count=len(picks) - 1,
                       first_choice_changed=picks[0][1] != picks[-1][1])
        rows['trials'].append(row)
        if t.get('tap_events'):                                        # the trial against the same stretch of the best calibration attempt
            last = t['tap_events'][-1]['t_ms']
            rows['tap_trial_times'].append({'upload_id': uid, 'overall_ordinal': i, 'first_tap_ms': t['tap_events'][0]['t_ms'], 'last_tap_ms': last,
                                            'calibration_taps_same_time': sum(ms <= last for ms in best_taps) if best_taps else None})
    for key, measure in CALIBRATION.items():
        value = (person.get('calibration') or {}).get(key)
        if value is not None:
            rows['calibration'].append({'upload_id': uid, 'measure': measure, 'value': value})
    for f in run.get('block_fatigue', []):
        rows['fatigue'].append({'upload_id': uid, 'fatigue': f['fatigue'], 'modality': f['modality'], 'recorded_at': f['recorded_at'],
                                'top_level_phase': f.get('top_level_phase'), 'nested_phase': f.get('nested_phase'),
                                'minutes_from_run_start': _seconds(run['started_at'], f['recorded_at']) / 60})
    for section, answers in (('baseline', person.get('questionnaire')), ('post', run.get('post_everything_questionnaire'))):
        for item, value in (answers or {}).items():
            if item not in ('code', 'recorded_at'):                    # the participant code stays out of the tables
                rows['questionnaire'].append({'upload_id': uid, 'section': section, 'item': item, 'value': value})
    end = run.get('ended_at') or run['trials'][-1]['completed_at']
    rows['run_summary'].append({'upload_id': uid, 'status': run.get('status'), 'protocol_mode': run.get('protocol_mode'),
                                'task_order': run.get('task_order'), 'declared_trials': run.get('total_trials'),
                                'observed_trials': len(run['trials']), 'duration_min': _seconds(run['started_at'], end) / 60,
                                'bonus_euros': (run.get('reward_summary') or {}).get('bonus_euros')})


# ---------------------------------------------------------------- prepare
def _bool(s):
    return s.astype(str).str.lower().map({'true': True, 'false': False})


def _midpoint(s):
    return (s.min() + s.max()) / 2


def prepare(tables):
    """The data sets of the three models and the centring that was used.

    core     one row per core choice: hard (1 = harder option chosen), R = reward difference in coins and
             E = effort difference in steps of 10 points, both centred at the middle of the offers.
    ratings  one row per effort rating of the familiarisation: level_c = effort level in steps of 10 points, centred.
    fatigue  one row per fatigue rating: block (1 or 2), position within the block (t_c, centred) and the rating on the
             participant's own range (0 = own lowest, 1 = own highest rating; the questionnaire answer before the task counts).
    """
    trials, runs = tables['trials'], tables['run_summary']
    found = set(trials.modality.unique())
    if found != set(MODALITIES):
        raise DataError(f'The analysis compares tapping and gripping; the data hold the modalities {sorted(found)}.')
    order = runs.set_index('upload_id').task_order
    if not order.isin(['tap_first', 'grip_first']).all():
        raise DataError('run_summary.task_order must be tap_first or grip_first for every run.')
    first = order.str.replace('_first', '')

    c = trials[(trials.trial_kind == 'choice') & (trials.offer_category == 'core')].copy()
    if c.empty:
        raise DataError('No core choice trials (trial_kind = choice, offer_category = core).')
    c['hard'] = _bool(c.hard_chosen).astype(int)
    centre = {'reward': float(_midpoint(c.extra_reward)), 'effort': float(_midpoint(c.extra_effort_pct))}
    c['R'] = c.extra_reward - centre['reward']
    c['E'] = (c.extra_effort_pct - centre['effort']) / 10
    c['order'] = c.upload_id.map(order)
    core = c[['upload_id', 'modality', 'order', 'overall_ordinal', 'hard', 'extra_reward', 'extra_effort_pct', 'R', 'E',
              'hard_effort_pct', 'easy_effort_pct']].rename(columns={'upload_id': 'id'})
    both = core.groupby('id').modality.nunique()
    if (both < 2).any():
        raise DataError(f'These runs have core choices in one modality only: {sorted(both[both < 2].index)}.')

    f = trials[(trials.trial_kind == 'familiarization') & trials.subjective_effort_rating.notna()]
    centre['level'] = float(_midpoint(f.selected_effort_pct)) if len(f) else None
    ratings = pd.DataFrame({'id': f.upload_id, 'modality': f.modality, 'level': f.selected_effort_pct,
                            'level_c': (f.selected_effort_pct - (centre['level'] or 0)) / 10, 'rating': f.subjective_effort_rating})

    fat = tables['fatigue'].sort_values(['upload_id', 'recorded_at']).copy()
    if len(fat):
        fat['rating_no'] = fat.groupby('upload_id').cumcount() + 1
        fat['block'] = np.where(fat.modality == fat.upload_id.map(first), 1, 2)
        fat['position'] = fat.groupby(['upload_id', 'block']).cumcount() + 1
        fat['t_c'] = fat.position - (fat.position.max() + 1) / 2
        q = tables['questionnaire']
        before = q[(q.section == 'baseline') & (q['item'] == 'state_fatigue')].set_index('upload_id')['value'].astype(float)
        fat['baseline'] = fat.upload_id.map(before)
        low = np.fmin(fat.groupby('upload_id').fatigue.transform('min'), fat.baseline)
        high = np.fmax(fat.groupby('upload_id').fatigue.transform('max'), fat.baseline)
        fat['own_range'] = (fat.fatigue - low) / (high - low).replace(0, np.nan)
        fat['order'] = fat.upload_id.map(order)
    else:
        fat = fat.assign(rating_no=[], block=[], position=[], t_c=[], baseline=[], own_range=[], order=[])
    fatigue = fat[['upload_id', 'modality', 'order', 'rating_no', 'block', 'position', 't_c', 'fatigue', 'baseline', 'own_range']] \
        .rename(columns={'upload_id': 'id'})
    return {'core': core, 'ratings': ratings, 'fatigue': fatigue}, centre


def person(tables):
    """One row per participant: task order, the calibration measures and age, sex and handedness if they were asked."""
    p = tables['run_summary'][['upload_id', 'task_order']].set_index('upload_id')
    cal = tables['calibration'].pivot_table(index='upload_id', columns='measure', values='value', aggfunc='first')
    q = tables['questionnaire']
    base = q[q.section == 'baseline'].pivot_table(index='upload_id', columns='item', values='value', aggfunc='first')
    return p.join(cal).join(base[[c for c in ('age', 'sex', 'handedness') if c in base]]).reset_index()
