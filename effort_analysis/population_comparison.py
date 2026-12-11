"""Compare the sample with a reference population: age, sex and grip strength.

    python population_comparison.py PATH/TO/MY/DATA --reference PATH/TO/REFERENCE.csv [--out FOLDER]

PATH/TO/MY/DATA is the folder that analyse.py takes (the uploads of the app or the five tables). Age and sex come from
the questionnaire before the task, grip strength is the maximum grip force of the calibration.

A reference file is a CSV with one row per person of the reference population, or one row per group of people:
    sex       female or male
    age       years
    grip_kg   maximum grip strength in kg
    weight    number of people the row stands for (leave the column out if every row is one person)
Every column is optional; what a file does not hold is not compared. Several reference files can be named after
--reference; each gets its own table and figure.

Grip strength: the app stores the grip force in sensor units, and the data hold no conversion to kg. Without a
conversion the sample and the reference are each divided by the mean of their own women, so the ratio of men to women
and the spread are compared, not the level. With --units-per-kg (sensor units per kg, from a calibration of the gripper
with known weights) grip strength is also compared in kg.

The references of the thesis (effort/extras/population.py builds both files from public files saved by hand; this
script downloads nothing):
    grip strength   NHANES 2011 to 2014, adults aged 18 to 40, best of six grip trials. From Python:
                        from effort.extras.population import nhanes_reference
                        nhanes_reference(['MGX_G.xpt', 'MGX_H.xpt'], ['DEMO_G.xpt', 'DEMO_H.xpt']).to_csv('nhanes_grip_18_40.csv', index=False)
    age and sex     adults in Germany on 1 January 2024 (Eurostat table demo_pjan, saved as JSON):
                        from effort.extras.population import eurostat_reference
                        eurostat_reference('demo_pjan_DE_2024.json').to_csv('germany_2024.csv', index=False)
The docstrings of the two functions name the web addresses of the public files.

Results: report.html, results.json and figures/ in a folder 'population_results' next to the data (or in --out).
"""
import argparse
import sys

from effort import DataError
from effort.extras.population import run

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', help='folder with the uploads of the app or with the tables')
    p.add_argument('--reference', nargs='+', required=True, help='one or more reference files (CSV, see above)')
    p.add_argument('--out', help="output folder (default: 'population_results' next to the data folder)")
    p.add_argument('--units-per-kg', type=float, help='sensor units of the gripper per kg of grip force')
    p.add_argument('--min-id', type=int, help='leave out uploads with a smaller id (for example pilot runs)')
    p.add_argument('--exclude', type=int, nargs='*', default=(), help='upload ids to leave out')
    a = p.parse_args()
    try:
        run(a.data, a.reference, out=a.out, units_per_kg=a.units_per_kg, min_id=a.min_id, exclude=a.exclude)
    except DataError as e:
        sys.exit(f'Stopped: {e}')
