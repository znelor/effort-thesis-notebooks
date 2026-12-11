"""Analyse a tapping and gripping effort study:   python analyse.py PATH/TO/MY/DATA

The data folder holds the uploads of the app (*.json or *.json.gz) or the five tables of an earlier analysis.
Everything is written to a folder 'effort_results' next to the data (or to --out); open report.html there.
"""
import argparse
import sys

from effort import DataError, run

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', help='folder with the uploads of the app or with the tables')
    p.add_argument('--out', help="output folder (default: 'effort_results' next to the data folder)")
    p.add_argument('--min-id', type=int, help='leave out uploads with a smaller id (for example pilot runs)')
    p.add_argument('--exclude', type=int, nargs='*', default=(), help='upload ids to leave out')
    p.add_argument('--full', action='store_true', help='also run the slow parts (minutes to half an hour)')
    p.add_argument('--only', nargs='*', help='run only these sections (names: see effort/sections/__init__.py)')
    p.add_argument('--rscript', help='path to Rscript, if R is not found by itself')
    a = p.parse_args()
    try:
        run(a.data, out=a.out, min_id=a.min_id, exclude=a.exclude, rscript=a.rscript, full=a.full, only=a.only)
    except DataError as e:
        sys.exit(f'Stopped: {e}')
