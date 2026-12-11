# Effort analysis: tapping and gripping

Analyses a study run with the effort app (tapping on the phone and gripping the handheld gripper). You name the folder with your data; the code reads them, runs every analysis of the thesis and writes a report.

```
python analyse.py PATH/TO/MY/DATA
```

Then open `effort_results/report.html`, which lies next to your data folder. A run takes two to four minutes; with `--full` it also does the long computations (about half an hour on 16 cores).

To try it without own data: `python analyse.py example_data` (24 simulated participants).

## What you need

- Python 3.10 or newer with `pandas`, `numpy`, `scipy` and `matplotlib`: `pip install -r requirements.txt`
- R 4 or newer with `lme4`, `lmerTest` and `jsonlite`. In R: `install.packages(c("lme4", "lmerTest", "jsonlite"))`

R is found by itself if it is on the PATH or in its usual install folder. Otherwise pass it: `--rscript "C:\Program Files\R\R-4.5.0\bin\Rscript.exe"`.

## Your data

The data folder holds one of two things.

1. **The uploads of the app**: one `.json` or `.json.gz` file per run, as the study server stores them. A run is analysed when it was recorded in study mode and all its trials are there. Test runs and aborted runs are left out, and the report lists them. Use the uploads if you have them: some analyses need the tap times and the force trace, which only the uploads hold.
2. **Tables**: `trials.csv`, `calibration.csv`, `fatigue.csv`, `questionnaire.csv`, `run_summary.csv`. Every analysis writes these tables to `effort_results/tables/`. To correct something by hand (a questionnaire answer, a run to drop, a measure to add), edit a copy of the tables and analyse that folder. `example_data/` shows the columns the main analysis needs.

A measure the app does not record (hand span, for example) can be added as rows of `questionnaire.csv` with `section` = `baseline`; the participants section then relates it to the cost of effort.

| Option | Meaning |
|---|---|
| `--out FOLDER` | where to write the results (default: `effort_results` next to the data folder) |
| `--min-id 344` | leave out uploads with a smaller id, for example pilot runs |
| `--exclude 365 366` | leave out single uploads by id |
| `--full` | also run the long computations |
| `--only choice_model ratings` | run only the named sections (and the ones they need) |
| `--rscript PATH` | path to Rscript |

## What you get

| File | Content |
|---|---|
| `report.html` | all sections with their numbers and figures |
| `results.json` | every number of the report, by section |
| `figures/` | the figures as PNG and PDF |
| `tables/` | the tables built from your data |
| `models/` | the data sets the models were fitted on and the model output |

## The sections

Each section is one file in `effort/sections/` (with an `.R` file of the same name if it fits models). The order is in `effort/sections/__init__.py`.

| Section | What it reports |
|---|---|
| `sample` | participants, trials, successful trials, check offers |
| `calibration` | maximum grip force, sustained grip, calibrated tap count |
| `calibration_checks` | calibration attempts, best trial against the calibrated value, success per effort level |
| `choices` | share of harder-option choices per modality |
| `choice_model` | baseline, reward slope and effort slope per modality; the cost of effort k and the ratio of gripping to tapping |
| `robustness` | choice consistency, baseline, the ratio per modality order, per block, with other random effects, without participants at ceiling; with `--full` a bootstrap over participants |
| `execution` | trial durations; time and intensity per effort level; the cost split into a price of time and a price of intensity |
| `ratings` | rating model of the effort ratings |
| `ratings_checks` | modality difference per effort level, ratings per participant, the choice model in units of felt effort |
| `fatigue` | fatigue model |
| `fatigue_checks` | choices by fatigue tertile, the modality switch, the final questionnaire |
| `ceiling` | participants who chose the harder option in at least 95% of the choices |
| `cost_shape` | linear cost against a curved cost and against separate weights for the two options |
| `cost_shape_full` | only with `--full`: fit grid, power per modality, held-out predictions, simulation |
| `response_times` | decision times per modality |
| `participants` | cost of effort per participant; participant measures against the cost of effort |
| `overview` | the cost ratio under every model of the run, side by side |

A section that the data do not allow is left out. This happens with tables that lack columns (decision times, force, tap intervals) and with studies that did not ask a questionnaire.

## The main quantities

**Choice model.** A logistic mixed model of the core choices: the harder option was chosen or not. Each modality has a baseline, a reward slope (per coin of reward difference) and an effort slope (per 10 points of effort difference). Each participant has an own baseline per modality, an own reward slope and an own effort slope. Reward difference and effort difference are centred at the middle of the offers.

**Cost of effort, k.** The effort slope divided by the reward slope, with the sign turned: the coins that outweigh 10 points of effort. The analysis reports k per modality and the ratio of gripping to tapping with a 95% CI and a test against 1 (delta method on the log scale).

**Rating model.** A linear mixed model of the effort ratings of the familiarisation: modality by effort level, all effects varying between participants.

**Fatigue model.** A linear mixed model of the fatigue ratings: modality, position of the rating within the modality, block and modality order. Each rating is on the participant's own range (0 = own lowest, 1 = own highest rating).

The report marks a model whose fit is singular or did not converge. This happens with few participants.

## Two more commands

They use data that are not your own, so they are not part of the main run.

- `python hewitt_reanalysis.py PATH/TO/HEWITT_DATA` fits the linear-cost model and the model with two weights to the published data of Hewitt et al. (2025). The docstring of the file names the source and the files the folder must hold.
- `python population_comparison.py PATH/TO/MY/DATA --reference REFERENCE.csv` compares the sample (age, sex, grip strength) with a reference population. The docstring describes the reference file. Grip strength in kg needs `--units-per-kg`; without it the comparison uses ratios that have no unit.

## The code

| File | Does |
|---|---|
| `analyse.py` | the command above |
| `analysis.ipynb` | the same in a notebook: set `DATA` in the first cell and run all cells |
| `effort/__init__.py` | `run()`: reads the data and runs the sections |
| `effort/data.py` | reads the uploads or the tables and prepares the data sets of the models |
| `effort/common.R` | start of every R script: packages, the choice model, the cost of effort |
| `effort/sections/` | the sections |
| `effort/figures.py`, `effort/report.py` | figure style and the four basic figures; the HTML helpers |
| `effort/extras/` | code of the two extra commands |
| `make_example_data.py` | writes the simulated `example_data/` |

From Python: `from effort import run; r = run('PATH/TO/MY/DATA')`. `r['results']` holds the numbers by section, `r['figures']` the figures.

To add an analysis, write `effort/sections/<name>.py` with `TITLE` and `run(ctx)` and add the name to `ORDER`.

## Checked against the thesis

Run on the thesis data (31 participants), the pipeline gives the reported values of the choice model, k and the ratio (1.55 [1.09, 2.21]), the rating model and the fatigue model to all digits, from the tables and from the uploads. The other sections agree with the thesis with these exceptions:

- Confidence limits and p values of some secondary models differ in the last printed digit (fatigue tertiles, cost shape, first modality only). The estimates agree.
- The gripping part of the time and intensity analysis agrees when the data are uploads; from tables without the force trace it uses the trial duration and the mean held force, and the numbers differ.
- The simulation of the cost shape runs 100 data sets, the thesis 150.
- Corrections made by hand in the thesis data (one questionnaire, one tapping calibration taken from a restarted run) are not in the uploads. Apply them in the tables.

## Limits

- The analysis compares the two modalities of the app, `tap` and `grip`. Each participant needs choices in both.
- Exclusions that rest on notes of the experimenter (doubts about a calibration) cannot be computed; use `--exclude`.
