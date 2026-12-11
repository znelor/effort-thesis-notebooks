# Result notebooks

9 December 2026. One notebook per section of the thesis that reports results. Each notebook holds the text of the section as it stands in the thesis document on that day, with its section and figure numbers, the scripts and output files its numbers come from, a table that puts every printed value next to the computed one, and the code of its figures.

To analyse **your own data** from the effort app, use [`effort_analysis/`](effort_analysis/README.md): one command that takes the folder with the data and writes a report. It runs on its own and covers the analyses of the thesis, one section each. The notebooks below document the results of the thesis as reported and need the files of the thesis project.

Every notebook starts with `from thesis_lib import *`. `thesis_lib.py` is the only shared file: paths and plot style, the loaders for the data and the saved model output, and the call of the R and Python scripts.

| Notebook | Thesis | Scripts in `2_analysis/models/` | Figures (number in the thesis, script) |
|---|---|---|---|
| `01_calibration` | Results 3.1, calibration | (`upstream/analysis.R`) | 3.1 `calibration` |
| `02_choices` | Results 3.2, choices | `upstream/analysis.R` |  |
| `03_reward_and_effort_H1_H2` | Results 3.3, reward and effort (first and second hypothesis) | `upstream/analysis.R`, `upstream/cost_model_ladder.R`, `results_v5_m1_person.R`, `results_v5_shape.R` | 3.2 `choice_model` |
| `04_cost_of_effort_H3` | Results 3.4, cost of effort (third hypothesis); Appendix A.1, Noise, Baseline, Robustness, Modality order | `upstream/analysis.R`, `choice_consistency.R`, `results_v5_shape.R`, `results_v5_models.R`, `upstream/effort_metrics_checks.R`, `hl_combined_cost.R`, `comment_checks.R` | 3.2F (drawn in `03`) |
| `05_what_a_level_changed` | Results 3.5, time and force per effort level | `results_v5_extras.py` | 3.3 `level_changed` |
| `06_felt_effort` | Results 3.6, effort ratings | `upstream/analysis.R`, `upstream/effort_metrics_checks.R`, `results_v5_models.R` | 3.4 `rating_model`, A.3 `rating_boxplot`, A.4 `rating_individuals`, A.5 `felt_effort` |
| `07_fatigue` | Results 3.7, fatigue | `upstream/analysis.R`, `results_v5_models.R`, `results_v5_extras.py` | 3.5 `fatigue_tertiles`, A.6 `fatigue_course`, A.7 `fatigue_position`, A.8 `fatigue_task_switch` |
| `08_shape_of_the_cost` | Results 3.9, shape of the cost; Appendix A.1, all "Cost shape" paragraphs but the reanalysis | `upstream/cost_model_ladder.R`, `results_v5_shape*.R`, `results_v5_models.R`, `hl_combined_cost.R`, `comment_checks.R`, `role_check_simulation.R`, `results_v5_shape_person_measures.py` | 3.7 `cost_shape`, A.9 `cost_shape_weights`, A.10 `cost_shape_person`, A.11 `choice_heatmap`, A.12 `fit_grid` |
| `09_ceiling` | Results 3.8, ceiling | `choice_response_times.py` | 3.6 `ceiling` |
| `10_model_overview_and_participant_measures` | Appendix A.1, body measures and calibration doubts | `results_v5_models.R` | A.13 `model_overview_full`, A.2 `body_measures` |
| `11_time_and_intensity` | Appendix C.1, time and intensity | `time_intensity_prices.R` | C.1 `time_intensity_prices` |
| `12_response_times` | Appendix C.2, response times | `choice_response_times.py` |  |
| `13_exchange_rates_per_participant` | Appendix C.3, exchange rates per participant | `person_k_per_task.R`, `comment_checks.R` | A.1 `cost_per_person` |
| `14_fatigue_item` | Appendix C.4, fatigue rating and final questionnaire | none (from the data) |  |
| `15_hewitt_reanalysis` | Appendix A.1, reanalysis of published data | `upstream/hewitt_models.R` (data in the main project) |  |
| `16_sample_vs_population` | Methods 2.1, participants | `reference_population.py` | 2.1 `sample_vs_population` |

## Saved output and refits

The notebooks read the saved output in `2_analysis/model_output/`. These are the values the thesis reports.

To run a script again, set `REFIT = True` in a notebook, or call the library:

```python
from thesis_lib import *
refit('choice_consistency.R')              # runs Rscript; needs R with lme4, dplyr, jsonlite
compare('choice_consistency.json')         # saved output against the refit
output('choice_consistency.json', fresh=True)
```

A refit runs in `8_notebooks/_refit/`, a copy of the project layout, and never overwrites the saved output. The folder can be deleted at any time. `SCRIPTS` in `thesis_lib.py` lists every script with the files it writes and its run time. The long runs (`upstream/analysis.R`, `upstream/cost_model_ladder.R`, `results_v5_models.R`) are not part of `REFIT = True`; call them by hand.

Some output files have no script in this folder; they were written in the main project (`NO_SCRIPT_HERE` in `thesis_lib.py`). The notebooks name them.

## Run all notebooks

```
cd 8_notebooks && for f in *.ipynb; do python3 -m nbconvert --to notebook --execute --inplace "$f"; done
```

About one minute. The figure code in the notebooks is a copy of the files in `2_analysis/figures/`; `6_thesis/revision/sync_notebooks_2.py` wrote the text, the figure numbers, the captions and the figure code from the thesis document of 9 December 2026. The thesis calls tapping and gripping the two modalities and reports means and SDs; the notebooks do the same. The models are named as in the thesis (choice model or linear-cost model, rating model, fatigue model); the output files and the R scripts keep the keys `M1`, `M0` and `M2`. The notebooks draw the figures and write no image files. `build_all.sh` and the results document do not use this folder.
