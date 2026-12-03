# Result notebooks

30 November 2026. One notebook per section of the thesis that reports results. Each notebook holds the text of the section, the scripts and output files its numbers come from, a table that puts every printed value next to the computed one, and the code of its figures.

Every notebook starts with `from thesis_lib import *`. `thesis_lib.py` is the only shared file: paths and plot style, the loaders for the data and the saved model output, and the call of the R and Python scripts.

| Notebook | Thesis | Scripts in `2_analysis/models/` | Figures |
|---|---|---|---|
| `01_calibration` | Results, Calibration | (`upstream/analysis.R`) | calibration |
| `02_choices` | Results, Choices | `upstream/analysis.R` | |
| `03_reward_and_effort_H1_H2` | Results, Reward and effort | `upstream/analysis.R`, `upstream/cost_model_ladder.R`, `results_v5_m1_person.R`, `results_v5_shape.R` | m1_observed, m1_effects |
| `04_cost_of_effort_H3` | Results, The cost of effort, with Noise, Baseline, Robustness, Task order | `upstream/analysis.R`, `choice_consistency.R`, `results_v5_shape.R`, `results_v5_models.R`, `upstream/effort_metrics_checks.R`, `hl_combined_cost.R`, `comment_checks.R` | cost_line |
| `05_what_a_level_changed` | Results, What a level changed | `results_v5_extras.py` | level_changed |
| `06_felt_effort` | Results, Felt effort | `upstream/analysis.R`, `upstream/effort_metrics_checks.R`, `results_v5_models.R` | rating_model, rating_boxplot, rating_individuals, felt_effort |
| `07_fatigue` | Results, Fatigue | `upstream/analysis.R`, `results_v5_models.R`, `results_v5_extras.py` | fatigue_tertiles, fatigue_course, fatigue_position, fatigue_task_switch |
| `08_shape_of_the_cost` | Results, The shape of the cost; Appendix A, all "Cost shape" paragraphs | `upstream/cost_model_ladder.R`, `results_v5_shape*.R`, `results_v5_models.R`, `hl_combined_cost.R`, `comment_checks.R`, `role_check_simulation.R`, `results_v5_shape_person_measures.py` | cost_shape, cost_shape_weights, cost_shape_person, fit_grid, choice_heatmap |
| `09_ceiling` | Results, Ceiling | none (from the data) | ceiling |
| `10_model_overview_and_participant_measures` | Appendix A, body measures and calibration doubts | `results_v5_models.R` | model_overview_full, body_measures |
| `11_time_and_intensity` | Appendix C, time and intensity | `time_intensity_prices.R` | time_intensity_prices |
| `12_response_times` | Appendix C, Response times | `choice_response_times.py` | |
| `13_exchange_rates_per_participant` | Appendix C, Exchange rates per participant | `person_k_per_task.R`, `comment_checks.R` | cost_per_person |
| `14_fatigue_item` | Appendix C, What the fatigue item measured | none (from the data) | |
| `15_hewitt_reanalysis` | Appendix A, same pattern in other data | `upstream/hewitt_models.R` (data in the main project) | |
| `16_sample_vs_population` | Methods, Participants | `reference_population.py` | sample_vs_population |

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

About one minute. The figure code in the notebooks is a copy of the files in `2_analysis/figures/`; the notebooks draw the figures and write no image files. `build_all.sh` and the results document do not use this folder.
