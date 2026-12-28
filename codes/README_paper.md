# Reproducing the results of the paper

0. `python codes/update_social_class.py`: social class of every household from the level of education per neighbourhood (CBS 85618NED, 2023). Already applied to the populations in `data/`. The share of workers of each class who work on Saturdays, for their usual hours, is in `system/saturday_work.csv` (CBS 86254NED, 2023).
1. `python codes/run_paper.py --thresholds survey --results paper_v3_survey`: complete model with the survey averages as mode-choice thresholds (ten population parts, both districts; about 8 min on two cores).
2. `python codes/calibration/calibrate.py options --results paper_v3_survey --work WORK`, then `de --free 1|3|14`, `profile`, `compare` and `cv`: calibration.
3. `python codes/run_paper.py --thresholds calibrated --results paper_v3`: complete model with the calibrated thresholds.
4. `python codes/paper_outputs.py --results paper_v3_survey --out results/paper_v3_outputs`: charging optimisation and all figures. The vehicle schedules, and therefore the charging results and maps, are identical with the calibrated thresholds.
5. `python codes/subcodes/Tests/sensitivity_cycling_access.py --out results/paper_v3_outputs/sensitivity`: comparison with the survey, cycling and charging access.
6. `python codes/calibration/replications.py --work WORK --n 100`: repeated mode choices, base thresholds and +-20 %.
7. `python codes/build_final_microdata.py --work WORK`: collects the microdata of the paper in `final_microdata/`; `python final_microdata/check_tables.py` recomputes its tables from them.

The paper reports the results of `paper_v3_survey` (no calibration); `paper_v3` is the calibrated reference. Thresholds: `system/mode_choice_thresholds.csv`. `results/100` was obtained with an earlier version of the code and is superseded; see `results/README.md`.
