# Reproducing the results of the paper

0. Input data, already applied to the populations in `data/` (meaning of every column: `docs/INPUT_DATA.md`):
   - `python codes/update_social_class.py`: social class of every household from the level of education per neighbourhood (CBS 85618NED, 2023). The share of workers of each class who work on Saturdays, for their usual hours, is in `system/saturday_work.csv` (CBS 86254NED, 2023).
   - `python codes/update_employment.py`: people without a place of work outside the home, from `system/employment.csv` (CBS 86089NED, 2023).
   - `python codes/update_licences.py`: people who can drive, with the shares of `pop_archetypes_citizen.xlsx`.
   - `python codes/update_cars.py`: cars of each household, with the values of `stats_trans.xlsx`.
1. `python codes/run_paper.py --thresholds survey --results paper_v3_survey`: complete model with the survey averages as mode-choice thresholds (ten population parts, both districts; about 8 min on two cores).
2. `python codes/calibration/calibrate.py options --results paper_v3_survey --work WORK`, then `de --free 1|3|14`, `profile`, `compare` and `cv`: calibration.
3. `python codes/run_paper.py --thresholds calibrated --results paper_v3`: complete model with the calibrated thresholds.
4. `python codes/paper_outputs.py --results paper_v3_survey --out results/paper_v3_outputs`: charging optimisation (the week is simulated twice in succession and the second one is evaluated; about half an hour) and all figures. The vehicle schedules, and therefore the charging results and maps, are identical with the calibrated thresholds.
5. `python codes/subcodes/Tests/sensitivity_cycling_access.py --out results/paper_v3_outputs/sensitivity`: comparison with the survey, cycling and charging access.
6. `python codes/calibration/replications.py --work WORK --n 100`: repeated mode choices, base thresholds and +-20 %.
7. `python codes/build_final_microdata.py --work WORK`: collects the microdata of the paper in `final_microdata/`; `python final_microdata/check_tables.py` recomputes its tables from them.

The paper reports the results of `paper_v3_survey` (no calibration); `paper_v3` is the calibrated reference. Thresholds: `system/mode_choice_thresholds.csv`. See `results/README.md` for the content of each folder.
