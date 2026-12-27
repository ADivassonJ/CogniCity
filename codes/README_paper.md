# Reproducing the results of the paper

1. `python codes/calibration/calibrate.py options --results 100 --work WORK` and then `de`, `profile`, `compare`, `cv`: calibration of the mode-choice thresholds.
2. `PYTHONHASHSEED=0 python codes/run_paper.py --results paper_v2`: complete model for the ten population parts of both districts (about 2.5 h on two cores).
3. `python codes/paper_outputs.py --results paper_v2 --out results/paper_v2_outputs`: charging optimisation, figures and validation tables.
4. `python "codes/subcodes/Tests/sensitivity_cycling_access.py" --results paper_v2 --charging results/paper_v2_outputs/grid_results_summary_min.json --out results/paper_v2_outputs/sensitivity`: cycling and charging access.

`results/100` holds the results obtained before the calibration; `results/paper_v2` those of the calibrated model.
The hourly citizen files (`*_schedule_citizen_quantified_24.xlsx`) are not stored; step 2 generates them.
