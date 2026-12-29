# Results: which folder is which

| Folder | Content | Status |
|---|---|---|
| `../final_microdata/` | Microdata of the paper with clear names, and a script that recomputes its tables | **Start here** |
| `paper_v3_survey/` | Raw output of the model with the survey averages as thresholds | Results of the paper |
| `paper_v3_outputs/` | Figures, charging results and charging access | Results of the paper, except `sensitivity/cycling.csv`, a simplified test that is not in the paper |
| `calibration/` | Repeated mode choices, base thresholds and +-20 % | Results of the paper |
| `paper_v3/` | Raw output of the model with the calibrated thresholds | Reference only |

All folders come from the same run (December 29, 2026), with the inputs of `docs/INPUT_DATA.md`.

Results obtained with earlier versions of the code (`100/`, `figures_academic/`, `validation_outputs/`, `sensitivity_cycling_access/`) were removed because they do not match the paper. They remain in the history of the branch, up to commit `4cc93bb`.
