# Corrected bugs

Results in `results/100` were obtained before these corrections. Each model bug marked with * has a test in `tests/test_model.py`.

## Model

| Bug | Effect | Now |
|---|---|---|
| B1* Latitude and longitude were swapped when measuring distances | East-west trips up to 60 % too long; affected time, energy, cost, CO2 and mode choice | Correct distance |
| B2* WP3: a misplaced parenthesis | Owning an EV or having children only counted for the class `Working` | Counts for all classes |
| B4* Errands were searched with the distance to work | Errands at the wrong distances | They use `dist_poi` |
| B5* Downloads always requested Utrecht and Kanaleneiland | Wrong area elsewhere | The requested area |
| B6* The `dist` column of work rows held another value or "Error" | Unreliable column | Straight-line distance from home to work |
| B7* Returning from an errand outside the map used the distance to work | Outbound and return trips differed | Same distance both ways |
| B10* With sigma 0, a fixed closing time was treated as a probability | 0 or 1 instead of the time | The time |
| B12 On Linux, parallel processes shared the same random sequence | Families with identical draws | Independent draws |

## Analysis scripts (`codes/subcodes/Tests/`)

Names of the scripts at the time. They have since been merged into a few general ones (see `README.md`).

| Script | Bug |
|---|---|
| `paper imagen mapa consumos grid.py` | Energy was spread over all the buildings of an electrical node, or over the whole city when the node was unknown. It now goes to the building where the car is parked. Dwellings per cell counted offices and car parks |
| `no rules charging optimization_v2.py`, `_v3.py` | Arrival at the first destination was used as the departure from home; days without trips counted as departures at midnight |
| `no rules charging optimization_v3.py`, `charging_mix_home_vs_work.py` | All the charging of a car was placed in the cell of its first day |
| `charging_mix_home_vs_work.py` | Work sessions were never found ("WOS" instead of "WoS"); results were divided by 10 and part `s010` was lost |
| `no rules charging optimization.py`, `_v2.py`, behaviour graphs | Looked for `s10` instead of `s010` |
| `franjas horarias.py` | Seven days were added up as one |
| `reuso vehiculos.py` | Mixed different days; occupancy was always 0 |
| `Validation with seeds.py` | Mixed the seven days; cost and CO2 only counted the last trip |
| `WoS_assignation_evaluation.py` | Metres multiplied by 1,000 |
| `Choice modeling*.py` | Used a single day per person |

## Known and left unchanged

- WP3 (B11): the time of the current transport includes walking and that of the alternatives does not. This is a modelling decision.
- `Service_closing` has maximum and minimum swapped in the archetype file (B9); it has no effect because that schedule is not used.
