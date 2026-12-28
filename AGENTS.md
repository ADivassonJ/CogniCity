# Guide for AI coding assistants

## STOP: checks before publishing

Requested by the author on 2026-12-28. Before creating the public repository, a release, or merging into `main`, **stop and tell the author** if any item is pending. Do not publish first and correct later. Delete this section once everything is done.

- [ ] **Base case = data of the paper.** The tables of `system/base_case/` must be the final archetype tables of Kanaleneiland used in the published paper. They are being improved in the paper branch (`paper-v2` on 2026-12-28, `data/s0*/Kanaleneiland/archetypes/`), and those in this branch have not been updated. Ask the author which branch and folder are final, compare the 8 tables value by value, report the differences, and copy them after the author agrees.
- [ ] **Model = model of the paper.** Changes made to the model in the paper branch must also be here, or the same data would give other results. Compare the code of both branches and report the differences. Known on 2026-12-28: children attend school only from Monday to Friday (`b698ac4`), and the calibrated mode-choice thresholds are read from `system/mode_choice_thresholds.csv` (`1da7a7f`, `4f3d805`). Then update `docs/MODEL.md` (sections 6.1, 7.2 and 14).
- [ ] **Data of the paper available to anyone.** The exact inputs, code version, seeds and results of the paper must be public in one place (a `paper` branch, a DOI, or both), linked from the README, so that every number can be traced.
- [ ] **DOI and licence.** Replace `[DOI TO BE ADDED HERE]` (README and `BASE_CASE_NOTICE` in `CogniCity.py`) and add a licence.

CogniCity is an agent-based model of the weekly mobility of a district. Start with `README.md` for the purpose and `docs/MODEL.md` for the methods and assumptions; this file has what you need to change the code safely.

## Commands

```bash
pip install -r requirements.txt
python -m unittest discover tests        # under a minute; offline, with an imaginary town
python codes/CogniCity.py "Kanaleneiland" --city Utrecht --population 1000 --base-case
```

## Code map (`codes/subcodes/`)

| File | Role |
|---|---|
| `study_area.py` | Name of a district -> boundary and surroundings (Nominatim), saved in `maps/area.geojson` |
| `osm_server.py` | Requests to the Overpass servers: retries, waits, rejection of partial answers |
| `osm_buildings.py` | Download of the buildings and services, and their types |
| `Documents_initialisation.py` | Paths, archetypes, buildings, synthetic population |
| `Daily_schedule_definition.py` | Day loop, `.pkl` checkpoint per day, weekly Excel files |
| `todo_list.py` | What each citizen does each day and where |
| `vehicle_choice_model.py` | `TripCalculator` (distance, time, cost, CO2), mode choice, schedules |
| `wp3_model.py` | Optional V2G adoption model |
| `results_clean.py`, `results_scenario.py` | Hourly tables, daily statistics |
| `tools_spatial.py` | `BuildingIndex`, distances, search in a ring |
| `tools_stats.py` | `ArchetypeSampler`, seeds |
| `tools_parallel.py` | `run_by_family`: serial or multi-process |
| `tools_excel.py` | Fast Excel input and output |
| `Tests/common.py` | Options, results, colours and maps shared by the analysis scripts |

Flow: `CogniCity()` -> `Documents_initialisation` -> `Daily_schedule_definition` (for each day: `todolist_family_creation`, then `vehicle_choice_model`) -> `results_clean` -> `results_scenario`.

## Vocabulary

| Term | Meaning |
|---|---|
| `WoS` | Work or study |
| `Dutties` | Errands (the spelling is part of the data: do not correct it) |
| `Home_out`, `Home_in` | Leaving home, coming back |
| `virtual...` in `osm_id` | Place outside the map; it has no coordinates |
| `c_arch_0` to `c_arch_4` | Adult man, adult woman, child, elderly, youth |
| `f_arch_N` | Family type |
| `PC_`, `UB_`, `CS_` | Private car, urban bus, shared car |
| `mjkm` in the schedules | Energy of the trip in MJ (not per km) |
| `TEA [kWh]` | Energy used by the vehicle in the day, in kWh |
| `ubication` | Location (a column name in the data) |

## Rules that are easy to break

- **Parts are added up, not averaged.** If a population was simulated in parts (subfolders of `--results`), each person is in only one.
- **Schedules are weekly.** Always group by `day` too; `in` and `out` are minutes from midnight of that day.
- **`*_quantified_24` files are cumulative.** The daily total is the last slot, not the sum.
- **Coordinates are `(lat, lon)`** in `haversine_m`, but `(lon, lat)` in shapely and GeoJSON.
- **Distances are in metres** in `dist_*` columns and in kilometres in the mode-choice thresholds.
- **Random order matters.** The same seed must give the same result with any number of processes. Adding or removing a random draw changes every later result.
- **Column names, Excel sheet names and archetype names are data.** Renaming one breaks the saved populations and the analysis scripts.
- **Existing results are not recomputed.** Use a new `results_folder` when testing a change.
- `data/` and `results/` are made by the program and are not in the repository. Do not add them.
- **The base case never replaces data silently.** Copying it needs `base_case=True`, `--base-case` or the answer of the user.

## Conventions

- Code, comments, messages and commits in English.
- Loop over plain dictionaries and lists inside the family loop; build the DataFrame at the end. Appending rows or filtering DataFrames per trip makes the model thousands of times slower.
- When the behaviour changes, update `docs/MODEL.md` in the same commit. It describes what the code does, with its values.
- When you fix a bug, add a test that fails without the fix.
- No study area, city or path may be written in the code: they are options. (`AREA_THRESHOLDS` is an old exception: do not add more.)
- Only `CogniCity.py` asks questions, before the work starts. The model never waits for an answer or opens a window. Figures belong in `Tests/`.
- Every request to Overpass goes through `osm_server.ask`, one at a time. The servers are shared: do not call them in tests or in parallel.
- Problems that the user can solve raise `StudyAreaError` with a message that says what to do.
- Compare before and after with the same seed when a change should not alter results.
