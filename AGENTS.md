# Guide for AI coding assistants

CogniCity is an agent-based model of the weekly mobility of a district. Start with `README.md` for the purpose; this file has what you need to change the code safely.

## Commands

```bash
pip install -r requirements.txt
python -m unittest discover tests        # under a minute; uses data/s01, writes nothing to results/
python codes/CogniCity.py "Otxarkoaga" --city Bilbao --population 1000        # new area: needs the internet
python codes/CogniCity.py "Oog in Al" --scenario s01 --results-folder /tmp/x  # existing area: offline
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
| `s01` to `s010` | Ten parts of one population |
| `mjkm` in the schedules | Energy of the trip in MJ (not per km) |
| `TEA [kWh]` | Energy used by the vehicle in the day, in kWh |
| `ubication` | Location (a column name in the data) |

## Rules that are easy to break

- **Parts are added up, not averaged.** Each person is in one part. The last one is `s010`.
- **Schedules are weekly.** Always group by `day` too; `in` and `out` are minutes from midnight of that day.
- **`*_quantified_24` files are cumulative.** The daily total is the last slot, not the sum.
- **Coordinates are `(lat, lon)`** in `haversine_m`, but `(lon, lat)` in shapely and GeoJSON.
- **Distances are in metres** in `dist_*` columns and in kilometres in the mode-choice thresholds.
- **Random order matters.** The same seed must give the same result with any number of processes. Adding or removing a random draw changes every later result.
- **Column names, Excel sheet names and archetype names are data.** Renaming one breaks the saved populations and the analysis scripts.
- **Existing results are not recomputed.** Use a new `results_folder` when testing a change.
- The model rewrites `data/<scenario>/<area>/population/pop_building.parquet` when it runs; do not commit that by accident.

## Conventions

- Code, comments, messages and commits in English.
- Loop over plain dictionaries and lists inside the family loop; build the DataFrame at the end. Appending rows or filtering DataFrames per trip makes the model thousands of times slower.
- When you fix a bug, add a test that fails without the fix.
- No study area, city or path may be written in the code: they are options.
- The model must never wait for an answer or open a window. Figures belong in `Tests/`.
- Every request to Overpass goes through `osm_server.ask`, one at a time. The servers are shared: do not call them in tests or in parallel.
- Problems that the user can solve raise `StudyAreaError` with a message that says what to do.
- Compare before and after with the same seed when a change should not alter results.
