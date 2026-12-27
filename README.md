# CogniCity: agent-based simulation of urban mobility and electric vehicle charging

CogniCity simulates what every inhabitant of a district does during a week: where they go, how they travel, and when and where their electric cars need to charge. It is an open agent-based model (ABM) in Python for researchers, city planners and energy analysts who have **little local data**: it needs OpenStreetMap, aggregate demographics and a small travel survey, not mobile-phone traces or smart-meter data.

**What you get:** daily activity schedules, transport mode choice, travel time, cost, energy use and CO2 emissions per person and vehicle, and EV charging demand at 100 m resolution.

**Study areas included:** Kanaleneiland and Oog in Al (Utrecht, the Netherlands).

## Quick start

```bash
git clone --depth 1 https://github.com/ADivassonJ/CogniCity.git
cd CogniCity
pip install -r requirements.txt
cd codes
python -c "from CogniCity import CogniCity; CogniCity(0, 'Oog in Al', False, scenario='s01', n_jobs=1, seed=1, results_folder='../results/my_first_run')"
```

This simulates one week of an existing synthetic population (about 400 people) and writes Excel files to `results/my_first_run/`. It takes less than a minute. The repository is large; `--depth 1` skips the history.

## How it works

```mermaid
flowchart LR
    A[Archetypes<br/>and statistics] --> C[Synthetic population]
    B[OpenStreetMap<br/>buildings] --> C
    C --> D[Daily to-do list]
    D --> E[Transport choice]
    E --> F[Schedules of citizens<br/>and vehicles]
    F --> G[Hourly results<br/>and statistics]
    F --> H[EV charging<br/>per 100 m cell]
```

1. **Synthetic population.** Citizens of five archetypes (adult men, adult women, children, elderly, youth) are grouped into families, and each family gets a home and vehicles.
2. **Daily to-do list.** Each citizen gets work or study (`WoS`) and errands (`Dutties`), with opening hours and places at realistic distances.
3. **Transport choice.** Each citizen walks, takes public transport or drives, with probabilities that depend on distance and archetype. The cars of a family are shared by its members.
4. **Results.** Arrival and departure times, energy, cost and CO2 for each trip, plus hourly tables and daily statistics.
5. **Optional V2G module (WP3).** Decides who would switch to an electric vehicle with vehicle-to-grid and plug it in.

The charging scripts in `codes/subcodes/Tests/` turn the schedules into charging power per minute and per 100 m cell, with and without delayed (optimised) charging.

## Using it

```python
from CogniCity import CogniCity          # run from the codes/ folder

CogniCity(
    population=400,          # citizens to create (ignored if the population already exists)
    study_area="Oog in Al",  # see codes/subcodes/study_areas.py
    WP3_active=False,        # V2G adoption module
    scenario="s01",          # reads data/s01/, writes results/s01/
    days=("Mo", "Tu"),       # default: the whole week
    n_jobs=1,                # parallel processes (None = automatic)
    seed=42,                 # same seed, same results
)
```

If the results already exist in the output folder, nothing is recomputed: choose another `results_folder` or delete them first.

| Output file | One row per |
|---|---|
| `<area>_todolist.xlsx` | citizen, day and activity |
| `<area>_schedule_citizen.xlsx` | citizen, day and trip, with time, cost, energy and emissions |
| `<area>_schedule_vehicle.xlsx` | vehicle, day and stop |
| `<area>_schedule_*_quantified_24.xlsx` | agent, day and hour (values accumulated through the day) |
| `<area>_daily_total_stats_inferred_24.xlsx` | statistics of the daily totals, by archetype, family type and social class |

## Repository layout

| Path | Contents |
|---|---|
| `codes/CogniCity.py` | Entry point |
| `codes/subcodes/` | The model: population, to-do list, transport choice, V2G, results |
| `codes/subcodes/Tests/` | Analysis and figure scripts (charging, maps, validation). They are not unit tests |
| `data/<scenario>/<area>/` | Archetypes, maps and synthetic population |
| `system/system_management.xlsx` | Which activities each social class does on each day |
| `results/` | Simulation results |
| `tests/` | Automatic checks: `python -m unittest discover tests` |
| `AGENTS.md` | Guide for AI coding assistants, also useful for people |

In this repository, `s01` to `s010` are **ten parts of the same population**, not ten scenarios: add them up to get the whole district. The last one is `s010`, not `s10`.

## Adapting it to another area

1. Add the boundary and the city to `codes/subcodes/study_areas.py`.
2. Copy an existing `data/<scenario>/<area>/` folder without `population/`, and edit the Excel files in `archetypes/` with your demographics, vehicles and habits.
3. Run `CogniCity(...)` with an internet connection: buildings are downloaded from OpenStreetMap and the population is created.

Working with an AI assistant? Point it to `AGENTS.md` first.

## Limits

- Distances are straight lines multiplied by a street factor (1.293); there is no traffic or congestion.
- Charging results are demand in kW and kWh. The model does not compute voltages or tell whether the local grid is overloaded.
- Transport thresholds and habits are set for the study areas. Review them before using the model elsewhere.

## Citation

The paper that describes the model is in preparation. Until it is published, please cite this repository.

## Funding

This project has been funded by Grant PCI2023-145951-2, supported by MCIN/AEI/10.13039/501100011033 under the Driving Urban Transitions Partnership (F-DUT-2022-0241), co-funded by the European Commission. The authors acknowledge the technical and human support provided by the DIPC Supercomputing Centre.

Map data © OpenStreetMap contributors, available under the Open Database License.
