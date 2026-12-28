# CogniCity: agent-based simulation of urban mobility and electric vehicle charging

CogniCity simulates what every inhabitant of a district does during a week: where they go, how they travel, and when and where their electric cars need to charge. It is an open agent-based model (ABM) in Python for researchers, city planners and energy analysts who have **little local data**: it needs OpenStreetMap, aggregate demographics and a small travel survey, not mobile-phone traces or smart-meter data.

**What you get:** daily activity schedules, transport mode choice, travel time, cost, energy use and CO2 emissions per person and vehicle, and EV charging demand at 100 m resolution.

**Any district.** Write its name and how many people live there: the boundary and the buildings are downloaded from OpenStreetMap, a synthetic population is created and a week of their life is simulated.

## Quick start

```bash
git clone https://github.com/ADivassonJ/CogniCity.git
cd CogniCity
pip install -r requirements.txt
python codes/CogniCity.py "Kanaleneiland" --city Utrecht --population 1000
```

Without arguments, `python codes/CogniCity.py` asks for the district. The Excel files are saved in `results/Kanaleneiland/`. The first run downloads the map of the city; later runs do not need the internet.

The OpenStreetMap servers are free and often overloaded. The program tries a second server, waits and asks again for about an hour, and saves every answer. If they still do not respond, run the same command later: it continues where it stopped. If you have your own Overpass server, use `--map-server URL`.

If the place cannot be used, the program says why:

| Message | What to do |
|---|---|
| Not found in OpenStreetMap | Use the local spelling. With `--city`, it suggests similar names |
| No district boundary | Give one with `--boundary limits.geojson --city Name` (draw it at [geojson.io](https://geojson.io)), or use a circle: `--radius 500` |
| Other places have the same name | Add `--city` |

### The base case

A new district has a map but no data about its people. The program says so and asks:

```
No data has been found for Kanaleneiland. Missing tables: ...
Do you want to use the base case? (yes/no):
```

The base case is Kanaleneiland (Utrecht, the Netherlands), the case study for which the model was developed (paper: [DOI TO BE ADDED HERE]). If you accept, its ages, families, vehicles, habits and distances are copied to `data/<area>/archetypes/`. In the example above they are the data of the district itself. **In any other district, the results show how the model works, but they do not represent it** until you edit those tables with local data. In every run, the program lists the tables that are still those of the base case.

After editing the tables, delete the `pop_*.parquet` files in `data/<area>/population/`, except `pop_building`, and the old results, so that both are created again. If you change the opening hours (`pop_archetypes_building`), delete `pop_building` too.

To run without questions, add `--base-case`.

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

The scripts in `codes/subcodes/Tests/` draw maps and figures from the results, and study the charging of the electric cars per minute and per 100 m cell.

**[How CogniCity works](docs/MODEL.md)** explains every step in detail: the methods and the reasons for them, the input tables, the output columns, the assumptions and how to change the model.

## Using it from Python

```python
from CogniCity import CogniCity          # run from the codes/ folder

CogniCity(
    population=1000,         # inhabitants to create (ignored if the area already has a population)
    study_area="Kanaleneiland",
    city="Utrecht",          # optional: to choose between places with the same name
    days=("Mo", "Tu"),       # default: the whole week
    seed=42,                 # same seed, same results
    WP3_active=False,        # V2G adoption module
    scenario=None,           # optional: a name, to keep several versions of the same area
    base_case=True,          # use the data of the base case if the area has none
)
```

`python codes/CogniCity.py --help` lists the same options for the command line.

If the results already exist in the output folder, nothing is recomputed: choose another `results_folder` or delete them first.

| Output file | One row per |
|---|---|
| `<area>_todolist.xlsx` | citizen, day and activity |
| `<area>_schedule_citizen.xlsx` | citizen, day and trip, with time, cost, energy and emissions |
| `<area>_schedule_vehicle.xlsx` | vehicle, day and stop |
| `<area>_schedule_*_quantified_24.xlsx` | agent, day and hour (values accumulated through the day) |
| `<area>_daily_total_stats_inferred_24.xlsx` | statistics of the daily totals, by archetype, family type and social class |

## Figures and analysis

The scripts are in `codes/subcodes/Tests/`. All of them work with any area and save PDF, PNG and tables in `results/figures/`:

```bash
python codes/subcodes/Tests/mode_share.py --area Kanaleneiland
```

| Script | What it shows |
|---|---|
| `mode_share.py` | Transport mode by type of citizen |
| `activity_by_hour.py` | What people or vehicles do at each hour |
| `travel_violins.py` | Distribution of time, cost and CO2, by citizen or family type |
| `study_area_map.py` | Buildings of the city, and where the inhabitants work or study |
| `hourly_map.py` | Interactive map of where people are at each hour |
| `energy_map.py` | Energy of the electric cars in each 100 m cell |
| `charging_optimization.py` | Charging power per minute, with immediate and with optimised charging |
| `charging_home_vs_work.py` | Charging at home, at work, and the best mix |
| `compare_results.py` | Change between two simulations |
| `replications.py` | How much the results vary by chance |
| `electrical_grid_map.py` | Optional: area supplied by each node, if you have the electrical grid |

Common options: several areas (`--area A B`), another results folder (`--results`), another output folder (`--out`) and opening the figures (`--show`).

## Repository layout

| Path | Contents |
|---|---|
| `codes/CogniCity.py` | The program |
| `codes/subcodes/` | The model |
| `codes/subcodes/Tests/` | Figures and analysis |
| `system/base_case/` | Tables of the base case |
| `system/system_management.xlsx` | Which activities take place on each day |
| `data/<area>/` | Tables, map and population of each area. Created when the program runs |
| `results/<area>/` | Results. Created when the program runs |
| `docs/MODEL.md` | Complete description of the model |
| `tests/` | Automatic checks: `python -m unittest discover tests` |
| `AGENTS.md` | Guide for AI coding assistants, also useful for people |

## Limits

The most important ones. The complete list is in [docs/MODEL.md](docs/MODEL.md#14-assumptions-and-known-behaviour).

- Distances are straight lines multiplied by a street factor (1.293); there is no traffic or congestion.
- Charging results are demand in kW and kWh. The model does not compute voltages or tell whether the local grid is overloaded.
- Habits, vehicles and the distance thresholds of the transport choice come from Dutch data. Review them before drawing conclusions about other countries.
- Only the municipality of the district is downloaded, up to 15 km. People who work or shop further away leave the map.
- The quality of the map depends on OpenStreetMap. Where most buildings have no use assigned, those of the district are treated as homes.

## Future work

- **More flexible family archetypes.** The model creates more one-person households than the input tables ask for (71 % instead of 54 % in Kanaleneiland), and more households in total. The numbers of people by age and the shares of family types cannot both be met with the current archetypes, because young people never live with their parents and there are no families with one child. As vehicles are assigned by household, this may also affect the number of cars.
- **Download area based on travel distances.** The model now downloads the municipality of the district, whose limits have little to do with where people go. In small municipalities, most destinations are left outside the map and become "virtual" places without coordinates: 87 % of the errands in a test with a district of a municipality of about 40 km². A buffer around the district would make more sense, with a radius calculated from the distances in the input tables, so that only exceptionally long trips are virtual. With the base case it would be about 14 km. That is an area of almost 600 km², about six times the municipality of Utrecht, so it also needs a lighter source of map data than the public servers, such as regional OpenStreetMap extracts.

## Citation

The paper that describes the model is in preparation. Until it is published, please cite this repository.

## Funding

This project has been funded by Grant PCI2023-145951-2, supported by MCIN/AEI/10.13039/501100011033 under the Driving Urban Transitions Partnership (F-DUT-2022-0241), co-funded by the European Commission. The authors acknowledge the technical and human support provided by the DIPC Supercomputing Centre.

Map data © OpenStreetMap contributors, available under the Open Database License.
